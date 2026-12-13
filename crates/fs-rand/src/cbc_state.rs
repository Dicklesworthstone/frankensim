//! Canonical portable state serialization, independent invariant checking,
//! non-reissuable budget authority, pause/resume/migrate, and deterministic
//! lineage forking for exact CBC lattice construction (bead
//! `frankensim-epic-bedrock-6ys.20.8`).
//!
//! Every serialized [`CbcState`] is a versioned, canonical little-endian byte
//! frame authenticated by a domain-separated 256-bit SHA-256 digest over:
//! - magic, identity domain, and every schema/protocol/cursor/theorem version,
//! - target compatibility class (pointer width, host endianness, determinism),
//! - problem, execution mode, admitted budgets, and sealed schedule digest,
//! - immutable origin admission digest, lineage identity, parent state root,
//!   fork index, monotonic continuation epoch, cumulative `work_spent`,
//!   non-reissuable `remaining_budget_authority`, and progress-chain root,
//! - exact committed generator prefix `z`, canonical normalized product limbs,
//!   complete resumable phase & limb microcursor state (with allocator-rounded
//!   capacity excluded in favor of admitted deterministic bounds), and any
//!   retained [`CbcPrefixCertificate`]s.
//!
//! Decoding is strictly iterative and bounded: every count, limb width, and
//! total payload size is checked against [`CbcDecodeLimits`] before any
//! fallible reservation (`try_reserve_exact`), rejecting truncation, trailing
//! bytes, non-canonical limbs, impossible cursor combinations, stale versions,
//! target incompatibilities, and tampered digests fail-closed.
//!
//! # Cross-ISA and No-Claim Policy
//! - Canonical wire bytes are little-endian and bit-identical across thread
//!   counts on the same target ABI.
//! - [`CbcCrossIsaPolicy::StrictSameTarget`] refuses cross-pointer-width or
//!   cross-endian resume with a structured [`CbcStateError::TargetIncompatible`]
//!   diagnostic because [`CbcAdmission`] binds host `usize`/`isize` capacity
//!   and inline owner sizes.
//! - [`CbcCrossIsaPolicy::ExactIntegerPortable`] explicitly permits migrating
//!   the exact mathematical integer state across pointer widths ONLY when the
//!   destination target supplies its own freshly validated [`CbcAdmission`]
//!   covering the problem and remaining work; it explicitly makes NO claim of
//!   cross-ISA `CbcEstimate::logical_state_bytes` equality.

#![forbid(unsafe_code)]

use core::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use crate::cbc::{
    CBC_ADMISSION_SCHEMA_VERSION, CbcAdmission, CbcExecutionMode, CbcExecutionSchedule, CbcProblem,
};
use crate::cbc_cert::{
    ADMISSIBLE_RULE_UNITS, CBC_CERTIFICATE_SCHEMA_VERSION, CbcCertError, CbcPrefixCertificate,
    TIE_RULE_LOWEST_CANDIDATE, verify_consistency_admitted,
};
use crate::cbc_exec::{
    CBC_EXECUTOR_SCHEMA_VERSION, CbcControl, CbcExecError, CbcExecutor, CbcPoll, Phase,
    RUN_PROTOCOL_VERSION, ScanAccum,
};
use crate::cbc_limb::{ExactOpKind, LIMB_CURSOR_VERSION, LimbCursor, factor_limbs_u32};
use crate::qmc::{ExactNat, exact_kernel_numerator, gcd, lattice_residue};

/// Fixed 8-byte magic tag at the start of every canonical CBC state frame.
pub const CBC_STATE_MAGIC: [u8; 8] = *b"FSCBCST\0";

/// Identity domain embedded verbatim in every canonical CBC state frame and
/// used to domain-separate every SHA-256 digest in this module.
pub const CBC_STATE_IDENTITY_DOMAIN: &str = "org.frankensim.fs-rand.cbc-state.v1";

/// Version of the canonical CBC state wire format.
pub const CBC_STATE_SCHEMA_VERSION: u32 = 1;

/// Version of the exact Bernoulli-B₂ / lowest-candidate-wins / units-modulo-n
/// CBC theorem semantics bound into every canonical state frame.
pub const CBC_THEOREM_VERSION: u32 = 1;

/// Explicit no-claim statement attached to every `.20.10` state contribution.
pub const CBC_STATE_NO_CLAIM_POLICY: &str =
    "Exact-integer mathematical state is canonical little-endian and bit-stable across threads on the same ISA; CbcAdmission logical_state_bytes and owner layout sizes remain host-ABI-specific (no cross-ISA memory-estimate equality claimed). Cross-ISA migration requires explicit ExactIntegerPortable policy and destination re-admission; allocator rounding, OS RSS, and elapsed wall time remain no-claims.";

const SHA256_LEN: usize = 32;
const POLL_CHUNK_ITEMS: usize = 64;

/// Determinism contract carried inside every canonical CBC state frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CbcDeterminismMode {
    /// Exact base-2³² arbitrary-precision integer arithmetic in canonical
    /// ascending point/candidate order with deterministic limb cursors.
    ExactIntegerCanonical = 1,
}

impl CbcDeterminismMode {
    const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::ExactIntegerCanonical),
            _ => None,
        }
    }
}

/// Cross-ISA compatibility policy governing state verification, resume, and migration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbcCrossIsaPolicy {
    /// Require exact match of pointer width, host endianness class, and
    /// admission layout authority. Any mismatch fails closed.
    StrictSameTarget,
    /// Permit migrating exact-integer mathematical state across host pointer
    /// widths or endianness classes provided the destination supplies a current
    /// [`CbcAdmission`] covering the same problem, mode, schedule, and remaining work.
    ExactIntegerPortable,
}

/// Host target compatibility class sealed into every canonical state frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcTargetCompatibilityClass {
    /// Host `usize::BITS` (e.g. 64 or 32).
    pub pointer_width_bits: u32,
    /// Host endianness tag (`1` = little-endian, `2` = big-endian).
    /// Wire bytes are always canonical little-endian regardless of host tag.
    pub host_endianness_tag: u8,
    /// Determinism class of the state.
    pub determinism_mode: CbcDeterminismMode,
}

impl CbcTargetCompatibilityClass {
    /// Compatibility class of the currently executing target.
    #[must_use]
    pub const fn current() -> Self {
        Self {
            pointer_width_bits: usize::BITS,
            host_endianness_tag: if cfg!(target_endian = "little") { 1 } else { 2 },
            determinism_mode: CbcDeterminismMode::ExactIntegerCanonical,
        }
    }
}

/// Explicit bounded-decode limits enforced BEFORE any fallible allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcDecodeLimits {
    /// Hard byte ceiling on the entire canonical frame.
    pub max_frame_bytes: usize,
    /// Hard ceiling on point count `n` (product vector length).
    pub max_products: usize,
    /// Hard ceiling on limbs per resident product.
    pub max_product_limbs: usize,
    /// Hard ceiling on limbs per exact candidate score.
    pub max_score_limbs: usize,
    /// Hard ceiling on lattice dimension `d`.
    pub max_dimension: usize,
    /// Hard ceiling on retained prefix certificates.
    pub max_certificates: usize,
    /// Hard ceiling on tie-class length per scan or certificate.
    pub max_tie_class: usize,
}

impl CbcDecodeLimits {
    /// Conservative bounded defaults suitable for untrusted-input pre-checks.
    #[must_use]
    pub const fn default_bounded() -> Self {
        Self {
            max_frame_bytes: 64 * 1024 * 1024,
            max_products: 1_048_576,
            max_product_limbs: 65_536,
            max_score_limbs: 65_536,
            max_dimension: 16_384,
            max_certificates: 16_384,
            max_tie_class: 1_048_576,
        }
    }

    /// Derive exact tight decode ceilings directly from a validated [`CbcAdmission`].
    #[must_use]
    pub fn from_admission(admission: &CbcAdmission) -> Self {
        let est = admission.estimate();
        let n = usize::try_from(admission.problem().point_count()).unwrap_or(usize::MAX);
        let d = admission.problem().dimension();
        let prod_limbs = usize::try_from(est.product_capacity_limbs()).unwrap_or(usize::MAX);
        let score_limbs = usize::try_from(est.score_capacity_limbs()).unwrap_or(usize::MAX);
        let tie_max = usize::try_from(est.admissible_candidates_per_prefix()).unwrap_or(usize::MAX);
        let certs = if admission.mode() == CbcExecutionMode::Certified {
            d.saturating_sub(1)
        } else {
            0
        };
        // Conservative frame-byte ceiling covering header + products + z + scan + certs + trailer.
        let prod_bytes = n
            .saturating_mul(prod_limbs.saturating_add(1))
            .saturating_mul(4);
        let cert_bytes = certs.saturating_mul(
            d.saturating_add(score_limbs.saturating_mul(2))
                .saturating_add(tie_max)
                .saturating_add(16)
                .saturating_mul(4),
        );
        let scan_bytes = score_limbs
            .saturating_mul(3)
            .saturating_add(tie_max)
            .saturating_add(64)
            .saturating_mul(4);
        let max_frame_bytes = 2048_usize
            .saturating_add(d.saturating_mul(4))
            .saturating_add(prod_bytes)
            .saturating_add(scan_bytes)
            .saturating_add(cert_bytes);
        Self {
            max_frame_bytes,
            max_products: n,
            max_product_limbs: prod_limbs,
            max_score_limbs: score_limbs,
            max_dimension: d,
            max_certificates: certs,
            max_tie_class: tie_max,
        }
    }
}

/// Structured explain diagnostic and ranked fixes for any [`CbcStateError`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CbcStateDiagnostic {
    /// Stable machine-readable error class identifier.
    pub code: &'static str,
    /// Human-readable explanation of what failed.
    pub summary: String,
    /// Ranked remediations (highest-leverage action first).
    pub ranked_fixes: &'static [&'static str],
}

/// Fail-closed refusal surface for CBC canonical state encode, decode,
/// verification, resume, migration, fork, and continuation authority.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CbcStateError {
    /// Leading 8-byte frame magic did not match [`CBC_STATE_MAGIC`].
    InvalidMagic,
    /// Embedded identity domain did not match [`CBC_STATE_IDENTITY_DOMAIN`].
    InvalidDomain,
    /// One of the bound schema, protocol, cursor, or theorem versions is unsupported or stale.
    UnsupportedVersion {
        /// Version field name.
        field: &'static str,
        /// Version expected by this binary.
        expected: u32,
        /// Version decoded from the frame.
        actual: u32,
    },
    /// Host target compatibility class mismatch under [`CbcCrossIsaPolicy::StrictSameTarget`].
    TargetIncompatible {
        /// Expected host pointer width in bits.
        expected_pointer_bits: u32,
        /// State host pointer width in bits.
        actual_pointer_bits: u32,
        /// Expected host endianness tag.
        expected_endian: u8,
        /// State host endianness tag.
        actual_endian: u8,
    },
    /// Input byte slice ended before the declared structure finished.
    TruncatedFrame,
    /// Unconsumed trailing bytes remained after the authenticated trailer.
    TrailingBytes {
        /// Count of unexpected extra bytes.
        extra: usize,
    },
    /// Frame exceeded `CbcDecodeLimits::max_frame_bytes` before parsing.
    FrameTooLarge {
        /// Observed frame size in bytes.
        actual: usize,
        /// Configured ceiling in bytes.
        limit: usize,
    },
    /// A declared element count or product exceeded [`CbcDecodeLimits`] before allocation.
    DecodeLimitExceeded {
        /// Field whose count exceeded the bound.
        field: &'static str,
        /// Count declared in the wire bytes.
        count: usize,
        /// Admitted limit.
        limit: usize,
    },
    /// Fallible buffer reservation failed (`try_reserve_exact`).
    AllocationDenied {
        /// Storage field name.
        field: &'static str,
        /// Element count requested.
        requested: usize,
    },
    /// Wire encoding violated canonicality (e.g. non-canonical trailing zero limbs,
    /// invalid boolean/tag byte, or non-ascending tie class).
    NonCanonicalEncoding {
        /// Field name.
        field: &'static str,
        /// Exact violation description.
        detail: &'static str,
    },
    /// Domain-separated SHA-256 frame authentication digest did not match payload bytes.
    DigestMismatch,
    /// Bound execution schedule digest did not match the supplied admission's schedule.
    ScheduleDigestMismatch,
    /// Supplied admission receipt is stale or disagrees with the serialized problem/mode/budgets.
    AdmissionMismatch {
        /// Exact mismatch description.
        detail: &'static str,
    },
    /// Impossible phase, candidate, point, or limb-microcursor combination.
    InvalidCursor {
        /// Exact cursor violation description.
        detail: &'static str,
    },
    /// Deep arithmetic audit proved a resident product does not equal the exact
    /// kernel product determined by `(n, z)` and current `Init`/`Update` progress.
    ProductInvariantMismatch {
        /// First disagreeing lattice point index.
        point_index: usize,
    },
    /// Retained prefix certificate failed independent consistency verification.
    CertificateInvariantFailed {
        /// Certificate index.
        index: usize,
        /// Underlying certificate checker refusal.
        error: CbcCertError,
    },
    /// Executor or state is irreversibly poisoned and cannot be paused, resumed, or forked.
    PoisonedState,
    /// Attempted to mint fresh work, rewind `work_spent`, or double-spend parent authority.
    BudgetReissuanceAttempt {
        /// Exact budget conservation violation.
        detail: &'static str,
    },
    /// Requested fork splits or resume requires more remaining authority than available.
    InsufficientBudgetAuthority {
        /// Work units requested.
        requested: u128,
        /// Remaining work authority available.
        available: u128,
    },
    /// Attempted to resume or fork an already-consumed `(lineage_id, continuation_epoch)` token.
    DuplicateContinuation {
        /// Conflicting lineage identifier.
        lineage_id: [u8; 32],
        /// Already-consumed continuation epoch.
        epoch: u64,
    },
    /// Continuation epoch regressed below the latest committed epoch for this lineage.
    EpochRegression {
        /// Highest previously committed epoch.
        previous: u64,
        /// Attempted regressive epoch.
        attempted: u64,
    },
    /// Cancellation observed at a bounded encode/decode/verify/publish boundary.
    Cancelled,
    /// A panic inside a callback or transition was contained without partial publication.
    PanicContained {
        /// Stable panic classification.
        reason: &'static str,
    },
}

impl core::fmt::Display for CbcStateError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let d = self.explain();
        write!(f, "[{}] {}", d.code, d.summary)
    }
}

impl std::error::Error for CbcStateError {}

impl CbcStateError {
    /// Structured explain diagnostic and ranked remediations for this refusal.
    #[must_use]
    pub fn explain(&self) -> CbcStateDiagnostic {
        match self {
            Self::InvalidMagic => CbcStateDiagnostic {
                code: "cbc-state/invalid-magic",
                summary: "frame magic did not match FSCBCST\\0".to_owned(),
                ranked_fixes: &[
                    "verify the input artifact is a canonical fs-rand CBC state frame",
                    "check for transport corruption or cross-type checkpoint mixup",
                ],
            },
            Self::InvalidDomain => CbcStateDiagnostic {
                code: "cbc-state/invalid-domain",
                summary: "frame identity domain did not match org.frankensim.fs-rand.cbc-state.v1"
                    .to_owned(),
                ranked_fixes: &[
                    "reject foreign-domain checkpoints rather than coercing them",
                    "re-export state using the current fs-rand::cbc_state encoder",
                ],
            },
            Self::UnsupportedVersion {
                field,
                expected,
                actual,
            } => CbcStateDiagnostic {
                code: "cbc-state/stale-version",
                summary: format!(
                    "stale or unsupported {field} version: expected {expected}, got {actual}"
                ),
                ranked_fixes: &[
                    "re-admit and rerun the CBC problem under the current schema version",
                    "replay with the exact archived binary matching the frame's schema version",
                ],
            },
            Self::TargetIncompatible {
                expected_pointer_bits,
                actual_pointer_bits,
                expected_endian,
                actual_endian,
            } => CbcStateDiagnostic {
                code: "cbc-state/incompatible-target",
                summary: format!(
                    "target compatibility mismatch: host=({expected_pointer_bits}-bit, endian={expected_endian}) vs state=({actual_pointer_bits}-bit, endian={actual_endian})"
                ),
                ranked_fixes: &[
                    "resume on a matching target pointer width/endianness class",
                    "migrate explicitly with CbcCrossIsaPolicy::ExactIntegerPortable and a fresh destination CbcAdmission",
                ],
            },
            Self::TruncatedFrame => CbcStateDiagnostic {
                code: "cbc-state/truncated-frame",
                summary: "canonical frame ended prematurely before all fields and digest were read"
                    .to_owned(),
                ranked_fixes: &[
                    "restore the last atomically published checkpoint slot",
                    "verify storage/network transfer completeness before decoding",
                ],
            },
            Self::TrailingBytes { extra } => CbcStateDiagnostic {
                code: "cbc-state/trailing-bytes",
                summary: format!("frame contained {extra} unexpected trailing byte(s)"),
                ranked_fixes: &[
                    "slice the exact canonical frame length with no framing padding",
                    "treat concatenated/ambiguous frames as corrupt and discard",
                ],
            },
            Self::FrameTooLarge { actual, limit } => CbcStateDiagnostic {
                code: "cbc-state/frame-too-large",
                summary: format!(
                    "frame size {actual} bytes exceeds decode limit {limit} bytes"
                ),
                ranked_fixes: &[
                    "derive CbcDecodeLimits::from_admission(&admission) for the admitted problem",
                    "reject untrusted oversized frames before allocation",
                ],
            },
            Self::DecodeLimitExceeded {
                field,
                count,
                limit,
            } => CbcStateDiagnostic {
                code: "cbc-state/decode-limit-exceeded",
                summary: format!("field {field} count {count} exceeds decode limit {limit}"),
                ranked_fixes: &[
                    "supply CbcDecodeLimits matching the admitted CbcAdmission",
                    "reject hostile resource-bomb frame counts before allocation",
                ],
            },
            Self::AllocationDenied { field, requested } => CbcStateDiagnostic {
                code: "cbc-state/allocation-denied",
                summary: format!("fallible reservation failed for {field} ({requested} elements)"),
                ranked_fixes: &[
                    "re-admit with a smaller memory budget or free host memory",
                    "migrate to a host with sufficient RAM for the admitted problem",
                ],
            },
            Self::NonCanonicalEncoding { field, detail } => CbcStateDiagnostic {
                code: "cbc-state/noncanonical-encoding",
                summary: format!("non-canonical encoding in {field}: {detail}"),
                ranked_fixes: &[
                    "reject non-canonical wire encodings fail-closed",
                    "produce frames exclusively via CbcState::to_canonical_bytes_checked",
                ],
            },
            Self::DigestMismatch => CbcStateDiagnostic {
                code: "cbc-state/digest-mismatch",
                summary: "SHA-256 frame authentication digest did not match payload bytes"
                    .to_owned(),
                ranked_fixes: &[
                    "discard the corrupted or tampered frame",
                    "restore from the last verified lineage checkpoint",
                ],
            },
            Self::ScheduleDigestMismatch => CbcStateDiagnostic {
                code: "cbc-state/stale-schedule",
                summary: "serialized schedule digest disagrees with the current admission schedule"
                    .to_owned(),
                ranked_fixes: &[
                    "resume with the exact CbcAdmission whose schedule matches the state",
                    "re-run construction from scratch if debit schedule semantics changed",
                ],
            },
            Self::AdmissionMismatch { detail } => CbcStateDiagnostic {
                code: "cbc-state/admission-mismatch",
                summary: format!("admission authority mismatch: {detail}"),
                ranked_fixes: &[
                    "provide a current CbcAdmission matching the state's problem and execution mode",
                    "do not mix Construction and Certified admissions across resume",
                ],
            },
            Self::InvalidCursor { detail } => CbcStateDiagnostic {
                code: "cbc-state/invalid-cursor",
                summary: format!("impossible phase or microcursor state: {detail}"),
                ranked_fixes: &[
                    "reject the inconsistent state without advancing the solver",
                    "resume from the most recent independently verified checkpoint",
                ],
            },
            Self::ProductInvariantMismatch { point_index } => CbcStateDiagnostic {
                code: "cbc-state/product-mismatch",
                summary: format!(
                    "deep arithmetic audit found resident product mismatch at point {point_index}"
                ),
                ranked_fixes: &[
                    "reject the tampered/corrupted product state",
                    "replay from the last clean checkpoint or recompute from the committed prefix z",
                ],
            },
            Self::CertificateInvariantFailed { index, error } => CbcStateDiagnostic {
                code: "cbc-state/certificate-invalid",
                summary: format!("retained certificate[{index}] failed verification: {error:?}"),
                ranked_fixes: &[
                    "reject the corrupted certified state",
                    "resume from a verified pre-corruption checkpoint",
                ],
            },
            Self::PoisonedState => CbcStateDiagnostic {
                code: "cbc-state/poisoned",
                summary: "executor or state is irreversibly poisoned after a contained fault"
                    .to_owned(),
                ranked_fixes: &[
                    "do not resume or publish from a poisoned executor",
                    "resume from the last committed checkpoint captured before the fault",
                ],
            },
            Self::BudgetReissuanceAttempt { detail } => CbcStateDiagnostic {
                code: "cbc-state/budget-reissuance",
                summary: format!("budget conservation or anti-reissuance violation: {detail}"),
                ranked_fixes: &[
                    "preserve cumulative work_spent and partition remaining_budget_authority explicitly",
                    "authorize additional budget via fork_state_with_new_admission rather than mutating state",
                ],
            },
            Self::InsufficientBudgetAuthority {
                requested,
                available,
            } => CbcStateDiagnostic {
                code: "cbc-state/insufficient-budget",
                summary: format!(
                    "requested work authority {requested} exceeds remaining non-reissuable authority {available}"
                ),
                ranked_fixes: &[
                    "reduce requested fork allocations so their sum <= remaining_budget_authority",
                    "re-authorize additional budget explicitly via fork_state_with_new_admission",
                ],
            },
            Self::DuplicateContinuation { epoch, .. } => CbcStateDiagnostic {
                code: "cbc-state/duplicate-continuation",
                summary: format!(
                    "continuation token for epoch {epoch} was already consumed on this lineage"
                ),
                ranked_fixes: &[
                    "resume from the latest published epoch rather than replaying a spent checkpoint",
                    "create an explicit budgeted fork before launching parallel continuations",
                ],
            },
            Self::EpochRegression {
                previous,
                attempted,
            } => CbcStateDiagnostic {
                code: "cbc-state/epoch-regression",
                summary: format!(
                    "continuation epoch {attempted} regressed behind committed epoch {previous}"
                ),
                ranked_fixes: &[
                    "load the newest checkpoint for this lineage",
                    "avoid overwriting newer state slots with stale snapshots",
                ],
            },
            Self::Cancelled => CbcStateDiagnostic {
                code: "cbc-state/cancelled",
                summary: "operation cancelled cleanly at a bounded checkpoint with no partial publication"
                    .to_owned(),
                ranked_fixes: &[
                    "retry with an active poll handle once cancellation clears",
                    "retain the previously committed checkpoint slot intact",
                ],
            },
            Self::PanicContained { reason } => CbcStateDiagnostic {
                code: "cbc-state/panic-contained",
                summary: format!("contained panic ({reason}) without partial publication"),
                ranked_fixes: &[
                    "fix the faulting callback before retrying",
                    "existing published checkpoint remains valid and uncorrupted",
                ],
            },
        }
    }
}

/// Serialized representation of an in-flight candidate accumulation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CbcSerializedAccum {
    /// Raw running score limbs (may hold zero-filled working limbs while active).
    pub score_limbs: Vec<u32>,
    /// Next lattice point to visit (`< point_count`).
    pub next_point: u32,
    /// Point index owning `micro` when a microprogram is paused mid-operation.
    pub micro_point: u32,
    /// Optional paused limb-level microcursor (with `limit` canonicalized to `score_capacity_limbs`).
    pub micro: Option<LimbCursor>,
}

/// Serialized representation of the resumable executor phase.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CbcSerializedPhase {
    /// First-component initialization (`z` empty).
    Init {
        /// Next lattice point to initialize (`0..=point_count`).
        next_point: u32,
    },
    /// Candidate scan for the next generator component.
    Scan {
        /// Current candidate under examination (`1..=point_count`).
        candidate: u32,
        /// Candidates already charged to the current tile block.
        tile_candidates: u32,
        /// Active candidate accumulation state, if mid-candidate.
        accum: Option<CbcSerializedAccum>,
        /// Best canonical score limbs and achieving candidate seen so far.
        best: Option<(Vec<u32>, u32)>,
        /// Runner-up canonical score limbs and achieving candidate, if any.
        runner_up: Option<(Vec<u32>, u32)>,
        /// Ascending tie-class candidates achieving `best` (certified mode).
        tie_class: Vec<u32>,
    },
    /// Folding the chosen candidate into resident point products.
    Update {
        /// Winning generator component being folded into `products`.
        chosen: u32,
        /// Next lattice point to fold (`0..=point_count`).
        next_point: u32,
    },
    /// All components chosen; lattice ready.
    Done,
}

/// Immutable lineage & budget-authority receipt attached to every pause,
/// resume, fork, migration, or atomic publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcLineageReceipt {
    /// Immutable origin admission digest shared across resumes and forks.
    pub origin_admission_digest: [u8; 32],
    /// Current lineage identifier (distinct per forked branch).
    pub lineage_id: [u8; 32],
    /// Authenticated state root of the immediate parent checkpoint (`[0; 32]` at root).
    pub parent_state_root: [u8; 32],
    /// Fork branch index (`0` on root lineage, `1..` on child forks).
    pub fork_index: u32,
    /// Monotonic continuation epoch along this lineage.
    pub continuation_epoch: u64,
    /// Cumulative schedule units already spent (never reset).
    pub work_spent: u128,
    /// Remaining non-reissuable work units authorized for this lineage.
    pub remaining_budget_authority: u128,
    /// Hash-chained progress root across epochs.
    pub progress_chain_root: [u8; 32],
    /// Domain-separated SHA-256 digest of this canonical state frame.
    pub state_root: [u8; 32],
}

/// Immutable state contribution published for downstream bead `.20.10`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcStateContribution {
    /// Canonical state wire schema version.
    pub state_schema_version: u32,
    /// Admission schema version.
    pub admission_schema_version: u32,
    /// Executor schema version.
    pub executor_schema_version: u32,
    /// Certificate schema version (`0` in Construction mode).
    pub certificate_schema_version: u32,
    /// Transactional runner protocol version.
    pub run_protocol_version: u32,
    /// Limb microcursor version.
    pub limb_cursor_version: u32,
    /// Exact CBC theorem semantics version.
    pub theorem_version: u32,
    /// Target compatibility class sealed into the state.
    pub target_class: CbcTargetCompatibilityClass,
    /// Cross-ISA policy under which this contribution was verified.
    pub cross_isa_policy: CbcCrossIsaPolicy,
    /// Lineage, progress chain, and non-reissuable budget receipt.
    pub lineage: CbcLineageReceipt,
    /// Explicit cross-ISA and non-claim policy boundary.
    pub no_claim_boundary: &'static str,
}

/// Result of independently checking a [`CbcState`] without advancing the solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcStateAudit {
    /// Number of resident product entries checked.
    pub verified_products: usize,
    /// Number of retained certificates checked.
    pub verified_certificates: usize,
    /// Whether deep exact product recomputation from `(n, z)` ran.
    pub deep_arithmetic_checked: bool,
    /// Authenticated SHA-256 root of the audited canonical frame.
    pub state_root: [u8; 32],
}

/// Portable, versioned, authenticated exact-CBC execution state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CbcState {
    /// Canonical state wire schema version.
    pub state_schema_version: u32,
    /// Admission receipt schema version.
    pub admission_schema_version: u32,
    /// Tiled executor schema version.
    pub executor_schema_version: u32,
    /// Certificate schema version (`0` in construction mode).
    pub certificate_schema_version: u32,
    /// Strict transactional run-protocol version.
    pub run_protocol_version: u32,
    /// Limb-cursor microprogram version.
    pub limb_cursor_version: u32,
    /// Exact CBC theorem semantics version.
    pub theorem_version: u32,
    /// Host target ABI compatibility class.
    pub target_class: CbcTargetCompatibilityClass,
    /// Admitted lattice point count `n`.
    pub point_count: u32,
    /// Admitted lattice dimension `d`.
    pub dimension: usize,
    /// Execution capability mode (`Construction` or `Certified`).
    pub mode: CbcExecutionMode,
    /// Whether per-prefix certificate emission is active.
    pub certifying: bool,
    /// Whether certificate storage/work was admitted by the receipt.
    pub certificates_admitted: bool,
    /// Conservative total schedule units admitted for the problem.
    pub admitted_work_units: u128,
    /// Explicit memory ceiling bound into the admission receipt.
    pub admitted_memory_bytes: u128,
    /// Domain-separated SHA-256 digest of the execution debit schedule.
    pub schedule_digest: [u8; 32],
    /// Domain-separated SHA-256 digest of the current admission receipt.
    pub admission_digest: [u8; 32],
    /// Immutable origin admission digest shared across resumes and forks.
    pub origin_admission_digest: [u8; 32],
    /// Unique identifier for this lineage (distinct per fork branch).
    pub lineage_id: [u8; 32],
    /// Authenticated state root of the immediate parent checkpoint.
    pub parent_state_root: [u8; 32],
    /// Fork branch index (`0` on root lineage, `1..` on child forks).
    pub fork_index: u32,
    /// Strictly monotonic continuation epoch counter for this lineage.
    pub continuation_epoch: u64,
    /// Cumulative schedule work units already debited (never reset).
    pub work_spent: u128,
    /// Remaining non-reissuable work authority authorized for this lineage.
    pub remaining_budget_authority: u128,
    /// Hash-chained progress root across epochs and forks.
    pub progress_chain_root: [u8; 32],
    /// Committed whole generator components `z`.
    pub z: Vec<u32>,
    /// Resident canonical normalized exact product limbs per lattice point.
    pub products: Vec<Vec<u32>>,
    /// Complete resumable execution phase and microcursor state.
    pub phase: CbcSerializedPhase,
    /// Retained per-prefix minimality certificates in commit order.
    pub certificates: Vec<CbcPrefixCertificate>,
    /// Domain-separated SHA-256 authentication digest of this canonical frame.
    pub state_root: [u8; 32],
}

impl CbcState {
    /// Extract the immutable lineage and budget-authority receipt.
    #[must_use]
    pub const fn lineage_receipt(&self) -> CbcLineageReceipt {
        CbcLineageReceipt {
            origin_admission_digest: self.origin_admission_digest,
            lineage_id: self.lineage_id,
            parent_state_root: self.parent_state_root,
            fork_index: self.fork_index,
            continuation_epoch: self.continuation_epoch,
            work_spent: self.work_spent,
            remaining_budget_authority: self.remaining_budget_authority,
            progress_chain_root: self.progress_chain_root,
            state_root: self.state_root,
        }
    }

    /// Build the immutable `.20.10` state contribution carrying explicit
    /// schema versions, lineage, cross-ISA policy, and no-claim boundary.
    #[must_use]
    pub const fn contribution(&self, policy: CbcCrossIsaPolicy) -> CbcStateContribution {
        CbcStateContribution {
            state_schema_version: self.state_schema_version,
            admission_schema_version: self.admission_schema_version,
            executor_schema_version: self.executor_schema_version,
            certificate_schema_version: self.certificate_schema_version,
            run_protocol_version: self.run_protocol_version,
            limb_cursor_version: self.limb_cursor_version,
            theorem_version: self.theorem_version,
            target_class: self.target_class,
            cross_isa_policy: policy,
            lineage: self.lineage_receipt(),
            no_claim_boundary: CBC_STATE_NO_CLAIM_POLICY,
        }
    }

    /// Encode this state into its canonical, authenticated little-endian byte
    /// frame without cancellation interruption.
    pub fn to_canonical_bytes(&self) -> Result<Vec<u8>, CbcStateError> {
        let mut keep = || CbcControl::Continue;
        self.to_canonical_bytes_checked(&mut keep)
    }

    /// Encode this state into its canonical, authenticated little-endian byte
    /// frame, observing `poll` at bounded chunk boundaries and containing any
    /// callback panic without partial publication.
    pub fn to_canonical_bytes_checked(
        &self,
        poll: &mut dyn CbcPoll,
    ) -> Result<Vec<u8>, CbcStateError> {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            encode_state_payload(self, poll)
        }));
        match outcome {
            Err(payload) => Err(CbcStateError::PanicContained {
                reason: contained_panic_reason(payload.as_ref()),
            }),
            Ok(Err(e)) => Err(e),
            Ok(Ok(mut payload)) => {
                if matches!(poll.poll(), CbcControl::Cancel) {
                    return Err(CbcStateError::Cancelled);
                }
                let digest = sha256_domain(CBC_STATE_IDENTITY_DOMAIN.as_bytes(), &payload);
                payload
                    .try_reserve_exact(SHA256_LEN)
                    .map_err(|_| CbcStateError::AllocationDenied {
                        field: "frame_digest",
                        requested: SHA256_LEN,
                    })?;
                payload.extend_from_slice(&digest);
                Ok(payload)
            }
        }
    }

    /// Decode and authenticate a canonical byte frame iteratively under `limits`.
    pub fn from_canonical_bytes(
        bytes: &[u8],
        limits: &CbcDecodeLimits,
    ) -> Result<Self, CbcStateError> {
        let mut keep = || CbcControl::Continue;
        Self::from_canonical_bytes_checked(bytes, limits, &mut keep)
    }

    /// Decode and authenticate a canonical byte frame iteratively under `limits`,
    /// polling `poll` at bounded chunk boundaries and rejecting any oversized,
    /// truncated, trailing, non-canonical, stale-version, or tampered frame
    /// before constructing state.
    pub fn from_canonical_bytes_checked(
        bytes: &[u8],
        limits: &CbcDecodeLimits,
        poll: &mut dyn CbcPoll,
    ) -> Result<Self, CbcStateError> {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            decode_state_frame(bytes, limits, poll)
        }));
        match outcome {
            Err(payload) => Err(CbcStateError::PanicContained {
                reason: contained_panic_reason(payload.as_ref()),
            }),
            Ok(res) => res,
        }
    }
}

/// Deterministic, zero-allocation, domain-separated SHA-256 digest of a
/// [`CbcExecutionSchedule`] and its admitted limb/unit-group capacities.
#[must_use]
pub fn schedule_digest(admission: &CbcAdmission) -> [u8; 32] {
    let est = admission.estimate();
    let sched: CbcExecutionSchedule = admission.execution_schedule();
    let mut h = sha256_domain_start(b"org.frankensim.fs-rand.cbc-schedule.v1");
    for w in sched.canonical_words() {
        h.update(&w.to_le_bytes());
    }
    h.update(&est.score_capacity_limbs().to_le_bytes());
    h.update(&est.product_capacity_limbs().to_le_bytes());
    h.update(&est.admissible_candidates_per_prefix().to_le_bytes());
    h.finalize()
}

/// Deterministic, zero-allocation, domain-separated SHA-256 digest binding a
/// [`CbcAdmission`]'s problem, mode, budgets, target pointer width, and
/// schedule digest.
#[must_use]
pub fn admission_digest(admission: &CbcAdmission) -> [u8; 32] {
    let sched = schedule_digest(admission);
    let mut h = sha256_domain_start(b"org.frankensim.fs-rand.cbc-admission.v1");
    h.update(&admission.schema_version().to_le_bytes());
    h.update(&admission.problem().point_count().to_le_bytes());
    h.update(&(admission.problem().dimension() as u64).to_le_bytes());
    h.update(&[match admission.mode() {
        CbcExecutionMode::Construction => 0,
        CbcExecutionMode::Certified => 1,
    }]);
    h.update(&admission.budget().max_work_units().to_le_bytes());
    h.update(&admission.budget().max_memory_bytes().to_le_bytes());
    h.update(&admission.estimate().work_units().to_le_bytes());
    h.update(&admission.estimate().target_pointer_width_bits().to_le_bytes());
    h.update(&sched);
    h.finalize()
}

/// Derive a deterministic root lineage identifier from an admission digest.
#[must_use]
pub fn root_lineage_id(origin_admission: [u8; 32]) -> [u8; 32] {
    sha256_domain(b"org.frankensim.fs-rand.cbc-lineage-root.v1", &origin_admission)
}

/// Derive a deterministic child lineage identifier for a fork branch.
#[must_use]
pub fn fork_lineage_id(
    parent_lineage: [u8; 32],
    parent_state_root: [u8; 32],
    fork_index: u32,
) -> [u8; 32] {
    let mut buf = [0_u8; 68];
    buf[..32].copy_from_slice(&parent_lineage);
    buf[32..64].copy_from_slice(&parent_state_root);
    buf[64..68].copy_from_slice(&fork_index.to_le_bytes());
    sha256_domain(b"org.frankensim.fs-rand.cbc-lineage-fork.v1", &buf)
}

fn advance_progress_chain(
    prev_root: [u8; 32],
    lineage_id: [u8; 32],
    epoch: u64,
    work_spent: u128,
    remaining_authority: u128,
    exec_state_root: u64,
    prefix_len: u64,
) -> [u8; 32] {
    let mut buf = [0_u8; 32 + 32 + 8 + 16 + 16 + 8 + 8];
    buf[0..32].copy_from_slice(&prev_root);
    buf[32..64].copy_from_slice(&lineage_id);
    buf[64..72].copy_from_slice(&epoch.to_le_bytes());
    buf[72..88].copy_from_slice(&work_spent.to_le_bytes());
    buf[88..104].copy_from_slice(&remaining_authority.to_le_bytes());
    buf[104..112].copy_from_slice(&exec_state_root.to_le_bytes());
    buf[112..120].copy_from_slice(&prefix_len.to_le_bytes());
    sha256_domain(b"org.frankensim.fs-rand.cbc-progress-chain.v1", &buf)
}

/// Independently verify all structural, version, target, schedule, admission,
/// canonical-encoding, cursor, budget-conservation, and certificate invariants
/// of a [`CbcState`] WITHOUT advancing the solver.
pub fn verify_cbc_state(
    state: &CbcState,
    admission: &CbcAdmission,
    policy: CbcCrossIsaPolicy,
) -> Result<CbcStateAudit, CbcStateError> {
    verify_state_inner(state, admission, policy, false, None)
}

/// Perform full [`verify_cbc_state`] PLUS deep independent arithmetic audit:
/// recompute every resident `products[p]` directly from `(n, z)` and current
/// `Init`/`Update` progress to detect any tampered product limbs even if the
/// transport digest was re-signed.
pub fn verify_cbc_state_deep(
    state: &CbcState,
    admission: &CbcAdmission,
    policy: CbcCrossIsaPolicy,
    poll: &mut dyn CbcPoll,
) -> Result<CbcStateAudit, CbcStateError> {
    verify_state_inner(state, admission, policy, true, Some(poll))
}

fn verify_state_inner(
    state: &CbcState,
    admission: &CbcAdmission,
    policy: CbcCrossIsaPolicy,
    deep_products: bool,
    mut poll: Option<&mut dyn CbcPoll>,
) -> Result<CbcStateAudit, CbcStateError> {
    if !admission.has_current_authority() {
        return Err(CbcStateError::AdmissionMismatch {
            detail: "supplied CbcAdmission lacks current schema/layout authority",
        });
    }
    if state.state_schema_version != CBC_STATE_SCHEMA_VERSION {
        return Err(CbcStateError::UnsupportedVersion {
            field: "state_schema_version",
            expected: CBC_STATE_SCHEMA_VERSION,
            actual: state.state_schema_version,
        });
    }
    if state.admission_schema_version != CBC_ADMISSION_SCHEMA_VERSION {
        return Err(CbcStateError::UnsupportedVersion {
            field: "admission_schema_version",
            expected: CBC_ADMISSION_SCHEMA_VERSION,
            actual: state.admission_schema_version,
        });
    }
    if state.executor_schema_version != CBC_EXECUTOR_SCHEMA_VERSION {
        return Err(CbcStateError::UnsupportedVersion {
            field: "executor_schema_version",
            expected: CBC_EXECUTOR_SCHEMA_VERSION,
            actual: state.executor_schema_version,
        });
    }
    let expected_cert_ver = match admission.mode() {
        CbcExecutionMode::Construction => 0,
        CbcExecutionMode::Certified => CBC_CERTIFICATE_SCHEMA_VERSION,
    };
    if state.certificate_schema_version != expected_cert_ver {
        return Err(CbcStateError::UnsupportedVersion {
            field: "certificate_schema_version",
            expected: expected_cert_ver,
            actual: state.certificate_schema_version,
        });
    }
    if state.run_protocol_version != RUN_PROTOCOL_VERSION {
        return Err(CbcStateError::UnsupportedVersion {
            field: "run_protocol_version",
            expected: RUN_PROTOCOL_VERSION,
            actual: state.run_protocol_version,
        });
    }
    if state.limb_cursor_version != LIMB_CURSOR_VERSION {
        return Err(CbcStateError::UnsupportedVersion {
            field: "limb_cursor_version",
            expected: LIMB_CURSOR_VERSION,
            actual: state.limb_cursor_version,
        });
    }
    if state.theorem_version != CBC_THEOREM_VERSION {
        return Err(CbcStateError::UnsupportedVersion {
            field: "theorem_version",
            expected: CBC_THEOREM_VERSION,
            actual: state.theorem_version,
        });
    }

    let current_target = CbcTargetCompatibilityClass::current();
    if policy == CbcCrossIsaPolicy::StrictSameTarget && state.target_class != current_target {
        return Err(CbcStateError::TargetIncompatible {
            expected_pointer_bits: current_target.pointer_width_bits,
            actual_pointer_bits: state.target_class.pointer_width_bits,
            expected_endian: current_target.host_endianness_tag,
            actual_endian: state.target_class.host_endianness_tag,
        });
    }

    let problem = admission.problem();
    let est = admission.estimate();
    let n = problem.point_count();
    let d = problem.dimension();
    if state.point_count != n || state.dimension != d {
        return Err(CbcStateError::AdmissionMismatch {
            detail: "state problem (point_count, dimension) disagrees with admission",
        });
    }
    if state.mode != admission.mode() {
        return Err(CbcStateError::AdmissionMismatch {
            detail: "state execution mode disagrees with admission mode",
        });
    }
    let expected_certs_admitted = matches!(admission.mode(), CbcExecutionMode::Certified);
    if state.certificates_admitted != expected_certs_admitted {
        return Err(CbcStateError::AdmissionMismatch {
            detail: "certificates_admitted flag disagrees with execution mode",
        });
    }
    if state.certifying && !state.certificates_admitted {
        return Err(CbcStateError::AdmissionMismatch {
            detail: "certifying enabled without certified admission",
        });
    }
    if state.schedule_digest != schedule_digest(admission) {
        return Err(CbcStateError::ScheduleDigestMismatch);
    }
    if policy == CbcCrossIsaPolicy::StrictSameTarget
        && state.admission_digest != admission_digest(admission)
    {
        return Err(CbcStateError::AdmissionMismatch {
            detail: "admission digest disagrees with supplied CbcAdmission",
        });
    }

    // Budget conservation & anti-reissuance bounds.
    let est_work = est.work_units();
    if state.admitted_work_units > admission.budget().max_work_units()
        || state.admitted_work_units < est_work
    {
        return Err(CbcStateError::AdmissionMismatch {
            detail: "serialized admitted_work_units inconsistent with admission budget/estimate",
        });
    }
    if state.work_spent > est_work {
        return Err(CbcStateError::BudgetReissuanceAttempt {
            detail: "work_spent exceeds admitted estimate work_units",
        });
    }
    let total_claimed = state
        .work_spent
        .checked_add(state.remaining_budget_authority)
        .ok_or(CbcStateError::BudgetReissuanceAttempt {
            detail: "work_spent + remaining_budget_authority overflowed u128",
        })?;
    if total_claimed > state.admitted_work_units {
        return Err(CbcStateError::BudgetReissuanceAttempt {
            detail: "work_spent + remaining_budget_authority exceeds admitted_work_units",
        });
    }

    // Recompute canonical payload digest and confirm `state_root` matches!
    let payload = if let Some(p) = poll.as_deref_mut() {
        encode_state_payload(state, p)?
    } else {
        let mut noop_poll = || CbcControl::Continue;
        encode_state_payload(state, &mut noop_poll)?
    };
    let recomputed_root = sha256_domain(CBC_STATE_IDENTITY_DOMAIN.as_bytes(), &payload);
    if recomputed_root != state.state_root {
        return Err(CbcStateError::DigestMismatch);
    }

    // Prefix `z` invariants.
    if state.z.len() > d {
        return Err(CbcStateError::InvalidCursor {
            detail: "committed prefix length exceeds problem dimension",
        });
    }
    if let Some(&first) = state.z.first()
        && first != 1
    {
        return Err(CbcStateError::InvalidCursor {
            detail: "first committed generator component z[0] must equal 1",
        });
    }
    for &zk in &state.z {
        if zk == 0 || zk >= n || gcd(zk, n) != 1 {
            return Err(CbcStateError::InvalidCursor {
                detail: "committed generator component out of range or not coprime to n",
            });
        }
    }

    // Resident products invariants.
    let n_usize = usize::try_from(n).map_err(|_| CbcStateError::InvalidCursor {
        detail: "point_count does not fit target usize",
    })?;
    let prod_cap = usize::try_from(est.product_capacity_limbs()).map_err(|_| {
        CbcStateError::AdmissionMismatch {
            detail: "product_capacity_limbs does not fit target usize",
        }
    })?;
    let score_cap = usize::try_from(est.score_capacity_limbs()).map_err(|_| {
        CbcStateError::AdmissionMismatch {
            detail: "score_capacity_limbs does not fit target usize",
        }
    })?;
    let max_tie = usize::try_from(est.admissible_candidates_per_prefix()).map_err(|_| {
        CbcStateError::AdmissionMismatch {
            detail: "admissible_candidates_per_prefix does not fit target usize",
        }
    })?;

    if state.products.len() != n_usize {
        return Err(CbcStateError::InvalidCursor {
            detail: "products length does not match point_count",
        });
    }
    for limbs in &state.products {
        if limbs.len() > prod_cap {
            return Err(CbcStateError::DecodeLimitExceeded {
                field: "product_limbs",
                count: limbs.len(),
                limit: prod_cap,
            });
        }
        if !is_canonical_nat(limbs) {
            return Err(CbcStateError::NonCanonicalEncoding {
                field: "products",
                detail: "resident product contains trailing zero limb",
            });
        }
    }

    // Phase & cursor invariants.
    match &state.phase {
        CbcSerializedPhase::Init { next_point } => {
            if !state.z.is_empty() || !state.certificates.is_empty() {
                return Err(CbcStateError::InvalidCursor {
                    detail: "Init phase requires empty z and empty certificates",
                });
            }
            if *next_point > n {
                return Err(CbcStateError::InvalidCursor {
                    detail: "Init next_point exceeds point_count",
                });
            }
        }
        CbcSerializedPhase::Scan {
            candidate,
            tile_candidates: _,
            accum,
            best,
            runner_up,
            tie_class,
        } => {
            if state.z.is_empty() || state.z.len() >= d {
                return Err(CbcStateError::InvalidCursor {
                    detail: "Scan phase requires 1 <= z.len() < dimension",
                });
            }
            if *candidate == 0 || *candidate > n {
                return Err(CbcStateError::InvalidCursor {
                    detail: "Scan candidate must lie in 1..=n",
                });
            }
            if state.certifying {
                if state.certificates.len() != state.z.len() - 1 {
                    return Err(CbcStateError::InvalidCursor {
                        detail: "Scan phase certificate count must equal z.len() - 1",
                    });
                }
            } else if !state.certificates.is_empty() || !tie_class.is_empty() {
                return Err(CbcStateError::InvalidCursor {
                    detail: "non-certifying Scan cannot hold certificates or tie_class",
                });
            }
            if let Some(acc) = accum {
                if *candidate >= n || gcd(*candidate, n) != 1 {
                    return Err(CbcStateError::InvalidCursor {
                        detail: "active ScanAccum requires coprime candidate < n",
                    });
                }
                if acc.next_point >= n {
                    return Err(CbcStateError::InvalidCursor {
                        detail: "active ScanAccum next_point must be < n",
                    });
                }
                if acc.score_limbs.len() > score_cap {
                    return Err(CbcStateError::DecodeLimitExceeded {
                        field: "accum.score_limbs",
                        count: acc.score_limbs.len(),
                        limit: score_cap,
                    });
                }
                if let Some(cursor) = acc.micro {
                    if cursor.version != LIMB_CURSOR_VERSION {
                        return Err(CbcStateError::UnsupportedVersion {
                            field: "limb_cursor.version",
                            expected: LIMB_CURSOR_VERSION,
                            actual: cursor.version,
                        });
                    }
                    if acc.micro_point != acc.next_point || acc.micro_point >= n {
                        return Err(CbcStateError::InvalidCursor {
                            detail: "paused LimbCursor micro_point must equal next_point < n",
                        });
                    }
                    let mp = usize::try_from(acc.micro_point).map_err(|_| {
                        CbcStateError::InvalidCursor {
                            detail: "micro_point overflow",
                        }
                    })?;
                    let src_len = state.products[mp].len();
                    let factor = exact_kernel_numerator(n, lattice_residue(mp, *candidate, n));
                    let (_, factor_len) = factor_limbs_u32(factor);
                    if cursor.src_pos > src_len
                        || cursor.factor_pos > factor_len
                        || cursor.fill_to > score_cap
                        || cursor.dst_pos > score_cap
                        || cursor.limit != score_cap
                    {
                        return Err(CbcStateError::InvalidCursor {
                            detail: "paused LimbCursor bounds exceed operand/score ceilings",
                        });
                    }
                } else if acc.micro_point > acc.next_point {
                    return Err(CbcStateError::InvalidCursor {
                        detail: "ScanAccum micro_point cannot exceed next_point",
                    });
                }
            }
            if let Some((best_limbs, best_cand)) = best {
                if best_limbs.len() > score_cap {
                    return Err(CbcStateError::DecodeLimitExceeded {
                        field: "scan.best",
                        count: best_limbs.len(),
                        limit: score_cap,
                    });
                }
                if !is_canonical_nat(best_limbs) {
                    return Err(CbcStateError::NonCanonicalEncoding {
                        field: "scan.best",
                        detail: "winning score contains trailing zero limb",
                    });
                }
                if *best_cand == 0 || *best_cand >= *candidate || gcd(*best_cand, n) != 1 {
                    return Err(CbcStateError::InvalidCursor {
                        detail: "scan.best candidate must be coprime in 1..candidate",
                    });
                }
                if let Some((run_limbs, run_cand)) = runner_up {
                    if run_limbs.len() > score_cap {
                        return Err(CbcStateError::DecodeLimitExceeded {
                            field: "scan.runner_up",
                            count: run_limbs.len(),
                            limit: score_cap,
                        });
                    }
                    if !is_canonical_nat(run_limbs) {
                        return Err(CbcStateError::NonCanonicalEncoding {
                            field: "scan.runner_up",
                            detail: "runner_up score contains trailing zero limb",
                        });
                    }
                    if *run_cand == 0
                        || *run_cand >= *candidate
                        || *run_cand == *best_cand
                        || gcd(*run_cand, n) != 1
                    {
                        return Err(CbcStateError::InvalidCursor {
                            detail: "scan.runner_up candidate invalid",
                        });
                    }
                    if nat_slice_cmp(run_limbs, best_limbs) != Ordering::Greater {
                        return Err(CbcStateError::InvalidCursor {
                            detail: "scan.runner_up score must be strictly greater than scan.best",
                        });
                    }
                }
                if state.certifying {
                    if tie_class.is_empty()
                        || tie_class.len() > max_tie
                        || tie_class[0] != *best_cand
                    {
                        return Err(CbcStateError::InvalidCursor {
                            detail: "certifying Scan tie_class must start at best candidate",
                        });
                    }
                    for pair in tie_class.windows(2) {
                        if pair[0] >= pair[1] {
                            return Err(CbcStateError::NonCanonicalEncoding {
                                field: "scan.tie_class",
                                detail: "tie_class must be strictly ascending",
                            });
                        }
                    }
                    for &tc in tie_class {
                        if tc == 0 || tc >= *candidate || gcd(tc, n) != 1 {
                            return Err(CbcStateError::InvalidCursor {
                                detail: "scan.tie_class member out of range or non-coprime",
                            });
                        }
                    }
                }
            } else {
                // Candidate 1 is always coprime to every n >= 3, so once candidate > 1
                // candidate 1 must have finished and populated `best`.
                if runner_up.is_some() || !tie_class.is_empty() || *candidate > 1 {
                    return Err(CbcStateError::InvalidCursor {
                        detail: "Scan without best cannot hold runner_up/tie_class or have candidate > 1",
                    });
                }
            }
            if *candidate == n && accum.is_some() {
                return Err(CbcStateError::InvalidCursor {
                    detail: "Scan at candidate==n cannot hold active ScanAccum",
                });
            }
        }
        CbcSerializedPhase::Update { chosen, next_point } => {
            if state.z.is_empty() || state.z.len() >= d {
                return Err(CbcStateError::InvalidCursor {
                    detail: "Update phase requires 1 <= z.len() < dimension",
                });
            }
            if *chosen == 0 || *chosen >= n || gcd(*chosen, n) != 1 || *next_point > n {
                return Err(CbcStateError::InvalidCursor {
                    detail: "Update chosen candidate or next_point out of range",
                });
            }
            if state.certifying {
                if state.certificates.len() != state.z.len() {
                    return Err(CbcStateError::InvalidCursor {
                        detail: "Update phase certificate count must equal z.len()",
                    });
                }
                if state.certificates.last().map(CbcPrefixCertificate::chosen) != Some(*chosen) {
                    return Err(CbcStateError::InvalidCursor {
                        detail: "latest certificate chosen candidate disagrees with Update.chosen",
                    });
                }
            } else if !state.certificates.is_empty() {
                return Err(CbcStateError::InvalidCursor {
                    detail: "non-certifying Update cannot hold certificates",
                });
            }
        }
        CbcSerializedPhase::Done => {
            if state.z.len() != d {
                return Err(CbcStateError::InvalidCursor {
                    detail: "Done phase requires z.len() == dimension",
                });
            }
            if state.certifying {
                if state.certificates.len() != d.saturating_sub(1) {
                    return Err(CbcStateError::InvalidCursor {
                        detail: "Done phase certificate count must equal dimension - 1",
                    });
                }
            } else if !state.certificates.is_empty() {
                return Err(CbcStateError::InvalidCursor {
                    detail: "non-certifying Done cannot hold certificates",
                });
            }
        }
    }

    // Independently verify every retained certificate against the admitted envelope.
    for (idx, cert) in state.certificates.iter().enumerate() {
        if let Some(p) = poll.as_deref_mut()
            && idx % POLL_CHUNK_ITEMS == 0
            && matches!(p.poll(), CbcControl::Cancel)
        {
            return Err(CbcStateError::Cancelled);
        }
        verify_consistency_admitted(*admission, cert).map_err(|error| {
            CbcStateError::CertificateInvariantFailed { index: idx, error }
        })?;
        // Each certificate i covers prefix length i + 2 and agrees with committed prefix z.
        if cert.prefix.len() != idx + 2 {
            return Err(CbcStateError::InvalidCursor {
                detail: "retained certificate prefix length out of commit order",
            });
        }
        let committed_overlap = cert.prefix.len().min(state.z.len());
        if cert.prefix[..committed_overlap] != state.z[..committed_overlap] {
            return Err(CbcStateError::InvalidCursor {
                detail: "retained certificate prefix diverges from committed z",
            });
        }
    }

    // Optional deep product verification: recompute exact products from `(n, z)` and phase.
    if deep_products {
        for p in 0..n_usize {
            if let Some(p_poll) = poll.as_deref_mut()
                && p % POLL_CHUNK_ITEMS == 0
                && matches!(p_poll.poll(), CbcControl::Cancel)
            {
                return Err(CbcStateError::Cancelled);
            }
            let mut expected = ExactNat::one();
            match &state.phase {
                CbcSerializedPhase::Init { next_point } => {
                    if p < usize::try_from(*next_point).unwrap_or(usize::MAX) {
                        let f = exact_kernel_numerator(n, lattice_residue(p, 1, n));
                        expected.mul_assign_factor(f);
                    }
                }
                CbcSerializedPhase::Scan { .. } | CbcSerializedPhase::Done => {
                    for &zk in &state.z {
                        let f = exact_kernel_numerator(n, lattice_residue(p, zk, n));
                        expected.mul_assign_factor(f);
                    }
                }
                CbcSerializedPhase::Update { chosen, next_point } => {
                    for &zk in &state.z {
                        let f = exact_kernel_numerator(n, lattice_residue(p, zk, n));
                        expected.mul_assign_factor(f);
                    }
                    if p < usize::try_from(*next_point).unwrap_or(usize::MAX) {
                        let f = exact_kernel_numerator(n, lattice_residue(p, *chosen, n));
                        expected.mul_assign_factor(f);
                    }
                }
            }
            if expected.limbs() != state.products[p].as_slice() {
                return Err(CbcStateError::ProductInvariantMismatch { point_index: p });
            }
        }
    }

    Ok(CbcStateAudit {
        verified_products: state.products.len(),
        verified_certificates: state.certificates.len(),
        deep_arithmetic_checked: deep_products,
        state_root: state.state_root,
    })
}

/// Non-reissuable continuation and budget-authority tracker for one root CBC
/// admission and all its resumed epochs and forked lineages.
///
/// Enforces:
/// - **No work reissuance:** a resumed or forked executor never regains already
///   spent `work_spent` or mints work above its allocated remaining authority.
/// - **Single-use continuation tokens:** each `(lineage_id, continuation_epoch)`
///   may be consumed (resumed or forked) at most once.
/// - **Monotonic epochs & progress:** stale/regressive snapshots fail closed.
/// - **Idempotent atomic publication:** [`Self::idempotent_publish`] verifies
///   every byte before atomically swapping the destination slot, succeeds
///   idempotently on exact duplicate publication of the same `(lineage, epoch,
///   state_root)`, and refuses conflicting duplicates without mutation.
#[derive(Debug, Clone)]
pub struct CbcContinuationAuthority {
    origin_admission_digest: [u8; 32],
    consumed_tokens: BTreeSet<([u8; 32], u64)>,
    lineage_high_water: BTreeMap<[u8; 32], LineageTracker>,
    published_slots: BTreeMap<([u8; 32], u64), [u8; 32]>,
    published_high_epoch: BTreeMap<[u8; 32], u64>,
    next_fork_counter: u32,
}

#[derive(Debug, Clone, Copy)]
struct LineageTracker {
    epoch: u64,
    work_spent: u128,
    remaining_authority: u128,
    last_state_root: [u8; 32],
    progress_chain_root: [u8; 32],
    fork_index: u32,
}

impl CbcContinuationAuthority {
    /// Initialize a fresh root continuation authority bound to `admission`.
    pub fn new_root(admission: &CbcAdmission) -> Result<Self, CbcStateError> {
        if !admission.has_current_authority() {
            return Err(CbcStateError::AdmissionMismatch {
                detail: "cannot initialize continuation authority from stale CbcAdmission",
            });
        }
        let origin = admission_digest(admission);
        let root_id = root_lineage_id(origin);
        let mut lineage_high_water = BTreeMap::new();
        lineage_high_water.insert(
            root_id,
            LineageTracker {
                epoch: 0,
                work_spent: 0,
                remaining_authority: admission.estimate().work_units(),
                last_state_root: [0; 32],
                progress_chain_root: [0; 32],
                fork_index: 0,
            },
        );
        Ok(Self {
            origin_admission_digest: origin,
            consumed_tokens: BTreeSet::new(),
            lineage_high_water,
            published_slots: BTreeMap::new(),
            published_high_epoch: BTreeMap::new(),
            next_fork_counter: 1,
        })
    }

    /// Immutable origin admission digest bound to this authority.
    #[must_use]
    pub const fn origin_admission_digest(&self) -> [u8; 32] {
        self.origin_admission_digest
    }

    /// Root lineage identifier for this authority.
    #[must_use]
    pub fn root_lineage_id(&self) -> [u8; 32] {
        root_lineage_id(self.origin_admission_digest)
    }

    /// Pause a live [`CbcExecutor`] on `lineage_id` (or the root lineage when
    /// `None`) into a canonical, authenticated [`CbcState`].
    ///
    /// Preserves cumulative `work_spent`, debits newly spent work against the
    /// lineage's remaining authority (never minting budget), advances the
    /// continuation epoch and hash-chained `progress_chain_root`, and refuses
    /// poisoned or mismatched executors cleanly.
    pub fn pause_executor(
        &mut self,
        executor: &CbcExecutor,
        admission: &CbcAdmission,
        lineage_id: Option<[u8; 32]>,
        poll: &mut dyn CbcPoll,
    ) -> Result<(CbcState, CbcLineageReceipt), CbcStateError> {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if matches!(poll.poll(), CbcControl::Cancel) {
                return Err(CbcStateError::Cancelled);
            }
            if !admission.has_current_authority() {
                return Err(CbcStateError::AdmissionMismatch {
                    detail: "stale CbcAdmission on pause",
                });
            }
            if matches!(executor.phase(), Phase::Poisoned { .. }) {
                return Err(CbcStateError::PoisonedState);
            }
            if executor.problem() != admission.problem()
                || executor.execution_schedule() != admission.execution_schedule()
                || executor.certificates_admitted()
                    != matches!(admission.mode(), CbcExecutionMode::Certified)
            {
                return Err(CbcStateError::AdmissionMismatch {
                    detail: "executor does not match supplied CbcAdmission",
                });
            }
            let lid = lineage_id.unwrap_or_else(|| self.root_lineage_id());
            let tracker = *self.lineage_high_water.get(&lid).ok_or(
                CbcStateError::AdmissionMismatch {
                    detail: "unknown lineage_id for this continuation authority",
                },
            )?;
            let spent = executor.work_spent();
            if spent < tracker.work_spent {
                return Err(CbcStateError::BudgetReissuanceAttempt {
                    detail: "executor work_spent regressed below previously committed total",
                });
            }
            let delta = spent - tracker.work_spent;
            if delta > tracker.remaining_authority {
                return Err(CbcStateError::InsufficientBudgetAuthority {
                    requested: delta,
                    available: tracker.remaining_authority,
                });
            }
            let new_remaining = tracker.remaining_authority - delta;
            let next_epoch = tracker
                .epoch
                .checked_add(1)
                .ok_or(CbcStateError::BudgetReissuanceAttempt {
                    detail: "continuation epoch overflowed u64",
                })?;

            let phase = serialize_phase(executor.phase(), executor.score_capacity_limbs())?;
            let mut products = Vec::new();
            products
                .try_reserve_exact(executor.products().len())
                .map_err(|_| CbcStateError::AllocationDenied {
                    field: "pause.products",
                    requested: executor.products().len(),
                })?;
            for (idx, p) in executor.products().iter().enumerate() {
                if idx % POLL_CHUNK_ITEMS == 0 && matches!(poll.poll(), CbcControl::Cancel) {
                    return Err(CbcStateError::Cancelled);
                }
                products.push(p.limbs().to_vec());
            }
            let mut certs = Vec::new();
            certs
                .try_reserve_exact(executor.certificates().len())
                .map_err(|_| CbcStateError::AllocationDenied {
                    field: "pause.certificates",
                    requested: executor.certificates().len(),
                })?;
            for (idx, c) in executor.certificates().iter().enumerate() {
                if idx % POLL_CHUNK_ITEMS == 0 && matches!(poll.poll(), CbcControl::Cancel) {
                    return Err(CbcStateError::Cancelled);
                }
                certs.push(c.clone());
            }

            let progress_chain_root = advance_progress_chain(
                tracker.progress_chain_root,
                lid,
                next_epoch,
                spent,
                new_remaining,
                executor.state_root(),
                executor.prefix().len() as u64,
            );
            let mut state = CbcState {
                state_schema_version: CBC_STATE_SCHEMA_VERSION,
                admission_schema_version: admission.schema_version(),
                executor_schema_version: CBC_EXECUTOR_SCHEMA_VERSION,
                certificate_schema_version: admission.estimate().certificate_schema_version(),
                run_protocol_version: RUN_PROTOCOL_VERSION,
                limb_cursor_version: LIMB_CURSOR_VERSION,
                theorem_version: CBC_THEOREM_VERSION,
                target_class: CbcTargetCompatibilityClass::current(),
                point_count: executor.problem().point_count(),
                dimension: executor.problem().dimension(),
                mode: admission.mode(),
                certifying: executor.is_certifying(),
                certificates_admitted: executor.certificates_admitted(),
                admitted_work_units: executor.admitted_work_units(),
                admitted_memory_bytes: admission.budget().max_memory_bytes(),
                schedule_digest: schedule_digest(admission),
                admission_digest: admission_digest(admission),
                origin_admission_digest: self.origin_admission_digest,
                lineage_id: lid,
                parent_state_root: tracker.last_state_root,
                fork_index: tracker.fork_index,
                continuation_epoch: next_epoch,
                work_spent: spent,
                remaining_budget_authority: new_remaining,
                progress_chain_root,
                z: executor.prefix().to_vec(),
                products,
                phase,
                certificates: certs,
                state_root: [0; 32],
            };
            let payload = encode_state_payload(&state, poll)?;
            let root = sha256_domain(CBC_STATE_IDENTITY_DOMAIN.as_bytes(), &payload);
            state.state_root = root;
            let receipt = state.lineage_receipt();
            Ok((state, receipt, lid, next_epoch, spent, new_remaining, progress_chain_root, root))
        }));

        match outcome {
            Err(payload) => Err(CbcStateError::PanicContained {
                reason: contained_panic_reason(payload.as_ref()),
            }),
            Ok(Err(e)) => Err(e),
            Ok(Ok((state, receipt, lid, next_epoch, spent, new_remaining, chain_root, root))) => {
                // Commit tracker update only after the full state succeeded!
                if let Some(t) = self.lineage_high_water.get_mut(&lid) {
                    t.epoch = next_epoch;
                    t.work_spent = spent;
                    t.remaining_authority = new_remaining;
                    t.last_state_root = root;
                    t.progress_chain_root = chain_root;
                }
                Ok((state, receipt))
            }
        }
    }

    /// Decode, authenticate, independently verify, consume the single-use
    /// continuation token, and materialize a live [`CbcExecutor`] ready to
    /// continue execution without reissuing spent budget.
    pub fn resume_executor(
        &mut self,
        bytes: &[u8],
        admission: &CbcAdmission,
        policy: CbcCrossIsaPolicy,
        deep_audit: bool,
        poll: &mut dyn CbcPoll,
    ) -> Result<(CbcExecutor, CbcState, CbcLineageReceipt), CbcStateError> {
        let limits = CbcDecodeLimits::from_admission(admission);
        let state = CbcState::from_canonical_bytes_checked(bytes, &limits, poll)?;
        self.resume_from_state(state, admission, policy, deep_audit, poll)
    }

    /// Resume a live [`CbcExecutor`] from an already-decoded [`CbcState`],
    /// enforcing non-reissuable continuation tokens and budget bounds.
    pub fn resume_from_state(
        &mut self,
        state: CbcState,
        admission: &CbcAdmission,
        policy: CbcCrossIsaPolicy,
        deep_audit: bool,
        poll: &mut dyn CbcPoll,
    ) -> Result<(CbcExecutor, CbcState, CbcLineageReceipt), CbcStateError> {
        if state.origin_admission_digest != self.origin_admission_digest {
            return Err(CbcStateError::AdmissionMismatch {
                detail: "state origin_admission_digest belongs to a different authority",
            });
        }
        if deep_audit {
            verify_cbc_state_deep(&state, admission, policy, poll)?;
        } else {
            verify_cbc_state(&state, admission, policy)?;
        }
        let token = (state.lineage_id, state.continuation_epoch);
        if self.consumed_tokens.contains(&token) {
            return Err(CbcStateError::DuplicateContinuation {
                lineage_id: state.lineage_id,
                epoch: state.continuation_epoch,
            });
        }
        if let Some(prev) = self.lineage_high_water.get(&state.lineage_id) {
            if state.continuation_epoch < prev.epoch {
                return Err(CbcStateError::EpochRegression {
                    previous: prev.epoch,
                    attempted: state.continuation_epoch,
                });
            }
            if state.work_spent < prev.work_spent {
                return Err(CbcStateError::BudgetReissuanceAttempt {
                    detail: "resumed state regressed work_spent below lineage high-water mark",
                });
            }
            if state.remaining_budget_authority > prev.remaining_authority
                && state.continuation_epoch == prev.epoch
            {
                return Err(CbcStateError::BudgetReissuanceAttempt {
                    detail: "resumed state inflated remaining_budget_authority",
                });
            }
        }

        let exec = materialize_executor(&state, admission, poll)?;
        // Commit consumption ONLY after full verification + fallible materialization!
        self.consumed_tokens.insert(token);
        self.lineage_high_water.insert(
            state.lineage_id,
            LineageTracker {
                epoch: state.continuation_epoch,
                work_spent: state.work_spent,
                remaining_authority: state.remaining_budget_authority,
                last_state_root: state.state_root,
                progress_chain_root: state.progress_chain_root,
                fork_index: state.fork_index,
            },
        );
        let receipt = state.lineage_receipt();
        Ok((exec, state, receipt))
    }

    /// Migrate a serialized canonical frame onto the current target under
    /// `policy` and `target_admission`, returning newly re-sealed canonical
    /// bytes bound to the destination target compatibility class while
    /// preserving immutable `origin_admission_digest`, `work_spent`, and
    /// non-reissuable remaining authority.
    pub fn migrate_frame(
        &mut self,
        bytes: &[u8],
        target_admission: &CbcAdmission,
        policy: CbcCrossIsaPolicy,
        poll: &mut dyn CbcPoll,
    ) -> Result<(Vec<u8>, CbcState, CbcLineageReceipt), CbcStateError> {
        // Stage on a cloned authority so a cancelled or failed migration NEVER
        // consumes the source continuation token or partially updates state!
        let mut staged = self.clone();
        let (exec, prev_state, _prev_rcpt) =
            staged.resume_executor(bytes, target_admission, policy, true, poll)?;
        let (migrated, rcpt) =
            staged.pause_executor(&exec, target_admission, Some(prev_state.lineage_id), poll)?;
        let out_bytes = migrated.to_canonical_bytes_checked(poll)?;
        *self = staged;
        Ok((out_bytes, migrated, rcpt))
    }

    /// Deterministically fork an authenticated parent [`CbcState`] into
    /// `budget_splits.len()` child lineages sharing immutable
    /// `origin_admission_digest` and `parent_state_root`, with strictly
    /// partitioned non-reissuable remaining budgets (`sum(budget_splits) <=
    /// parent.remaining_budget_authority`).
    ///
    /// Consumes the parent `(lineage_id, continuation_epoch)` token atomically
    /// so the parent byte copy cannot also be resumed or re-forked to
    /// double-spend authority!
    pub fn fork_state(
        &mut self,
        parent: &CbcState,
        admission: &CbcAdmission,
        budget_splits: &[u128],
        poll: &mut dyn CbcPoll,
    ) -> Result<Vec<(CbcState, CbcLineageReceipt)>, CbcStateError> {
        self.fork_state_inner(parent, admission, budget_splits, None, poll)
    }

    /// Fork a parent [`CbcState`] while explicitly authorizing fresh remaining
    /// work budgets for each child under a newly validated `reauthorized_admission`.
    /// Preserves immutable `origin_admission_digest` and cumulative `work_spent`,
    /// never rewinding prior debits.
    pub fn fork_state_with_new_admission(
        &mut self,
        parent: &CbcState,
        reauthorized_admission: &CbcAdmission,
        child_remaining_budgets: &[u128],
        poll: &mut dyn CbcPoll,
    ) -> Result<Vec<(CbcState, CbcLineageReceipt)>, CbcStateError> {
        let cap = reauthorized_admission
            .estimate()
            .work_units()
            .checked_sub(parent.work_spent)
            .ok_or(CbcStateError::BudgetReissuanceAttempt {
                detail: "reauthorized admission does not cover already-spent work",
            })?;
        self.fork_state_inner(
            parent,
            reauthorized_admission,
            child_remaining_budgets,
            Some(cap),
            poll,
        )
    }

    fn fork_state_inner(
        &mut self,
        parent: &CbcState,
        admission: &CbcAdmission,
        child_budgets: &[u128],
        reauthorized_cap: Option<u128>,
        poll: &mut dyn CbcPoll,
    ) -> Result<Vec<(CbcState, CbcLineageReceipt)>, CbcStateError> {
        if matches!(poll.poll(), CbcControl::Cancel) {
            return Err(CbcStateError::Cancelled);
        }
        if child_budgets.is_empty() {
            return Err(CbcStateError::BudgetReissuanceAttempt {
                detail: "fork requires at least one child budget allocation",
            });
        }
        if parent.origin_admission_digest != self.origin_admission_digest {
            return Err(CbcStateError::AdmissionMismatch {
                detail: "parent state origin_admission_digest disagrees with authority",
            });
        }
        verify_cbc_state(parent, admission, CbcCrossIsaPolicy::StrictSameTarget)?;
        let parent_token = (parent.lineage_id, parent.continuation_epoch);
        if self.consumed_tokens.contains(&parent_token) {
            return Err(CbcStateError::DuplicateContinuation {
                lineage_id: parent.lineage_id,
                epoch: parent.continuation_epoch,
            });
        }
        if let Some(prev) = self.lineage_high_water.get(&parent.lineage_id) {
            if parent.continuation_epoch < prev.epoch {
                return Err(CbcStateError::EpochRegression {
                    previous: prev.epoch,
                    attempted: parent.continuation_epoch,
                });
            }
            if parent.work_spent < prev.work_spent {
                return Err(CbcStateError::BudgetReissuanceAttempt {
                    detail: "fork parent regressed work_spent below lineage high-water mark",
                });
            }
            if parent.remaining_budget_authority > prev.remaining_authority
                && parent.continuation_epoch == prev.epoch
            {
                return Err(CbcStateError::BudgetReissuanceAttempt {
                    detail: "fork parent inflated remaining_budget_authority",
                });
            }
        }

        // Check total child budget conservation BEFORE allocating or mutating anything!
        let mut total_requested = 0_u128;
        for &b in child_budgets {
            total_requested = total_requested
                .checked_add(b)
                .ok_or(CbcStateError::BudgetReissuanceAttempt {
                    detail: "sum of child fork budgets overflowed u128",
                })?;
        }
        let available = reauthorized_cap.unwrap_or(parent.remaining_budget_authority);
        if total_requested > available {
            return Err(CbcStateError::InsufficientBudgetAuthority {
                requested: total_requested,
                available,
            });
        }

        let next_epoch = parent
            .continuation_epoch
            .checked_add(1)
            .ok_or(CbcStateError::BudgetReissuanceAttempt {
                detail: "fork epoch overflowed u64",
            })?;
        let mut children = Vec::new();
        children
            .try_reserve_exact(child_budgets.len())
            .map_err(|_| CbcStateError::AllocationDenied {
                field: "fork.children",
                requested: child_budgets.len(),
            })?;

        let mut next_fork_id = self.next_fork_counter;
        let mut pending_trackers = Vec::new();
        for &child_rem in child_budgets {
            if matches!(poll.poll(), CbcControl::Cancel) {
                return Err(CbcStateError::Cancelled);
            }
            let f_idx = next_fork_id;
            next_fork_id = next_fork_id
                .checked_add(1)
                .ok_or(CbcStateError::BudgetReissuanceAttempt {
                    detail: "fork index counter overflowed u32",
                })?;
            let child_lid = fork_lineage_id(parent.lineage_id, parent.state_root, f_idx);
            let child_chain = advance_progress_chain(
                parent.progress_chain_root,
                child_lid,
                next_epoch,
                parent.work_spent,
                child_rem,
                u64::from(f_idx),
                parent.z.len() as u64,
            );
            let mut child = parent.clone();
            child.admission_digest = admission_digest(admission);
            child.admitted_work_units = admission.estimate().work_units();
            child.admitted_memory_bytes = admission.budget().max_memory_bytes();
            child.lineage_id = child_lid;
            child.parent_state_root = parent.state_root;
            child.fork_index = f_idx;
            child.continuation_epoch = next_epoch;
            child.remaining_budget_authority = child_rem;
            child.progress_chain_root = child_chain;
            child.state_root = [0; 32];

            let payload = encode_state_payload(&child, poll)?;
            let root = sha256_domain(CBC_STATE_IDENTITY_DOMAIN.as_bytes(), &payload);
            child.state_root = root;
            let rcpt = child.lineage_receipt();
            pending_trackers.push((
                child_lid,
                LineageTracker {
                    epoch: next_epoch,
                    work_spent: child.work_spent,
                    remaining_authority: child_rem,
                    last_state_root: root,
                    progress_chain_root: child_chain,
                    fork_index: f_idx,
                },
            ));
            children.push((child, rcpt));
        }

        // Atomic commit: mark parent token spent and register every child lineage.
        self.consumed_tokens.insert(parent_token);
        self.next_fork_counter = next_fork_id;
        for (lid, tracker) in pending_trackers {
            self.lineage_high_water.insert(lid, tracker);
        }
        Ok(children)
    }

    /// Idempotent atomic state publication: decodes and independently verifies
    /// `bytes` completely BEFORE atomically replacing `target_slot`.
    ///
    /// - Identical retry for the same `(lineage_id, continuation_epoch, state_root)`
    ///   succeeds idempotently without disturbing the committed slot.
    /// - Conflicting bytes for the same `(lineage_id, continuation_epoch)` fail
    ///   closed with [`CbcStateError::DuplicateContinuation`] and leave
    ///   `target_slot` untouched.
    /// - Truncated, tampered, cancelled, or invalid frames leave `target_slot`
    ///   byte-for-byte untouched.
    pub fn idempotent_publish(
        &mut self,
        target_slot: &mut Vec<u8>,
        bytes: &[u8],
        admission: &CbcAdmission,
        policy: CbcCrossIsaPolicy,
        poll: &mut dyn CbcPoll,
    ) -> Result<CbcLineageReceipt, CbcStateError> {
        let limits = CbcDecodeLimits::from_admission(admission);
        let state = CbcState::from_canonical_bytes_checked(bytes, &limits, poll)?;
        if state.origin_admission_digest != self.origin_admission_digest {
            return Err(CbcStateError::AdmissionMismatch {
                detail: "published frame origin_admission_digest disagrees with authority",
            });
        }
        verify_cbc_state_deep(&state, admission, policy, poll)?;
        let key = (state.lineage_id, state.continuation_epoch);
        if let Some(&existing_root) = self.published_slots.get(&key) {
            if existing_root == state.state_root {
                return Ok(state.lineage_receipt());
            }
            return Err(CbcStateError::DuplicateContinuation {
                lineage_id: state.lineage_id,
                epoch: state.continuation_epoch,
            });
        }
        if let Some(prev) = self.lineage_high_water.get(&state.lineage_id)
            && state.continuation_epoch < prev.epoch
        {
            return Err(CbcStateError::EpochRegression {
                previous: prev.epoch,
                attempted: state.continuation_epoch,
            });
        }
        if let Some(&pub_high) = self.published_high_epoch.get(&state.lineage_id)
            && state.continuation_epoch < pub_high
        {
            return Err(CbcStateError::EpochRegression {
                previous: pub_high,
                attempted: state.continuation_epoch,
            });
        }
        if matches!(poll.poll(), CbcControl::Cancel) {
            return Err(CbcStateError::Cancelled);
        }
        let mut staged = Vec::new();
        staged
            .try_reserve_exact(bytes.len())
            .map_err(|_| CbcStateError::AllocationDenied {
                field: "publish.staged_slot",
                requested: bytes.len(),
            })?;
        staged.extend_from_slice(bytes);
        // Atomic swap: impossible to observe a half-written `target_slot`.
        *target_slot = staged;
        self.published_slots.insert(key, state.state_root);
        let entry = self
            .published_high_epoch
            .entry(state.lineage_id)
            .or_insert(0);
        if state.continuation_epoch > *entry {
            *entry = state.continuation_epoch;
        }
        Ok(state.lineage_receipt())
    }
}

// ============================================================================
// Internal conversion between live CbcExecutor and CbcState
// ============================================================================

fn serialize_phase(
    phase: &Phase,
    score_capacity_limbs: usize,
) -> Result<CbcSerializedPhase, CbcStateError> {
    match phase {
        Phase::Init { next_point } => Ok(CbcSerializedPhase::Init {
            next_point: *next_point,
        }),
        Phase::Scan {
            candidate,
            tile_candidates,
            accum,
            best,
            runner_up,
            tie_class,
        } => {
            let s_accum = accum.as_ref().map(|a| {
                // Canonicalize cursor.limit to admitted `score_capacity_limbs`
                // so allocator capacity rounding can NEVER leak into wire bytes!
                let micro = a.micro.map(|mut c| {
                    c.limit = score_capacity_limbs;
                    c
                });
                CbcSerializedAccum {
                    score_limbs: a.score.limbs().to_vec(),
                    next_point: a.next_point,
                    micro_point: a.micro_point,
                    micro,
                }
            });
            Ok(CbcSerializedPhase::Scan {
                candidate: *candidate,
                tile_candidates: *tile_candidates,
                accum: s_accum,
                best: best.as_ref().map(|(nat, c)| (nat.limbs().to_vec(), *c)),
                runner_up: runner_up.as_ref().map(|(nat, c)| (nat.limbs().to_vec(), *c)),
                tie_class: tie_class.clone(),
            })
        }
        Phase::Update { chosen, next_point } => Ok(CbcSerializedPhase::Update {
            chosen: *chosen,
            next_point: *next_point,
        }),
        Phase::Done => Ok(CbcSerializedPhase::Done),
        Phase::Poisoned { .. } => Err(CbcStateError::PoisonedState),
    }
}

fn materialize_executor(
    state: &CbcState,
    admission: &CbcAdmission,
    poll: &mut dyn CbcPoll,
) -> Result<CbcExecutor, CbcStateError> {
    let est = admission.estimate();
    let prod_cap = usize::try_from(est.product_capacity_limbs()).map_err(|_| {
        CbcStateError::AdmissionMismatch {
            detail: "product_capacity_limbs exceeds usize",
        }
    })?;
    let score_cap = usize::try_from(est.score_capacity_limbs()).map_err(|_| {
        CbcStateError::AdmissionMismatch {
            detail: "score_capacity_limbs exceeds usize",
        }
    })?;
    let max_tie = usize::try_from(est.admissible_candidates_per_prefix()).map_err(|_| {
        CbcStateError::AdmissionMismatch {
            detail: "admissible_candidates_per_prefix exceeds usize",
        }
    })?;

    let mut products = Vec::new();
    products
        .try_reserve_exact(state.products.len())
        .map_err(|_| CbcStateError::AllocationDenied {
            field: "resume.products",
            requested: state.products.len(),
        })?;
    for (idx, limbs) in state.products.iter().enumerate() {
        if idx % POLL_CHUNK_ITEMS == 0 && matches!(poll.poll(), CbcControl::Cancel) {
            return Err(CbcStateError::Cancelled);
        }
        let nat = ExactNat::try_from_limbs_with_capacity(limbs, prod_cap).map_err(|_| {
            CbcStateError::AllocationDenied {
                field: "resume.product_limbs",
                requested: prod_cap,
            }
        })?;
        products.push(nat);
    }

    let mut z = Vec::new();
    z.try_reserve_exact(state.dimension)
        .map_err(|_| CbcStateError::AllocationDenied {
            field: "resume.z",
            requested: state.dimension,
        })?;
    z.extend_from_slice(&state.z);

    let phase = match &state.phase {
        CbcSerializedPhase::Init { next_point } => Phase::Init {
            next_point: *next_point,
        },
        CbcSerializedPhase::Scan {
            candidate,
            tile_candidates,
            accum,
            best,
            runner_up,
            tie_class,
        } => {
            let live_accum = match accum {
                None => None,
                Some(a) => {
                    let score = ExactNat::try_from_limbs_with_capacity(&a.score_limbs, score_cap)
                        .map_err(|_| CbcStateError::AllocationDenied {
                        field: "resume.accum_score",
                        requested: score_cap,
                    })?;
                    let live_micro = a.micro.map(|mut c| {
                        c.limit = score.capacity_limbs().max(score_cap);
                        c
                    });
                    Some(ScanAccum {
                        score,
                        next_point: a.next_point,
                        micro: live_micro,
                        micro_point: a.micro_point,
                    })
                }
            };
            let live_best = match best {
                None => None,
                Some((limbs, cand)) => {
                    let nat = ExactNat::try_from_limbs_with_capacity(limbs, score_cap).map_err(
                        |_| CbcStateError::AllocationDenied {
                            field: "resume.best_score",
                            requested: score_cap,
                        },
                    )?;
                    Some((nat, *cand))
                }
            };
            let live_runner = match runner_up {
                None => None,
                Some((limbs, cand)) => {
                    let nat = ExactNat::try_from_limbs_with_capacity(limbs, score_cap).map_err(
                        |_| CbcStateError::AllocationDenied {
                            field: "resume.runner_up_score",
                            requested: score_cap,
                        },
                    )?;
                    Some((nat, *cand))
                }
            };
            let mut live_tie = Vec::new();
            if state.certifying {
                live_tie.try_reserve_exact(max_tie).map_err(|_| {
                    CbcStateError::AllocationDenied {
                        field: "resume.tie_class",
                        requested: max_tie,
                    }
                })?;
                live_tie.extend_from_slice(tie_class);
            }
            Phase::Scan {
                candidate: *candidate,
                tile_candidates: *tile_candidates,
                accum: live_accum,
                best: live_best,
                runner_up: live_runner,
                tie_class: live_tie,
            }
        }
        CbcSerializedPhase::Update { chosen, next_point } => Phase::Update {
            chosen: *chosen,
            next_point: *next_point,
        },
        CbcSerializedPhase::Done => Phase::Done,
    };

    let cert_cap = if state.certificates_admitted {
        state.dimension.saturating_sub(1)
    } else {
        0
    };
    let mut certificates = Vec::new();
    if cert_cap > 0 {
        certificates
            .try_reserve_exact(cert_cap)
            .map_err(|_| CbcStateError::AllocationDenied {
                field: "resume.certificates",
                requested: cert_cap,
            })?;
    }
    for cert in &state.certificates {
        certificates.push(cert.clone());
    }

    CbcExecutor::from_verified_parts(
        *admission,
        products,
        z,
        phase,
        state.work_spent,
        state.certifying,
        certificates,
    )
    .map_err(|err| match err {
        CbcExecError::Storage(r) => CbcStateError::AllocationDenied {
            field: "resume.executor_storage",
            requested: r.requested,
        },
        _ => CbcStateError::AdmissionMismatch {
            detail: "executor reconstruction rejected verified parts",
        },
    })
}

// ============================================================================
// Canonical little-endian encoder & bounded iterative decoder
// ============================================================================

fn encode_state_payload(
    state: &CbcState,
    poll: &mut dyn CbcPoll,
) -> Result<Vec<u8>, CbcStateError> {
    if matches!(poll.poll(), CbcControl::Cancel) {
        return Err(CbcStateError::Cancelled);
    }
    let mut out = Vec::new();
    out.try_reserve(512)
        .map_err(|_| CbcStateError::AllocationDenied {
            field: "encode.header",
            requested: 512,
        })?;
    out.extend_from_slice(&CBC_STATE_MAGIC);
    let dom = CBC_STATE_IDENTITY_DOMAIN.as_bytes();
    out.extend_from_slice(&(dom.len() as u32).to_le_bytes());
    out.extend_from_slice(dom);

    // Versions
    out.extend_from_slice(&state.state_schema_version.to_le_bytes());
    out.extend_from_slice(&state.admission_schema_version.to_le_bytes());
    out.extend_from_slice(&state.executor_schema_version.to_le_bytes());
    out.extend_from_slice(&state.certificate_schema_version.to_le_bytes());
    out.extend_from_slice(&state.run_protocol_version.to_le_bytes());
    out.extend_from_slice(&state.limb_cursor_version.to_le_bytes());
    out.extend_from_slice(&state.theorem_version.to_le_bytes());

    // Target compatibility class
    out.extend_from_slice(&state.target_class.pointer_width_bits.to_le_bytes());
    out.push(state.target_class.host_endianness_tag);
    out.push(state.target_class.determinism_mode as u8);

    // Problem, mode, budgets, digests
    out.extend_from_slice(&state.point_count.to_le_bytes());
    out.extend_from_slice(&(state.dimension as u64).to_le_bytes());
    out.push(match state.mode {
        CbcExecutionMode::Construction => 0,
        CbcExecutionMode::Certified => 1,
    });
    out.push(u8::from(state.certifying));
    out.push(u8::from(state.certificates_admitted));
    out.extend_from_slice(&state.admitted_work_units.to_le_bytes());
    out.extend_from_slice(&state.admitted_memory_bytes.to_le_bytes());
    out.extend_from_slice(&state.schedule_digest);
    out.extend_from_slice(&state.admission_digest);

    // Lineage, continuation epoch, non-reissuable budget authority, progress chain
    out.extend_from_slice(&state.origin_admission_digest);
    out.extend_from_slice(&state.lineage_id);
    out.extend_from_slice(&state.parent_state_root);
    out.extend_from_slice(&state.fork_index.to_le_bytes());
    out.extend_from_slice(&state.continuation_epoch.to_le_bytes());
    out.extend_from_slice(&state.work_spent.to_le_bytes());
    out.extend_from_slice(&state.remaining_budget_authority.to_le_bytes());
    out.extend_from_slice(&state.progress_chain_root);

    // Prefix z
    write_u32_vec(&mut out, &state.z)?;

    // Products
    let prod_count = u32::try_from(state.products.len()).map_err(|_| {
        CbcStateError::DecodeLimitExceeded {
            field: "products",
            count: state.products.len(),
            limit: u32::MAX as usize,
        }
    })?;
    out.extend_from_slice(&prod_count.to_le_bytes());
    for (idx, limbs) in state.products.iter().enumerate() {
        if idx % POLL_CHUNK_ITEMS == 0 && matches!(poll.poll(), CbcControl::Cancel) {
            return Err(CbcStateError::Cancelled);
        }
        write_u32_vec(&mut out, limbs)?;
    }

    // Phase
    match &state.phase {
        CbcSerializedPhase::Init { next_point } => {
            out.push(0);
            out.extend_from_slice(&next_point.to_le_bytes());
        }
        CbcSerializedPhase::Scan {
            candidate,
            tile_candidates,
            accum,
            best,
            runner_up,
            tie_class,
        } => {
            out.push(1);
            out.extend_from_slice(&candidate.to_le_bytes());
            out.extend_from_slice(&tile_candidates.to_le_bytes());
            match accum {
                None => out.push(0),
                Some(a) => {
                    out.push(1);
                    write_u32_vec(&mut out, &a.score_limbs)?;
                    out.extend_from_slice(&a.next_point.to_le_bytes());
                    out.extend_from_slice(&a.micro_point.to_le_bytes());
                    match a.micro {
                        None => out.push(0),
                        Some(c) => {
                            out.push(1);
                            out.extend_from_slice(&c.version.to_le_bytes());
                            out.push(match c.kind {
                                ExactOpKind::ZeroFill => 0,
                                ExactOpKind::AddMultiplyCell => 1,
                                ExactOpKind::AddMultiplyDrain => 2,
                            });
                            out.extend_from_slice(&(c.src_pos as u64).to_le_bytes());
                            out.extend_from_slice(&(c.factor_pos as u64).to_le_bytes());
                            out.extend_from_slice(&(c.dst_pos as u64).to_le_bytes());
                            out.extend_from_slice(&(c.fill_to as u64).to_le_bytes());
                            out.extend_from_slice(&(c.limit as u64).to_le_bytes());
                            out.extend_from_slice(&c.carry.to_le_bytes());
                        }
                    }
                }
            }
            match best {
                None => out.push(0),
                Some((limbs, cand)) => {
                    out.push(1);
                    write_u32_vec(&mut out, limbs)?;
                    out.extend_from_slice(&cand.to_le_bytes());
                }
            }
            match runner_up {
                None => out.push(0),
                Some((limbs, cand)) => {
                    out.push(1);
                    write_u32_vec(&mut out, limbs)?;
                    out.extend_from_slice(&cand.to_le_bytes());
                }
            }
            write_u32_vec(&mut out, tie_class)?;
        }
        CbcSerializedPhase::Update { chosen, next_point } => {
            out.push(2);
            out.extend_from_slice(&chosen.to_le_bytes());
            out.extend_from_slice(&next_point.to_le_bytes());
        }
        CbcSerializedPhase::Done => {
            out.push(3);
        }
    }

    // Retained certificates
    let cert_count = u32::try_from(state.certificates.len()).map_err(|_| {
        CbcStateError::DecodeLimitExceeded {
            field: "certificates",
            count: state.certificates.len(),
            limit: u32::MAX as usize,
        }
    })?;
    out.extend_from_slice(&cert_count.to_le_bytes());
    for (idx, cert) in state.certificates.iter().enumerate() {
        if idx % POLL_CHUNK_ITEMS == 0 && matches!(poll.poll(), CbcControl::Cancel) {
            return Err(CbcStateError::Cancelled);
        }
        out.extend_from_slice(&cert.point_count.to_le_bytes());
        write_u32_vec(&mut out, &cert.prefix)?;
        write_u32_vec(&mut out, &cert.winning_score_limbs)?;
        write_u32_vec(&mut out, &cert.tie_class)?;
        match &cert.runner_up {
            None => out.push(0),
            Some((limbs, cand)) => {
                out.push(1);
                write_u32_vec(&mut out, limbs)?;
                out.extend_from_slice(&cand.to_le_bytes());
            }
        }
        out.extend_from_slice(&cert.denominator_exponent.to_le_bytes());
        write_bytes_len_prefixed(&mut out, cert.tie_rule.as_bytes())?;
        write_bytes_len_prefixed(&mut out, cert.admissible_rule.as_bytes())?;
    }

    Ok(out)
}

fn write_u32_vec(out: &mut Vec<u8>, words: &[u32]) -> Result<(), CbcStateError> {
    let len = u32::try_from(words.len()).map_err(|_| CbcStateError::DecodeLimitExceeded {
        field: "u32_vec",
        count: words.len(),
        limit: u32::MAX as usize,
    })?;
    let bytes_needed = 4usize
        .checked_add(words.len().checked_mul(4).ok_or(CbcStateError::AllocationDenied {
            field: "encode.u32_vec",
            requested: usize::MAX,
        })?)
        .ok_or(CbcStateError::AllocationDenied {
            field: "encode.u32_vec",
            requested: usize::MAX,
        })?;
    out.try_reserve(bytes_needed)
        .map_err(|_| CbcStateError::AllocationDenied {
            field: "encode.u32_vec",
            requested: bytes_needed,
        })?;
    out.extend_from_slice(&len.to_le_bytes());
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    Ok(())
}

fn write_bytes_len_prefixed(out: &mut Vec<u8>, data: &[u8]) -> Result<(), CbcStateError> {
    let len = u32::try_from(data.len()).map_err(|_| CbcStateError::DecodeLimitExceeded {
        field: "bytes_slice",
        count: data.len(),
        limit: u32::MAX as usize,
    })?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(data);
    Ok(())
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], CbcStateError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(CbcStateError::TruncatedFrame)?;
        if end > self.bytes.len() {
            return Err(CbcStateError::TruncatedFrame);
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, CbcStateError> {
        Ok(self.take(1)?[0])
    }

    fn read_bool(&mut self, field: &'static str) -> Result<bool, CbcStateError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(CbcStateError::NonCanonicalEncoding {
                field,
                detail: "boolean tag must be 0 or 1",
            }),
        }
    }

    fn read_u32(&mut self) -> Result<u32, CbcStateError> {
        let mut arr = [0_u8; 4];
        arr.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(arr))
    }

    fn read_u64(&mut self) -> Result<u64, CbcStateError> {
        let mut arr = [0_u8; 8];
        arr.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(arr))
    }

    fn read_u128(&mut self) -> Result<u128, CbcStateError> {
        let mut arr = [0_u8; 16];
        arr.copy_from_slice(self.take(16)?);
        Ok(u128::from_le_bytes(arr))
    }

    fn read_hash(&mut self) -> Result<[u8; 32], CbcStateError> {
        let mut arr = [0_u8; 32];
        arr.copy_from_slice(self.take(32)?);
        Ok(arr)
    }

    fn read_usize_from_u64(&mut self, field: &'static str) -> Result<usize, CbcStateError> {
        let v = self.read_u64()?;
        usize::try_from(v).map_err(|_| CbcStateError::DecodeLimitExceeded {
            field,
            count: usize::MAX,
            limit: usize::MAX,
        })
    }

    fn read_u32_vec(
        &mut self,
        field: &'static str,
        limit: usize,
    ) -> Result<Vec<u32>, CbcStateError> {
        let count_u32 = self.read_u32()?;
        let count = usize::try_from(count_u32).map_err(|_| CbcStateError::DecodeLimitExceeded {
            field,
            count: usize::MAX,
            limit,
        })?;
        if count > limit {
            return Err(CbcStateError::DecodeLimitExceeded {
                field,
                count,
                limit,
            });
        }
        let byte_len = count
            .checked_mul(4)
            .ok_or(CbcStateError::DecodeLimitExceeded {
                field,
                count,
                limit,
            })?;
        if byte_len > self.remaining() {
            return Err(CbcStateError::TruncatedFrame);
        }
        let raw = self.take(byte_len)?;
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|_| CbcStateError::AllocationDenied {
                field,
                requested: count,
            })?;
        for chunk in raw.chunks_exact(4) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn read_rule_token(
        &mut self,
        field: &'static str,
        expected: &'static str,
    ) -> Result<&'static str, CbcStateError> {
        let len_u32 = self.read_u32()?;
        let len = usize::try_from(len_u32).map_err(|_| CbcStateError::DecodeLimitExceeded {
            field,
            count: usize::MAX,
            limit: expected.len(),
        })?;
        if len > expected.len().max(64) {
            return Err(CbcStateError::DecodeLimitExceeded {
                field,
                count: len,
                limit: expected.len().max(64),
            });
        }
        let raw = self.take(len)?;
        if raw == expected.as_bytes() {
            Ok(expected)
        } else {
            Err(CbcStateError::NonCanonicalEncoding {
                field,
                detail: "unknown or non-canonical certificate rule token",
            })
        }
    }
}

fn decode_state_frame(
    bytes: &[u8],
    limits: &CbcDecodeLimits,
    poll: &mut dyn CbcPoll,
) -> Result<CbcState, CbcStateError> {
    if matches!(poll.poll(), CbcControl::Cancel) {
        return Err(CbcStateError::Cancelled);
    }
    if bytes.len() > limits.max_frame_bytes {
        return Err(CbcStateError::FrameTooLarge {
            actual: bytes.len(),
            limit: limits.max_frame_bytes,
        });
    }
    if bytes.len() < CBC_STATE_MAGIC.len() + SHA256_LEN {
        return Err(CbcStateError::TruncatedFrame);
    }
    let payload_end = bytes.len() - SHA256_LEN;
    let payload = &bytes[..payload_end];
    let trailer = &bytes[payload_end..];

    // Check magic and domain BEFORE running digest so cross-type errors are clear.
    let mut r = Reader::new(payload);
    if r.take(CBC_STATE_MAGIC.len())? != CBC_STATE_MAGIC {
        return Err(CbcStateError::InvalidMagic);
    }
    let dom_len = usize::try_from(r.read_u32()?).map_err(|_| CbcStateError::InvalidDomain)?;
    if dom_len != CBC_STATE_IDENTITY_DOMAIN.len() || r.remaining() < dom_len {
        return Err(CbcStateError::InvalidDomain);
    }
    if r.take(dom_len)? != CBC_STATE_IDENTITY_DOMAIN.as_bytes() {
        return Err(CbcStateError::InvalidDomain);
    }

    // Verify collision-resistant domain-separated SHA-256 digest before parsing variable sections!
    let expected_digest = sha256_domain(CBC_STATE_IDENTITY_DOMAIN.as_bytes(), payload);
    if trailer != expected_digest {
        return Err(CbcStateError::DigestMismatch);
    }

    // Versions
    let state_schema_version = r.read_u32()?;
    let admission_schema_version = r.read_u32()?;
    let executor_schema_version = r.read_u32()?;
    let certificate_schema_version = r.read_u32()?;
    let run_protocol_version = r.read_u32()?;
    let limb_cursor_version = r.read_u32()?;
    let theorem_version = r.read_u32()?;

    if state_schema_version != CBC_STATE_SCHEMA_VERSION {
        return Err(CbcStateError::UnsupportedVersion {
            field: "state_schema_version",
            expected: CBC_STATE_SCHEMA_VERSION,
            actual: state_schema_version,
        });
    }

    // Target compatibility class
    let pointer_width_bits = r.read_u32()?;
    let host_endianness_tag = r.read_u8()?;
    if host_endianness_tag != 1 && host_endianness_tag != 2 {
        return Err(CbcStateError::NonCanonicalEncoding {
            field: "host_endianness_tag",
            detail: "endianness tag must be 1 (little) or 2 (big)",
        });
    }
    let det_tag = r.read_u8()?;
    let determinism_mode = CbcDeterminismMode::from_tag(det_tag).ok_or(
        CbcStateError::NonCanonicalEncoding {
            field: "determinism_mode",
            detail: "unknown determinism mode tag",
        },
    )?;
    let target_class = CbcTargetCompatibilityClass {
        pointer_width_bits,
        host_endianness_tag,
        determinism_mode,
    };

    // Problem, mode, budgets, digests
    let point_count = r.read_u32()?;
    let dimension = r.read_usize_from_u64("dimension")?;
    if dimension == 0 || dimension > limits.max_dimension {
        return Err(CbcStateError::DecodeLimitExceeded {
            field: "dimension",
            count: dimension,
            limit: limits.max_dimension,
        });
    }
    if CbcProblem::new(point_count, dimension).is_err() {
        return Err(CbcStateError::InvalidCursor {
            detail: "decoded (point_count, dimension) is outside valid CbcProblem domain",
        });
    }
    let mode = match r.read_u8()? {
        0 => CbcExecutionMode::Construction,
        1 => CbcExecutionMode::Certified,
        _ => {
            return Err(CbcStateError::NonCanonicalEncoding {
                field: "mode",
                detail: "execution mode tag must be 0 or 1",
            });
        }
    };
    let certifying = r.read_bool("certifying")?;
    let certificates_admitted = r.read_bool("certificates_admitted")?;
    let admitted_work_units = r.read_u128()?;
    let admitted_memory_bytes = r.read_u128()?;
    let schedule_digest = r.read_hash()?;
    let admission_digest = r.read_hash()?;

    // Lineage, continuation epoch, non-reissuable budget authority, progress chain
    let origin_admission_digest = r.read_hash()?;
    let lineage_id = r.read_hash()?;
    let parent_state_root = r.read_hash()?;
    let fork_index = r.read_u32()?;
    let continuation_epoch = r.read_u64()?;
    let work_spent = r.read_u128()?;
    let remaining_budget_authority = r.read_u128()?;
    let progress_chain_root = r.read_hash()?;

    // Prefix z
    let z = r.read_u32_vec("z", dimension.min(limits.max_dimension))?;

    // Products (bounded count check before allocating!)
    let prod_count = usize::try_from(r.read_u32()?).map_err(|_| {
        CbcStateError::DecodeLimitExceeded {
            field: "products",
            count: usize::MAX,
            limit: limits.max_products,
        }
    })?;
    if prod_count > limits.max_products || prod_count != point_count as usize {
        return Err(CbcStateError::DecodeLimitExceeded {
            field: "products",
            count: prod_count,
            limit: limits.max_products.min(point_count as usize),
        });
    }
    // Every product takes at least 4 bytes for its limb length.
    if prod_count.saturating_mul(4) > r.remaining() {
        return Err(CbcStateError::TruncatedFrame);
    }
    let mut products = Vec::new();
    products
        .try_reserve_exact(prod_count)
        .map_err(|_| CbcStateError::AllocationDenied {
            field: "decode.products",
            requested: prod_count,
        })?;
    for idx in 0..prod_count {
        if idx % POLL_CHUNK_ITEMS == 0 && matches!(poll.poll(), CbcControl::Cancel) {
            return Err(CbcStateError::Cancelled);
        }
        let limbs = r.read_u32_vec("product_limbs", limits.max_product_limbs)?;
        if !is_canonical_nat(&limbs) {
            return Err(CbcStateError::NonCanonicalEncoding {
                field: "products",
                detail: "resident product contains trailing zero limb",
            });
        }
        products.push(limbs);
    }

    // Phase
    let phase_tag = r.read_u8()?;
    let phase = match phase_tag {
        0 => CbcSerializedPhase::Init {
            next_point: r.read_u32()?,
        },
        1 => {
            let candidate = r.read_u32()?;
            let tile_candidates = r.read_u32()?;
            let accum = if r.read_bool("scan.accum_present")? {
                let score_limbs = r.read_u32_vec("scan.accum.score", limits.max_score_limbs)?;
                let next_point = r.read_u32()?;
                let micro_point = r.read_u32()?;
                let micro = if r.read_bool("scan.accum.micro_present")? {
                    let version = r.read_u32()?;
                    let kind = match r.read_u8()? {
                        0 => ExactOpKind::ZeroFill,
                        1 => ExactOpKind::AddMultiplyCell,
                        2 => ExactOpKind::AddMultiplyDrain,
                        _ => {
                            return Err(CbcStateError::NonCanonicalEncoding {
                                field: "limb_cursor.kind",
                                detail: "unknown ExactOpKind tag",
                            });
                        }
                    };
                    let src_pos = r.read_usize_from_u64("limb_cursor.src_pos")?;
                    let factor_pos = r.read_usize_from_u64("limb_cursor.factor_pos")?;
                    let dst_pos = r.read_usize_from_u64("limb_cursor.dst_pos")?;
                    let fill_to = r.read_usize_from_u64("limb_cursor.fill_to")?;
                    let limit = r.read_usize_from_u64("limb_cursor.limit")?;
                    let carry = r.read_u64()?;
                    Some(LimbCursor {
                        version,
                        kind,
                        src_pos,
                        factor_pos,
                        dst_pos,
                        fill_to,
                        limit,
                        carry,
                    })
                } else {
                    None
                };
                Some(CbcSerializedAccum {
                    score_limbs,
                    next_point,
                    micro_point,
                    micro,
                })
            } else {
                None
            };
            let best = if r.read_bool("scan.best_present")? {
                let limbs = r.read_u32_vec("scan.best.score", limits.max_score_limbs)?;
                if !is_canonical_nat(&limbs) {
                    return Err(CbcStateError::NonCanonicalEncoding {
                        field: "scan.best",
                        detail: "winning score has trailing zero limb",
                    });
                }
                let cand = r.read_u32()?;
                Some((limbs, cand))
            } else {
                None
            };
            let runner_up = if r.read_bool("scan.runner_up_present")? {
                let limbs = r.read_u32_vec("scan.runner_up.score", limits.max_score_limbs)?;
                if !is_canonical_nat(&limbs) {
                    return Err(CbcStateError::NonCanonicalEncoding {
                        field: "scan.runner_up",
                        detail: "runner_up score has trailing zero limb",
                    });
                }
                let cand = r.read_u32()?;
                Some((limbs, cand))
            } else {
                None
            };
            let tie_class = r.read_u32_vec("scan.tie_class", limits.max_tie_class)?;
            CbcSerializedPhase::Scan {
                candidate,
                tile_candidates,
                accum,
                best,
                runner_up,
                tie_class,
            }
        }
        2 => CbcSerializedPhase::Update {
            chosen: r.read_u32()?,
            next_point: r.read_u32()?,
        },
        3 => CbcSerializedPhase::Done,
        4 => return Err(CbcStateError::PoisonedState),
        _ => {
            return Err(CbcStateError::NonCanonicalEncoding {
                field: "phase",
                detail: "unknown phase discriminant",
            });
        }
    };

    // Certificates
    let cert_count = usize::try_from(r.read_u32()?).map_err(|_| {
        CbcStateError::DecodeLimitExceeded {
            field: "certificates",
            count: usize::MAX,
            limit: limits.max_certificates,
        }
    })?;
    if cert_count > limits.max_certificates {
        return Err(CbcStateError::DecodeLimitExceeded {
            field: "certificates",
            count: cert_count,
            limit: limits.max_certificates,
        });
    }
    // Every serialized certificate requires at least 29 bytes (headers + lengths + 1-byte flag).
    if cert_count.saturating_mul(29) > r.remaining() {
        return Err(CbcStateError::TruncatedFrame);
    }
    let mut certificates = Vec::new();
    certificates
        .try_reserve_exact(cert_count)
        .map_err(|_| CbcStateError::AllocationDenied {
            field: "decode.certificates",
            requested: cert_count,
        })?;
    for idx in 0..cert_count {
        if idx % POLL_CHUNK_ITEMS == 0 && matches!(poll.poll(), CbcControl::Cancel) {
            return Err(CbcStateError::Cancelled);
        }
        let cert_n = r.read_u32()?;
        let prefix = r.read_u32_vec("cert.prefix", dimension.min(limits.max_dimension))?;
        let winning_score_limbs =
            r.read_u32_vec("cert.winning_score_limbs", limits.max_score_limbs)?;
        if !is_canonical_nat(&winning_score_limbs) {
            return Err(CbcStateError::NonCanonicalEncoding {
                field: "cert.winning_score_limbs",
                detail: "certificate winning score has trailing zero limb",
            });
        }
        let tie_class = r.read_u32_vec("cert.tie_class", limits.max_tie_class)?;
        let runner_up = if r.read_bool("cert.runner_up_present")? {
            let limbs = r.read_u32_vec("cert.runner_up_limbs", limits.max_score_limbs)?;
            if !is_canonical_nat(&limbs) {
                return Err(CbcStateError::NonCanonicalEncoding {
                    field: "cert.runner_up_limbs",
                    detail: "certificate runner_up score has trailing zero limb",
                });
            }
            let cand = r.read_u32()?;
            Some((limbs, cand))
        } else {
            None
        };
        let denominator_exponent = r.read_u32()?;
        let tie_rule = r.read_rule_token("cert.tie_rule", TIE_RULE_LOWEST_CANDIDATE)?;
        let admissible_rule = r.read_rule_token("cert.admissible_rule", ADMISSIBLE_RULE_UNITS)?;
        certificates.push(CbcPrefixCertificate {
            point_count: cert_n,
            prefix,
            winning_score_limbs,
            tie_class,
            runner_up,
            denominator_exponent,
            tie_rule,
            admissible_rule,
        });
    }

    if r.remaining() != 0 {
        return Err(CbcStateError::TrailingBytes {
            extra: r.remaining(),
        });
    }

    Ok(CbcState {
        state_schema_version,
        admission_schema_version,
        executor_schema_version,
        certificate_schema_version,
        run_protocol_version,
        limb_cursor_version,
        theorem_version,
        target_class,
        point_count,
        dimension,
        mode,
        certifying,
        certificates_admitted,
        admitted_work_units,
        admitted_memory_bytes,
        schedule_digest,
        admission_digest,
        origin_admission_digest,
        lineage_id,
        parent_state_root,
        fork_index,
        continuation_epoch,
        work_spent,
        remaining_budget_authority,
        progress_chain_root,
        z,
        products,
        phase,
        certificates,
        state_root: expected_digest,
    })
}

fn is_canonical_nat(limbs: &[u32]) -> bool {
    limbs.last().is_none_or(|&w| w != 0)
}

fn nat_slice_cmp(a: &[u32], b: &[u32]) -> Ordering {
    match a.len().cmp(&b.len()) {
        Ordering::Equal => a.iter().rev().cmp(b.iter().rev()),
        other => other,
    }
}

fn contained_panic_reason(payload: &(dyn std::any::Any + Send)) -> &'static str {
    if let Some(s) = payload.downcast_ref::<&'static str>() {
        return s;
    }
    if payload.downcast_ref::<String>().is_some() {
        return "panic with dynamic message";
    }
    "panic with opaque payload"
}

// ============================================================================
// Pure, zero-dependency, cross-ISA deterministic FIPS 180-4 SHA-256
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
    0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
    0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
    0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
    0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
    0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
    0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
    0xc671_78f2,
];

pub(crate) struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    pub(crate) const fn new() -> Self {
        Self {
            h: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        let mut chunks = data.chunks_exact(64);
        for chunk in &mut chunks {
            let mut block = [0_u8; 64];
            block.copy_from_slice(chunk);
            self.compress(&block);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    pub(crate) fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);
        let mut out = [0_u8; 32];
        for (i, &word) in self.h.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0_u32; 64];
        for (i, slot) in w.iter_mut().take(16).enumerate() {
            *slot = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }
}

/// Initialize a streaming domain-separated SHA-256 hasher over
/// `len(domain)_le32 || domain || 0x00 || ...` without heap allocation.
pub(crate) fn sha256_domain_start(domain: &[u8]) -> Sha256 {
    let mut hasher = Sha256::new();
    hasher.update(&(domain.len() as u32).to_le_bytes());
    hasher.update(domain);
    hasher.update(&[0x00]);
    hasher
}

/// Compute a collision-resistant, domain-separated SHA-256 digest over
/// `len(domain)_le32 || domain || 0x00 || payload`.
#[must_use]
pub fn sha256_domain(domain: &[u8], payload: &[u8]) -> [u8; 32] {
    let mut hasher = sha256_domain_start(domain);
    hasher.update(payload);
    hasher.finalize()
}

/// Zero-allocation domain-separated SHA-256 digest of a generator `(n, z)`.
pub(crate) fn generator_digest(n: u32, z: &[u32]) -> [u8; 32] {
    let mut hasher = sha256_domain_start(b"org.frankensim.fs-rand.cbc-generator.v1");
    hasher.update(&n.to_le_bytes());
    hasher.update(&(z.len() as u64).to_le_bytes());
    for &zk in z {
        hasher.update(&zk.to_le_bytes());
    }
    hasher.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_fips_180_4_kats() {
        let mut empty = Sha256::new();
        empty.update(b"");
        assert_eq!(
            empty.finalize(),
            [
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
                0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
                0x78, 0x52, 0xb8, 0x55,
            ]
        );
        let mut abc = Sha256::new();
        abc.update(b"abc");
        assert_eq!(
            abc.finalize(),
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
                0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
                0xf2, 0x00, 0x15, 0xad,
            ]
        );
    }
}
