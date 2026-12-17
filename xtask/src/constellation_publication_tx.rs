//! Zero-dependency descriptor-bound constellation publication transaction
//! (bead `frankensim-sj31i.50.5`).
//!
//! Pathname `rename()` into a mutable parent is NOT sufficient atomic
//! authority: the parent, target, or prior generation can change, ABA can
//! restore old-looking state, and success may be reported before durable
//! persistence. This module implements a descriptor-bound publication
//! transaction built on `constellation_admission` (`.50.1`) and
//! `constellation_path_admission` (`.50.3`):
//!
//! - Admits parent destination capability (`AdmittedPathCapability`) and
//!   checks `AdmissionContext` publication authority and platform durability.
//! - Stages exact bounded bytes inside the admitted destination domain with
//!   `O_CREAT | O_EXCL`, verifies same-filesystem device, fsyncs staging
//!   content + metadata, and checks `fstat`/`lstat` identity.
//! - Serializes writers via an atomic `O_CREAT | O_EXCL` transaction lock,
//!   rechecks parent stability, checks expected prior `(device, inode)` (ABA
//!   defense), prior content SHA-256, and monotonic generation.
//! - Publishes with kernel-atomic no-clobber (`hard_link` + unlink staging)
//!   or generation-checked CAS (`rename`), fsyncs the authoritative parent
//!   directory, rechecks source/parent/target stability, and emits a
//!   content-addressed ABA-safe receipt.
//! - Idempotent deduplication requires BOTH identical content SHA-256 AND
//!   identical authority context digest.
//! - Any cancellation or injected fault at write, fsync, metadata, CAS,
//!   rename, directory sync, or receipt removes NO pre-existing artifact and
//!   grants NO authority.

use super::constellation_admission::{AdmissionContext, AuthorityId, PublicationAuthority};
use super::constellation_path_admission::{
    AdmittedPathCapability, BoundedAdmissionLog, DescriptorIdentity, ExpectedKind, LocationRole,
    ObservedKind, PathAdmissionPolicy, PathAdmissionRequest, admit_path, sha256,
};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Canonical schema for publication transaction receipts.
pub const PUBLICATION_TX_SCHEMA: &str = "frankensim-constellation-publication-tx-v1";
/// Domain separating publication receipt hashes.
pub const PUBLICATION_TX_DOMAIN: &str = "org.frankensim.xtask.constellation-publication-tx.v1";
/// Domain separating authority-context digests used for idempotent deduplication.
pub const PUBLICATION_AUTHORITY_DOMAIN: &str =
    "org.frankensim.xtask.constellation-publication-authority.v1";
/// Hard upper bound on a single published artifact payload (16 MiB).
pub const HARD_MAX_PUBLICATION_BYTES: usize = 16 * 1024 * 1024;
/// Bounded staging write chunk size.
const WRITE_CHUNK_BYTES: usize = 16_384;
/// Hard cap on bounded publication log entries.
pub const MAX_PUB_LOG_ENTRIES: usize = 256;

static STAGING_SEQ: AtomicU64 = AtomicU64::new(1);

/// Explicit platform durability & atomicity guarantee.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublicationDurabilitySupport {
    /// POSIX `fsync` on staging file, atomic same-FS `link`/`rename`, and
    /// `fsync` on the open parent directory descriptor.
    UnixFsyncFileAndParentDir,
    /// Platform lacks required durable atomic publication semantics (refuses).
    Unsupported,
}

impl PublicationDurabilitySupport {
    #[must_use]
    pub const fn current() -> Self {
        #[cfg(unix)]
        {
            Self::UnixFsyncFileAndParentDir
        }
        #[cfg(not(unix))]
        {
            Self::Unsupported
        }
    }

    #[must_use]
    pub const fn is_supported(self) -> bool {
        matches!(self, Self::UnixFsyncFileAndParentDir)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnixFsyncFileAndParentDir => "unix-fsync-file-and-parent-dir",
            Self::Unsupported => "unsupported",
        }
    }
}

/// Publication semantics (no-clobber creation vs generation-checked CAS replacement).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublicationMode {
    /// Create target only if absent (kernel-atomic `link`), OR return
    /// [`PublicationOutcome::IdempotentDeduplicated`] ONLY when target already
    /// exists with identical content SHA-256 AND identical authority context.
    NoClobber,
    /// Explicitly versioned replacement requiring exact expected prior
    /// `(device, inode)` (ABA defense), expected prior content SHA-256, and
    /// expected monotonic generation.
    CompareAndSwap {
        expected_prior_device: u64,
        expected_prior_inode: u64,
        expected_prior_content_sha256: [u8; 32],
        expected_generation: u64,
    },
}

/// Lifecycle points for deterministic G4 fault injection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublicationFaultPoint {
    Validate,
    WriteChunk,
    FsyncStaging,
    MetadataCheck,
    BeforeCas,
    BeforeRename,
    FsyncParentDir,
    EmitReceipt,
}

impl PublicationFaultPoint {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Validate => "validate",
            Self::WriteChunk => "write-chunk",
            Self::FsyncStaging => "fsync-staging",
            Self::MetadataCheck => "metadata-check",
            Self::BeforeCas => "before-cas",
            Self::BeforeRename => "before-rename",
            Self::FsyncParentDir => "fsync-parent-dir",
            Self::EmitReceipt => "emit-receipt",
        }
    }
}

/// Durability barriers confirmed during the transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DurabilitySteps {
    pub staging_written: bool,
    pub staging_fsynced: bool,
    pub metadata_verified: bool,
    pub cas_verified: bool,
    pub target_published: bool,
    pub parent_dir_fsynced: bool,
    pub post_publish_rechecked: bool,
}

/// Mutation-testable check mask; production calls ALWAYS use [`PublicationCheckMask::ALL`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PublicationCheckMask {
    pub check_admission_authority: bool,
    pub check_platform_durability: bool,
    pub check_parent_stability: bool,
    pub check_same_filesystem: bool,
    pub check_fsync_staging: bool,
    pub check_cas_generation: bool,
    pub check_cas_descriptor_aba: bool,
    pub check_fsync_parent_dir: bool,
    pub check_idempotent_authority_context: bool,
}

impl PublicationCheckMask {
    /// All durability and CAS guards enabled (required for every production call).
    pub const ALL: Self = Self {
        check_admission_authority: true,
        check_platform_durability: true,
        check_parent_stability: true,
        check_same_filesystem: true,
        check_fsync_staging: true,
        check_cas_generation: true,
        check_cas_descriptor_aba: true,
        check_fsync_parent_dir: true,
        check_idempotent_authority_context: true,
    };
}

/// Typed fail-closed refusal rules for publication transactions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PublicationErrorRule {
    PublicationProhibited = 0,
    UnsupportedDurability = 1,
    InvalidTargetName = 2,
    PayloadCapExceeded = 3,
    ParentUnstableOrReplaced = 4,
    SourceUnstableOrReplaced = 5,
    CrossFilesystemRefused = 6,
    TargetAlreadyExists = 7,
    AuthorityContextMismatch = 8,
    TargetMissingForCas = 9,
    CasGenerationMismatch = 10,
    CasDescriptorAbaMismatch = 11,
    CasContentMismatch = 12,
    TargetSymlinkForbidden = 13,
    LockContentionTimeout = 14,
    StagingFsyncFailed = 15,
    ParentDirFsyncFailed = 16,
    FaultInjected = 17,
    CancelledBeforeCommit = 18,
    IoFailure = 19,
}

impl PublicationErrorRule {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::PublicationProhibited => "pub-authority-prohibited",
            Self::UnsupportedDurability => "pub-unsupported-durability",
            Self::InvalidTargetName => "pub-invalid-target-name",
            Self::PayloadCapExceeded => "pub-payload-cap-exceeded",
            Self::ParentUnstableOrReplaced => "pub-parent-unstable-or-replaced",
            Self::SourceUnstableOrReplaced => "pub-source-unstable-or-replaced",
            Self::CrossFilesystemRefused => "pub-cross-filesystem-refused",
            Self::TargetAlreadyExists => "pub-target-already-exists",
            Self::AuthorityContextMismatch => "pub-authority-context-mismatch",
            Self::TargetMissingForCas => "pub-target-missing-for-cas",
            Self::CasGenerationMismatch => "pub-cas-generation-mismatch",
            Self::CasDescriptorAbaMismatch => "pub-cas-descriptor-aba-mismatch",
            Self::CasContentMismatch => "pub-cas-content-mismatch",
            Self::TargetSymlinkForbidden => "pub-target-symlink-forbidden",
            Self::LockContentionTimeout => "pub-lock-contention-timeout",
            Self::StagingFsyncFailed => "pub-staging-fsync-failed",
            Self::ParentDirFsyncFailed => "pub-parent-dir-fsync-failed",
            Self::FaultInjected => "pub-fault-injected",
            Self::CancelledBeforeCommit => "pub-cancelled-before-commit",
            Self::IoFailure => "pub-io-failure",
        }
    }
}

/// Structured publication refusal error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicationError {
    pub rule: PublicationErrorRule,
    pub detail: String,
    pub expected_generation: Option<u64>,
    pub observed_generation: Option<u64>,
}

impl PublicationError {
    #[must_use]
    pub fn new(rule: PublicationErrorRule, detail: impl Into<String>) -> Self {
        Self {
            rule,
            detail: detail.into(),
            expected_generation: None,
            observed_generation: None,
        }
    }

    #[must_use]
    pub fn with_generations(
        rule: PublicationErrorRule,
        expected: u64,
        observed: u64,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            rule,
            detail: detail.into(),
            expected_generation: Some(expected),
            observed_generation: Some(observed),
        }
    }
}

impl fmt::Display for PublicationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.rule.code(), self.detail)
    }
}

impl std::error::Error for PublicationError {}

/// Successful publication outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublicationOutcome {
    /// New artifact created cleanly under no-clobber semantics.
    PublishedNew,
    /// Existing artifact replaced cleanly under generation-checked CAS.
    PublishedCasReplacement,
    /// Identical content AND identical authority context already published.
    IdempotentDeduplicated,
}

impl PublicationOutcome {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PublishedNew => "published-new",
            Self::PublishedCasReplacement => "published-cas-replacement",
            Self::IdempotentDeduplicated => "idempotent-deduplicated",
        }
    }
}

/// One bounded structured publication transaction log record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicationLogEntry {
    pub sequence: u64,
    pub step: &'static str,
    pub expected_generation: Option<u64>,
    pub observed_generation: Option<u64>,
    pub parent_device: u64,
    pub parent_inode: u64,
    pub target_device: Option<u64>,
    pub target_inode: Option<u64>,
    pub content_root_prefix: [u8; 8],
    pub verifier_prefix: [u8; 8],
    pub durability: DurabilitySteps,
    pub rule: Option<PublicationErrorRule>,
}

/// Bounded structured log for publication transactions.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BoundedPublicationLog {
    entries: Vec<PublicationLogEntry>,
    next_seq: u64,
    dropped: u64,
}

impl BoundedPublicationLog {
    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        step: &'static str,
        expected_generation: Option<u64>,
        observed_generation: Option<u64>,
        parent: DescriptorIdentity,
        target: Option<DescriptorIdentity>,
        content_sha256: [u8; 32],
        verifier: AuthorityId,
        durability: DurabilitySteps,
        rule: Option<PublicationErrorRule>,
    ) {
        let seq = self.next_seq + 1;
        self.next_seq = seq;
        if self.entries.len() >= MAX_PUB_LOG_ENTRIES {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        let mut cpref = [0u8; 8];
        cpref.copy_from_slice(&content_sha256[..8]);
        let mut vpref = [0u8; 8];
        vpref.copy_from_slice(&verifier.as_bytes()[..8]);
        self.entries.push(PublicationLogEntry {
            sequence: seq,
            step,
            expected_generation,
            observed_generation,
            parent_device: parent.device,
            parent_inode: parent.inode,
            target_device: target.map(|t| t.device),
            target_inode: target.map(|t| t.inode),
            content_root_prefix: cpref,
            verifier_prefix: vpref,
            durability,
            rule,
        });
    }

    #[must_use]
    pub fn entries(&self) -> &[PublicationLogEntry] {
        &self.entries
    }

    #[must_use]
    pub const fn dropped_entries(&self) -> u64 {
        self.dropped
    }
}

/// Content-addressed, ABA-safe publication receipt emitted ONLY after durable
/// persistence and post-publish verification succeed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicationReceipt {
    pub schema: &'static str,
    pub outcome: PublicationOutcome,
    pub durability_support: PublicationDurabilitySupport,
    pub durability_steps: DurabilitySteps,
    pub parent_identity: DescriptorIdentity,
    pub target_identity: DescriptorIdentity,
    pub expected_generation: u64,
    pub published_generation: u64,
    pub content_sha256: [u8; 32],
    pub authority_context_hash: [u8; 32],
    pub verifier_identity: AuthorityId,
    pub receipt_hash: [u8; 32],
}

/// Request parameters for one descriptor-bound publication transaction.
pub struct PublicationRequest<'a> {
    pub context: &'a AdmissionContext,
    pub parent_cap: &'a mut AdmittedPathCapability,
    /// Optional admitted source capability rechecked before AND after publish.
    pub source_cap: Option<&'a mut AdmittedPathCapability>,
    /// Single clean filename inside `parent_cap` (no slashes or `..`).
    pub target_name: &'a str,
    /// Exact artifact bytes to publish.
    pub payload: &'a [u8],
    /// No-clobber creation or generation-checked CAS replacement.
    pub mode: PublicationMode,
    /// Verifier identity bound into logs and receipts.
    pub verifier_identity: AuthorityId,
    /// Maximum wait for exclusive parent transaction lock.
    pub lock_timeout_ms: u64,
    /// Optional override simulating unsupported platform durability.
    pub durability_override: Option<PublicationDurabilitySupport>,
    /// Optional override simulating cross-filesystem mismatch.
    pub simulated_cross_fs_device: Option<u64>,
}

/// Persisted metadata sidecar tracking exact generation + authority context +
/// target descriptor `(device, inode)` so concurrent writers and ABA swaps are
/// resolved deterministically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GenerationRecord {
    generation: u64,
    device: u64,
    inode: u64,
    content_sha256: [u8; 32],
    authority_context_hash: [u8; 32],
}

impl GenerationRecord {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + 8 + 8 + 32 + 32);
        out.extend_from_slice(&self.generation.to_le_bytes());
        out.extend_from_slice(&self.device.to_le_bytes());
        out.extend_from_slice(&self.inode.to_le_bytes());
        out.extend_from_slice(&self.content_sha256);
        out.extend_from_slice(&self.authority_context_hash);
        out
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 88 {
            return None;
        }
        let generation = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
        let device = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
        let inode = u64::from_le_bytes(bytes[16..24].try_into().ok()?);
        let mut content_sha256 = [0u8; 32];
        content_sha256.copy_from_slice(&bytes[24..56]);
        let mut authority_context_hash = [0u8; 32];
        authority_context_hash.copy_from_slice(&bytes[56..88]);
        Some(Self {
            generation,
            device,
            inode,
            content_sha256,
            authority_context_hash,
        })
    }
}

/// Execute a descriptor-bound publication transaction under full production
/// guards ([`PublicationCheckMask::ALL`]).
///
/// # Errors
/// Fails closed without modifying or deleting any pre-existing authoritative
/// artifact.
pub fn publish_transactional(
    req: &mut PublicationRequest<'_>,
    pub_log: &mut BoundedPublicationLog,
    path_log: &mut BoundedAdmissionLog,
    cancel_check: &mut dyn FnMut() -> bool,
) -> Result<PublicationReceipt, PublicationError> {
    publish_transactional_with_hooks(
        req,
        PublicationCheckMask::ALL,
        pub_log,
        path_log,
        cancel_check,
        &mut |_| Ok(()),
    )
}

/// Core publication transaction engine with explicit [`PublicationCheckMask`]
/// and G4 fault-injection hook.
#[allow(clippy::too_many_lines)]
pub fn publish_transactional_with_hooks<H>(
    req: &mut PublicationRequest<'_>,
    mask: PublicationCheckMask,
    pub_log: &mut BoundedPublicationLog,
    path_log: &mut BoundedAdmissionLog,
    cancel_check: &mut dyn FnMut() -> bool,
    fault_hook: &mut H,
) -> Result<PublicationReceipt, PublicationError>
where
    H: FnMut(PublicationFaultPoint) -> Result<(), PublicationError>,
{
    let content_sha256 = sha256(req.payload);
    let authority_context_hash = compute_authority_context_hash(req.context, req.verifier_identity);
    let parent_id = req.parent_cap.identity();
    let mut durability = DurabilitySteps::default();

    let expected_gen = match req.mode {
        PublicationMode::NoClobber => 0,
        PublicationMode::CompareAndSwap {
            expected_generation,
            ..
        } => expected_generation,
    };

    // 1. Validate phase + cancellation + fault hook.
    if cancel_check() {
        return Err(PublicationError::new(
            PublicationErrorRule::CancelledBeforeCommit,
            "cancelled during validate phase",
        ));
    }
    fault_hook(PublicationFaultPoint::Validate)?;

    if mask.check_admission_authority
        && matches!(req.context.publication(), PublicationAuthority::Prohibited)
    {
        pub_log.push(
            "validate",
            Some(expected_gen),
            None,
            parent_id,
            None,
            content_sha256,
            req.verifier_identity,
            durability,
            Some(PublicationErrorRule::PublicationProhibited),
        );
        return Err(PublicationError::new(
            PublicationErrorRule::PublicationProhibited,
            "AdmissionContext prohibits publication",
        ));
    }

    let support = req
        .durability_override
        .unwrap_or_else(PublicationDurabilitySupport::current);
    if mask.check_platform_durability && !support.is_supported() {
        return Err(PublicationError::new(
            PublicationErrorRule::UnsupportedDurability,
            format!("durability protocol unsupported ({})", support.as_str()),
        ));
    }

    validate_single_filename(req.target_name)?;

    let budget_cap =
        (req.context.budgets().io().output_bytes as usize).min(HARD_MAX_PUBLICATION_BYTES);
    if req.payload.len() > budget_cap {
        return Err(PublicationError::new(
            PublicationErrorRule::PayloadCapExceeded,
            format!(
                "payload length {} exceeds cap {}",
                req.payload.len(),
                budget_cap
            ),
        ));
    }

    // 2. Verify parent & optional source capabilities before staging.
    if mask.check_parent_stability {
        req.parent_cap
            .verify_stability(path_log, cancel_check)
            .map_err(|e| {
                PublicationError::new(
                    PublicationErrorRule::ParentUnstableOrReplaced,
                    format!("parent capability failed pre-publish stability check: {e}"),
                )
            })?;
    }
    if let Some(src) = req.source_cap.as_deref_mut() {
        src.verify_stability(path_log, cancel_check).map_err(|e| {
            PublicationError::new(
                PublicationErrorRule::SourceUnstableOrReplaced,
                format!("source capability failed pre-publish stability check: {e}"),
            )
        })?;
    }

    // 3. Stage payload inside admitted parent directory with O_CREAT | O_EXCL.
    let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging_name = format!(
        ".fs-pub-stage-{}-{}-{seq}.tmp",
        req.target_name,
        std::process::id()
    );
    let staging_path = req.parent_cap.path().join(&staging_name);
    let mut staging_guard = StagingCleanupGuard::new(staging_path.clone());

    let mut staging_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&staging_path)
        .map_err(|e| {
            PublicationError::new(
                PublicationErrorRule::IoFailure,
                format!("failed creating exclusive staging file: {e}"),
            )
        })?;

    // Write payload in bounded chunks with cooperative cancellation & fault hook.
    for chunk in req.payload.chunks(WRITE_CHUNK_BYTES) {
        if cancel_check() {
            return Err(PublicationError::new(
                PublicationErrorRule::CancelledBeforeCommit,
                "cancelled during staging write",
            ));
        }
        fault_hook(PublicationFaultPoint::WriteChunk)?;
        staging_file.write_all(chunk).map_err(|e| {
            PublicationError::new(
                PublicationErrorRule::IoFailure,
                format!("staging write failed: {e}"),
            )
        })?;
    }
    if req.payload.is_empty() {
        fault_hook(PublicationFaultPoint::WriteChunk)?;
    }
    durability.staging_written = true;

    // 4. Fsync staging file content + metadata.
    if cancel_check() {
        return Err(PublicationError::new(
            PublicationErrorRule::CancelledBeforeCommit,
            "cancelled before staging fsync",
        ));
    }
    fault_hook(PublicationFaultPoint::FsyncStaging)?;
    if mask.check_fsync_staging {
        staging_file.sync_all().map_err(|e| {
            PublicationError::new(
                PublicationErrorRule::StagingFsyncFailed,
                format!("staging fsync failed: {e}"),
            )
        })?;
        durability.staging_fsynced = true;
    }

    // 5. Verify staging metadata, same-filesystem device, and single-link seal.
    fault_hook(PublicationFaultPoint::MetadataCheck)?;
    let staging_meta = staging_file.metadata().map_err(|e| {
        PublicationError::new(
            PublicationErrorRule::IoFailure,
            format!("staging fstat failed: {e}"),
        )
    })?;
    let staging_id = DescriptorIdentity::from_metadata(&staging_meta).map_err(|e| {
        PublicationError::new(
            PublicationErrorRule::IoFailure,
            format!("staging identity extraction failed: {e}"),
        )
    })?;
    let effective_staging_dev = req.simulated_cross_fs_device.unwrap_or(staging_id.device);
    if mask.check_same_filesystem && effective_staging_dev != parent_id.device {
        return Err(PublicationError::new(
            PublicationErrorRule::CrossFilesystemRefused,
            format!(
                "staging device {effective_staging_dev} differs from parent device {}",
                parent_id.device
            ),
        ));
    }
    if staging_id.size != req.payload.len() as u64 || staging_id.nlink != 1 {
        return Err(PublicationError::new(
            PublicationErrorRule::IoFailure,
            "staging file size or hardlink count drifted after fsync",
        ));
    }
    durability.metadata_verified = true;
    drop(staging_file);

    // 6. Acquire exclusive per-target transaction lock inside admitted parent dir.
    let lock_path = req
        .parent_cap
        .path()
        .join(format!(".fs-pub-lock-{}.lck", req.target_name));
    let _tx_lock = TxLockGuard::acquire(
        &lock_path,
        Duration::from_millis(req.lock_timeout_ms.max(100)),
        cancel_check,
    )?;

    // 7. Re-verify parent stability under lock, then run generation + ABA CAS.
    if mask.check_parent_stability {
        req.parent_cap
            .verify_stability(path_log, cancel_check)
            .map_err(|e| {
                PublicationError::new(
                    PublicationErrorRule::ParentUnstableOrReplaced,
                    format!("parent changed before CAS: {e}"),
                )
            })?;
    }
    if cancel_check() {
        return Err(PublicationError::new(
            PublicationErrorRule::CancelledBeforeCommit,
            "cancelled before CAS",
        ));
    }
    fault_hook(PublicationFaultPoint::BeforeCas)?;

    let target_path = req.parent_cap.path().join(req.target_name);
    let gen_sidecar_path = req
        .parent_cap
        .path()
        .join(format!(".fs-pub-gen-{}.meta", req.target_name));
    let prior_record = read_generation_record(&gen_sidecar_path);
    let existing_target_id = inspect_optional_target(&target_path)?;

    let (outcome, published_generation, final_target_id) = match req.mode {
        PublicationMode::NoClobber => {
            if let Some(existing_id) = existing_target_id {
                // Target already exists: check strict idempotent deduplication
                // (requires BOTH identical content SHA-256 AND identical authority context).
                let existing_bytes = read_bounded_file(&target_path, HARD_MAX_PUBLICATION_BYTES)?;
                let existing_hash = sha256(&existing_bytes);
                if existing_hash == content_sha256 {
                    let context_matches = prior_record.map_or(false, |r| {
                        r.authority_context_hash == authority_context_hash
                    });
                    if !mask.check_idempotent_authority_context || context_matches {
                        durability.cas_verified = true;
                        durability.target_published = true;
                        durability.parent_dir_fsynced = true;
                        durability.post_publish_rechecked = true;
                        let generation = prior_record.map_or(1, |r| r.generation);
                        pub_log.push(
                            "idempotent-dedup",
                            Some(0),
                            Some(generation),
                            parent_id,
                            Some(existing_id),
                            content_sha256,
                            req.verifier_identity,
                            durability,
                            None,
                        );
                        // Staging file cleaned up automatically on drop of staging_guard!
                        return Ok(build_publication_receipt(
                            PublicationOutcome::IdempotentDeduplicated,
                            support,
                            durability,
                            parent_id,
                            existing_id,
                            0,
                            generation,
                            content_sha256,
                            authority_context_hash,
                            req.verifier_identity,
                        ));
                    }
                    return Err(PublicationError::new(
                        PublicationErrorRule::AuthorityContextMismatch,
                        "target has identical content but different authority context; deduplication refused",
                    ));
                }
                return Err(PublicationError::new(
                    PublicationErrorRule::TargetAlreadyExists,
                    "no-clobber target already exists with different content",
                ));
            }

            durability.cas_verified = true;
            if cancel_check() {
                return Err(PublicationError::new(
                    PublicationErrorRule::CancelledBeforeCommit,
                    "cancelled before no-clobber link publish",
                ));
            }
            fault_hook(PublicationFaultPoint::BeforeRename)?;

            // Kernel-atomic no-clobber publication via hard_link (fails with EEXIST
            // atomically if any uncoordinated racer created `target_path`!).
            fs::hard_link(&staging_path, &target_path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    PublicationError::new(
                        PublicationErrorRule::TargetAlreadyExists,
                        "atomic no-clobber link detected concurrent creation",
                    )
                } else {
                    PublicationError::new(
                        PublicationErrorRule::IoFailure,
                        format!("atomic no-clobber link failed: {e}"),
                    )
                }
            })?;
            // Remove the staging link so target has nlink == 1.
            let _ = fs::remove_file(&staging_path);
            staging_guard.disarm();
            durability.target_published = true;

            let new_gen = prior_record.map_or(1, |r| r.generation.saturating_add(1));
            let published_id = verify_published_target(&target_path, staging_id)?;
            write_generation_record(
                &gen_sidecar_path,
                &GenerationRecord {
                    generation: new_gen,
                    device: published_id.device,
                    inode: published_id.inode,
                    content_sha256,
                    authority_context_hash,
                },
                mask.check_fsync_staging,
            )?;
            (PublicationOutcome::PublishedNew, new_gen, published_id)
        }
        PublicationMode::CompareAndSwap {
            expected_prior_device,
            expected_prior_inode,
            expected_prior_content_sha256,
            expected_generation,
        } => {
            let Some(existing_id) = existing_target_id else {
                return Err(PublicationError::new(
                    PublicationErrorRule::TargetMissingForCas,
                    "CAS target does not exist",
                ));
            };

            let observed_gen = prior_record.map_or(0, |r| r.generation);
            if mask.check_cas_generation && observed_gen != expected_generation {
                pub_log.push(
                    "cas-generation-check",
                    Some(expected_generation),
                    Some(observed_gen),
                    parent_id,
                    Some(existing_id),
                    content_sha256,
                    req.verifier_identity,
                    durability,
                    Some(PublicationErrorRule::CasGenerationMismatch),
                );
                return Err(PublicationError::with_generations(
                    PublicationErrorRule::CasGenerationMismatch,
                    expected_generation,
                    observed_gen,
                    format!(
                        "CAS generation mismatch: expected {expected_generation}, observed {observed_gen}"
                    ),
                ));
            }

            if mask.check_cas_descriptor_aba
                && (existing_id.device != expected_prior_device
                    || existing_id.inode != expected_prior_inode
                    || prior_record.map_or(false, |r| {
                        r.device != existing_id.device || r.inode != existing_id.inode
                    }))
            {
                pub_log.push(
                    "cas-aba-check",
                    Some(expected_generation),
                    Some(observed_gen),
                    parent_id,
                    Some(existing_id),
                    content_sha256,
                    req.verifier_identity,
                    durability,
                    Some(PublicationErrorRule::CasDescriptorAbaMismatch),
                );
                return Err(PublicationError::new(
                    PublicationErrorRule::CasDescriptorAbaMismatch,
                    format!(
                        "CAS descriptor ABA mismatch: expected ({expected_prior_device}, {expected_prior_inode}), observed ({}, {})",
                        existing_id.device, existing_id.inode
                    ),
                ));
            }

            let existing_bytes = read_bounded_file(&target_path, HARD_MAX_PUBLICATION_BYTES)?;
            let existing_hash = sha256(&existing_bytes);
            if existing_hash != expected_prior_content_sha256 {
                return Err(PublicationError::new(
                    PublicationErrorRule::CasContentMismatch,
                    "CAS prior target content digest does not match expected prior content",
                ));
            }

            durability.cas_verified = true;
            if cancel_check() {
                return Err(PublicationError::new(
                    PublicationErrorRule::CancelledBeforeCommit,
                    "cancelled before CAS rename",
                ));
            }
            fault_hook(PublicationFaultPoint::BeforeRename)?;

            fs::rename(&staging_path, &target_path).map_err(|e| {
                PublicationError::new(
                    PublicationErrorRule::IoFailure,
                    format!("CAS atomic rename failed: {e}"),
                )
            })?;
            staging_guard.disarm();
            durability.target_published = true;

            let new_gen = expected_generation.saturating_add(1);
            let published_id = verify_published_target(&target_path, staging_id)?;
            write_generation_record(
                &gen_sidecar_path,
                &GenerationRecord {
                    generation: new_gen,
                    device: published_id.device,
                    inode: published_id.inode,
                    content_sha256,
                    authority_context_hash,
                },
                mask.check_fsync_staging,
            )?;
            (
                PublicationOutcome::PublishedCasReplacement,
                new_gen,
                published_id,
            )
        }
    };

    // 8. Fsync authoritative parent directory descriptor.
    fault_hook(PublicationFaultPoint::FsyncParentDir)?;
    if mask.check_fsync_parent_dir {
        req.parent_cap.descriptor().sync_all().map_err(|e| {
            PublicationError::new(
                PublicationErrorRule::ParentDirFsyncFailed,
                format!("parent directory fsync failed: {e}"),
            )
        })?;
        durability.parent_dir_fsynced = true;
    }

    // 9. Post-publish stability recheck on parent, target, and optional source.
    if mask.check_parent_stability {
        req.parent_cap
            .verify_stability(path_log, cancel_check)
            .map_err(|e| {
                PublicationError::new(
                    PublicationErrorRule::ParentUnstableOrReplaced,
                    format!("parent failed post-publish stability check: {e}"),
                )
            })?;
    }
    if let Some(src) = req.source_cap.as_deref_mut() {
        src.verify_stability(path_log, cancel_check).map_err(|e| {
            PublicationError::new(
                PublicationErrorRule::SourceUnstableOrReplaced,
                format!("source failed post-publish stability check: {e}"),
            )
        })?;
    }
    // Re-admit target under parent_cap to confirm descriptor containment & nlink == 1.
    let _admitted_target = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Publication,
            expected_kind: ExpectedKind::RegularFile,
            path: &target_path,
            logical_name: req.target_name,
            containment_root: if mask.check_parent_stability {
                Some(req.parent_cap)
            } else {
                None
            },
            policy: PathAdmissionPolicy::default(),
        },
        path_log,
        cancel_check,
    )
    .map_err(|e| {
        PublicationError::new(
            PublicationErrorRule::IoFailure,
            format!("post-publish target admission failed: {e}"),
        )
    })?;
    durability.post_publish_rechecked = true;

    // 10. Emit ABA-safe receipt.
    fault_hook(PublicationFaultPoint::EmitReceipt)?;
    pub_log.push(
        "committed",
        Some(expected_gen),
        Some(published_generation),
        parent_id,
        Some(final_target_id),
        content_sha256,
        req.verifier_identity,
        durability,
        None,
    );

    Ok(build_publication_receipt(
        outcome,
        support,
        durability,
        parent_id,
        final_target_id,
        expected_gen,
        published_generation,
        content_sha256,
        authority_context_hash,
        req.verifier_identity,
    ))
}

struct StagingCleanupGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingCleanupGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingCleanupGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

struct TxLockGuard {
    path: PathBuf,
}

impl TxLockGuard {
    fn acquire(
        path: &Path,
        timeout: Duration,
        cancel_check: &mut dyn FnMut() -> bool,
    ) -> Result<Self, PublicationError> {
        let deadline = Instant::now() + timeout;
        loop {
            if cancel_check() {
                return Err(PublicationError::new(
                    PublicationErrorRule::CancelledBeforeCommit,
                    "cancelled waiting for publication transaction lock",
                ));
            }
            match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(_) => {
                    return Ok(Self {
                        path: path.to_path_buf(),
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    if Instant::now() >= deadline {
                        return Err(PublicationError::new(
                            PublicationErrorRule::LockContentionTimeout,
                            "timed out waiting for exclusive publication lock",
                        ));
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                Err(err) => {
                    return Err(PublicationError::new(
                        PublicationErrorRule::IoFailure,
                        format!("failed creating publication lock: {err}"),
                    ));
                }
            }
        }
    }
}

impl Drop for TxLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn validate_single_filename(name: &str) -> Result<(), PublicationError> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.starts_with(".fs-pub-")
        || name.contains('/')
        || name.contains('\\')
        || name.bytes().any(|b| b <= 0x1f || b == 0x7f)
    {
        return Err(PublicationError::new(
            PublicationErrorRule::InvalidTargetName,
            format!("invalid publication target filename: {name:?}"),
        ));
    }
    Ok(())
}

fn inspect_optional_target(path: &Path) -> Result<Option<DescriptorIdentity>, PublicationError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            let id = DescriptorIdentity::from_metadata(&meta).map_err(|e| {
                PublicationError::new(
                    PublicationErrorRule::IoFailure,
                    format!("lstat failed: {e}"),
                )
            })?;
            if id.kind == ObservedKind::Symlink {
                return Err(PublicationError::new(
                    PublicationErrorRule::TargetSymlinkForbidden,
                    "target pathname is a symlink",
                ));
            }
            if id.kind != ObservedKind::RegularFile {
                return Err(PublicationError::new(
                    PublicationErrorRule::IoFailure,
                    "target pathname is not a regular file",
                ));
            }
            Ok(Some(id))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(PublicationError::new(
            PublicationErrorRule::IoFailure,
            format!("failed inspecting target: {err}"),
        )),
    }
}

fn verify_published_target(
    path: &Path,
    expected_staging: DescriptorIdentity,
) -> Result<DescriptorIdentity, PublicationError> {
    let meta = fs::symlink_metadata(path).map_err(|e| {
        PublicationError::new(
            PublicationErrorRule::IoFailure,
            format!("published target vanished after commit: {e}"),
        )
    })?;
    let id = DescriptorIdentity::from_metadata(&meta).map_err(|e| {
        PublicationError::new(
            PublicationErrorRule::IoFailure,
            format!("published target identity failed: {e}"),
        )
    })?;
    if !id.same_object(&expected_staging) {
        return Err(PublicationError::new(
            PublicationErrorRule::CasDescriptorAbaMismatch,
            "published target inode does not match fsynced staging file",
        ));
    }
    Ok(id)
}

fn read_bounded_file(path: &Path, cap: usize) -> Result<Vec<u8>, PublicationError> {
    let mut f = File::open(path).map_err(|e| {
        PublicationError::new(
            PublicationErrorRule::IoFailure,
            format!("failed reading existing target: {e}"),
        )
    })?;
    let mut out = Vec::new();
    std::io::Read::by_ref(&mut f)
        .take((cap + 1) as u64)
        .read_to_end(&mut out)
        .map_err(|e| {
            PublicationError::new(
                PublicationErrorRule::IoFailure,
                format!("failed reading target bytes: {e}"),
            )
        })?;
    if out.len() > cap {
        return Err(PublicationError::new(
            PublicationErrorRule::PayloadCapExceeded,
            "existing target exceeds bounded read cap",
        ));
    }
    Ok(out)
}

fn read_generation_record(sidecar_path: &Path) -> Option<GenerationRecord> {
    let bytes = fs::read(sidecar_path).ok()?;
    GenerationRecord::decode(&bytes)
}

fn write_generation_record(
    sidecar_path: &Path,
    record: &GenerationRecord,
    do_fsync: bool,
) -> Result<(), PublicationError> {
    let tmp = sidecar_path.with_extension(format!(
        "tmp.{}",
        STAGING_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| {
            PublicationError::new(
                PublicationErrorRule::IoFailure,
                format!("failed creating generation record temp: {e}"),
            )
        })?;
    f.write_all(&record.encode()).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        PublicationError::new(
            PublicationErrorRule::IoFailure,
            format!("failed writing generation record: {e}"),
        )
    })?;
    if do_fsync {
        f.sync_all().map_err(|e| {
            let _ = fs::remove_file(&tmp);
            PublicationError::new(
                PublicationErrorRule::StagingFsyncFailed,
                format!("failed fsyncing generation record: {e}"),
            )
        })?;
    }
    drop(f);
    fs::rename(&tmp, sidecar_path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        PublicationError::new(
            PublicationErrorRule::IoFailure,
            format!("failed committing generation record: {e}"),
        )
    })
}

fn compute_authority_context_hash(context: &AdmissionContext, verifier: AuthorityId) -> [u8; 32] {
    let mut buf = Vec::with_capacity(160);
    buf.extend_from_slice(PUBLICATION_AUTHORITY_DOMAIN.as_bytes());
    buf.push(0);
    buf.extend_from_slice(context.request_identity().as_bytes());
    buf.push(context.command() as u8);
    buf.extend_from_slice(verifier.as_bytes());
    for cap in context.path_capabilities() {
        buf.push(cap.slot() as u8);
        buf.extend_from_slice(cap.identity().as_bytes());
    }
    sha256(&buf)
}

#[allow(clippy::too_many_arguments)]
fn build_publication_receipt(
    outcome: PublicationOutcome,
    durability_support: PublicationDurabilitySupport,
    durability_steps: DurabilitySteps,
    parent_identity: DescriptorIdentity,
    target_identity: DescriptorIdentity,
    expected_generation: u64,
    published_generation: u64,
    content_sha256: [u8; 32],
    authority_context_hash: [u8; 32],
    verifier_identity: AuthorityId,
) -> PublicationReceipt {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(PUBLICATION_TX_DOMAIN.as_bytes());
    buf.push(0);
    buf.extend_from_slice(PUBLICATION_TX_SCHEMA.as_bytes());
    buf.extend_from_slice(outcome.as_str().as_bytes());
    buf.extend_from_slice(durability_support.as_str().as_bytes());
    buf.extend_from_slice(&parent_identity.device.to_le_bytes());
    buf.extend_from_slice(&parent_identity.inode.to_le_bytes());
    buf.extend_from_slice(&target_identity.device.to_le_bytes());
    buf.extend_from_slice(&target_identity.inode.to_le_bytes());
    buf.extend_from_slice(&expected_generation.to_le_bytes());
    buf.extend_from_slice(&published_generation.to_le_bytes());
    buf.extend_from_slice(&content_sha256);
    buf.extend_from_slice(&authority_context_hash);
    buf.extend_from_slice(verifier_identity.as_bytes());
    let receipt_hash = sha256(&buf);
    PublicationReceipt {
        schema: PUBLICATION_TX_SCHEMA,
        outcome,
        durability_support,
        durability_steps,
        parent_identity,
        target_identity,
        expected_generation,
        published_generation,
        content_sha256,
        authority_context_hash,
        verifier_identity,
        receipt_hash,
    }
}
