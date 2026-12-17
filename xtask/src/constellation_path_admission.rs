//! Zero-dependency descriptor-bound path and repository admission protocol
//! (bead `frankensim-sj31i.50.3`).
//!
//! Canonicalized strings and lexical containment do not survive symlink,
//! hardlink, mount, repository, or pathname replacement races. This module
//! admits workspace, repository, sibling, source, destination, publication,
//! and archive-root locations as live descriptor-bound capabilities backed by
//! open OS file handles, verified ancestor descriptor chains, explicit
//! ownership/mode/hardlink/mount policies, repository boundary identity,
//! before/after stability rechecks, ABA swap detection, and bounded structured
//! admission logs.
//!
//! This module is path-included by both `xtask` and the standalone bootstrap
//! (`tools/bootstrap`), so it deliberately uses only `std`, remains compatible
//! with Rust 2021 and 2024, and forbids `unsafe` code.

use std::collections::BTreeSet;
use std::fmt;
use std::fs::{File, Metadata, OpenOptions};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Canonical schema identifier for path admission receipts and logs.
pub const PATH_ADMISSION_SCHEMA: &str = "frankensim-constellation-path-admission-v1";
/// Domain separating path capability identities from every other surface.
pub const PATH_CAPABILITY_DOMAIN: &str = "org.frankensim.xtask.constellation-path-capability.v1";
/// Domain separating relocation-invariant semantic source identities.
pub const SEMANTIC_SOURCE_DOMAIN: &str = "org.frankensim.xtask.constellation-semantic-source.v1";
/// Domain separating admission receipt hashes.
pub const PATH_RECEIPT_DOMAIN: &str = "org.frankensim.xtask.constellation-path-receipt.v1";
/// Hard cap on path component count checked before filesystem walks.
pub const MAX_PATH_COMPONENTS: usize = 128;
/// Hard cap on raw pathname byte length.
pub const MAX_PATH_BYTES: usize = 4_096;
/// Hard cap on repository `.git/HEAD` bytes inspected during admission.
pub const MAX_GIT_HEAD_BYTES: usize = 4_096;
/// Hard cap on bounded structured admission log entries.
pub const MAX_LOG_ENTRIES: usize = 256;
/// Hard cap on total bounded structured admission log bytes.
pub const MAX_LOG_BYTES: usize = 65_536;

/// Monotonic generation counter ensuring every admission instance gets a
/// distinct generation even if a pathname and file contents undergo ABA reuse.
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Closed set of constellation location roles admitted as capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LocationRole {
    /// Canonical FrankenSim workspace root.
    Workspace = 0,
    /// Pinned Git repository root (workspace or sibling checkout).
    Repository = 1,
    /// Sibling repository checkout next to the workspace.
    Sibling = 2,
    /// Read-only source or mirror input location.
    Source = 3,
    /// Materialization destination root.
    Destination = 4,
    /// Publication target file or directory.
    Publication = 5,
    /// Extracted non-Git archive root (refused unless explicitly admitted).
    ArchiveRoot = 6,
}

impl LocationRole {
    /// Stable lowercase wire tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Workspace => "workspace",
            Self::Repository => "repository",
            Self::Sibling => "sibling",
            Self::Source => "source",
            Self::Destination => "destination",
            Self::Publication => "publication",
            Self::ArchiveRoot => "archive-root",
        }
    }

    /// True if this role may write or publish mutations.
    #[must_use]
    pub const fn is_mutable_target(self) -> bool {
        matches!(self, Self::Destination | Self::Publication)
    }
}

/// Expected filesystem object kind for an admitted location.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExpectedKind {
    /// Ordinary regular file (no symlinks, FIFOs, sockets, or devices).
    RegularFile = 0,
    /// Ordinary directory (no symlinks).
    Directory = 1,
}

impl ExpectedKind {
    /// Stable wire tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RegularFile => "regular-file",
            Self::Directory => "directory",
        }
    }
}

/// Observed filesystem object kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ObservedKind {
    RegularFile = 0,
    Directory = 1,
    Symlink = 2,
    Special = 3,
}

impl ObservedKind {
    /// Stable wire tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RegularFile => "regular-file",
            Self::Directory => "directory",
            Self::Symlink => "symlink",
            Self::Special => "special",
        }
    }
}

/// Explicit per-platform descriptor identity and open-flag guarantees.
///
/// Authority is refused whenever the target platform does not supply
/// descriptor-bound object identity (`Unsupported`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlatformDescriptorGuarantee {
    /// POSIX `fstat` (`dev`, `ino`, `uid`, `gid`, `mode`, `nlink`, `size`,
    /// `mtime`, `ctime`) paired with `lstat` and kernel `O_NOFOLLOW` +
    /// `O_NONBLOCK` open flags.
    UnixDescriptorNoFollow {
        /// Whether kernel `O_NOFOLLOW` was verified active for this OS/arch.
        kernel_nofollow: bool,
        /// Whether kernel `O_NONBLOCK` was verified active for this OS/arch.
        kernel_nonblock: bool,
        /// Whether kernel `O_DIRECTORY` is active for directory opens.
        kernel_directory: bool,
    },
    /// Windows handle-bound volume serial + file index + link count + reparse
    /// point suppression (`FILE_FLAG_OPEN_REPARSE_POINT`).
    WindowsByHandleReparseGuard,
    /// Platform lacks required descriptor-bound object identity semantics.
    /// Admission MUST fail closed when this guarantee is active.
    Unsupported,
}

impl PlatformDescriptorGuarantee {
    /// Query the active compile-time platform guarantee.
    #[must_use]
    pub const fn current() -> Self {
        #[cfg(all(
            unix,
            any(
                target_os = "macos",
                target_os = "ios",
                target_os = "freebsd",
                target_os = "netbsd",
                target_os = "openbsd",
                target_os = "dragonfly",
                all(
                    target_os = "linux",
                    any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
                )
            )
        ))]
        {
            Self::UnixDescriptorNoFollow {
                kernel_nofollow: true,
                kernel_nonblock: true,
                kernel_directory: true,
            }
        }
        #[cfg(all(
            unix,
            not(any(
                target_os = "macos",
                target_os = "ios",
                target_os = "freebsd",
                target_os = "netbsd",
                target_os = "openbsd",
                target_os = "dragonfly",
                all(
                    target_os = "linux",
                    any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
                )
            ))
        ))]
        {
            Self::UnixDescriptorNoFollow {
                kernel_nofollow: false,
                kernel_nonblock: false,
                kernel_directory: false,
            }
        }
        #[cfg(windows)]
        {
            Self::WindowsByHandleReparseGuard
        }
        #[cfg(not(any(unix, windows)))]
        {
            Self::Unsupported
        }
    }

    /// True if this platform provides the descriptor semantics required for
    /// live authority.
    #[must_use]
    pub const fn supports_authority(self) -> bool {
        match self {
            Self::UnixDescriptorNoFollow {
                kernel_nofollow, ..
            } => kernel_nofollow,
            Self::WindowsByHandleReparseGuard => true,
            Self::Unsupported => false,
        }
    }

    /// Stable wire tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnixDescriptorNoFollow {
                kernel_nofollow: true,
                ..
            } => "unix-fstat-lstat-nofollow",
            Self::UnixDescriptorNoFollow {
                kernel_nofollow: false,
                ..
            } => "unix-fstat-lstat-no-kernel-nofollow",
            Self::WindowsByHandleReparseGuard => "windows-handle-reparse-guard",
            Self::Unsupported => "unsupported",
        }
    }
}

/// Exact OS object identity captured from an open file descriptor (`fstat`) or
/// directory entry (`lstat`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescriptorIdentity {
    /// Filesystem device identifier (`st_dev` / volume serial).
    pub device: u64,
    /// Filesystem object identifier (`st_ino` / file index).
    pub inode: u64,
    /// Observed filesystem object kind.
    pub kind: ObservedKind,
    /// Owner user ID (`st_uid`, 0 on non-Unix).
    pub owner_uid: u32,
    /// Owner group ID (`st_gid`, 0 on non-Unix).
    pub group_gid: u32,
    /// Full POSIX mode bits (`st_mode`, or Windows attributes).
    pub mode: u32,
    /// Hard-link count (`st_nlink` / `number_of_links`).
    pub nlink: u64,
    /// Byte size (`st_size` / `file_size`).
    pub size: u64,
    /// Modification time seconds.
    pub mtime_sec: i64,
    /// Modification time sub-second nanoseconds.
    pub mtime_nsec: i64,
    /// Metadata-change time seconds (`st_ctime` / Windows creation time).
    pub ctime_sec: i64,
    /// Metadata-change time sub-second nanoseconds.
    pub ctime_nsec: i64,
}

impl DescriptorIdentity {
    /// Extract descriptor identity from OS `Metadata`.
    ///
    /// # Errors
    /// Refuses if the platform cannot expose descriptor-bound identity.
    pub fn from_metadata(meta: &Metadata) -> Result<Self, PathAdmissionError> {
        let ft = meta.file_type();
        let kind = if ft.is_symlink() {
            ObservedKind::Symlink
        } else if ft.is_dir() {
            ObservedKind::Directory
        } else if ft.is_file() {
            ObservedKind::RegularFile
        } else {
            ObservedKind::Special
        };

        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            Ok(Self {
                device: meta.dev(),
                inode: meta.ino(),
                kind,
                owner_uid: meta.uid(),
                group_gid: meta.gid(),
                mode: meta.mode(),
                nlink: meta.nlink(),
                size: meta.size(),
                mtime_sec: meta.mtime(),
                mtime_nsec: meta.mtime_nsec(),
                ctime_sec: meta.ctime(),
                ctime_nsec: meta.ctime_nsec(),
            })
        }

        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt as _;
            let device = u64::from(meta.volume_serial_number().ok_or_else(|| {
                PathAdmissionError::new(
                    PathAdmissionRule::UnsupportedPlatformSemantics,
                    "Windows filesystem did not expose volume_serial_number",
                )
            })?);
            let inode = meta.file_index().ok_or_else(|| {
                PathAdmissionError::new(
                    PathAdmissionRule::UnsupportedPlatformSemantics,
                    "Windows filesystem did not expose file_index",
                )
            })?;
            let nlink = u64::from(meta.number_of_links().ok_or_else(|| {
                PathAdmissionError::new(
                    PathAdmissionRule::UnsupportedPlatformSemantics,
                    "Windows filesystem did not expose number_of_links",
                )
            })?);
            Ok(Self {
                device,
                inode,
                kind,
                owner_uid: 0,
                group_gid: 0,
                mode: meta.file_attributes(),
                nlink,
                size: meta.file_size(),
                mtime_sec: meta.last_write_time() as i64,
                mtime_nsec: 0,
                ctime_sec: meta.creation_time() as i64,
                ctime_nsec: 0,
            })
        }

        #[cfg(not(any(unix, windows)))]
        {
            let _ = kind;
            Err(PathAdmissionError::new(
                PathAdmissionRule::UnsupportedPlatformSemantics,
                "platform does not expose descriptor-bound file identity",
            ))
        }
    }

    /// True if `(device, inode)` identifies the exact same OS filesystem object.
    #[must_use]
    pub const fn same_object(&self, other: &Self) -> bool {
        self.device == other.device && self.inode == other.inode
    }

    /// Check identity stability for before/after verification.
    ///
    /// For regular files, every identity field including `nlink`, `size`,
    /// `mtime`, and `ctime` must match. For directories, `device`, `inode`,
    /// `kind`, `owner_uid`, `group_gid`, and `mode` must always match; when
    /// `strict_dir_timestamps` is true, `mtime` and `ctime` must also match.
    #[must_use]
    pub const fn matches_stability(&self, other: &Self, strict_dir_timestamps: bool) -> bool {
        let base_eq = self.device == other.device
            && self.inode == other.inode
            && (self.kind as u8) == (other.kind as u8)
            && self.owner_uid == other.owner_uid
            && self.group_gid == other.group_gid
            && self.mode == other.mode;
        if !base_eq {
            return false;
        }
        match self.kind {
            ObservedKind::RegularFile => {
                self.nlink == other.nlink
                    && self.size == other.size
                    && self.mtime_sec == other.mtime_sec
                    && self.mtime_nsec == other.mtime_nsec
                    && self.ctime_sec == other.ctime_sec
                    && self.ctime_nsec == other.ctime_nsec
            }
            ObservedKind::Directory => {
                if strict_dir_timestamps {
                    self.mtime_sec == other.mtime_sec
                        && self.mtime_nsec == other.mtime_nsec
                        && self.ctime_sec == other.ctime_sec
                        && self.ctime_nsec == other.ctime_nsec
                } else {
                    true
                }
            }
            ObservedKind::Symlink | ObservedKind::Special => false,
        }
    }

    /// Write canonical bytes of this identity into a SHA-256 hasher buffer.
    fn append_canonical_bytes(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.device.to_le_bytes());
        out.extend_from_slice(&self.inode.to_le_bytes());
        out.push(self.kind as u8);
        out.extend_from_slice(&self.owner_uid.to_le_bytes());
        out.extend_from_slice(&self.group_gid.to_le_bytes());
        out.extend_from_slice(&self.mode.to_le_bytes());
        out.extend_from_slice(&self.nlink.to_le_bytes());
        out.extend_from_slice(&self.size.to_le_bytes());
        out.extend_from_slice(&self.mtime_sec.to_le_bytes());
        out.extend_from_slice(&self.mtime_nsec.to_le_bytes());
        out.extend_from_slice(&self.ctime_sec.to_le_bytes());
        out.extend_from_slice(&self.ctime_nsec.to_le_bytes());
    }
}

/// Ownership and permission mode policy enforced during admission and stability rechecks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnershipPolicy {
    /// If non-empty, every verified node's `owner_uid` MUST appear in this set.
    pub allowed_uids: Vec<u32>,
    /// Refuse world-writable (`0o002`) files and directories (unless sticky tmpdir exempted).
    pub forbid_world_writable: bool,
    /// Refuse group-writable (`0o020`) files and directories.
    pub forbid_group_writable: bool,
    /// Refuse setuid (`0o4000`) or setgid (`0o2000`) bits.
    pub forbid_setuid_setgid: bool,
    /// Refuse regular files with `nlink > 1` (hardlink alias defense).
    pub forbid_multiple_hardlinks: bool,
}

impl Default for OwnershipPolicy {
    fn default() -> Self {
        Self {
            allowed_uids: Vec::new(),
            forbid_world_writable: true,
            forbid_group_writable: false,
            forbid_setuid_setgid: true,
            forbid_multiple_hardlinks: true,
        }
    }
}

/// Granular check-enable bitmask used strictly for mutation-testing verification
/// of individual guards. Production admission ALWAYS runs [`CheckMask::ALL`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckMask {
    pub check_lexical_hygiene: bool,
    pub check_platform_guarantee: bool,
    pub check_symlink_ancestors: bool,
    pub check_mount_boundary: bool,
    pub check_ownership: bool,
    pub check_mode: bool,
    pub check_hardlinks: bool,
    pub check_containment: bool,
    pub check_repository_boundary: bool,
    pub check_before_after_stability: bool,
    pub check_overlap: bool,
}

impl CheckMask {
    /// All checks active (required for every production admission).
    pub const ALL: Self = Self {
        check_lexical_hygiene: true,
        check_platform_guarantee: true,
        check_symlink_ancestors: true,
        check_mount_boundary: true,
        check_ownership: true,
        check_mode: true,
        check_hardlinks: true,
        check_containment: true,
        check_repository_boundary: true,
        check_before_after_stability: true,
        check_overlap: true,
    };
}

/// Complete admission policy governing path, containment, mount, ownership,
/// archive-root, submodule, and platform rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathAdmissionPolicy {
    /// Ownership, permission mode, and hardlink rules.
    pub ownership: OwnershipPolicy,
    /// Refuse crossing filesystem mount boundaries (`st_dev` change) inside a
    /// containment tree or repository boundary.
    pub forbid_mount_crossing: bool,
    /// Optional explicit filesystem device (`st_dev`) required for the target
    /// and walked subtree (enables deterministic mount-replacement refusal).
    pub expected_device: Option<u64>,
    /// Allow resolving a relative path ONLY when an admitted anchor root is given.
    pub allow_relative_under_root: bool,
    /// Explicitly admit a non-Git extracted archive root (default `false`: refused).
    pub allow_archive_root: bool,
    /// Explicitly admit `.git` file pointers (submodules / linked worktrees; default `false`).
    pub allow_git_file_boundary: bool,
    /// Explicitly admit nested `.git` directories inside an admitted repository (default `false`).
    pub allow_nested_repositories: bool,
    /// Require directory `mtime`/`ctime` equality during stability checks.
    pub strict_dir_timestamps: bool,
    /// Optional platform guarantee override for testing unsupported-platform refusal.
    pub platform_override: Option<PlatformDescriptorGuarantee>,
}

impl Default for PathAdmissionPolicy {
    fn default() -> Self {
        Self {
            ownership: OwnershipPolicy::default(),
            forbid_mount_crossing: true,
            expected_device: None,
            allow_relative_under_root: false,
            allow_archive_root: false,
            allow_git_file_boundary: false,
            allow_nested_repositories: false,
            strict_dir_timestamps: false,
            platform_override: None,
        }
    }
}

/// Structured, fail-closed refusal rules for path and repository admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PathAdmissionRule {
    EmptyPath = 0,
    PathTooLong = 1,
    PathTooDeep = 2,
    ControlCharacterInPath = 3,
    BidiControlInPath = 4,
    RelativePathForbidden = 5,
    ParentTraversalForbidden = 6,
    UnsupportedPlatformSemantics = 7,
    SymlinkNotAdmitted = 8,
    SpecialFileForbidden = 9,
    KindMismatch = 10,
    HostileOwnership = 11,
    HostileMode = 12,
    HardlinkAliasForbidden = 13,
    MountBoundaryCrossed = 14,
    ContainmentBroken = 15,
    CheckUseSwapDetected = 16,
    AbaReplacementDetected = 17,
    RepositoryMissingGit = 18,
    ArchiveRootUnadmitted = 19,
    RepositoryGitBoundarySymlink = 20,
    SubmoduleOrLinkedWorktreeBoundary = 21,
    NestedRepositoryBoundary = 22,
    RepositoryReplacementDetected = 23,
    DestinationOverlap = 24,
    DescriptorAliasOverlap = 25,
    CancelledBeforeAuthority = 26,
    IoFailure = 27,
}

impl PathAdmissionRule {
    /// Stable kebab-case rule code for structured logs and receipts.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::EmptyPath => "path-empty",
            Self::PathTooLong => "path-too-long",
            Self::PathTooDeep => "path-too-deep",
            Self::ControlCharacterInPath => "path-control-character",
            Self::BidiControlInPath => "path-bidi-control",
            Self::RelativePathForbidden => "path-relative-forbidden",
            Self::ParentTraversalForbidden => "path-parent-traversal-forbidden",
            Self::UnsupportedPlatformSemantics => "platform-descriptor-semantics-unavailable",
            Self::SymlinkNotAdmitted => "path-symlink-not-admitted",
            Self::SpecialFileForbidden => "path-special-file-forbidden",
            Self::KindMismatch => "path-kind-mismatch",
            Self::HostileOwnership => "path-hostile-ownership",
            Self::HostileMode => "path-hostile-mode",
            Self::HardlinkAliasForbidden => "path-hardlink-alias-forbidden",
            Self::MountBoundaryCrossed => "path-mount-boundary-crossed",
            Self::ContainmentBroken => "path-containment-broken",
            Self::CheckUseSwapDetected => "path-check-use-swap-detected",
            Self::AbaReplacementDetected => "path-aba-replacement-detected",
            Self::RepositoryMissingGit => "repo-missing-git-boundary",
            Self::ArchiveRootUnadmitted => "repo-archive-root-unadmitted",
            Self::RepositoryGitBoundarySymlink => "repo-git-boundary-symlink",
            Self::SubmoduleOrLinkedWorktreeBoundary => "repo-submodule-or-worktree-boundary",
            Self::NestedRepositoryBoundary => "repo-nested-repository-boundary",
            Self::RepositoryReplacementDetected => "repo-replacement-detected",
            Self::DestinationOverlap => "slot-destination-overlap",
            Self::DescriptorAliasOverlap => "slot-descriptor-alias-overlap",
            Self::CancelledBeforeAuthority => "admission-cancelled-before-authority",
            Self::IoFailure => "path-io-failure",
        }
    }
}

/// Deterministic structured admission refusal error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathAdmissionError {
    pub rule: PathAdmissionRule,
    pub detail: String,
    pub observed_device: Option<u64>,
    pub observed_inode: Option<u64>,
}

impl PathAdmissionError {
    #[must_use]
    pub fn new(rule: PathAdmissionRule, detail: impl Into<String>) -> Self {
        Self {
            rule,
            detail: detail.into(),
            observed_device: None,
            observed_inode: None,
        }
    }

    #[must_use]
    pub fn with_identity(
        rule: PathAdmissionRule,
        identity: DescriptorIdentity,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            rule,
            detail: detail.into(),
            observed_device: Some(identity.device),
            observed_inode: Some(identity.inode),
        }
    }
}

impl fmt::Display for PathAdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.rule.code(), self.detail)?;
        if let (Some(dev), Some(ino)) = (self.observed_device, self.observed_inode) {
            write!(f, " [dev={dev}, ino={ino}]")?;
        }
        Ok(())
    }
}

impl std::error::Error for PathAdmissionError {}

/// Check/use boundaries where G4 tests may inject filesystem swaps or cancellation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckUseBoundary {
    BeforePreflight,
    AfterAncestorWalkBeforeOpen,
    AfterOpenBeforeIdentityVerify,
    AfterIdentityBeforeRepositoryCheck,
    BeforeMutation,
    AfterMutationStabilityRecheck,
}

impl CheckUseBoundary {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BeforePreflight => "before-preflight",
            Self::AfterAncestorWalkBeforeOpen => "after-ancestor-walk-before-open",
            Self::AfterOpenBeforeIdentityVerify => "after-open-before-identity-verify",
            Self::AfterIdentityBeforeRepositoryCheck => "after-identity-before-repo-check",
            Self::BeforeMutation => "before-mutation",
            Self::AfterMutationStabilityRecheck => "after-mutation-stability-recheck",
        }
    }
}

/// Admission lifecycle state recorded in bounded logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionLogState {
    Preflight,
    Admitted,
    StabilityVerified,
    Refused,
    Cancelled,
}

impl AdmissionLogState {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Preflight => "preflight",
            Self::Admitted => "admitted",
            Self::StabilityVerified => "stability-verified",
            Self::Refused => "refused",
            Self::Cancelled => "cancelled",
        }
    }
}

/// One structured bounded-log record retaining descriptor identities and states
/// (not merely path strings).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionLogEntry {
    pub sequence: u64,
    pub boundary: CheckUseBoundary,
    pub role: LocationRole,
    pub state: AdmissionLogState,
    pub device: Option<u64>,
    pub inode: Option<u64>,
    pub owner_uid: Option<u32>,
    pub mode: Option<u32>,
    pub nlink: Option<u64>,
    pub generation: u64,
    pub capability_prefix: [u8; 8],
    pub rule: Option<PathAdmissionRule>,
}

impl AdmissionLogEntry {
    fn approx_wire_bytes(&self) -> usize {
        160
    }
}

/// Bounded structured admission log enforcing entry and byte limits without
/// unbounded allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundedAdmissionLog {
    entries: Vec<AdmissionLogEntry>,
    next_sequence: u64,
    estimated_bytes: usize,
    dropped_entries: u64,
    max_entries: usize,
    max_bytes: usize,
}

impl Default for BoundedAdmissionLog {
    fn default() -> Self {
        Self::with_caps(MAX_LOG_ENTRIES, MAX_LOG_BYTES)
    }
}

impl BoundedAdmissionLog {
    /// Construct a bounded log with explicit entry and byte caps (clamped to
    /// the hard module limits).
    #[must_use]
    pub fn with_caps(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            next_sequence: 1,
            estimated_bytes: 0,
            dropped_entries: 0,
            max_entries: max_entries.min(MAX_LOG_ENTRIES),
            max_bytes: max_bytes.min(MAX_LOG_BYTES),
        }
    }

    /// Record a descriptor-identity event if within the entry and byte caps.
    pub fn record(
        &mut self,
        boundary: CheckUseBoundary,
        role: LocationRole,
        state: AdmissionLogState,
        identity: Option<DescriptorIdentity>,
        generation: u64,
        capability_id: [u8; 32],
        rule: Option<PathAdmissionRule>,
    ) {
        let mut prefix = [0u8; 8];
        prefix.copy_from_slice(&capability_id[..8]);
        let entry = AdmissionLogEntry {
            sequence: self.next_sequence,
            boundary,
            role,
            state,
            device: identity.map(|i| i.device),
            inode: identity.map(|i| i.inode),
            owner_uid: identity.map(|i| i.owner_uid),
            mode: identity.map(|i| i.mode),
            nlink: identity.map(|i| i.nlink),
            generation,
            capability_prefix: prefix,
            rule,
        };
        self.next_sequence = self.next_sequence.saturating_add(1);
        let cost = entry.approx_wire_bytes();
        if self.entries.len() >= self.max_entries
            || self.estimated_bytes.saturating_add(cost) > self.max_bytes
        {
            self.dropped_entries = self.dropped_entries.saturating_add(1);
            return;
        }
        self.estimated_bytes = self.estimated_bytes.saturating_add(cost);
        self.entries.push(entry);
    }

    /// Retained log entries.
    #[must_use]
    pub fn entries(&self) -> &[AdmissionLogEntry] {
        &self.entries
    }

    /// Number of entries dropped after hitting the entry or byte cap.
    #[must_use]
    pub const fn dropped_entries(&self) -> u64 {
        self.dropped_entries
    }

    /// Estimated wire byte consumption.
    #[must_use]
    pub const fn estimated_bytes(&self) -> usize {
        self.estimated_bytes
    }
}

/// Verified descriptor-bound Git repository boundary identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepositoryBoundaryIdentity {
    /// Descriptor identity of the `.git` directory.
    pub git_dir_identity: DescriptorIdentity,
    /// Descriptor identity of `.git/HEAD`.
    pub head_file_identity: DescriptorIdentity,
    /// Descriptor identity of `.git/objects` directory.
    pub objects_dir_identity: DescriptorIdentity,
    /// SHA-256 digest of the trimmed `.git/HEAD` bytes (content-bound).
    pub head_content_sha256: [u8; 32],
    /// Whether this repository was admitted as a non-Git archive root.
    pub is_archive_root: bool,
}

impl RepositoryBoundaryIdentity {
    fn append_canonical_bytes(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.is_archive_root));
        self.git_dir_identity.append_canonical_bytes(out);
        self.head_file_identity.append_canonical_bytes(out);
        self.objects_dir_identity.append_canonical_bytes(out);
        out.extend_from_slice(&self.head_content_sha256);
    }
}

/// Inert receipt binding descriptor identity, generation, platform guarantee,
/// and relocation-invariant semantic source identity into downstream receipts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathAdmissionReceipt {
    pub schema: &'static str,
    pub role: LocationRole,
    pub expected_kind: ExpectedKind,
    pub platform_guarantee: PlatformDescriptorGuarantee,
    pub descriptor_identity: DescriptorIdentity,
    pub repository_identity: Option<RepositoryBoundaryIdentity>,
    pub generation: u64,
    pub stability_rechecks: u64,
    /// Unique capability identity binding descriptor + repo + generation.
    /// Safe to pass to `constellation_admission::AuthorityId::try_from_bytes`.
    pub capability_id: [u8; 32],
    /// Relocation-invariant semantic source identity (independent of host mount
    /// prefix or equivalent path spelling; never conflated with `capability_id`).
    pub semantic_source_id: [u8; 32],
    /// Domain-separated SHA-256 over all receipt fields.
    pub receipt_hash: [u8; 32],
}

/// Live descriptor-bound capability holding an open OS file handle pinning the
/// underlying filesystem object against silent unlink/rename races.
#[derive(Debug)]
pub struct AdmittedPathCapability {
    role: LocationRole,
    expected_kind: ExpectedKind,
    admitted_path: PathBuf,
    /// Open OS descriptor pinning the target object.
    descriptor: File,
    /// Optional open OS descriptor pinning `.git` for repositories.
    git_dir_descriptor: Option<File>,
    /// Verified identity captured at admission time.
    identity: DescriptorIdentity,
    /// Descriptor identities of every walked ancestor from anchor down to target
    /// (excluding target itself), stored along with each ancestor's path.
    ancestor_chain: Vec<(PathBuf, DescriptorIdentity)>,
    /// Optional verified repository boundary identity.
    repository_identity: Option<RepositoryBoundaryIdentity>,
    /// Platform guarantee active at admission time.
    platform_guarantee: PlatformDescriptorGuarantee,
    /// Monotonic admission generation (ABA-safe).
    generation: u64,
    /// Number of successful stability rechecks performed.
    stability_rechecks: u64,
    /// Unique capability ID (changes on relocation or ABA replacement).
    capability_id: [u8; 32],
    /// Relocation-invariant semantic source identity (preserved across relocations
    /// and equivalent clean paths, without conflating capability identities).
    semantic_source_id: [u8; 32],
    /// Logical label used for semantic identity (e.g. sibling/repo logical name).
    logical_name: String,
    /// Policy active when admitted (retained for stability rechecks).
    policy: PathAdmissionPolicy,
}

impl AdmittedPathCapability {
    /// Role bound to this capability.
    #[must_use]
    pub const fn role(&self) -> LocationRole {
        self.role
    }

    /// Expected filesystem object kind.
    #[must_use]
    pub const fn expected_kind(&self) -> ExpectedKind {
        self.expected_kind
    }

    /// Admitted pathname (informational; authority is bound to the open descriptor).
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.admitted_path
    }

    /// Live open descriptor pinning the admitted object.
    #[must_use]
    pub fn descriptor(&self) -> &File {
        &self.descriptor
    }

    /// Descriptor identity captured at admission time.
    #[must_use]
    pub const fn identity(&self) -> DescriptorIdentity {
        self.identity
    }

    /// Verified ancestor chain `(path, identity)` from anchor down to parent.
    #[must_use]
    pub fn ancestor_chain(&self) -> &[(PathBuf, DescriptorIdentity)] {
        &self.ancestor_chain
    }

    /// Optional repository boundary identity.
    #[must_use]
    pub fn repository_identity(&self) -> Option<&RepositoryBoundaryIdentity> {
        self.repository_identity.as_ref()
    }

    /// Platform guarantee under which this capability was admitted.
    #[must_use]
    pub const fn platform_guarantee(&self) -> PlatformDescriptorGuarantee {
        self.platform_guarantee
    }

    /// Monotonic ABA-safe generation.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Unique capability identifier (32 nonzero bytes).
    #[must_use]
    pub const fn capability_id(&self) -> [u8; 32] {
        self.capability_id
    }

    /// Relocation-invariant semantic source identifier (32 nonzero bytes).
    #[must_use]
    pub const fn semantic_source_id(&self) -> [u8; 32] {
        self.semantic_source_id
    }

    /// Logical label bound to this capability's semantic source identity.
    #[must_use]
    pub fn logical_name(&self) -> &str {
        &self.logical_name
    }

    /// Emit an inert downstream receipt capturing descriptor identity,
    /// generation, platform guarantee, and semantic source identity.
    #[must_use]
    pub fn to_receipt(&self) -> PathAdmissionReceipt {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(PATH_RECEIPT_DOMAIN.as_bytes());
        buf.push(0);
        buf.extend_from_slice(PATH_ADMISSION_SCHEMA.as_bytes());
        buf.push(self.role as u8);
        buf.push(self.expected_kind as u8);
        buf.extend_from_slice(self.platform_guarantee.as_str().as_bytes());
        self.identity.append_canonical_bytes(&mut buf);
        if let Some(repo) = &self.repository_identity {
            buf.push(1);
            repo.append_canonical_bytes(&mut buf);
        } else {
            buf.push(0);
        }
        buf.extend_from_slice(&self.generation.to_le_bytes());
        buf.extend_from_slice(&self.stability_rechecks.to_le_bytes());
        buf.extend_from_slice(&self.capability_id);
        buf.extend_from_slice(&self.semantic_source_id);
        let receipt_hash = sha256(&buf);
        PathAdmissionReceipt {
            schema: PATH_ADMISSION_SCHEMA,
            role: self.role,
            expected_kind: self.expected_kind,
            platform_guarantee: self.platform_guarantee,
            descriptor_identity: self.identity,
            repository_identity: self.repository_identity.clone(),
            generation: self.generation,
            stability_rechecks: self.stability_rechecks,
            capability_id: self.capability_id,
            semantic_source_id: self.semantic_source_id,
            receipt_hash,
        }
    }

    /// Verify before/after stability of this capability, its ancestor chain,
    /// its ownership/mode invariants, and (if repository-bound) its `.git`
    /// boundary. Detects symlink/hardlink swaps, pathname replacement,
    /// repository replacement, and path ABA even when content or path spelling
    /// matches an earlier value.
    ///
    /// # Errors
    /// Returns [`PathAdmissionError`] on any swap, ownership/mode drift,
    /// repository replacement, or cancellation.
    pub fn verify_stability(
        &mut self,
        log: &mut BoundedAdmissionLog,
        cancel_check: &mut dyn FnMut() -> bool,
    ) -> Result<(), PathAdmissionError> {
        self.verify_stability_with_mask(CheckMask::ALL, log, cancel_check)
    }

    /// Internal/mutation-testable stability check with explicit [`CheckMask`].
    pub fn verify_stability_with_mask(
        &mut self,
        mask: CheckMask,
        log: &mut BoundedAdmissionLog,
        cancel_check: &mut dyn FnMut() -> bool,
    ) -> Result<(), PathAdmissionError> {
        if cancel_check() {
            log.record(
                CheckUseBoundary::AfterMutationStabilityRecheck,
                self.role,
                AdmissionLogState::Cancelled,
                Some(self.identity),
                self.generation,
                self.capability_id,
                Some(PathAdmissionRule::CancelledBeforeAuthority),
            );
            return Err(PathAdmissionError::new(
                PathAdmissionRule::CancelledBeforeAuthority,
                "cancelled before stability recheck",
            ));
        }

        if !mask.check_before_after_stability {
            return Ok(());
        }

        // 1. Re-check the pinned open descriptor (`fstat`).
        let pinned_meta = self.descriptor.metadata().map_err(|e| {
            PathAdmissionError::new(
                PathAdmissionRule::IoFailure,
                format!("fstat on pinned descriptor failed: {e}"),
            )
        })?;
        let pinned_now = DescriptorIdentity::from_metadata(&pinned_meta)?;

        // 2. Re-check the visible pathname (`lstat`, never following symlinks).
        let visible_meta = std::fs::symlink_metadata(&self.admitted_path).map_err(|e| {
            PathAdmissionError::with_identity(
                PathAdmissionRule::CheckUseSwapDetected,
                pinned_now,
                format!("visible pathname vanished or inaccessible: {e}"),
            )
        })?;
        let visible_now = DescriptorIdentity::from_metadata(&visible_meta)?;

        if visible_now.kind == ObservedKind::Symlink {
            log.record(
                CheckUseBoundary::AfterMutationStabilityRecheck,
                self.role,
                AdmissionLogState::Refused,
                Some(visible_now),
                self.generation,
                self.capability_id,
                Some(PathAdmissionRule::SymlinkNotAdmitted),
            );
            return Err(PathAdmissionError::with_identity(
                PathAdmissionRule::SymlinkNotAdmitted,
                visible_now,
                "visible pathname was swapped to a symlink after admission",
            ));
        }

        // Detect ABA or replacement: pathname points to a different (dev, ino)
        // or the pinned object's metadata/nlink/mode/timestamps drifted.
        if !visible_now.same_object(&self.identity) || !pinned_now.same_object(&self.identity) {
            let rule = if self.repository_identity.is_some() {
                PathAdmissionRule::RepositoryReplacementDetected
            } else {
                PathAdmissionRule::AbaReplacementDetected
            };
            log.record(
                CheckUseBoundary::AfterMutationStabilityRecheck,
                self.role,
                AdmissionLogState::Refused,
                Some(visible_now),
                self.generation,
                self.capability_id,
                Some(rule),
            );
            return Err(PathAdmissionError::with_identity(
                rule,
                visible_now,
                format!(
                    "descriptor identity changed: admitted=({}, {}), pinned=({}, {}), visible=({}, {})",
                    self.identity.device,
                    self.identity.inode,
                    pinned_now.device,
                    pinned_now.inode,
                    visible_now.device,
                    visible_now.inode
                ),
            ));
        }

        if !self
            .identity
            .matches_stability(&pinned_now, self.policy.strict_dir_timestamps)
            || !self
                .identity
                .matches_stability(&visible_now, self.policy.strict_dir_timestamps)
        {
            log.record(
                CheckUseBoundary::AfterMutationStabilityRecheck,
                self.role,
                AdmissionLogState::Refused,
                Some(visible_now),
                self.generation,
                self.capability_id,
                Some(PathAdmissionRule::CheckUseSwapDetected),
            );
            return Err(PathAdmissionError::with_identity(
                PathAdmissionRule::CheckUseSwapDetected,
                visible_now,
                "descriptor metadata, hardlink count, mode, ownership, or timestamp changed since admission",
            ));
        }

        // 3. Re-verify ownership/mode/hardlink policy on current metadata.
        enforce_ownership_mode_hardlink(&visible_now, &self.policy.ownership, mask)?;

        // 4. Re-verify every ancestor in the descriptor chain.
        if mask.check_symlink_ancestors || mask.check_containment {
            for (anc_path, anc_expected) in &self.ancestor_chain {
                let anc_meta = std::fs::symlink_metadata(anc_path).map_err(|e| {
                    PathAdmissionError::new(
                        PathAdmissionRule::ContainmentBroken,
                        format!("ancestor vanished during stability recheck: {e}"),
                    )
                })?;
                let anc_now = DescriptorIdentity::from_metadata(&anc_meta)?;
                if anc_now.kind == ObservedKind::Symlink {
                    return Err(PathAdmissionError::with_identity(
                        PathAdmissionRule::SymlinkNotAdmitted,
                        anc_now,
                        "ancestor directory replaced by symlink",
                    ));
                }
                if !anc_now.same_object(anc_expected) {
                    return Err(PathAdmissionError::with_identity(
                        PathAdmissionRule::AbaReplacementDetected,
                        anc_now,
                        "ancestor directory inode/device changed (directory swap / ABA)",
                    ));
                }
            }
        }

        // 5. Re-verify repository `.git` boundary if repository-bound.
        if mask.check_repository_boundary {
            if let Some(expected_repo) = &self.repository_identity {
                if !expected_repo.is_archive_root {
                    let live_git_meta = self
                        .git_dir_descriptor
                        .as_ref()
                        .ok_or_else(|| {
                            PathAdmissionError::new(
                                PathAdmissionRule::RepositoryReplacementDetected,
                                "missing pinned .git descriptor",
                            )
                        })?
                        .metadata()
                        .map_err(|e| {
                            PathAdmissionError::new(
                                PathAdmissionRule::IoFailure,
                                format!("pinned .git fstat failed: {e}"),
                            )
                        })?;
                    let live_git_id = DescriptorIdentity::from_metadata(&live_git_meta)?;
                    let (rechecked_repo, _fresh_handle) = inspect_repository_boundary(
                        &self.admitted_path,
                        &self.identity,
                        &self.policy,
                        mask,
                    )?;
                    if !live_git_id.same_object(&expected_repo.git_dir_identity)
                        || !rechecked_repo
                            .git_dir_identity
                            .same_object(&expected_repo.git_dir_identity)
                        || !rechecked_repo
                            .head_file_identity
                            .same_object(&expected_repo.head_file_identity)
                        || !rechecked_repo
                            .objects_dir_identity
                            .same_object(&expected_repo.objects_dir_identity)
                        || rechecked_repo.head_content_sha256 != expected_repo.head_content_sha256
                    {
                        log.record(
                            CheckUseBoundary::AfterMutationStabilityRecheck,
                            self.role,
                            AdmissionLogState::Refused,
                            Some(rechecked_repo.git_dir_identity),
                            self.generation,
                            self.capability_id,
                            Some(PathAdmissionRule::RepositoryReplacementDetected),
                        );
                        return Err(PathAdmissionError::with_identity(
                            PathAdmissionRule::RepositoryReplacementDetected,
                            rechecked_repo.git_dir_identity,
                            "repository .git directory, HEAD, or objects boundary changed since admission",
                        ));
                    }
                }
            }
        }

        self.stability_rechecks = self.stability_rechecks.saturating_add(1);
        log.record(
            CheckUseBoundary::AfterMutationStabilityRecheck,
            self.role,
            AdmissionLogState::StabilityVerified,
            Some(visible_now),
            self.generation,
            self.capability_id,
            None,
        );
        Ok(())
    }
}

/// Request parameters for admitting a path or repository capability.
#[derive(Debug, Clone)]
pub struct PathAdmissionRequest<'a> {
    pub role: LocationRole,
    pub expected_kind: ExpectedKind,
    pub path: &'a Path,
    /// Stable logical identifier (e.g. `"asupersync"`, `"workspace"`, `"lockfile"`)
    /// used in relocation-invariant `semantic_source_id`.
    pub logical_name: &'a str,
    /// Optional admitted parent root that MUST contain `path` via descriptor walk.
    pub containment_root: Option<&'a AdmittedPathCapability>,
    /// Policy governing ownership, mode, mount, relative, archive, and repo checks.
    pub policy: PathAdmissionPolicy,
}

/// Admit a path or repository as a descriptor-bound capability under full
/// production checks ([`CheckMask::ALL`]).
///
/// # Errors
/// Fails closed before any mutation on lexical violations, symlink/hardlink/mount
/// aliases, hostile ownership/modes, broken containment, unadmitted archive or
/// submodule/nested-repo boundaries, check/use swaps, unsupported platforms, or
/// cancellation.
pub fn admit_path(
    req: &PathAdmissionRequest<'_>,
    log: &mut BoundedAdmissionLog,
    cancel_check: &mut dyn FnMut() -> bool,
) -> Result<AdmittedPathCapability, PathAdmissionError> {
    admit_path_with_hooks(req, CheckMask::ALL, log, cancel_check, &mut |_| Ok(()))
}

/// Execute a guarded mutation under before/after stability rechecks and
/// G4 boundary hooks, refusing before calling `mutate` if stability or
/// cancellation fails.
///
/// # Errors
/// Returns [`PathAdmissionError`] if pre-mutation verification, cancellation,
/// hook fault injection, or post-mutation verification fails.
pub fn execute_under_stability_guard<T, F, H>(
    cap: &mut AdmittedPathCapability,
    log: &mut BoundedAdmissionLog,
    cancel_check: &mut dyn FnMut() -> bool,
    mut boundary_hook: H,
    mutate: F,
) -> Result<T, PathAdmissionError>
where
    F: FnOnce(&AdmittedPathCapability) -> Result<T, PathAdmissionError>,
    H: FnMut(CheckUseBoundary) -> Result<(), PathAdmissionError>,
{
    boundary_hook(CheckUseBoundary::BeforeMutation)?;
    cap.verify_stability(log, cancel_check)?;
    let out = mutate(cap)?;
    boundary_hook(CheckUseBoundary::AfterMutationStabilityRecheck)?;
    cap.verify_stability(log, cancel_check)?;
    Ok(out)
}

/// Core admission engine with explicit [`CheckMask`] and G4 boundary hook for
/// deterministic fault injection and mutation testing.
pub fn admit_path_with_hooks<H>(
    req: &PathAdmissionRequest<'_>,
    mask: CheckMask,
    log: &mut BoundedAdmissionLog,
    cancel_check: &mut dyn FnMut() -> bool,
    boundary_hook: &mut H,
) -> Result<AdmittedPathCapability, PathAdmissionError>
where
    H: FnMut(CheckUseBoundary) -> Result<(), PathAdmissionError>,
{
    let generation = NEXT_GENERATION.fetch_add(1, Ordering::Relaxed);
    let zero_id = [0u8; 32];

    // Boundary 0: preflight cancellation + hook.
    boundary_hook(CheckUseBoundary::BeforePreflight)?;
    if cancel_check() {
        log.record(
            CheckUseBoundary::BeforePreflight,
            req.role,
            AdmissionLogState::Cancelled,
            None,
            generation,
            zero_id,
            Some(PathAdmissionRule::CancelledBeforeAuthority),
        );
        return Err(PathAdmissionError::new(
            PathAdmissionRule::CancelledBeforeAuthority,
            "admission cancelled before preflight",
        ));
    }

    // 1. Platform descriptor semantics guarantee.
    let guarantee = req
        .policy
        .platform_override
        .unwrap_or_else(PlatformDescriptorGuarantee::current);
    if mask.check_platform_guarantee && !guarantee.supports_authority() {
        log.record(
            CheckUseBoundary::BeforePreflight,
            req.role,
            AdmissionLogState::Refused,
            None,
            generation,
            zero_id,
            Some(PathAdmissionRule::UnsupportedPlatformSemantics),
        );
        return Err(PathAdmissionError::new(
            PathAdmissionRule::UnsupportedPlatformSemantics,
            format!(
                "required descriptor-bound semantics unavailable on platform ({})",
                guarantee.as_str()
            ),
        ));
    }

    // 1b. Directory-only roles cannot be admitted as regular files.
    if matches!(
        req.role,
        LocationRole::Workspace
            | LocationRole::Repository
            | LocationRole::Sibling
            | LocationRole::ArchiveRoot
    ) && req.expected_kind != ExpectedKind::Directory
    {
        return Err(PathAdmissionError::new(
            PathAdmissionRule::KindMismatch,
            format!("role {} requires a directory", req.role.as_str()),
        ));
    }

    // 2. Lexical, Unicode, control-character, and relative-path hygiene.
    if mask.check_lexical_hygiene {
        validate_lexical_path(req.path, req.containment_root.is_some(), &req.policy)?;
    }

    // Resolve full path cleanly (handling explicit relative-under-root only when admitted).
    let (resolved_path, walk_start_path, root_expected_id) =
        resolve_walk_anchor(req.path, req.containment_root, &req.policy, mask)?;

    // 3. Walk every component from the anchor to parent, checking symlink,
    //    mount boundary, ownership/mode, and nested-repository boundaries.
    let mut ancestor_chain = Vec::new();
    let mut anchor_device: Option<u64> = req
        .policy
        .expected_device
        .or_else(|| root_expected_id.map(|id| id.device));

    if let Some(root_cap) = req.containment_root {
        // Re-verify the containment root's own live descriptor before trusting it!
        let root_pinned_meta = root_cap.descriptor.metadata().map_err(|e| {
            PathAdmissionError::new(
                PathAdmissionRule::ContainmentBroken,
                format!("containment root fstat failed: {e}"),
            )
        })?;
        let root_pinned = DescriptorIdentity::from_metadata(&root_pinned_meta)?;
        let root_visible_meta =
            std::fs::symlink_metadata(&root_cap.admitted_path).map_err(|e| {
                PathAdmissionError::new(
                    PathAdmissionRule::ContainmentBroken,
                    format!("containment root lstat failed: {e}"),
                )
            })?;
        let root_visible = DescriptorIdentity::from_metadata(&root_visible_meta)?;
        if mask.check_containment
            && (!root_pinned.same_object(&root_cap.identity)
                || !root_visible.same_object(&root_cap.identity)
                || root_visible.kind == ObservedKind::Symlink)
        {
            return Err(PathAdmissionError::with_identity(
                PathAdmissionRule::ContainmentBroken,
                root_visible,
                "admitted containment root changed identity before child admission",
            ));
        }
        ancestor_chain.extend(root_cap.ancestor_chain.iter().cloned());
        ancestor_chain.push((root_cap.admitted_path.clone(), root_visible));
        if anchor_device.is_none() {
            anchor_device = Some(root_visible.device);
        }
    }

    // Walk intermediate directories between walk_start_path and resolved_path (exclusive of target).
    let rel_tail = if let Some(anchor) = &walk_start_path {
        resolved_path
            .strip_prefix(anchor)
            .map_err(|_| {
                PathAdmissionError::new(
                    PathAdmissionRule::ContainmentBroken,
                    "target path is not lexically under admitted containment anchor",
                )
            })?
            .to_path_buf()
    } else {
        resolved_path.clone()
    };

    let walking_inside_anchor = walk_start_path.is_some();
    let mut cursor = walk_start_path.unwrap_or_default();
    let tail_components: Vec<Component<'_>> = rel_tail.components().collect();
    let intermediate_count = tail_components.len().saturating_sub(1);
    for (idx, comp) in tail_components.iter().enumerate() {
        match comp {
            Component::Prefix(p) => cursor.push(p.as_os_str()),
            Component::RootDir => cursor.push(Component::RootDir.as_os_str()),
            Component::CurDir => continue,
            Component::ParentDir => {
                if mask.check_lexical_hygiene || mask.check_containment {
                    return Err(PathAdmissionError::new(
                        PathAdmissionRule::ParentTraversalForbidden,
                        "parent directory traversal (`..`) is forbidden during descriptor walk",
                    ));
                }
                cursor.push("..");
            }
            Component::Normal(seg) => {
                cursor.push(seg);
                if idx < intermediate_count {
                    let meta = std::fs::symlink_metadata(&cursor).map_err(|e| {
                        PathAdmissionError::new(
                            PathAdmissionRule::IoFailure,
                            format!("failed lstat on ancestor component: {e}"),
                        )
                    })?;
                    let id = DescriptorIdentity::from_metadata(&meta)?;
                    if mask.check_symlink_ancestors && id.kind == ObservedKind::Symlink {
                        log.record(
                            CheckUseBoundary::AfterAncestorWalkBeforeOpen,
                            req.role,
                            AdmissionLogState::Refused,
                            Some(id),
                            generation,
                            zero_id,
                            Some(PathAdmissionRule::SymlinkNotAdmitted),
                        );
                        return Err(PathAdmissionError::with_identity(
                            PathAdmissionRule::SymlinkNotAdmitted,
                            id,
                            "intermediate path component is a symlink",
                        ));
                    }
                    if id.kind != ObservedKind::Directory
                        && !(id.kind == ObservedKind::Symlink && !mask.check_symlink_ancestors)
                    {
                        return Err(PathAdmissionError::with_identity(
                            PathAdmissionRule::KindMismatch,
                            id,
                            "intermediate path component is not a directory",
                        ));
                    }
                    if mask.check_mount_boundary && req.policy.forbid_mount_crossing {
                        if let Some(expected_dev) = anchor_device {
                            if id.device != expected_dev {
                                return Err(PathAdmissionError::with_identity(
                                    PathAdmissionRule::MountBoundaryCrossed,
                                    id,
                                    format!(
                                        "mount boundary crossed at intermediate directory (dev {} != anchor dev {})",
                                        id.device, expected_dev
                                    ),
                                ));
                            }
                        }
                    }
                    // When walking inside an admitted containment anchor, enforce
                    // ownership/mode and check for unexpected nested `.git` boundaries.
                    if walking_inside_anchor
                        && !(id.kind == ObservedKind::Symlink && !mask.check_symlink_ancestors)
                    {
                        enforce_ownership_mode_hardlink(&id, &req.policy.ownership, mask)?;
                        if mask.check_repository_boundary
                            && !req.policy.allow_nested_repositories
                            && matches!(
                                req.role,
                                LocationRole::Repository
                                    | LocationRole::Sibling
                                    | LocationRole::Source
                                    | LocationRole::Destination
                                    | LocationRole::Publication
                            )
                        {
                            check_no_unexpected_git_boundary(&cursor)?;
                        }
                    }
                    ancestor_chain.push((cursor.clone(), id));
                }
            }
        }
    }

    // Boundary 1: after ancestor walk, before opening target descriptor.
    boundary_hook(CheckUseBoundary::AfterAncestorWalkBeforeOpen)?;
    if cancel_check() {
        log.record(
            CheckUseBoundary::AfterAncestorWalkBeforeOpen,
            req.role,
            AdmissionLogState::Cancelled,
            None,
            generation,
            zero_id,
            Some(PathAdmissionRule::CancelledBeforeAuthority),
        );
        return Err(PathAdmissionError::new(
            PathAdmissionRule::CancelledBeforeAuthority,
            "admission cancelled before opening target descriptor",
        ));
    }

    // 4. Pre-open `lstat` check on target (prevents blocking on FIFO/special files
    //    and captures pre-open identity for check/use comparison).
    let pre_meta = std::fs::symlink_metadata(&resolved_path).map_err(|e| {
        PathAdmissionError::new(
            PathAdmissionRule::IoFailure,
            format!("target lstat failed: {e}"),
        )
    })?;
    let pre_id = DescriptorIdentity::from_metadata(&pre_meta)?;
    if mask.check_symlink_ancestors && pre_id.kind == ObservedKind::Symlink {
        log.record(
            CheckUseBoundary::AfterAncestorWalkBeforeOpen,
            req.role,
            AdmissionLogState::Refused,
            Some(pre_id),
            generation,
            zero_id,
            Some(PathAdmissionRule::SymlinkNotAdmitted),
        );
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::SymlinkNotAdmitted,
            pre_id,
            "target pathname is a symlink",
        ));
    }
    if pre_id.kind == ObservedKind::Special {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::SpecialFileForbidden,
            pre_id,
            "target is a special file (FIFO/socket/device)",
        ));
    }
    verify_expected_kind(req.expected_kind, pre_id)?;

    // 5. Open live descriptor with platform nofollow + nonblock flags.
    let descriptor = open_pinned_descriptor(&resolved_path, req.expected_kind, guarantee)?;

    // Boundary 2: after open, before verifying fstat/lstat identity.
    boundary_hook(CheckUseBoundary::AfterOpenBeforeIdentityVerify)?;
    if cancel_check() {
        log.record(
            CheckUseBoundary::AfterOpenBeforeIdentityVerify,
            req.role,
            AdmissionLogState::Cancelled,
            Some(pre_id),
            generation,
            zero_id,
            Some(PathAdmissionRule::CancelledBeforeAuthority),
        );
        return Err(PathAdmissionError::new(
            PathAdmissionRule::CancelledBeforeAuthority,
            "admission cancelled after open before identity verification",
        ));
    }

    // 6. Capture `fstat` from open descriptor and post-open `lstat` from path,
    //    proving zero check/use swap across open().
    let pinned_meta = descriptor.metadata().map_err(|e| {
        PathAdmissionError::new(
            PathAdmissionRule::IoFailure,
            format!("fstat on opened descriptor failed: {e}"),
        )
    })?;
    let pinned_id = DescriptorIdentity::from_metadata(&pinned_meta)?;
    verify_expected_kind(req.expected_kind, pinned_id)?;

    let post_meta = std::fs::symlink_metadata(&resolved_path).map_err(|e| {
        PathAdmissionError::with_identity(
            PathAdmissionRule::CheckUseSwapDetected,
            pinned_id,
            format!("target vanished immediately after open: {e}"),
        )
    })?;
    let post_id = DescriptorIdentity::from_metadata(&post_meta)?;

    if mask.check_before_after_stability
        && (!pinned_id.same_object(&pre_id)
            || !post_id.same_object(&pinned_id)
            || post_id.kind == ObservedKind::Symlink
            || !pinned_id.matches_stability(&post_id, req.policy.strict_dir_timestamps))
    {
        log.record(
            CheckUseBoundary::AfterOpenBeforeIdentityVerify,
            req.role,
            AdmissionLogState::Refused,
            Some(post_id),
            generation,
            zero_id,
            Some(PathAdmissionRule::CheckUseSwapDetected),
        );
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::CheckUseSwapDetected,
            post_id,
            "check/use swap detected between pre-open lstat, open fstat, and post-open lstat",
        ));
    }

    // 7. Mount boundary check relative to containment root (or parent directory).
    if mask.check_mount_boundary && req.policy.forbid_mount_crossing {
        if let Some(expected_dev) = anchor_device {
            if pinned_id.device != expected_dev {
                return Err(PathAdmissionError::with_identity(
                    PathAdmissionRule::MountBoundaryCrossed,
                    pinned_id,
                    format!(
                        "target crossed mount boundary (target dev {} != anchor dev {})",
                        pinned_id.device, expected_dev
                    ),
                ));
            }
        }
    }

    // 8. Ownership, permission mode, and hardlink checks.
    enforce_ownership_mode_hardlink(&pinned_id, &req.policy.ownership, mask)?;

    // Boundary 3: after identity verification, before repository boundary check.
    boundary_hook(CheckUseBoundary::AfterIdentityBeforeRepositoryCheck)?;
    if cancel_check() {
        log.record(
            CheckUseBoundary::AfterIdentityBeforeRepositoryCheck,
            req.role,
            AdmissionLogState::Cancelled,
            Some(pinned_id),
            generation,
            zero_id,
            Some(PathAdmissionRule::CancelledBeforeAuthority),
        );
        return Err(PathAdmissionError::new(
            PathAdmissionRule::CancelledBeforeAuthority,
            "admission cancelled before repository boundary inspection",
        ));
    }

    // 9. Repository / archive-root / submodule boundary inspection.
    let (repository_identity, git_dir_descriptor) = if mask.check_repository_boundary
        && matches!(
            req.role,
            LocationRole::Workspace
                | LocationRole::Repository
                | LocationRole::Sibling
                | LocationRole::ArchiveRoot
        ) {
        if req.role == LocationRole::ArchiveRoot {
            if !req.policy.allow_archive_root {
                log.record(
                    CheckUseBoundary::AfterIdentityBeforeRepositoryCheck,
                    req.role,
                    AdmissionLogState::Refused,
                    Some(pinned_id),
                    generation,
                    zero_id,
                    Some(PathAdmissionRule::ArchiveRootUnadmitted),
                );
                return Err(PathAdmissionError::with_identity(
                    PathAdmissionRule::ArchiveRootUnadmitted,
                    pinned_id,
                    "archive root requires explicit policy admission",
                ));
            }
            let repo_id = RepositoryBoundaryIdentity {
                git_dir_identity: pinned_id,
                head_file_identity: pinned_id,
                objects_dir_identity: pinned_id,
                head_content_sha256: sha256(b"archive-root-no-git"),
                is_archive_root: true,
            };
            (Some(repo_id), None)
        } else {
            let (repo_id, git_handle) =
                inspect_repository_boundary(&resolved_path, &pinned_id, &req.policy, mask)?;
            (Some(repo_id), git_handle)
        }
    } else {
        (None, None)
    };

    // 10. Compute distinct capability_id (descriptor + repo + generation bound)
    //     and relocation-invariant semantic_source_id.
    let capability_id = compute_capability_id(
        req.role,
        req.expected_kind,
        guarantee,
        &pinned_id,
        repository_identity.as_ref(),
        generation,
    );
    let semantic_source_id = compute_semantic_source_id(
        req.role,
        req.expected_kind,
        req.logical_name,
        repository_identity.as_ref(),
        &descriptor,
        &resolved_path,
    )?;

    log.record(
        CheckUseBoundary::AfterIdentityBeforeRepositoryCheck,
        req.role,
        AdmissionLogState::Admitted,
        Some(pinned_id),
        generation,
        capability_id,
        None,
    );

    Ok(AdmittedPathCapability {
        role: req.role,
        expected_kind: req.expected_kind,
        admitted_path: resolved_path,
        descriptor,
        git_dir_descriptor,
        identity: pinned_id,
        ancestor_chain,
        repository_identity,
        platform_guarantee: guarantee,
        generation,
        stability_rechecks: 0,
        capability_id,
        semantic_source_id,
        logical_name: req.logical_name.to_string(),
        policy: req.policy.clone(),
    })
}

/// Check a set of admitted capabilities for descriptor aliasing or
/// ancestor/descendant overlap (e.g., overlapping `Source` and `Destination`,
/// duplicate siblings aliasing the same inode, or `Destination` overlapping
/// `Workspace` / `Publication`).
///
/// Uses descriptor `(device, inode)` identities and descriptor ancestor chains,
/// NOT string prefixes — catches hardlinks, bind mounts, and alias paths.
///
/// # Errors
/// Returns [`PathAdmissionRule::DescriptorAliasOverlap`] or
/// [`PathAdmissionRule::DestinationOverlap`].
pub fn verify_disjoint_slots(
    capabilities: &[&AdmittedPathCapability],
    mask: CheckMask,
    log: &mut BoundedAdmissionLog,
) -> Result<(), PathAdmissionError> {
    if !mask.check_overlap {
        return Ok(());
    }

    for i in 0..capabilities.len() {
        for j in (i + 1)..capabilities.len() {
            let a = capabilities[i];
            let b = capabilities[j];

            // 1. Direct same-object alias (`dev == dev && ino == ino`).
            if a.identity.same_object(&b.identity) {
                log.record(
                    CheckUseBoundary::BeforeMutation,
                    b.role,
                    AdmissionLogState::Refused,
                    Some(b.identity),
                    b.generation,
                    b.capability_id,
                    Some(PathAdmissionRule::DescriptorAliasOverlap),
                );
                return Err(PathAdmissionError::with_identity(
                    PathAdmissionRule::DescriptorAliasOverlap,
                    b.identity,
                    format!(
                        "slots ({}, {}) alias the exact same filesystem object (dev={}, ino={})",
                        a.role.as_str(),
                        b.role.as_str(),
                        b.identity.device,
                        b.identity.inode
                    ),
                ));
            }

            // 2. Containment overlap whenever either slot is a mutable target
            //    (`Destination` or `Publication`) or two siblings overlap.
            let requires_strict_non_containment = a.role.is_mutable_target()
                || b.role.is_mutable_target()
                || (a.role == LocationRole::Sibling && b.role == LocationRole::Sibling)
                || (a.role == LocationRole::Repository && b.role == LocationRole::Repository);

            if requires_strict_non_containment {
                let a_is_ancestor_of_b = b
                    .ancestor_chain
                    .iter()
                    .any(|(_, anc)| anc.same_object(&a.identity));
                let b_is_ancestor_of_a = a
                    .ancestor_chain
                    .iter()
                    .any(|(_, anc)| anc.same_object(&b.identity));
                if a_is_ancestor_of_b || b_is_ancestor_of_a {
                    log.record(
                        CheckUseBoundary::BeforeMutation,
                        b.role,
                        AdmissionLogState::Refused,
                        Some(b.identity),
                        b.generation,
                        b.capability_id,
                        Some(PathAdmissionRule::DestinationOverlap),
                    );
                    return Err(PathAdmissionError::with_identity(
                        PathAdmissionRule::DestinationOverlap,
                        b.identity,
                        format!(
                            "descriptor ancestor chain overlap between {} and {}",
                            a.role.as_str(),
                            b.role.as_str()
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Inspect a repository root's `.git` boundary, refusing symlinks, `.git` file
/// pointers (submodules/worktrees unless admitted), archive roots (unless
/// admitted), mount-boundary crossings, and hostile ownership/mode.
fn inspect_repository_boundary(
    repo_root: &Path,
    root_identity: &DescriptorIdentity,
    policy: &PathAdmissionPolicy,
    mask: CheckMask,
) -> Result<(RepositoryBoundaryIdentity, Option<File>), PathAdmissionError> {
    let git_path = repo_root.join(".git");
    let git_meta = match std::fs::symlink_metadata(&git_path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if policy.allow_archive_root {
                return Ok((
                    RepositoryBoundaryIdentity {
                        git_dir_identity: *root_identity,
                        head_file_identity: *root_identity,
                        objects_dir_identity: *root_identity,
                        head_content_sha256: sha256(b"archive-root-no-git"),
                        is_archive_root: true,
                    },
                    None,
                ));
            }
            return Err(PathAdmissionError::with_identity(
                PathAdmissionRule::ArchiveRootUnadmitted,
                *root_identity,
                "directory has no .git boundary (archive root is not admitted by policy)",
            ));
        }
        Err(err) => {
            return Err(PathAdmissionError::new(
                PathAdmissionRule::RepositoryMissingGit,
                format!("failed to inspect .git boundary: {err}"),
            ));
        }
    };

    let git_id = DescriptorIdentity::from_metadata(&git_meta)?;
    if git_id.kind == ObservedKind::Symlink {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::RepositoryGitBoundarySymlink,
            git_id,
            ".git boundary is a symlink",
        ));
    }
    if git_id.kind == ObservedKind::RegularFile {
        if !policy.allow_git_file_boundary {
            return Err(PathAdmissionError::with_identity(
                PathAdmissionRule::SubmoduleOrLinkedWorktreeBoundary,
                git_id,
                ".git is a regular file pointer (submodule or linked worktree boundary refused)",
            ));
        }
    } else if git_id.kind != ObservedKind::Directory {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::SpecialFileForbidden,
            git_id,
            ".git is a special file",
        ));
    }

    if mask.check_mount_boundary
        && policy.forbid_mount_crossing
        && git_id.device != root_identity.device
    {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::MountBoundaryCrossed,
            git_id,
            ".git boundary crosses filesystem mount boundary relative to repository root",
        ));
    }
    enforce_ownership_mode_hardlink(&git_id, &policy.ownership, mask)?;

    // Check for disallowed `.gitmodules` boundary unless nested/submodule admitted.
    if !policy.allow_git_file_boundary && !policy.allow_nested_repositories {
        let gitmodules = repo_root.join(".gitmodules");
        if let Ok(gm_meta) = std::fs::symlink_metadata(&gitmodules) {
            let gm_id = DescriptorIdentity::from_metadata(&gm_meta)?;
            if gm_id.kind == ObservedKind::Symlink {
                return Err(PathAdmissionError::with_identity(
                    PathAdmissionRule::SymlinkNotAdmitted,
                    gm_id,
                    ".gitmodules is a symlink",
                ));
            }
            return Err(PathAdmissionError::with_identity(
                PathAdmissionRule::SubmoduleOrLinkedWorktreeBoundary,
                gm_id,
                "repository declares .gitmodules submodule boundary without explicit policy admission",
            ));
        }
    }

    let guarantee = policy
        .platform_override
        .unwrap_or_else(PlatformDescriptorGuarantee::current);

    if git_id.kind == ObservedKind::RegularFile {
        // Explicit `allow_git_file_boundary` path: pin the `.git` pointer file.
        let mut f = open_pinned_descriptor(&git_path, ExpectedKind::RegularFile, guarantee)?;
        let mut head_bytes = Vec::new();
        f.by_ref()
            .take((MAX_GIT_HEAD_BYTES + 1) as u64)
            .read_to_end(&mut head_bytes)
            .map_err(|e| {
                PathAdmissionError::new(
                    PathAdmissionRule::IoFailure,
                    format!("failed reading .git file pointer: {e}"),
                )
            })?;
        let head_digest = sha256(head_bytes.trim_ascii_ws());
        return Ok((
            RepositoryBoundaryIdentity {
                git_dir_identity: git_id,
                head_file_identity: git_id,
                objects_dir_identity: git_id,
                head_content_sha256: head_digest,
                is_archive_root: false,
            },
            Some(f),
        ));
    }

    // Standard full `.git/` directory boundary: pin `.git`, inspect `.git/HEAD` & `.git/objects`.
    let git_dir_handle = open_pinned_descriptor(&git_path, ExpectedKind::Directory, guarantee)?;
    let pinned_git_id =
        DescriptorIdentity::from_metadata(&git_dir_handle.metadata().map_err(|e| {
            PathAdmissionError::new(
                PathAdmissionRule::IoFailure,
                format!("fstat on .git directory failed: {e}"),
            )
        })?)?;
    if !pinned_git_id.same_object(&git_id) {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::CheckUseSwapDetected,
            pinned_git_id,
            ".git directory swapped between lstat and open",
        ));
    }

    // Refuse linked worktree commondir marker inside `.git`.
    if !policy.allow_git_file_boundary && repo_root.join(".git").join("commondir").exists() {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::SubmoduleOrLinkedWorktreeBoundary,
            pinned_git_id,
            ".git/commondir indicates linked worktree boundary",
        ));
    }

    // Inspect `.git/HEAD` via nofollow open + fstat.
    let head_path = git_path.join("HEAD");
    let head_lstat = std::fs::symlink_metadata(&head_path).map_err(|e| {
        PathAdmissionError::new(
            PathAdmissionRule::RepositoryMissingGit,
            format!("missing or unreadable .git/HEAD: {e}"),
        )
    })?;
    let head_id = DescriptorIdentity::from_metadata(&head_lstat)?;
    if head_id.kind == ObservedKind::Symlink {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::RepositoryGitBoundarySymlink,
            head_id,
            ".git/HEAD is a symlink",
        ));
    }
    if head_id.kind != ObservedKind::RegularFile {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::KindMismatch,
            head_id,
            ".git/HEAD is not a regular file",
        ));
    }
    enforce_ownership_mode_hardlink(&head_id, &policy.ownership, mask)?;
    let mut head_file = open_pinned_descriptor(&head_path, ExpectedKind::RegularFile, guarantee)?;
    let head_fstat = DescriptorIdentity::from_metadata(&head_file.metadata().map_err(|e| {
        PathAdmissionError::new(
            PathAdmissionRule::IoFailure,
            format!("fstat on .git/HEAD failed: {e}"),
        )
    })?)?;
    if !head_fstat.same_object(&head_id) {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::CheckUseSwapDetected,
            head_fstat,
            ".git/HEAD swapped between lstat and open",
        ));
    }
    let mut head_bytes = Vec::new();
    head_file
        .by_ref()
        .take((MAX_GIT_HEAD_BYTES + 1) as u64)
        .read_to_end(&mut head_bytes)
        .map_err(|e| {
            PathAdmissionError::new(
                PathAdmissionRule::IoFailure,
                format!("failed reading .git/HEAD: {e}"),
            )
        })?;
    if head_bytes.is_empty() || head_bytes.len() > MAX_GIT_HEAD_BYTES {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::RepositoryMissingGit,
            head_fstat,
            ".git/HEAD is empty or exceeds size cap",
        ));
    }
    let head_content_sha256 = sha256(head_bytes.trim_ascii_ws());

    // Inspect `.git/objects` directory.
    let objects_path = git_path.join("objects");
    let objects_lstat = std::fs::symlink_metadata(&objects_path).map_err(|e| {
        PathAdmissionError::new(
            PathAdmissionRule::RepositoryMissingGit,
            format!("missing or unreadable .git/objects: {e}"),
        )
    })?;
    let objects_id = DescriptorIdentity::from_metadata(&objects_lstat)?;
    if objects_id.kind == ObservedKind::Symlink {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::RepositoryGitBoundarySymlink,
            objects_id,
            ".git/objects is a symlink",
        ));
    }
    if objects_id.kind != ObservedKind::Directory {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::KindMismatch,
            objects_id,
            ".git/objects is not a directory",
        ));
    }
    if mask.check_mount_boundary
        && policy.forbid_mount_crossing
        && objects_id.device != root_identity.device
    {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::MountBoundaryCrossed,
            objects_id,
            ".git/objects crossed filesystem mount boundary",
        ));
    }

    Ok((
        RepositoryBoundaryIdentity {
            git_dir_identity: pinned_git_id,
            head_file_identity: head_fstat,
            objects_dir_identity: objects_id,
            head_content_sha256,
            is_archive_root: false,
        },
        Some(git_dir_handle),
    ))
}

fn check_no_unexpected_git_boundary(intermediate_dir: &Path) -> Result<(), PathAdmissionError> {
    let git_candidate = intermediate_dir.join(".git");
    if let Ok(meta) = std::fs::symlink_metadata(&git_candidate) {
        let id = DescriptorIdentity::from_metadata(&meta)?;
        let rule = if id.kind == ObservedKind::RegularFile {
            PathAdmissionRule::SubmoduleOrLinkedWorktreeBoundary
        } else {
            PathAdmissionRule::NestedRepositoryBoundary
        };
        return Err(PathAdmissionError::with_identity(
            rule,
            id,
            "intermediate directory inside containment root contains an unadmitted nested .git boundary",
        ));
    }
    Ok(())
}

/// Validate raw pathname syntax BEFORE any OS filesystem lookup.
fn validate_lexical_path(
    path: &Path,
    has_containment_root: bool,
    policy: &PathAdmissionPolicy,
) -> Result<(), PathAdmissionError> {
    let raw_bytes = path_as_bytes(path);
    if raw_bytes.is_empty() {
        return Err(PathAdmissionError::new(
            PathAdmissionRule::EmptyPath,
            "pathname is empty",
        ));
    }
    if raw_bytes.len() > MAX_PATH_BYTES {
        return Err(PathAdmissionError::new(
            PathAdmissionRule::PathTooLong,
            format!(
                "pathname byte length {} exceeds cap {}",
                raw_bytes.len(),
                MAX_PATH_BYTES
            ),
        ));
    }
    // Check ASCII control characters (0x00..=0x1f and 0x7f) on raw bytes.
    for &b in raw_bytes {
        if b <= 0x1f || b == 0x7f {
            return Err(PathAdmissionError::new(
                PathAdmissionRule::ControlCharacterInPath,
                format!("pathname contains forbidden ASCII control byte 0x{b:02x}"),
            ));
        }
    }
    // Check UTF-8 C1 controls and Unicode bidirectional override characters.
    if let Some(s) = path.to_str() {
        for ch in s.chars() {
            let cp = ch as u32;
            if (0x0080..=0x009f).contains(&cp) {
                return Err(PathAdmissionError::new(
                    PathAdmissionRule::ControlCharacterInPath,
                    format!("pathname contains forbidden C1 control U+{cp:04X}"),
                ));
            }
            if matches!(
                cp,
                0x061C | 0x200E | 0x200F | 0x202A..=0x202E | 0x2066..=0x2069
            ) {
                return Err(PathAdmissionError::new(
                    PathAdmissionRule::BidiControlInPath,
                    format!("pathname contains forbidden Unicode bidi control U+{cp:04X}"),
                ));
            }
        }
    }

    let mut comp_count = 0usize;
    for comp in path.components() {
        comp_count += 1;
        if comp_count > MAX_PATH_COMPONENTS {
            return Err(PathAdmissionError::new(
                PathAdmissionRule::PathTooDeep,
                format!("pathname exceeds maximum component depth {MAX_PATH_COMPONENTS}"),
            ));
        }
        if matches!(comp, Component::ParentDir) {
            return Err(PathAdmissionError::new(
                PathAdmissionRule::ParentTraversalForbidden,
                "pathname contains forbidden `..` parent traversal component",
            ));
        }
    }

    if !path.is_absolute() && !(has_containment_root && policy.allow_relative_under_root) {
        return Err(PathAdmissionError::new(
            PathAdmissionRule::RelativePathForbidden,
            "relative pathname is forbidden without explicit relative-under-root admission policy",
        ));
    }

    Ok(())
}

fn resolve_walk_anchor(
    path: &Path,
    containment_root: Option<&AdmittedPathCapability>,
    policy: &PathAdmissionPolicy,
    mask: CheckMask,
) -> Result<(PathBuf, Option<PathBuf>, Option<DescriptorIdentity>), PathAdmissionError> {
    if let Some(root) = containment_root {
        let joined = if path.is_absolute() {
            normalize_curdir(path)
        } else {
            if mask.check_lexical_hygiene && !policy.allow_relative_under_root {
                return Err(PathAdmissionError::new(
                    PathAdmissionRule::RelativePathForbidden,
                    "relative path refused under containment root",
                ));
            }
            normalize_curdir(&root.admitted_path.join(path))
        };
        if !joined.starts_with(&root.admitted_path) {
            if mask.check_containment {
                return Err(PathAdmissionError::new(
                    PathAdmissionRule::ContainmentBroken,
                    "target path escapes admitted containment root",
                ));
            }
            return Ok((joined, None, None));
        }
        Ok((
            joined,
            Some(root.admitted_path.clone()),
            Some(root.identity),
        ))
    } else {
        Ok((normalize_curdir(path), None, None))
    }
}

/// Remove redundant `.` (`CurDir`) segments without resolving symlinks or touching the OS.
fn normalize_curdir(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        if !matches!(comp, Component::CurDir) {
            out.push(comp.as_os_str());
        }
    }
    out
}

fn verify_expected_kind(
    expected: ExpectedKind,
    actual: DescriptorIdentity,
) -> Result<(), PathAdmissionError> {
    let ok = match (expected, actual.kind) {
        (ExpectedKind::RegularFile, ObservedKind::RegularFile)
        | (ExpectedKind::Directory, ObservedKind::Directory) => true,
        _ => false,
    };
    if !ok {
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::KindMismatch,
            actual,
            format!(
                "expected {} but observed {}",
                expected.as_str(),
                actual.kind.as_str()
            ),
        ));
    }
    Ok(())
}

fn enforce_ownership_mode_hardlink(
    identity: &DescriptorIdentity,
    policy: &OwnershipPolicy,
    mask: CheckMask,
) -> Result<(), PathAdmissionError> {
    #[cfg(unix)]
    {
        if mask.check_ownership
            && !policy.allowed_uids.is_empty()
            && !policy.allowed_uids.contains(&identity.owner_uid)
        {
            return Err(PathAdmissionError::with_identity(
                PathAdmissionRule::HostileOwnership,
                *identity,
                format!(
                    "owner uid {} is not in admitted allowlist {:?}",
                    identity.owner_uid, policy.allowed_uids
                ),
            ));
        }

        if mask.check_mode {
            let perm = identity.mode & 0o7777;
            if policy.forbid_setuid_setgid && (perm & 0o6000) != 0 {
                return Err(PathAdmissionError::with_identity(
                    PathAdmissionRule::HostileMode,
                    *identity,
                    format!("forbidden setuid/setgid mode 0o{perm:04o}"),
                ));
            }
            if policy.forbid_world_writable && (perm & 0o0002) != 0 {
                return Err(PathAdmissionError::with_identity(
                    PathAdmissionRule::HostileMode,
                    *identity,
                    format!("forbidden world-writable mode 0o{perm:04o}"),
                ));
            }
            if policy.forbid_group_writable && (perm & 0o0020) != 0 {
                return Err(PathAdmissionError::with_identity(
                    PathAdmissionRule::HostileMode,
                    *identity,
                    format!("forbidden group-writable mode 0o{perm:04o}"),
                ));
            }
        }
    }

    if mask.check_hardlinks
        && policy.forbid_multiple_hardlinks
        && identity.kind == ObservedKind::RegularFile
        && identity.nlink != 1
    {
        if identity.nlink == 0 {
            return Err(PathAdmissionError::with_identity(
                PathAdmissionRule::CheckUseSwapDetected,
                *identity,
                "regular file was unlinked (nlink == 0) during admission",
            ));
        }
        return Err(PathAdmissionError::with_identity(
            PathAdmissionRule::HardlinkAliasForbidden,
            *identity,
            format!(
                "regular file has {} hard links; expected exactly 1",
                identity.nlink
            ),
        ));
    }

    Ok(())
}

fn open_pinned_descriptor(
    path: &Path,
    expected_kind: ExpectedKind,
    guarantee: PlatformDescriptorGuarantee,
) -> Result<File, PathAdmissionError> {
    let mut opts = OpenOptions::new();
    opts.read(true);

    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        let mut flags: i32 = 0;

        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly"
        ))]
        {
            const O_NONBLOCK: i32 = 0x0000_0004;
            const O_NOFOLLOW: i32 = 0x0000_0100;
            const O_DIRECTORY: i32 = 0x0010_0000;
            if let PlatformDescriptorGuarantee::UnixDescriptorNoFollow {
                kernel_nofollow,
                kernel_nonblock,
                kernel_directory,
            } = guarantee
            {
                if kernel_nofollow {
                    flags |= O_NOFOLLOW;
                }
                if kernel_nonblock {
                    flags |= O_NONBLOCK;
                }
                if kernel_directory && expected_kind == ExpectedKind::Directory {
                    flags |= O_DIRECTORY;
                }
            }
        }

        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
        ))]
        {
            const O_NONBLOCK: i32 = 0x0000_0800;
            const O_DIRECTORY: i32 = 0x0001_0000;
            const O_NOFOLLOW: i32 = 0x0002_0000;
            if let PlatformDescriptorGuarantee::UnixDescriptorNoFollow {
                kernel_nofollow,
                kernel_nonblock,
                kernel_directory,
            } = guarantee
            {
                if kernel_nofollow {
                    flags |= O_NOFOLLOW;
                }
                if kernel_nonblock {
                    flags |= O_NONBLOCK;
                }
                if kernel_directory && expected_kind == ExpectedKind::Directory {
                    flags |= O_DIRECTORY;
                }
            }
        }

        if flags != 0 {
            opts.custom_flags(flags);
        }
    }

    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        let _ = (expected_kind, guarantee);
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS);
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = (expected_kind, guarantee);
        return Err(PathAdmissionError::new(
            PathAdmissionRule::UnsupportedPlatformSemantics,
            "cannot open pinned descriptor on unsupported platform",
        ));
    }

    opts.open(path).map_err(|err| {
        // ELOOP on macOS (62) or Linux (40) means the final component was a symlink!
        #[cfg(unix)]
        {
            if matches!(err.raw_os_error(), Some(40) | Some(62)) {
                return PathAdmissionError::new(
                    PathAdmissionRule::SymlinkNotAdmitted,
                    format!("kernel O_NOFOLLOW refused symlink at open: {err}"),
                );
            }
        }
        PathAdmissionError::new(
            PathAdmissionRule::IoFailure,
            format!("failed opening pinned descriptor: {err}"),
        )
    })
}

fn compute_capability_id(
    role: LocationRole,
    expected_kind: ExpectedKind,
    guarantee: PlatformDescriptorGuarantee,
    identity: &DescriptorIdentity,
    repo: Option<&RepositoryBoundaryIdentity>,
    generation: u64,
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(PATH_CAPABILITY_DOMAIN.as_bytes());
    buf.push(0);
    buf.push(role as u8);
    buf.push(expected_kind as u8);
    buf.extend_from_slice(guarantee.as_str().as_bytes());
    identity.append_canonical_bytes(&mut buf);
    if let Some(r) = repo {
        buf.push(1);
        r.append_canonical_bytes(&mut buf);
    } else {
        buf.push(0);
    }
    buf.extend_from_slice(&generation.to_le_bytes());
    ensure_nonzero(sha256(&buf))
}

/// Compute a relocation-invariant semantic source identity.
///
/// For repositories, this commits to the role, logical name, and `.git/HEAD`
/// content digest (independent of mount prefix, parent directory, inode, or
/// generation). For regular files, it commits to the role, logical name, and
/// file content SHA-256 (bounded read). For plain directories, it commits to
/// role, logical name, and sorted child entry names.
fn compute_semantic_source_id(
    role: LocationRole,
    expected_kind: ExpectedKind,
    logical_name: &str,
    repo: Option<&RepositoryBoundaryIdentity>,
    pinned_descriptor: &File,
    resolved_path: &Path,
) -> Result<[u8; 32], PathAdmissionError> {
    let mut buf = Vec::with_capacity(128);
    buf.extend_from_slice(SEMANTIC_SOURCE_DOMAIN.as_bytes());
    buf.push(0);
    buf.push(role as u8);
    buf.push(expected_kind as u8);
    buf.extend_from_slice(&(logical_name.len() as u64).to_le_bytes());
    buf.extend_from_slice(logical_name.as_bytes());

    if let Some(r) = repo {
        buf.push(1);
        buf.push(u8::from(r.is_archive_root));
        buf.extend_from_slice(&r.head_content_sha256);
    } else {
        buf.push(0);
        match expected_kind {
            ExpectedKind::RegularFile => {
                // Read directly from the already-pinned OS descriptor so no
                // pathname race can swap the content being hashed.
                let mut f = pinned_descriptor.try_clone().map_err(|e| {
                    PathAdmissionError::new(
                        PathAdmissionRule::IoFailure,
                        format!("failed cloning pinned descriptor for semantic identity: {e}"),
                    )
                })?;
                let mut sample = Vec::new();
                f.by_ref()
                    .take(1_048_576)
                    .read_to_end(&mut sample)
                    .map_err(|e| {
                        PathAdmissionError::new(
                            PathAdmissionRule::IoFailure,
                            format!("failed reading semantic content bytes: {e}"),
                        )
                    })?;
                let _ = f.seek(SeekFrom::Start(0));
                let digest = sha256(&sample);
                buf.extend_from_slice(&digest);
            }
            ExpectedKind::Directory => {
                let mut names = BTreeSet::new();
                if let Ok(rd) = std::fs::read_dir(resolved_path) {
                    for entry in rd.flatten().take(256) {
                        names.insert(entry.file_name().to_string_lossy().into_owned());
                    }
                }
                for name in names {
                    buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
                    buf.extend_from_slice(name.as_bytes());
                }
            }
        }
    }

    Ok(ensure_nonzero(sha256(&buf)))
}

const fn ensure_nonzero(mut digest: [u8; 32]) -> [u8; 32] {
    let mut all_zero = true;
    let mut i = 0;
    while i < 32 {
        if digest[i] != 0 {
            all_zero = false;
            break;
        }
        i += 1;
    }
    if all_zero {
        digest[0] = 1;
    }
    digest
}

fn path_as_bytes(path: &Path) -> &[u8] {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        path.as_os_str().as_bytes()
    }
    #[cfg(not(unix))]
    {
        path.to_str().map_or(&[], str::as_bytes)
    }
}

trait TrimAsciiWs {
    fn trim_ascii_ws(&self) -> &[u8];
}

impl TrimAsciiWs for [u8] {
    fn trim_ascii_ws(&self) -> &[u8] {
        let mut start = 0;
        let mut end = self.len();
        while start < end && self[start].is_ascii_whitespace() {
            start += 1;
        }
        while end > start && self[end - 1].is_ascii_whitespace() {
            end -= 1;
        }
        &self[start..end]
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 (zero external crate dependencies).
#[must_use]
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(bytes.len() + 72);
    padded.extend_from_slice(bytes);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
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

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}
