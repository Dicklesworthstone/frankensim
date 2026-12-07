#![forbid(unsafe_code)]
//! Quarantined asset-path resolution (`package://` + meshdir), bounded
//! pure-Rust STORED `.mjz`/`.zip` archive reading, and content-addressed
//! [`AssetCache`] with byte cap and deterministic ref-tracked eviction
//! (cf. MuJoCo `user_cache.cc`).
//!
//! Zero external crates, zero `HashMap`/`HashSet`, and zero hidden global
//! environment or filesystem traversal.

use core::fmt;
use fs_blake3::{ContentHash, hash_bytes};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Default maximum total uncompressed bytes accepted when reading a STORED `.mjz`/`.zip`.
pub const DEFAULT_MAX_ZIP_TOTAL_BYTES: usize = 64 * 1024 * 1024;
/// Default maximum entry count accepted when reading a STORED `.mjz`/`.zip`.
pub const DEFAULT_MAX_ZIP_ENTRIES: usize = 4096;

/// Structured refusal from quarantined asset path / URI validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssetPathError {
    /// Empty path or URI.
    Empty,
    /// Path contained a NUL byte or ASCII control character.
    ControlCharacter {
        /// Offending raw URI or path.
        raw: String,
    },
    /// Path attempted directory traversal (`..`).
    PathTraversal {
        /// Offending raw URI or path.
        raw: String,
    },
    /// Path escaped the asset root via an absolute prefix, backslash, UNC, or drive letter.
    EscapesRoot {
        /// Offending raw URI or path.
        raw: String,
        /// Short machine-stable reason.
        reason: &'static str,
    },
    /// Malformed `package://` URI.
    InvalidPackageUri {
        /// Offending raw URI.
        raw: String,
        /// Short machine-stable reason.
        reason: &'static str,
    },
    /// Referenced ROS package was not present in the caller-supplied package root map.
    UnknownPackage {
        /// Requested package name.
        package: String,
        /// Full raw URI.
        raw: String,
    },
    /// URI used a scheme other than `package://` (e.g. `file://`, `http://`).
    UnsupportedScheme {
        /// Scheme prefix before `://`.
        scheme: String,
        /// Full raw URI.
        raw: String,
    },
}

impl fmt::Display for AssetPathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("asset path must not be empty"),
            Self::ControlCharacter { raw } => {
                write!(f, "asset path {raw:?} contains NUL or control characters")
            }
            Self::PathTraversal { raw } => {
                write!(f, "asset path {raw:?} refused: path traversal ('..') detected")
            }
            Self::EscapesRoot { raw, reason } => {
                write!(f, "asset path {raw:?} refused ({reason})")
            }
            Self::InvalidPackageUri { raw, reason } => {
                write!(f, "invalid package:// URI {raw:?}: {reason}")
            }
            Self::UnknownPackage { package, raw } => {
                write!(
                    f,
                    "unknown ROS package {package:?} in {raw:?} (not in caller package_roots map)"
                )
            }
            Self::UnsupportedScheme { scheme, raw } => {
                write!(f, "unsupported asset URI scheme {scheme:?} in {raw:?}")
            }
        }
    }
}

impl std::error::Error for AssetPathError {}

/// Outcome of resolving one asset URI or relative mesh/texture path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedAssetPath {
    /// Normalized forward-slash relative path inside its root (never contains `..`).
    pub normalized_relative: String,
    /// Optional ROS package name if resolved via `package://<pkg>/<rel>`.
    pub package: Option<String>,
    /// Joined path anchored at the package root or `base_dir` (or relative when `base_dir` is `None`).
    pub resolved: PathBuf,
    /// True if `package://` matched no entry in `package_roots` under explicit `allow_unresolved`.
    pub unresolved_package: bool,
}

/// Validate and normalize a strict relative POSIX-style asset path.
///
/// Rejects empty paths, NUL/control bytes, backslashes, UNC prefixes, leading `/`,
/// Windows drive prefixes (`C:...`), and any `..` traversal component. Collapses
/// redundant `.` and empty interior `//` segments.
pub fn validate_relative_asset_path(raw: &str) -> Result<String, AssetPathError> {
    if raw.is_empty() {
        return Err(AssetPathError::Empty);
    }
    if raw.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7F) {
        return Err(AssetPathError::ControlCharacter {
            raw: raw.to_string(),
        });
    }
    if raw.contains('\\') {
        return Err(AssetPathError::EscapesRoot {
            raw: raw.to_string(),
            reason: "backslashes and UNC paths are forbidden",
        });
    }
    if raw.starts_with('/') {
        return Err(AssetPathError::EscapesRoot {
            raw: raw.to_string(),
            reason: "absolute paths are forbidden",
        });
    }
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(AssetPathError::EscapesRoot {
            raw: raw.to_string(),
            reason: "Windows drive prefixes are forbidden",
        });
    }
    if raw.contains("://") {
        let scheme = raw.split("://").next().unwrap_or("");
        return Err(AssetPathError::UnsupportedScheme {
            scheme: scheme.to_string(),
            raw: raw.to_string(),
        });
    }
    let mut parts: Vec<&str> = Vec::new();
    for segment in raw.split('/') {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." {
            return Err(AssetPathError::PathTraversal {
                raw: raw.to_string(),
            });
        }
        parts.push(segment);
    }
    if parts.is_empty() {
        return Err(AssetPathError::Empty);
    }
    Ok(parts.join("/"))
}

/// Validate a single optional directory prefix such as `<compiler meshdir="..."/>`.
///
/// Permits `"."` as the empty prefix (returns `None`), rejects traversal and root escapes.
pub fn validate_asset_subdir(raw: &str) -> Result<Option<String>, AssetPathError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == "./" {
        return Ok(None);
    }
    validate_relative_asset_path(trimmed).map(Some)
}

/// Strip directory components from a validated relative path (matching MuJoCo `strippath="true"`),
/// still refusing path traversal and control characters *before* stripping.
pub fn strip_asset_path_validated(raw: &str) -> Result<String, AssetPathError> {
    if let Some(after) = raw.strip_prefix("package://") {
        let (_pkg, rel) = split_package_uri(raw, after)?;
        let normalized = validate_relative_asset_path(rel)?;
        return normalized
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .ok_or(AssetPathError::Empty);
    }
    let normalized = validate_relative_asset_path(raw)?;
    normalized
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .ok_or(AssetPathError::Empty)
}

fn split_package_uri<'a>(raw: &str, after: &'a str) -> Result<(&'a str, &'a str), AssetPathError> {
    if raw.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7F) {
        return Err(AssetPathError::ControlCharacter {
            raw: raw.to_string(),
        });
    }
    if after.contains('\\') {
        return Err(AssetPathError::EscapesRoot {
            raw: raw.to_string(),
            reason: "backslashes are forbidden in package:// URIs",
        });
    }
    let Some((pkg, rel)) = after.split_once('/') else {
        return Err(AssetPathError::InvalidPackageUri {
            raw: raw.to_string(),
            reason: "expected package://<package>/<relative-path>",
        });
    };
    if pkg.is_empty() || pkg == "." || pkg == ".." {
        return Err(AssetPathError::InvalidPackageUri {
            raw: raw.to_string(),
            reason: "package name must be non-empty and not '.' or '..'",
        });
    }
    if !pkg
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(AssetPathError::InvalidPackageUri {
            raw: raw.to_string(),
            reason: "package name contains invalid characters",
        });
    }
    if rel.is_empty() {
        return Err(AssetPathError::InvalidPackageUri {
            raw: raw.to_string(),
            reason: "missing relative path after package name",
        });
    }
    Ok((pkg, rel))
}

/// Resolve a URDF/MJCF asset reference (`package://pkg/rel` or relative path)
/// strictly inside caller-supplied roots.
///
/// Path traversal (`..`), absolute paths, backslashes, drive prefixes, and NUL
/// bytes are ALWAYS refused — even when `allow_unresolved_packages` is `true`.
pub fn resolve_asset_uri(
    uri: &str,
    base_dir: Option<&Path>,
    subdir: Option<&str>,
    package_roots: &BTreeMap<String, PathBuf>,
    allow_unresolved_packages: bool,
) -> Result<ResolvedAssetPath, AssetPathError> {
    let trimmed = uri.trim();
    if trimmed.is_empty() {
        return Err(AssetPathError::Empty);
    }
    if let Some(after) = trimmed.strip_prefix("package://") {
        let (pkg, rel) = split_package_uri(trimmed, after)?;
        let normalized = validate_relative_asset_path(rel)?;
        if let Some(root) = package_roots.get(pkg) {
            let mut joined = root.clone();
            for seg in normalized.split('/') {
                joined.push(seg);
            }
            return Ok(ResolvedAssetPath {
                normalized_relative: normalized,
                package: Some(pkg.to_string()),
                resolved: joined,
                unresolved_package: false,
            });
        }
        if allow_unresolved_packages {
            return Ok(ResolvedAssetPath {
                normalized_relative: normalized.clone(),
                package: Some(pkg.to_string()),
                resolved: PathBuf::from(format!("package://{pkg}/{normalized}")),
                unresolved_package: true,
            });
        }
        return Err(AssetPathError::UnknownPackage {
            package: pkg.to_string(),
            raw: trimmed.to_string(),
        });
    }
    if let Some((scheme, _)) = trimmed.split_once("://") {
        return Err(AssetPathError::UnsupportedScheme {
            scheme: scheme.to_string(),
            raw: trimmed.to_string(),
        });
    }
    let clean_rel = validate_relative_asset_path(trimmed)?;
    let clean_sub = match subdir {
        Some(s) => validate_asset_subdir(s)?,
        None => None,
    };
    let normalized = match clean_sub {
        Some(sub) => format!("{sub}/{clean_rel}"),
        None => clean_rel,
    };
    let mut resolved = base_dir.map_or_else(PathBuf::new, Path::to_path_buf);
    for seg in normalized.split('/') {
        resolved.push(seg);
    }
    Ok(ResolvedAssetPath {
        normalized_relative: normalized,
        package: None,
        resolved,
        unresolved_package: false,
    })
}

/// Explicit opt-in helper that builds a deterministic `package_name -> root` map
/// from a caller-provided colon-delimited (`std::env::split_paths`) ROS path list
/// such as `AMENT_PREFIX_PATH` or `ROS_PACKAGE_PATH`.
///
/// The parsers never call this implicitly; callers must explicitly read the
/// environment and pass the resulting map when ROS discovery is desired.
#[must_use]
pub fn package_roots_from_path_list(
    path_list: &std::ffi::OsStr,
    ament_share_layout: bool,
) -> BTreeMap<String, PathBuf> {
    let mut map = BTreeMap::new();
    for entry in std::env::split_paths(path_list) {
        let search_dir = if ament_share_layout {
            entry.join("share")
        } else {
            entry
        };
        if let Ok(read_dir) = std::fs::read_dir(&search_dir) {
            let mut candidates: Vec<(String, PathBuf)> = Vec::new();
            for item in read_dir.flatten() {
                let path = item.path();
                if path.is_dir()
                    && let Some(name) = item.file_name().to_str()
                {
                    candidates.push((name.to_string(), path));
                }
            }
            candidates.sort_by(|a, b| a.0.cmp(&b.0));
            for (name, path) in candidates {
                map.entry(name).or_insert(path);
            }
        }
    }
    map
}

// ---------------------------------------------------------------------------
// Bounded pure-Rust STORED .mjz / .zip bundle unpacker
// ---------------------------------------------------------------------------

/// Limits applied when unpacking an untrusted `.mjz` / `.zip` archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZipReadLimits {
    /// Maximum number of entries allowed in the archive.
    pub max_entries: usize,
    /// Maximum total bytes across all extracted entries.
    pub max_total_bytes: usize,
}

impl Default for ZipReadLimits {
    fn default() -> Self {
        Self {
            max_entries: DEFAULT_MAX_ZIP_ENTRIES,
            max_total_bytes: DEFAULT_MAX_ZIP_TOTAL_BYTES,
        }
    }
}

/// Refusal from the bounded pure-Rust STORED ZIP reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZipReadError {
    /// Archive structure was truncated or carried an invalid signature.
    Malformed(&'static str),
    /// Entry used a compression method other than `0` (`STORED`).
    UnsupportedCompression {
        /// Entry name.
        entry: String,
        /// ZIP compression method ID.
        method: u16,
    },
    /// Entry path failed quarantine validation (e.g. zip-slip `..` or absolute path).
    UnsafePath {
        /// Entry name.
        entry: String,
        /// Underlying path refusal.
        source: AssetPathError,
    },
    /// Duplicate normalized entry path.
    DuplicateEntry {
        /// Duplicate normalized path.
        entry: String,
    },
    /// CRC-32 mismatch on extracted payload.
    CrcMismatch {
        /// Entry name.
        entry: String,
        /// Expected CRC-32 from header.
        expected: u32,
        /// Observed CRC-32 of payload bytes.
        actual: u32,
    },
    /// Archive exceeded configured entry or byte budget.
    ResourceBound {
        /// Bound name.
        what: &'static str,
        /// Configured ceiling.
        limit: usize,
    },
}

impl fmt::Display for ZipReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(msg) => write!(f, "malformed ZIP/MJZ archive: {msg}"),
            Self::UnsupportedCompression { entry, method } => write!(
                f,
                "ZIP/MJZ entry {entry:?} uses unsupported compression method {method} (only STORED=0 is built in)"
            ),
            Self::UnsafePath { entry, source } => {
                write!(f, "unsafe ZIP/MJZ entry path {entry:?}: {source}")
            }
            Self::DuplicateEntry { entry } => {
                write!(f, "duplicate ZIP/MJZ entry {entry:?}")
            }
            Self::CrcMismatch {
                entry,
                expected,
                actual,
            } => write!(
                f,
                "CRC-32 mismatch in ZIP/MJZ entry {entry:?}: expected {expected:#010x}, got {actual:#010x}"
            ),
            Self::ResourceBound { what, limit } => {
                write!(f, "ZIP/MJZ resource bound exceeded ({what} > {limit})")
            }
        }
    }
}

impl std::error::Error for ZipReadError {}

/// Unpack a pure-Rust `STORED` (method 0) `.mjz`/`.zip` archive into a
/// deterministic `BTreeMap<normalized_path, bytes>`, validating every entry
/// against zip-slip traversal, duplicate names, CRC-32, and size/count caps.
pub fn unpack_stored_zip(
    data: &[u8],
    limits: ZipReadLimits,
) -> Result<BTreeMap<String, Vec<u8>>, ZipReadError> {
    const EOCD_SIG: [u8; 4] = [0x50, 0x4B, 0x05, 0x06];
    const CD_SIG: [u8; 4] = [0x50, 0x4B, 0x01, 0x02];
    const LFH_SIG: [u8; 4] = [0x50, 0x4B, 0x03, 0x04];

    if data.len() < 22 {
        return Err(ZipReadError::Malformed("archive shorter than 22-byte EOCD"));
    }
    let min_eocd = data.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    for pos in (min_eocd..=data.len() - 22).rev() {
        if data[pos..pos + 4] == EOCD_SIG {
            let comment_len = read_u16_le(data, pos + 20)? as usize;
            if pos + 22 + comment_len == data.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let eocd = eocd_pos.ok_or(ZipReadError::Malformed("missing end-of-central-directory"))?;
    let entry_count = read_u16_le(data, eocd + 10)? as usize;
    if entry_count > limits.max_entries {
        return Err(ZipReadError::ResourceBound {
            what: "max_entries",
            limit: limits.max_entries,
        });
    }
    let cd_size = read_u32_le(data, eocd + 12)? as usize;
    let cd_offset = read_u32_le(data, eocd + 16)? as usize;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or(ZipReadError::Malformed("central directory offset overflow"))?;
    if cd_end > eocd {
        return Err(ZipReadError::Malformed(
            "central directory extends past EOCD",
        ));
    }

    let mut out = BTreeMap::new();
    let mut cursor = cd_offset;
    let mut total_bytes = 0usize;
    for _ in 0..entry_count {
        if cursor.saturating_add(46) > cd_end || data[cursor..cursor + 4] != CD_SIG {
            return Err(ZipReadError::Malformed("invalid central directory header"));
        }
        let flags = read_u16_le(data, cursor + 8)?;
        let method = read_u16_le(data, cursor + 10)?;
        let expected_crc = read_u32_le(data, cursor + 16)?;
        let comp_size = read_u32_le(data, cursor + 20)? as usize;
        let uncomp_size = read_u32_le(data, cursor + 24)? as usize;
        let name_len = read_u16_le(data, cursor + 28)? as usize;
        let extra_len = read_u16_le(data, cursor + 30)? as usize;
        let comment_len = read_u16_le(data, cursor + 32)? as usize;
        let local_offset = read_u32_le(data, cursor + 42)? as usize;

        let name_start = cursor + 46;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or(ZipReadError::Malformed("entry name length overflow"))?;
        let next_cursor = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .ok_or(ZipReadError::Malformed("central directory header overflow"))?;
        if next_cursor > cd_end {
            return Err(ZipReadError::Malformed(
                "central directory entry truncated",
            ));
        }
        let raw_name = core::str::from_utf8(&data[name_start..name_end])
            .map_err(|_| ZipReadError::Malformed("entry filename is not valid UTF-8"))?;
        cursor = next_cursor;

        if flags & 0x0001 != 0 {
            return Err(ZipReadError::Malformed("encrypted entries are refused"));
        }
        // Directory placeholder entry (trailing '/').
        if raw_name.ends_with('/') {
            let trimmed = raw_name.trim_end_matches('/');
            if !trimmed.is_empty() {
                let _ = validate_relative_asset_path(trimmed).map_err(|source| {
                    ZipReadError::UnsafePath {
                        entry: raw_name.to_string(),
                        source,
                    }
                })?;
            }
            continue;
        }
        let normalized =
            validate_relative_asset_path(raw_name).map_err(|source| ZipReadError::UnsafePath {
                entry: raw_name.to_string(),
                source,
            })?;
        if method != 0 {
            return Err(ZipReadError::UnsupportedCompression {
                entry: normalized,
                method,
            });
        }
        if comp_size != uncomp_size {
            return Err(ZipReadError::Malformed(
                "STORED entry compressed and uncompressed sizes disagree",
            ));
        }
        total_bytes = total_bytes.saturating_add(uncomp_size);
        if total_bytes > limits.max_total_bytes {
            return Err(ZipReadError::ResourceBound {
                what: "max_total_bytes",
                limit: limits.max_total_bytes,
            });
        }
        if local_offset.saturating_add(30) > data.len()
            || data[local_offset..local_offset + 4] != LFH_SIG
        {
            return Err(ZipReadError::Malformed("invalid local file header"));
        }
        let lfh_name_len = read_u16_le(data, local_offset + 26)? as usize;
        let lfh_extra_len = read_u16_le(data, local_offset + 28)? as usize;
        let payload_start = local_offset
            .checked_add(30)
            .and_then(|v| v.checked_add(lfh_name_len))
            .and_then(|v| v.checked_add(lfh_extra_len))
            .ok_or(ZipReadError::Malformed("local header overflow"))?;
        let payload_end = payload_start
            .checked_add(comp_size)
            .ok_or(ZipReadError::Malformed("payload length overflow"))?;
        if payload_end > cd_offset {
            return Err(ZipReadError::Malformed("entry payload overlaps directory"));
        }
        let payload = &data[payload_start..payload_end];
        let actual_crc = crc32_ieee(payload);
        if actual_crc != expected_crc {
            return Err(ZipReadError::CrcMismatch {
                entry: normalized,
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        if out.contains_key(&normalized) {
            return Err(ZipReadError::DuplicateEntry { entry: normalized });
        }
        out.insert(normalized, payload.to_vec());
    }
    Ok(out)
}

fn read_u16_le(data: &[u8], offset: usize) -> Result<u16, ZipReadError> {
    let slice = data
        .get(offset..offset + 2)
        .ok_or(ZipReadError::Malformed("unexpected EOF reading u16"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(data: &[u8], offset: usize) -> Result<u32, ZipReadError> {
    let slice = data
        .get(offset..offset + 4)
        .ok_or(ZipReadError::Malformed("unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// IEEE 802.3 reflected CRC-32 (polynomial `0xEDB88320`).
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = 0_u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

// ---------------------------------------------------------------------------
// Content-addressed AssetCache (cf. MuJoCo user_cache.cc)
// ---------------------------------------------------------------------------

/// Refusal from [`AssetCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssetCacheError {
    /// Entry size exceeds total cache capacity, or pinned entries leave insufficient room.
    CapacityExceeded {
        /// Size of the requested entry (or retained pinned bytes).
        required_bytes: usize,
        /// Configured cache byte capacity.
        capacity_bytes: usize,
        /// Bytes currently held by pinned / model-referenced entries.
        pinned_bytes: usize,
    },
    /// Requested content digest is not present in the cache.
    NotFound {
        /// Missing BLAKE3 digest.
        hash: ContentHash,
    },
    /// Attempted to unpin an entry whose explicit pin count is already zero.
    NotPinned {
        /// Entry BLAKE3 digest.
        hash: ContentHash,
    },
}

impl fmt::Display for AssetCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CapacityExceeded {
                required_bytes,
                capacity_bytes,
                pinned_bytes,
            } => write!(
                f,
                "asset cache capacity exceeded: need {required_bytes} bytes with {pinned_bytes} bytes pinned in {capacity_bytes}-byte cache"
            ),
            Self::NotFound { hash } => write!(f, "asset {hash} not found in cache"),
            Self::NotPinned { hash } => write!(f, "asset {hash} is not pinned"),
        }
    }
}

impl std::error::Error for AssetCacheError {}

#[derive(Debug, Clone)]
struct CacheEntry {
    bytes: Arc<[u8]>,
    pin_count: usize,
    models: BTreeSet<String>,
    insert_seq: u64,
    last_access_seq: u64,
}

impl CacheEntry {
    fn is_evictable(&self) -> bool {
        self.pin_count == 0 && self.models.is_empty()
    }

    fn total_refs(&self) -> usize {
        self.pin_count.saturating_add(self.models.len())
    }
}

/// Deterministic content-addressed decoded-asset cache keyed by BLAKE3 [`ContentHash`].
///
/// Mirrors MuJoCo `mjCCache` (`user_cache.cc`) with a strict byte ceiling,
/// per-entry explicit pin counts and named-model ownership references, and
/// deterministic LRU eviction ordered by `(last_access_seq, insert_seq, hash)`.
#[derive(Debug, Clone)]
pub struct AssetCache {
    capacity_bytes: usize,
    used_bytes: usize,
    next_seq: u64,
    entries: BTreeMap<ContentHash, CacheEntry>,
    evictions: u64,
}

impl AssetCache {
    /// Construct an empty cache with the given hard capacity in bytes.
    #[must_use]
    pub const fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            used_bytes: 0,
            next_seq: 1,
            entries: BTreeMap::new(),
            evictions: 0,
        }
    }

    /// Configured maximum byte capacity.
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    /// Bytes currently resident across all cached entries (pinned + unpinned).
    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Bytes held by entries that currently cannot be evicted (`pin_count > 0` or model-owned).
    #[must_use]
    pub fn pinned_bytes(&self) -> usize {
        self.entries
            .values()
            .filter(|e| !e.is_evictable())
            .map(|e| e.bytes.len())
            .sum()
    }

    /// Number of unique content-addressed entries currently stored.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Total number of unpinned entries evicted since cache creation.
    #[must_use]
    pub const fn eviction_count(&self) -> u64 {
        self.evictions
    }

    /// Return `true` if `hash` is currently cached (does not bump LRU order).
    #[must_use]
    pub fn contains(&self, hash: ContentHash) -> bool {
        self.entries.contains_key(&hash)
    }

    /// Return total active references (`pin_count + referencing model count`), or `0` if absent.
    #[must_use]
    pub fn ref_count(&self, hash: ContentHash) -> usize {
        self.entries.get(&hash).map_or(0, CacheEntry::total_refs)
    }

    /// Insert bytes into the cache (initially unpinned). Deduplicates identical content.
    ///
    /// Evicts oldest unpinned entries as needed to stay within `capacity_bytes`.
    pub fn insert(&mut self, bytes: Vec<u8>) -> Result<ContentHash, AssetCacheError> {
        self.insert_inner(None, bytes)
    }

    /// Insert bytes owned by `model_name` (preventing eviction until [`Self::release_model`]
    /// removes the last owning model and no explicit pins remain).
    pub fn insert_for_model(
        &mut self,
        model_name: &str,
        bytes: Vec<u8>,
    ) -> Result<ContentHash, AssetCacheError> {
        self.insert_inner(Some(model_name), bytes)
    }

    fn insert_inner(
        &mut self,
        model_name: Option<&str>,
        bytes: Vec<u8>,
    ) -> Result<ContentHash, AssetCacheError> {
        let hash = hash_bytes(&bytes);
        let seq = self.bump_seq();
        if let Some(existing) = self.entries.get_mut(&hash) {
            existing.last_access_seq = seq;
            if let Some(model) = model_name {
                existing.models.insert(model.to_string());
            }
            return Ok(hash);
        }
        let len = bytes.len();
        if len > self.capacity_bytes {
            return Err(AssetCacheError::CapacityExceeded {
                required_bytes: len,
                capacity_bytes: self.capacity_bytes,
                pinned_bytes: self.pinned_bytes(),
            });
        }
        let target_used = self.capacity_bytes - len;
        let pinned = self.pinned_bytes();
        if pinned > target_used {
            return Err(AssetCacheError::CapacityExceeded {
                required_bytes: len,
                capacity_bytes: self.capacity_bytes,
                pinned_bytes: pinned,
            });
        }
        let _ = self.evict_down_to(target_used);
        let mut models = BTreeSet::new();
        if let Some(model) = model_name {
            models.insert(model.to_string());
        }
        self.entries.insert(
            hash,
            CacheEntry {
                bytes: Arc::from(bytes.into_boxed_slice()),
                pin_count: 0,
                models,
                insert_seq: seq,
                last_access_seq: seq,
            },
        );
        self.used_bytes += len;
        Ok(hash)
    }

    /// Retrieve cached bytes by digest, bumping its deterministic LRU sequence number.
    pub fn get(&mut self, hash: ContentHash) -> Option<Arc<[u8]>> {
        let seq = self.bump_seq();
        let entry = self.entries.get_mut(&hash)?;
        entry.last_access_seq = seq;
        Some(Arc::clone(&entry.bytes))
    }

    /// Increment the explicit pin count for `hash`, blocking LRU eviction.
    pub fn pin(&mut self, hash: ContentHash) -> Result<usize, AssetCacheError> {
        let entry = self
            .entries
            .get_mut(&hash)
            .ok_or(AssetCacheError::NotFound { hash })?;
        entry.pin_count = entry.pin_count.saturating_add(1);
        Ok(entry.total_refs())
    }

    /// Decrement the explicit pin count for `hash`.
    pub fn unpin(&mut self, hash: ContentHash) -> Result<usize, AssetCacheError> {
        let entry = self
            .entries
            .get_mut(&hash)
            .ok_or(AssetCacheError::NotFound { hash })?;
        if entry.pin_count == 0 {
            return Err(AssetCacheError::NotPinned { hash });
        }
        entry.pin_count -= 1;
        Ok(entry.total_refs())
    }

    /// Drop `model_name`'s reference from every cached entry.
    ///
    /// If `evict_orphaned` is `true`, entries whose total ref-count drops to zero
    /// are immediately removed (matching MuJoCo `mjCCache::RemoveModel`).
    /// Returns the number of entries removed.
    pub fn release_model(&mut self, model_name: &str, evict_orphaned: bool) -> usize {
        let mut to_remove = Vec::new();
        for (&hash, entry) in &mut self.entries {
            if entry.models.remove(model_name) && evict_orphaned && entry.is_evictable() {
                to_remove.push(hash);
            }
        }
        let mut removed = 0usize;
        for hash in to_remove {
            if let Some(entry) = self.entries.remove(&hash) {
                self.used_bytes = self.used_bytes.saturating_sub(entry.bytes.len());
                removed += 1;
            }
        }
        removed
    }

    /// Resize the cache capacity, deterministically evicting unpinned LRU entries.
    ///
    /// Refuses without mutating capacity if pinned entries exceed `new_capacity_bytes`.
    /// Returns the number of evicted entries.
    pub fn set_capacity(&mut self, new_capacity_bytes: usize) -> Result<usize, AssetCacheError> {
        let pinned = self.pinned_bytes();
        if pinned > new_capacity_bytes {
            return Err(AssetCacheError::CapacityExceeded {
                required_bytes: pinned,
                capacity_bytes: new_capacity_bytes,
                pinned_bytes: pinned,
            });
        }
        self.capacity_bytes = new_capacity_bytes;
        Ok(self.evict_down_to(new_capacity_bytes))
    }

    fn evict_down_to(&mut self, target_bytes: usize) -> usize {
        let mut evicted = 0usize;
        while self.used_bytes > target_bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.is_evictable())
                .min_by_key(|(h, e)| (e.last_access_seq, e.insert_seq, **h))
                .map(|(h, _)| *h);
            let Some(hash) = victim else {
                break;
            };
            if let Some(entry) = self.entries.remove(&hash) {
                self.used_bytes = self.used_bytes.saturating_sub(entry.bytes.len());
                self.evictions = self.evictions.saturating_add(1);
                evicted += 1;
            }
        }
        evicted
    }

    const fn bump_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        seq
    }
}
