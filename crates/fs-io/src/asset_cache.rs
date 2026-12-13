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

// ---------------------------------------------------------------------------
// Byte-deterministic STORED .mjz / .zip writer, bundler, and 4-candidate probe
// ---------------------------------------------------------------------------

/// Refusal from [`pack_stored_zip`] or [`pack_mjz_bundle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZipWriteError {
    /// An entry path failed quarantine relative-path validation (e.g. `..` or absolute).
    InvalidPath {
        /// Original offending path.
        path: String,
        /// Validation diagnostic.
        detail: String,
    },
    /// Two entries normalized to the same relative path.
    DuplicateEntry {
        /// Conflicting normalized path.
        entry: String,
    },
    /// Entry filename exceeded ZIP32 `u16::MAX` bytes.
    EntryNameTooLong {
        /// Offending entry path.
        entry: String,
        /// Byte length of the path.
        len: usize,
    },
    /// Entry count exceeded `limits.max_entries` or ZIP32 `u16::MAX`.
    TooManyEntries {
        /// Requested entry count.
        count: usize,
        /// Effective cap.
        max: usize,
    },
    /// Archive payload or offset exceeded `limits.max_total_bytes` or ZIP32 `u32::MAX`.
    SizeOverflow {
        /// Stage or field that overflowed.
        what: &'static str,
    },
    /// Invalid MJCF XML or entry filename when bundling `.mjz`.
    InvalidBundle {
        /// Diagnostic reason.
        reason: &'static str,
    },
}

impl fmt::Display for ZipWriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath { path, detail } => {
                write!(f, "invalid zip entry path {path:?}: {detail}")
            }
            Self::DuplicateEntry { entry } => write!(f, "duplicate zip entry {entry:?}"),
            Self::EntryNameTooLong { entry, len } => {
                write!(f, "zip entry name {entry:?} too long ({len} bytes)")
            }
            Self::TooManyEntries { count, max } => {
                write!(f, "too many zip entries: {count} exceeds limit {max}")
            }
            Self::SizeOverflow { what } => write!(f, "zip size/offset overflow in {what}"),
            Self::InvalidBundle { reason } => write!(f, "invalid .mjz bundle: {reason}"),
        }
    }
}

impl std::error::Error for ZipWriteError {}

/// Pack a deterministic, pure-Rust `STORED` (method 0) `.mjz`/`.zip` archive from
/// relative paths and payloads, validating every path against zip-slip traversal and
/// enforcing `limits` and ZIP32 bounds.
///
/// Timestamps are fixed to zero and entries are emitted in canonical lexicographic path
/// order so identical inputs produce bit-identical archives across runs and hosts.
/// Round-trips losslessly through [`unpack_stored_zip`].
///
/// # Errors
/// Refuses invalid or duplicate normalized paths, oversized entry counts/names, or
/// total payloads exceeding `limits.max_total_bytes` / `u32::MAX`.
pub fn pack_stored_zip(
    entries: &BTreeMap<String, Vec<u8>>,
    limits: ZipReadLimits,
) -> Result<Vec<u8>, ZipWriteError> {
    let max_entries = limits.max_entries.min(usize::from(u16::MAX));
    if entries.len() > max_entries {
        return Err(ZipWriteError::TooManyEntries {
            count: entries.len(),
            max: max_entries,
        });
    }

    let mut normalized: BTreeMap<String, &[u8]> = BTreeMap::new();
    let mut total_payload_bytes = 0usize;
    for (raw_name, data) in entries {
        let norm =
            validate_relative_asset_path(raw_name).map_err(|e| ZipWriteError::InvalidPath {
                path: raw_name.clone(),
                detail: e.to_string(),
            })?;
        if norm.len() > usize::from(u16::MAX) {
            let norm_len = norm.len();
            return Err(ZipWriteError::EntryNameTooLong {
                entry: norm,
                len: norm_len,
            });
        }
        total_payload_bytes = total_payload_bytes
            .checked_add(data.len())
            .ok_or(ZipWriteError::SizeOverflow {
                what: "total_payload_bytes",
            })?;
        if total_payload_bytes > limits.max_total_bytes {
            return Err(ZipWriteError::SizeOverflow {
                what: "limits.max_total_bytes",
            });
        }
        if normalized.insert(norm.clone(), data.as_slice()).is_some() {
            return Err(ZipWriteError::DuplicateEntry { entry: norm });
        }
    }

    struct CentralRecord<'a> {
        name: &'a str,
        offset: u32,
        crc: u32,
        len: u32,
    }

    let mut out = Vec::with_capacity(total_payload_bytes.saturating_add(entries.len() * 128 + 32));
    let mut records = Vec::with_capacity(normalized.len());

    for (name, data) in &normalized {
        let offset =
            u32::try_from(out.len()).map_err(|_| ZipWriteError::SizeOverflow {
                what: "local_header_offset",
            })?;
        let len = u32::try_from(data.len()).map_err(|_| ZipWriteError::SizeOverflow {
            what: "entry_payload_len",
        })?;
        let name_len =
            u16::try_from(name.len()).map_err(|_| ZipWriteError::EntryNameTooLong {
                entry: name.clone(),
                len: name.len(),
            })?;
        let crc = crc32_ieee(data);

        // 30-byte Local File Header + filename + raw STORED payload.
        out.extend_from_slice(&[0x50, 0x4B, 0x03, 0x04]); // LFH signature
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed: 2.0
        out.extend_from_slice(&0u16.to_le_bytes()); // general purpose flags
        out.extend_from_slice(&0u16.to_le_bytes()); // compression method: STORED
        out.extend_from_slice(&[0u8; 4]); // fixed zero DOS time/date (deterministic)
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra field length
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);

        records.push(CentralRecord {
            name: name.as_str(),
            offset,
            crc,
            len,
        });
    }

    let cd_start = u32::try_from(out.len()).map_err(|_| ZipWriteError::SizeOverflow {
        what: "central_directory_offset",
    })?;
    for rec in &records {
        let name_len = u16::try_from(rec.name.len()).expect("validated above");
        // 46-byte Central Directory File Header + filename.
        out.extend_from_slice(&[0x50, 0x4B, 0x01, 0x02]); // CD signature
        out.extend_from_slice(&20u16.to_le_bytes()); // version made by
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // STORED
        out.extend_from_slice(&[0u8; 4]); // fixed zero DOS time/date
        out.extend_from_slice(&rec.crc.to_le_bytes());
        out.extend_from_slice(&rec.len.to_le_bytes());
        out.extend_from_slice(&rec.len.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&[0u8; 8]); // extra(2)+comment(2)+disk(2)+internal(2)
        out.extend_from_slice(&[0u8; 4]); // external attrs
        out.extend_from_slice(&rec.offset.to_le_bytes());
        out.extend_from_slice(rec.name.as_bytes());
    }
    let cd_end = u32::try_from(out.len()).map_err(|_| ZipWriteError::SizeOverflow {
        what: "central_directory_end",
    })?;
    let cd_len = cd_end - cd_start;
    let count_u16 = u16::try_from(records.len()).expect("validated above");

    // 22-byte End of Central Directory record.
    out.extend_from_slice(&[0x50, 0x4B, 0x05, 0x06]);
    out.extend_from_slice(&[0u8; 4]); // disk numbers
    out.extend_from_slice(&count_u16.to_le_bytes());
    out.extend_from_slice(&count_u16.to_le_bytes());
    out.extend_from_slice(&cd_len.to_le_bytes());
    out.extend_from_slice(&cd_start.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment length

    Ok(out)
}

/// One external asset (mesh, texture, heightfield, skin, etc.) to embed into a
/// self-contained `.mjz` robot bundle via [`pack_mjz_bundle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MjzBundleAsset {
    /// Original `file="..."` reference as authored in the MJCF XML.
    pub original_ref: String,
    /// Raw asset payload bytes.
    pub bytes: Vec<u8>,
}

/// Receipt emitted by [`pack_mjz_bundle`] documenting canonical entry path,
/// rewritten asset paths, deduplication, and total archived size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MjzPackReceipt {
    /// Normalized root MJCF XML path stored in the archive (e.g. `"model.xml"`).
    pub entry_xml_path: String,
    /// Map from each authored `original_ref` to its sanitized archive-relative path.
    pub rewritten_refs: BTreeMap<String, String>,
    /// Number of unique assets archived (after BLAKE3 content deduplication).
    pub unique_assets: usize,
    /// Number of duplicate-content asset references deduplicated to an existing archive entry.
    pub deduplicated_refs: usize,
    /// Number of filename collisions disambiguated with deterministic `_N` suffixes.
    pub renamed_collisions: usize,
    /// Total entries written into the `.mjz` archive (XML + unique assets).
    pub entry_count: usize,
    /// Final `.mjz` archive byte length.
    pub archive_bytes: usize,
}

fn sanitize_mjz_asset_basename(raw_ref: &str) -> String {
    let trimmed = raw_ref.trim();
    // Strip URI scheme if present (e.g. `package://pkg/meshes/foo.stl` -> `foo.stl`).
    let tail = trimmed
        .rsplit(['/', '\\', ':'])
        .find(|seg| !seg.is_empty() && *seg != "." && *seg != "..")
        .unwrap_or("asset.bin");
    let mut clean = String::with_capacity(tail.len());
    for ch in tail.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            clean.push(ch);
        } else {
            clean.push('_');
        }
    }
    let clean = clean.trim_matches('.').to_string();
    if clean.is_empty() {
        "asset.bin".to_string()
    } else {
        clean
    }
}

fn split_filename_stem_ext(filename: &str) -> (&str, &str) {
    match filename.rfind('.') {
        Some(dot) if dot > 0 => (&filename[..dot], &filename[dot..]),
        _ => (filename, ""),
    }
}

fn rewrite_xml_file_attributes(xml: &str, mapping: &BTreeMap<String, String>) -> String {
    if mapping.is_empty() {
        return xml.to_string();
    }
    let mut out = String::with_capacity(xml.len() + 64);
    let bytes = xml.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        // Look for `file=` preceded by XML whitespace (or start of attribute token).
        if i + 6 <= bytes.len()
            && &bytes[i..i + 5] == b"file="
            && (i == 0 || bytes[i - 1].is_ascii_whitespace())
            && (bytes[i + 5] == b'"' || bytes[i + 5] == b'\'')
        {
            let quote = bytes[i + 5];
            let val_start = i + 6;
            if let Some(rel_end) = bytes[val_start..].iter().position(|&b| b == quote) {
                let val_end = val_start + rel_end;
                let orig = &xml[val_start..val_end];
                out.push_str("file=");
                out.push(quote as char);
                if let Some(rewritten) = mapping.get(orig) {
                    out.push_str(rewritten);
                } else {
                    out.push_str(orig);
                }
                out.push(quote as char);
                i = val_end + 1;
                continue;
            }
        }
        let ch = xml[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Package an MJCF XML document and its referenced binary assets into a self-contained,
/// byte-deterministic STORED `.mjz` archive.
///
/// - Sanitizes every asset reference into `assets/<basename>` (stripping `../`, absolute
///   prefixes, and `package://` URIs).
/// - Deduplicates byte-identical assets via BLAKE3 (`fs_blake3::hash_bytes`).
/// - Disambiguates filename collisions deterministically (`foo.stl` -> `foo_1.stl`, ...).
/// - Rewrites matching `file="..."` / `file='...'` attributes in `mjcf_xml` to point at
///   their archived relative paths.
///
/// # Errors
/// Refuses empty XML, non-`.xml` or invalid `entry_xml_name`, or archives violating
/// `limits`.
pub fn pack_mjz_bundle(
    entry_xml_name: &str,
    mjcf_xml: &str,
    assets: &[MjzBundleAsset],
    limits: ZipReadLimits,
) -> Result<(Vec<u8>, MjzPackReceipt), ZipWriteError> {
    if mjcf_xml.trim().is_empty() {
        return Err(ZipWriteError::InvalidBundle {
            reason: "mjcf_xml must be non-empty",
        });
    }
    let entry_xml_path =
        validate_relative_asset_path(entry_xml_name).map_err(|e| ZipWriteError::InvalidPath {
            path: entry_xml_name.to_string(),
            detail: e.to_string(),
        })?;
    if !entry_xml_path.to_ascii_lowercase().ends_with(".xml") {
        return Err(ZipWriteError::InvalidBundle {
            reason: "entry_xml_name must end with .xml",
        });
    }

    let mut archive_entries: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut hash_to_path: BTreeMap<ContentHash, String> = BTreeMap::new();
    let mut rewritten_refs: BTreeMap<String, String> = BTreeMap::new();
    let mut deduplicated_refs = 0usize;
    let mut renamed_collisions = 0usize;

    for asset in assets {
        let hash = hash_bytes(&asset.bytes);
        if let Some(prev_path) = rewritten_refs.get(&asset.original_ref) {
            let prev_hash = archive_entries
                .get(prev_path)
                .map(|b| hash_bytes(b));
            if prev_hash == Some(hash) {
                deduplicated_refs += 1;
                continue;
            }
            return Err(ZipWriteError::DuplicateEntry {
                entry: asset.original_ref.clone(),
            });
        }
        if let Some(existing) = hash_to_path.get(&hash) {
            rewritten_refs.insert(asset.original_ref.clone(), existing.clone());
            deduplicated_refs += 1;
            continue;
        }

        let base = sanitize_mjz_asset_basename(&asset.original_ref);
        let mut candidate = format!("assets/{base}");
        if archive_entries.contains_key(&candidate) || candidate == entry_xml_path {
            let (stem, ext) = split_filename_stem_ext(&base);
            let mut suffix = 1usize;
            loop {
                let alt = format!("assets/{stem}_{suffix}{ext}");
                if !archive_entries.contains_key(&alt) && alt != entry_xml_path {
                    candidate = alt;
                    renamed_collisions += 1;
                    break;
                }
                suffix += 1;
            }
        }
        hash_to_path.insert(hash, candidate.clone());
        rewritten_refs.insert(asset.original_ref.clone(), candidate.clone());
        archive_entries.insert(candidate, asset.bytes.clone());
    }

    let unique_assets = archive_entries.len();
    let rewritten_xml = rewrite_xml_file_attributes(mjcf_xml, &rewritten_refs);
    archive_entries.insert(entry_xml_path.clone(), rewritten_xml.into_bytes());
    let entry_count = archive_entries.len();

    let archive = pack_stored_zip(&archive_entries, limits)?;
    let receipt = MjzPackReceipt {
        entry_xml_path,
        rewritten_refs,
        unique_assets,
        deduplicated_refs,
        renamed_collisions,
        entry_count,
        archive_bytes: archive.len(),
    };
    Ok((archive, receipt))
}

/// Refusal from [`resolve_mjz_entry_xml`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MjzEntryError {
    /// Archive contained no `.xml` files.
    NotFound,
    /// Multiple `.xml` files matched with no canonical entry winner.
    Ambiguous {
        /// Sorted candidate `.xml` entry paths.
        candidates: Vec<String>,
    },
}

impl fmt::Display for MjzEntryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound => write!(f, "no .xml entry found in .mjz archive"),
            Self::Ambiguous { candidates } => {
                write!(f, "ambiguous .mjz entry xml candidates: {candidates:?}")
            }
        }
    }
}

impl std::error::Error for MjzEntryError {}

/// Resolve the canonical root MJCF XML entry inside an unpacked `.mjz` archive using
/// MuJoCo's 4-candidate probe order (fail-closed on ambiguity):
///
/// 1. Exact root `"model.xml"`.
/// 2. Exact root `"<archive_stem>.xml"` when `archive_stem` is supplied (e.g. `"panda"`
///    for `panda.mjz`).
/// 3. Unambiguous single top-level (no `/`) `.xml` file.
/// 4. Unambiguous single `.xml` file anywhere in the archive.
///
/// # Errors
/// Returns [`MjzEntryError::NotFound`] if no `.xml` entry exists, or
/// [`MjzEntryError::Ambiguous`] if multiple candidates remain tied.
pub fn resolve_mjz_entry_xml<'a>(
    entries: &'a BTreeMap<String, Vec<u8>>,
    archive_stem: Option<&str>,
) -> Result<(&'a str, &'a [u8]), MjzEntryError> {
    if let Some((k, v)) = entries.get_key_value("model.xml") {
        return Ok((k.as_str(), v.as_slice()));
    }
    if let Some(stem) = archive_stem {
        let stem_trimmed = stem.trim();
        if !stem_trimmed.is_empty() {
            let candidate = format!("{stem_trimmed}.xml");
            if let Some((k, v)) = entries.get_key_value(&candidate) {
                return Ok((k.as_str(), v.as_slice()));
            }
        }
    }
    let root_xmls: Vec<(&'a str, &'a [u8])> = entries
        .iter()
        .filter(|(k, _)| !k.contains('/') && k.to_ascii_lowercase().ends_with(".xml"))
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    if root_xmls.len() == 1 {
        return Ok(root_xmls[0]);
    }
    if root_xmls.len() > 1 {
        return Err(MjzEntryError::Ambiguous {
            candidates: root_xmls.into_iter().map(|(k, _)| k.to_string()).collect(),
        });
    }
    let all_xmls: Vec<(&'a str, &'a [u8])> = entries
        .iter()
        .filter(|(k, _)| k.to_ascii_lowercase().ends_with(".xml"))
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    match all_xmls.len() {
        0 => Err(MjzEntryError::NotFound),
        1 => Ok(all_xmls[0]),
        _ => Err(MjzEntryError::Ambiguous {
            candidates: all_xmls.into_iter().map(|(k, _)| k.to_string()).collect(),
        }),
    }
}

#[cfg(test)]
mod mjz_writer_tests {
    use super::*;

    #[test]
    fn pack_mjz_bundle_sanitizes_dedups_resolves_collisions_and_roundtrips() {
        let xml = r#"<mujoco model="demo">
  <asset>
    <mesh name="m1" file="../outside/link.stl"/>
    <mesh name="m2" file="/abs/path/link.stl"/>
    <mesh name="m3" file="package://robot/meshes/link.stl"/>
    <texture name="t1" type="2d" file='textures/wood.png'/>
  </asset>
  <worldbody><body name="b"/></worldbody>
</mujoco>"#;

        let mesh_a = b"SOLID_MESH_A_BYTES".to_vec();
        let mesh_b = b"SOLID_MESH_B_DIFFERENT".to_vec();
        let tex = b"PNG_BYTES".to_vec();

        let assets = vec![
            MjzBundleAsset {
                original_ref: "../outside/link.stl".to_string(),
                bytes: mesh_a.clone(),
            },
            // Different payload with colliding basename -> renamed deterministically to link_1.stl!
            MjzBundleAsset {
                original_ref: "/abs/path/link.stl".to_string(),
                bytes: mesh_b.clone(),
            },
            // Identical payload to mesh_a -> deduplicated to assets/link.stl!
            MjzBundleAsset {
                original_ref: "package://robot/meshes/link.stl".to_string(),
                bytes: mesh_a.clone(),
            },
            MjzBundleAsset {
                original_ref: "textures/wood.png".to_string(),
                bytes: tex.clone(),
            },
        ];

        let (bytes_1, rec) =
            pack_mjz_bundle("model.xml", xml, &assets, ZipReadLimits::default()).unwrap();
        let (bytes_2, _) =
            pack_mjz_bundle("model.xml", xml, &assets, ZipReadLimits::default()).unwrap();
        assert_eq!(bytes_1, bytes_2, ".mjz encoding must be bit-deterministic");

        assert_eq!(rec.entry_xml_path, "model.xml");
        assert_eq!(rec.unique_assets, 3);
        assert_eq!(rec.deduplicated_refs, 1);
        assert_eq!(rec.renamed_collisions, 1);
        assert_eq!(rec.entry_count, 4);
        assert_eq!(rec.rewritten_refs["../outside/link.stl"], "assets/link.stl");
        assert_eq!(
            rec.rewritten_refs["/abs/path/link.stl"],
            "assets/link_1.stl"
        );
        assert_eq!(
            rec.rewritten_refs["package://robot/meshes/link.stl"],
            "assets/link.stl"
        );
        assert_eq!(rec.rewritten_refs["textures/wood.png"], "assets/wood.png");

        // Round-trip through unpack_stored_zip + 4-candidate probe.
        let unpacked = unpack_stored_zip(&bytes_1, ZipReadLimits::default()).unwrap();
        assert_eq!(unpacked.len(), 4);
        assert_eq!(unpacked["assets/link.stl"], mesh_a);
        assert_eq!(unpacked["assets/link_1.stl"], mesh_b);
        assert_eq!(unpacked["assets/wood.png"], tex);

        let (entry_name, entry_bytes) = resolve_mjz_entry_xml(&unpacked, Some("other")).unwrap();
        assert_eq!(entry_name, "model.xml");
        let rewritten = std::str::from_utf8(entry_bytes).unwrap();
        assert!(rewritten.contains(r#"file="assets/link.stl""#));
        assert!(rewritten.contains(r#"file="assets/link_1.stl""#));
        assert!(rewritten.contains("file='assets/wood.png'"));
        assert!(!rewritten.contains("../outside"));
        assert!(!rewritten.contains("package://"));
    }

    #[test]
    fn resolve_mjz_entry_xml_follows_four_candidate_probe_and_refuses_ambiguity() {
        // Candidate 2: <stem>.xml wins over another root xml.
        let mut entries = BTreeMap::new();
        entries.insert("panda.xml".to_string(), b"<mujoco/>".to_vec());
        entries.insert("include_hand.xml".to_string(), b"<mujocoinclude/>".to_vec());
        let (name, _) = resolve_mjz_entry_xml(&entries, Some("panda")).unwrap();
        assert_eq!(name, "panda.xml");

        // Without matching stem, 2 root xmls fail closed as Ambiguous.
        let err = resolve_mjz_entry_xml(&entries, Some("other")).unwrap_err();
        assert!(matches!(err, MjzEntryError::Ambiguous { candidates } if candidates.len() == 2));

        // Candidate 4: single nested xml resolves cleanly.
        let mut nested = BTreeMap::new();
        nested.insert("sub/robot.xml".to_string(), b"<mujoco/>".to_vec());
        let (name_n, _) = resolve_mjz_entry_xml(&nested, None).unwrap();
        assert_eq!(name_n, "sub/robot.xml");

        // Reject zip-slip paths in pack_stored_zip.
        let mut bad = BTreeMap::new();
        bad.insert("../evil.xml".to_string(), b"<mujoco/>".to_vec());
        assert!(matches!(
            pack_stored_zip(&bad, ZipReadLimits::default()),
            Err(ZipWriteError::InvalidPath { .. })
        ));

        // Conflicting duplicate original_ref with different payloads fails closed.
        let conflicting = vec![
            MjzBundleAsset {
                original_ref: "meshes/part.stl".to_string(),
                bytes: b"A".to_vec(),
            },
            MjzBundleAsset {
                original_ref: "meshes/part.stl".to_string(),
                bytes: b"B".to_vec(),
            },
        ];
        assert!(matches!(
            pack_mjz_bundle("model.xml", "<mujoco/>", &conflicting, ZipReadLimits::default()),
            Err(ZipWriteError::DuplicateEntry { ref entry }) if entry == "meshes/part.stl"
        ));
    }

    #[test]
    fn q4_compiled_cache_5b6b588_aspect_ratio_noncollision_and_8563410_needhull_skip() {
        // 1. MuJoCo 5b6b588: two open tubes with identical mesh source hash & cell_counts
        //    but different non-uniform aspect ratios (flat [1, 1, 0.2] vs tall [1, 1, 2.0])
        //    MUST produce distinct FCM cache keys (zero false collision)!
        let src_hash = hash_bytes(b"open-tube-mesh");
        let k_flat = CompiledFlexFcmCacheKey::from_extents(src_hash, [4, 4, 4], 1, [1.0, 1.0, 0.2]);
        let k_tall = CompiledFlexFcmCacheKey::from_extents(src_hash, [4, 4, 4], 1, [1.0, 1.0, 2.0]);
        assert_ne!(k_flat.content_hash(), k_tall.content_hash());
        // Uniformly scaled copy ([2, 2, 0.4]) shares identical aspect ratio with [1, 1, 0.2]!
        let k_flat_2x =
            CompiledFlexFcmCacheKey::from_extents(src_hash, [4, 4, 4], 1, [2.0, 2.0, 0.4]);
        assert_eq!(k_flat.content_hash(), k_flat_2x.content_hash());

        // 2. MuJoCo 8563410: visual-only mesh (`need_hull == false`) skips convex-hull build
        //    entirely, while colliding mesh (`need_hull == true`) compiles & caches the hull!
        let mut cache = CompiledAssetCache::new(1024 * 1024);
        let mut hull_builds = 0usize;
        let vis_key = CompiledMeshCacheKey::new(
            src_hash,
            [1.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            None,
            false,
            false,
        );
        let vis_entry = cache.get_or_compile_mesh(
            &vis_key,
            || vec![[0.0; 3]; 10],
            || {
                hull_builds += 1;
                vec![[0.0; 3]; 4]
            },
        );
        assert_eq!(hull_builds, 0, "visual-only mesh (need_hull=false) must skip hull build");
        assert!(vis_entry.hull_vertices.is_none());

        let col_key = CompiledMeshCacheKey::new(
            src_hash,
            [1.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            Some(64),
            true,
            false,
        );
        let col_entry_1 = cache.get_or_compile_mesh(
            &col_key,
            || vec![[0.0; 3]; 10],
            || {
                hull_builds += 1;
                vec![[1.0; 3]; 4]
            },
        );
        assert_eq!(hull_builds, 1);
        assert!(col_entry_1.hull_vertices.is_some());
        // Second lookup with identical key hits cache with ZERO rebuild!
        let _col_entry_2 = cache.get_or_compile_mesh(
            &col_key,
            || panic!("must hit cache"),
            || {
                hull_builds += 1;
                vec![]
            },
        );
        assert_eq!(hull_builds, 1);
        assert_eq!(cache.mesh_hits(), 1);

        // 3. Discriminant check: max_hull_vert None != Some(0).
        let k_none = CompiledMeshCacheKey::new(
            src_hash,
            [1.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            None,
            true,
            false,
        );
        let k_zero = CompiledMeshCacheKey::new(
            src_hash,
            [1.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            Some(0),
            true,
            false,
        );
        assert_ne!(k_none.content_hash(), k_zero.content_hash());

        // 4. Disabled cache (`max_bytes == 0`) stores nothing even for empty entries,
        //    and small byte cap enforces cross-eviction between meshes and FCM payloads.
        let mut disabled = CompiledAssetCache::new(0);
        let _ = disabled.get_or_compile_mesh(&vis_key, Vec::new, Vec::new);
        let _ = disabled.get_or_compute_fcm(&k_flat, Vec::new);
        assert_eq!(disabled.mesh_count(), 0);
        assert_eq!(disabled.fcm_count(), 0);
        assert_eq!(disabled.used_bytes(), 0);

        let mut tight = CompiledAssetCache::new(128);
        let _ = tight.get_or_compile_mesh(&vis_key, || vec![[0.0; 3]; 4], Vec::new); // 96 bytes
        assert_eq!(tight.mesh_count(), 1);
        assert_eq!(tight.used_bytes(), 96);
        let _ = tight.get_or_compute_fcm(&k_flat, || vec![1.0; 12]); // 96 bytes -> must evict mesh!
        assert_eq!(tight.mesh_count(), 0);
        assert_eq!(tight.fcm_count(), 1);
        assert!(tight.used_bytes() <= 128);
    }
}

// ============================================================================
// Typed Compiled Mesh & FCM Flex Cache (`Q4`: MuJoCo 4421b70, 8563410, 5b6b588)
// ============================================================================

#[inline]
fn quantize_1e9(val: f64) -> u64 {
    if !val.is_finite() {
        return u64::MAX;
    }
    let scaled = (val * 1.0e9).round();
    if scaled <= 0.0 {
        0
    } else if scaled >= (u64::MAX as f64) {
        u64::MAX - 1
    } else {
        scaled as u64
    }
}

/// Compute the canonical BLAKE3 [`ContentHash`] of a raw asset byte slice.
#[must_use]
pub fn hash_asset_bytes(bytes: &[u8]) -> ContentHash {
    hash_bytes(bytes)
}

/// Compute the canonical BLAKE3 [`ContentHash`] of raw 3D mesh vertices, canonicalizing
/// `-0.0` to `+0.0` for bit-exact cache keys across platforms.
#[must_use]
pub fn hash_mesh_vertices(vertices: &[[f64; 3]]) -> ContentHash {
    let mut buf = Vec::with_capacity(16 + vertices.len() * 24);
    buf.extend_from_slice(b"fs-io::verts-v1:");
    buf.extend_from_slice(&(vertices.len() as u64).to_le_bytes());
    for v in vertices {
        for &c in v {
            let bits = if c == 0.0 { 0.0_f64.to_bits() } else { c.to_bits() };
            buf.extend_from_slice(&bits.to_le_bytes());
        }
    }
    hash_bytes(&buf)
}

/// Typed content-addressed cache key for compiled mesh geometry (`4421b70`, `8563410`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledMeshCacheKey {
    /// BLAKE3 hash of raw source mesh bytes.
    pub source_hash: ContentHash,
    /// Quantized `(sx, sy, sz)` scale bits.
    pub scale_bits: [u64; 3],
    /// Quantized `refpos` bits.
    pub refpos_bits: [u64; 3],
    /// Quantized `refquat` bits.
    pub refquat_bits: [u64; 4],
    /// Optional convex hull vertex cap (`maxhullvert`).
    pub max_hull_vert: Option<usize>,
    /// Whether this mesh participates in collision/inertia requiring convex hull build (`8563410`).
    pub need_hull: bool,
    /// Whether this mesh participates in SDF collision (`8563410`).
    pub need_sdf: bool,
}

impl CompiledMeshCacheKey {
    /// Construct a deterministic [`CompiledMeshCacheKey`] canonicalizing `-0.0` to `+0.0`.
    #[must_use]
    pub fn new(
        source_hash: ContentHash,
        scale: [f64; 3],
        refpos: [f64; 3],
        refquat: [f64; 4],
        max_hull_vert: Option<usize>,
        need_hull: bool,
        need_sdf: bool,
    ) -> Self {
        let canon = |x: f64| -> u64 { if x == 0.0 { 0.0_f64.to_bits() } else { x.to_bits() } };
        Self {
            source_hash,
            scale_bits: [canon(scale[0]), canon(scale[1]), canon(scale[2])],
            refpos_bits: [canon(refpos[0]), canon(refpos[1]), canon(refpos[2])],
            refquat_bits: [
                canon(refquat[0]),
                canon(refquat[1]),
                canon(refquat[2]),
                canon(refquat[3]),
            ],
            max_hull_vert,
            need_hull,
            need_sdf,
        }
    }

    /// Deterministic BLAKE3 digest of all key parameters.
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        let mut buf = Vec::with_capacity(128);
        buf.extend_from_slice(b"fs-io::compiled-mesh-v1:");
        buf.extend_from_slice(self.source_hash.as_bytes());
        for w in self.scale_bits {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        for w in self.refpos_bits {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        for w in self.refquat_bits {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        buf.push(u8::from(self.max_hull_vert.is_some()));
        buf.extend_from_slice(&(self.max_hull_vert.unwrap_or(0) as u64).to_le_bytes());
        buf.push(u8::from(self.need_hull));
        buf.push(u8::from(self.need_sdf));
        hash_bytes(&buf)
    }
}

/// Typed content-addressed cache key for FCM flex cut-cell quadrature (`5b6b588`), encoding
/// aspect-ratio-quantized (`1e-9`) bounding extents so non-uniformly scaled open meshes never
/// collide in cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledFlexFcmCacheKey {
    /// BLAKE3 hash of raw source mesh/flex geometry.
    pub source_hash: ContentHash,
    /// Coarse lattice cell counts `[cx, cy, cz]`.
    pub cell_counts: [usize; 3],
    /// Lagrange interpolation order (`1..=3`).
    pub interp_order: u8,
    /// Scale-normalized bounding-box aspect ratios `[dx/max_d, dy/max_d, dz/max_d]`
    /// quantized to `1e-9` (MuJoCo `5b6b588`).
    pub aspect_ratio_q1e9: [u64; 3],
}

impl CompiledFlexFcmCacheKey {
    /// Construct a cache key from physical bounding-box extents `[dx, dy, dz]`.
    #[must_use]
    pub fn from_extents(
        source_hash: ContentHash,
        cell_counts: [usize; 3],
        interp_order: u8,
        extents_m: [f64; 3],
    ) -> Self {
        let max_e = extents_m[0]
            .abs()
            .max(extents_m[1].abs())
            .max(extents_m[2].abs())
            .max(1.0e-15);
        Self {
            source_hash,
            cell_counts,
            interp_order,
            aspect_ratio_q1e9: [
                quantize_1e9(extents_m[0].abs() / max_e),
                quantize_1e9(extents_m[1].abs() / max_e),
                quantize_1e9(extents_m[2].abs() / max_e),
            ],
        }
    }

    /// Deterministic BLAKE3 digest of all FCM key fields.
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        let mut buf = Vec::with_capacity(96);
        buf.extend_from_slice(b"fs-io::compiled-flex-fcm-v1:");
        buf.extend_from_slice(self.source_hash.as_bytes());
        for c in self.cell_counts {
            buf.extend_from_slice(&(c as u64).to_le_bytes());
        }
        buf.push(self.interp_order);
        for q in self.aspect_ratio_q1e9 {
            buf.extend_from_slice(&q.to_le_bytes());
        }
        hash_bytes(&buf)
    }
}

/// Cached compiled mesh geometry + optional convex hull vertices (`8563410`).
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledMeshEntry {
    /// Transformed mesh vertices `[m]`.
    pub vertices: Vec<[f64; 3]>,
    /// Optional compiled convex hull vertices (`None` when `need_hull == false`).
    pub hull_vertices: Option<Vec<[f64; 3]>>,
}

/// Deterministic byte-capped cache for compiled mesh hulls and FCM quadrature payloads
/// (`Q4`: MuJoCo `4421b70`, `8563410`, `5b6b588`).
#[derive(Clone, Debug)]
pub struct CompiledAssetCache {
    max_bytes: usize,
    used_bytes: usize,
    meshes: BTreeMap<ContentHash, Arc<CompiledMeshEntry>>,
    fcm_fractions: BTreeMap<ContentHash, Arc<Vec<f64>>>,
    mesh_hits: usize,
    fcm_hits: usize,
}

impl CompiledAssetCache {
    /// Construct a new empty typed compiled asset cache with `max_bytes` capacity.
    #[must_use]
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            meshes: BTreeMap::new(),
            fcm_fractions: BTreeMap::new(),
            mesh_hits: 0,
            fcm_hits: 0,
        }
    }

    /// Number of compiled mesh cache hits served.
    #[must_use]
    pub const fn mesh_hits(&self) -> usize {
        self.mesh_hits
    }

    /// Number of FCM quadrature cache hits served.
    #[must_use]
    pub const fn fcm_hits(&self) -> usize {
        self.fcm_hits
    }

    /// Current approximate memory footprint tracked by this cache `[bytes]`.
    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Number of compiled mesh entries currently resident in the cache.
    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    /// Number of FCM quadrature entries currently resident in the cache.
    #[must_use]
    pub fn fcm_count(&self) -> usize {
        self.fcm_fractions.len()
    }

    /// Fetch or compile a mesh entry keyed by `key`.
    ///
    /// Strictly skips invoking `build_hull` whenever `key.need_hull == false` (`8563410`),
    /// avoiding unnecessary convex-hull computation on visual-only robot meshes.
    pub fn get_or_compile_mesh<FV, FH>(
        &mut self,
        key: &CompiledMeshCacheKey,
        build_vertices: FV,
        build_hull: FH,
    ) -> Arc<CompiledMeshEntry>
    where
        FV: FnOnce() -> Vec<[f64; 3]>,
        FH: FnOnce() -> Vec<[f64; 3]>,
    {
        let h = key.content_hash();
        if let Some(existing) = self.meshes.get(&h) {
            self.mesh_hits += 1;
            return Arc::clone(existing);
        }
        let vertices = build_vertices();
        let hull_vertices = if key.need_hull {
            Some(build_hull())
        } else {
            None
        };
        let entry_bytes = ((vertices.len() + hull_vertices.as_ref().map_or(0, Vec::len)) * 24).max(1);
        let arc = Arc::new(CompiledMeshEntry {
            vertices,
            hull_vertices,
        });
        if self.max_bytes > 0 && entry_bytes <= self.max_bytes {
            while self.used_bytes.saturating_add(entry_bytes) > self.max_bytes {
                if let Some((_, oldest_v)) = self.meshes.pop_first() {
                    let sz = ((oldest_v.vertices.len()
                        + oldest_v.hull_vertices.as_ref().map_or(0, Vec::len))
                        * 24)
                        .max(1);
                    self.used_bytes = self.used_bytes.saturating_sub(sz);
                } else if let Some((_, oldest_fcm)) = self.fcm_fractions.pop_first() {
                    let sz = (oldest_fcm.len() * 8).max(1);
                    self.used_bytes = self.used_bytes.saturating_sub(sz);
                } else {
                    break;
                }
            }
            self.meshes.insert(h, Arc::clone(&arc));
            self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
        }
        arc
    }

    /// Fetch or compute FCM per-cell solid volume fractions keyed by `key` (`5b6b588`).
    pub fn get_or_compute_fcm<F>(
        &mut self,
        key: &CompiledFlexFcmCacheKey,
        compute: F,
    ) -> Arc<Vec<f64>>
    where
        F: FnOnce() -> Vec<f64>,
    {
        let h = key.content_hash();
        if let Some(existing) = self.fcm_fractions.get(&h) {
            self.fcm_hits += 1;
            return Arc::clone(existing);
        }
        let fracs = compute();
        let entry_bytes = (fracs.len() * 8).max(1);
        let arc = Arc::new(fracs);
        if self.max_bytes > 0 && entry_bytes <= self.max_bytes {
            while self.used_bytes.saturating_add(entry_bytes) > self.max_bytes {
                if let Some((_, oldest_fcm)) = self.fcm_fractions.pop_first() {
                    let sz = (oldest_fcm.len() * 8).max(1);
                    self.used_bytes = self.used_bytes.saturating_sub(sz);
                } else if let Some((_, oldest_v)) = self.meshes.pop_first() {
                    let sz = ((oldest_v.vertices.len()
                        + oldest_v.hull_vertices.as_ref().map_or(0, Vec::len))
                        * 24)
                        .max(1);
                    self.used_bytes = self.used_bytes.saturating_sub(sz);
                } else {
                    break;
                }
            }
            self.fcm_fractions.insert(h, Arc::clone(&arc));
            self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
        }
        arc
    }
}
