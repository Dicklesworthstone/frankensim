//! Content-addressed operator cache on the Design Ledger (`frankensim-rc-1109-root-3gc12.15.3`).
//!
//! Expensive invariant operators — BEM skin loads and receiver transfers,
//! exact-linear block exponentials, component-mode bases, factorisations, and
//! fitted rational loads — are stored as immutable content-addressed artifacts
//! indexed by a canonical domain-separated BLAKE3 [`OperatorCacheKey`] plus a
//! structured [`OperatorCacheReceipt`].
//!
//! # Contract
//! - **Optimization only:** a cache miss or size bypass is never an error.
//! - **Deterministic bitwise identity:** in deterministic mode a verified cache
//!   hit returns the exact bytes that recomputation produces.
//! - **Hash-verified reads:** every load recomputes the BLAKE3 hash of the
//!   materialized bytes and checks both length and receipt validity. Corrupted
//!   artifacts are never returned; [`Ledger::get_or_compute_operator`] drops
//!   the corrupt index entry and recomputes transparently.
//! - **Explicit size and eviction policy:** [`OperatorCachePolicy`] bounds
//!   entry count, total logical cached bytes, and maximum single-entry bytes
//!   using deterministic LRU eviction (`last_accessed_at ASC, cache_key ASC`).

use fsqlite::SqliteValue;

use crate::{
    Blake3, ContentHash, Ledger, LedgerError, blob_param, hash_bytes, now_wall_ns, row_text,
    row_u64, sql_err, text_param,
};

/// Artifact kind used in the `artifacts` table for cached operator payloads.
pub const OPERATOR_CACHE_ARTIFACT_KIND: &str = "operator-cache-v1";

/// Domain-separation prefix for canonical [`OperatorCacheKey`] digests.
pub const OPERATOR_CACHE_KEY_DOMAIN: &str = "org.frankensim.fs-ledger.operator-cache-key.v1";

/// Canonical operator kind for BEM boundary skin-load matrices/operators.
pub const OPERATOR_KIND_BEM_SKIN_LOAD: &str = "bem.skin_load";

/// Canonical operator kind for BEM exterior receiver transfer operators.
pub const OPERATOR_KIND_BEM_RECEIVER_TRANSFER: &str = "bem.receiver_transfer";

/// Canonical operator kind for exact-linear block matrix exponentials.
pub const OPERATOR_KIND_EXACT_LINEAR_EXPONENTIAL: &str = "linear.block_exponential";

/// Canonical operator kind for structural/acoustic component-mode bases.
pub const OPERATOR_KIND_COMPONENT_MODE_BASIS: &str = "modal.component_basis";

/// Default maximum cached operator entries retained before LRU eviction.
pub const DEFAULT_OPERATOR_CACHE_MAX_ENTRIES: usize = 4096;

/// Default maximum aggregate logical bytes retained before LRU eviction (2 GiB).
pub const DEFAULT_OPERATOR_CACHE_MAX_TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Default maximum single operator payload admitted into the cache (512 MiB).
pub const DEFAULT_OPERATOR_CACHE_MAX_ENTRY_BYTES: u64 = 512 * 1024 * 1024;

/// Maximum UTF-8 byte length of `operator_kind`.
const MAX_OPERATOR_KIND_BYTES: usize = 128;

/// Maximum UTF-8 byte length of `kernel_code_id` or `machine_fingerprint`.
const MAX_IDENTITY_BYTES: usize = 256;

/// Floating-point or exact arithmetic precision recorded in [`OperatorCacheKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OperatorPrecision {
    /// IEEE-754 binary32.
    F32,
    /// IEEE-754 binary64.
    F64,
    /// Compensated double-double (`Dd`).
    DoubleDouble,
    /// Exact rational / interval arithmetic.
    ExactRational,
    /// Mixed precision (e.g. f32 assembly + f64 refinement).
    Mixed,
}

impl OperatorPrecision {
    /// Stable canonical tag included in key hashing.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::DoubleDouble => "dd",
            Self::ExactRational => "exact-rational",
            Self::Mixed => "mixed",
        }
    }
}

/// Complete cache key for an expensive invariant physics operator.
///
/// Every ingredient is hashed into a single domain-separated BLAKE3 digest with
/// explicit length framing so changing any single field produces a cache miss.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperatorCacheKey {
    /// Operator family identifier (e.g. [`OPERATOR_KIND_BEM_SKIN_LOAD`]).
    pub operator_kind: String,
    /// Operator binary/algorithmic schema version.
    pub operator_version: u32,
    /// Content hash of the geometry / mesh / surface representation.
    pub geometry_fingerprint: ContentHash,
    /// Content hash of material cards and constitutive parameters.
    pub material_state_hash: ContentHash,
    /// Content hash of surrounding medium state (e.g. air density, speed of sound, temperature).
    pub medium_state_hash: ContentHash,
    /// Content hash of discretization settings and frequency/quadrature grid.
    pub discretization_grid_hash: ContentHash,
    /// Numerical precision class of the stored operator.
    pub precision: OperatorPrecision,
    /// Code identity (crate version, commit, kernel tag) of the producing kernel.
    pub kernel_code_id: String,
}

impl OperatorCacheKey {
    /// Validate key fields and compute the canonical 32-byte BLAKE3 cache key digest.
    ///
    /// # Errors
    /// [`LedgerError::Invalid`] if `operator_kind` or `kernel_code_id` is empty
    /// or exceeds its bounded length.
    pub fn digest(&self) -> Result<ContentHash, LedgerError> {
        validate_nonempty_bounded(
            "operator_cache.operator_kind",
            &self.operator_kind,
            MAX_OPERATOR_KIND_BYTES,
        )?;
        validate_nonempty_bounded(
            "operator_cache.kernel_code_id",
            &self.kernel_code_id,
            MAX_IDENTITY_BYTES,
        )?;

        let mut h = Blake3::new();
        h.update(OPERATOR_CACHE_KEY_DOMAIN.as_bytes());
        h.update(&[0u8]);
        hash_len_prefixed(&mut h, self.operator_kind.as_bytes());
        h.update(&self.operator_version.to_le_bytes());
        h.update(self.geometry_fingerprint.as_bytes());
        h.update(self.material_state_hash.as_bytes());
        h.update(self.medium_state_hash.as_bytes());
        h.update(self.discretization_grid_hash.as_bytes());
        hash_len_prefixed(&mut h, self.precision.as_str().as_bytes());
        hash_len_prefixed(&mut h, self.kernel_code_id.as_bytes());
        Ok(h.finalize())
    }
}

/// Provenance and cost receipt stored alongside a cached operator artifact.
#[derive(Debug, Clone, PartialEq)]
pub struct OperatorCacheReceipt {
    /// Wall-clock compute time spent producing this operator [ns].
    pub compute_cost_ns: u64,
    /// Non-negative finite a-priori or a-posteriori approximation error estimate.
    pub error_estimate: f64,
    /// Producing host/ISA fingerprint (e.g. `"x86_64-avx2"` or `"aarch64-neon"`).
    pub machine_fingerprint: String,
    /// Whether the producing kernel ran in deterministic bit-reproducible mode.
    pub deterministic: bool,
}

impl OperatorCacheReceipt {
    /// Validate receipt fields.
    ///
    /// # Errors
    /// [`LedgerError::Invalid`] for a negative/non-finite error estimate or
    /// empty/oversized `machine_fingerprint`.
    pub fn validate(&self) -> Result<(), LedgerError> {
        if !self.error_estimate.is_finite() || self.error_estimate < 0.0 {
            return Err(LedgerError::Invalid {
                field: "operator_cache.error_estimate".to_string(),
                problem: format!(
                    "expected finite non-negative error estimate, got {}",
                    self.error_estimate
                ),
            });
        }
        validate_nonempty_bounded(
            "operator_cache.machine_fingerprint",
            &self.machine_fingerprint,
            MAX_IDENTITY_BYTES,
        )?;
        Ok(())
    }

    /// Encode the receipt as deterministic canonical JSON.
    ///
    /// # Errors
    /// Returns [`LedgerError::Invalid`] if validation fails.
    pub fn to_canonical_json(&self) -> Result<String, LedgerError> {
        self.validate()?;
        let normalized_err = if self.error_estimate == 0.0 {
            0.0
        } else {
            self.error_estimate
        };
        let err_bits = normalized_err.to_bits();
        let mut out = String::with_capacity(160);
        out.push_str("{\"compute_cost_ns\":");
        out.push_str(&self.compute_cost_ns.to_string());
        out.push_str(",\"deterministic\":");
        out.push_str(if self.deterministic { "true" } else { "false" });
        out.push_str(",\"error_estimate\":");
        out.push_str(&format!("{normalized_err:.17e}"));
        out.push_str(",\"error_estimate_bits\":");
        out.push_str(&err_bits.to_string());
        out.push_str(",\"machine_fingerprint\":");
        push_json_string(&mut out, &self.machine_fingerprint);
        out.push('}');
        Ok(out)
    }

    /// Decode a receipt previously written by [`Self::to_canonical_json`].
    #[must_use]
    pub fn from_canonical_json(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        let inner = trimmed.strip_prefix('{')?.strip_suffix('}')?;
        let mut compute_cost_ns: Option<u64> = None;
        let mut deterministic: Option<bool> = None;
        let mut error_estimate_bits: Option<u64> = None;
        let mut error_estimate: Option<f64> = None;
        let mut machine_fingerprint: Option<String> = None;

        for (k, v) in split_top_level_json_fields(inner)? {
            match k.as_str() {
                "compute_cost_ns" => {
                    if compute_cost_ns.is_some() {
                        return None;
                    }
                    compute_cost_ns = Some(v.parse::<u64>().ok()?);
                }
                "deterministic" => {
                    if deterministic.is_some() {
                        return None;
                    }
                    deterministic = Some(match v {
                        "true" => true,
                        "false" => false,
                        _ => return None,
                    });
                }
                "error_estimate_bits" => {
                    if error_estimate_bits.is_some() {
                        return None;
                    }
                    error_estimate_bits = Some(v.parse::<u64>().ok()?);
                }
                "error_estimate" => {
                    if error_estimate.is_some() {
                        return None;
                    }
                    error_estimate = Some(v.parse::<f64>().ok()?);
                }
                "machine_fingerprint" => {
                    if machine_fingerprint.is_some() {
                        return None;
                    }
                    machine_fingerprint = Some(parse_json_string(v)?);
                }
                _ => return None,
            }
        }

        let err = match (error_estimate_bits, error_estimate) {
            (Some(bits), Some(val)) => {
                let from_bits = f64::from_bits(bits);
                if !(from_bits.is_finite() && val.is_finite()) {
                    return None;
                }
                // Reject contradictory dual fields in tampered receipt JSON.
                if (from_bits - val).abs() > 1e-12 * (1.0 + from_bits.abs().max(val.abs())) {
                    return None;
                }
                from_bits
            }
            (Some(bits), None) => f64::from_bits(bits),
            (None, Some(val)) => val,
            (None, None) => return None,
        };
        let receipt = Self {
            compute_cost_ns: compute_cost_ns?,
            error_estimate: if err == 0.0 { 0.0 } else { err },
            machine_fingerprint: machine_fingerprint?,
            deterministic: deterministic?,
        };
        receipt.validate().ok()?;
        Some(receipt)
    }
}

/// Explicit size and deterministic LRU eviction policy for the operator cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OperatorCachePolicy {
    /// Maximum number of cache entries retained (`0` disables caching).
    pub max_entries: usize,
    /// Maximum aggregate logical payload bytes retained (`0` disables caching).
    pub max_total_bytes: u64,
    /// Maximum size of a single cached payload; larger operators bypass caching without error.
    pub max_entry_bytes: u64,
}

impl Default for OperatorCachePolicy {
    fn default() -> Self {
        Self {
            max_entries: DEFAULT_OPERATOR_CACHE_MAX_ENTRIES,
            max_total_bytes: DEFAULT_OPERATOR_CACHE_MAX_TOTAL_BYTES,
            max_entry_bytes: DEFAULT_OPERATOR_CACHE_MAX_ENTRY_BYTES,
        }
    }
}

/// Verified operator payload loaded from the ledger cache.
#[derive(Debug, Clone, PartialEq)]
pub struct OperatorCacheHit {
    /// Canonical cache key digest.
    pub cache_key: ContentHash,
    /// Content hash of the verified artifact payload.
    pub artifact_hash: ContentHash,
    /// Exact payload bytes (verified against `artifact_hash` via BLAKE3 on load).
    pub bytes: Vec<u8>,
    /// Stored provenance and cost receipt.
    pub receipt: OperatorCacheReceipt,
    /// Cumulative hit count after this lookup.
    pub hit_count: u64,
}

/// Result of a direct [`Ledger::lookup_operator_cache`] probe.
#[derive(Debug, Clone, PartialEq)]
pub enum OperatorCacheLookup {
    /// Cache key is not present.
    Miss,
    /// Verified payload and receipt loaded cleanly.
    Hit(OperatorCacheHit),
    /// Index entry pointed to a missing, length-mismatched, hash-corrupted, or
    /// receipt-corrupted artifact; bytes were rejected and never returned.
    Corrupt {
        /// Canonical cache key digest.
        cache_key: ContentHash,
        /// Expected artifact content hash recorded in `operator_cache`.
        expected_hash: ContentHash,
        /// Observed hash of materialized bytes if bytes were readable.
        observed_hash: Option<ContentHash>,
        /// Human-readable reason for rejection.
        reason: String,
    },
}

/// Result of inserting an operator into the ledger cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperatorCachePutReport {
    /// Canonical cache key digest.
    pub cache_key: ContentHash,
    /// Content hash of the payload bytes.
    pub artifact_hash: ContentHash,
    /// Whether the entry was admitted into `operator_cache` (`false` if bypassed by policy or corrupt backing row).
    pub stored: bool,
    /// Number of older entries evicted by LRU policy.
    pub evicted_entries: usize,
    /// Logical payload bytes freed by LRU eviction.
    pub evicted_bytes: u64,
}

/// How [`Ledger::get_or_compute_operator`] obtained the returned bytes.
#[derive(Debug, Clone, PartialEq)]
pub enum OperatorCacheResolution {
    /// Served directly from verified cache without invoking `compute`.
    Hit {
        /// Compute time recorded in the cached receipt [ns].
        saved_compute_ns: u64,
        /// Cumulative hit count for this cache entry.
        hit_count: u64,
    },
    /// Key was absent; `compute` ran and the result was stored (or cleanly bypassed if oversized).
    MissComputed {
        /// Whether the freshly computed operator was admitted into the cache.
        stored: bool,
        /// Entries evicted by LRU policy during admission.
        evicted_entries: usize,
    },
    /// Stored artifact failed hash/integrity verification; corrupt index row was
    /// dropped and `compute` regenerated the operator cleanly.
    CorruptRecomputed {
        /// Expected artifact hash recorded before corruption was detected.
        expected_hash: ContentHash,
        /// Observed corrupted payload hash if readable.
        observed_hash: Option<ContentHash>,
        /// Whether the recomputed operator was safely re-indexed.
        stored: bool,
    },
}

/// Return value of [`Ledger::get_or_compute_operator`].
#[derive(Debug, Clone, PartialEq)]
pub struct OperatorCacheOutcome {
    /// Canonical cache key digest.
    pub cache_key: ContentHash,
    /// BLAKE3 hash of `bytes`.
    pub artifact_hash: ContentHash,
    /// Exact operator bytes.
    pub bytes: Vec<u8>,
    /// Receipt for the returned operator.
    pub receipt: OperatorCacheReceipt,
    /// Whether this call hit, missed, or recovered from corruption.
    pub resolution: OperatorCacheResolution,
}

/// Aggregate operator-cache statistics across the ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OperatorCacheStats {
    /// Number of indexed entries in `operator_cache`.
    pub entry_count: u64,
    /// Sum of `artifact_len` across indexed entries [bytes].
    pub total_bytes: u64,
    /// Sum of `hit_count` across indexed entries.
    pub total_hits: u64,
    /// Cumulative recorded compute time saved by hits across indexed entries [ns].
    pub total_saved_compute_ns: u64,
}

/// Encode an `f64` slice in exact IEEE-754 little-endian byte order for
/// deterministic operator storage (BEM matrices, exponentials, modal bases).
#[must_use]
pub fn encode_f64_slice_le(values: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len().saturating_mul(8));
    for &v in values {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    bytes
}

/// Decode an `f64` slice previously produced by [`encode_f64_slice_le`].
/// Returns `None` if `bytes.len()` is not a multiple of 8.
#[must_use]
pub fn decode_f64_slice_le(bytes: &[u8]) -> Option<Vec<f64>> {
    if !bytes.len().is_multiple_of(8) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks_exact(8) {
        let arr: [u8; 8] = chunk.try_into().ok()?;
        out.push(f64::from_bits(u64::from_le_bytes(arr)));
    }
    Some(out)
}

impl Ledger {
    /// Probe the operator cache for `key`, verifying artifact length, receipt
    /// integrity, and BLAKE3 content hash on every hit.
    ///
    /// # Errors
    /// [`LedgerError::Invalid`] if `key` is malformed, or storage engine errors.
    /// Corrupted payload bytes are returned as [`OperatorCacheLookup::Corrupt`],
    /// never as an unverified hit.
    pub fn lookup_operator_cache(
        &self,
        key: &OperatorCacheKey,
    ) -> Result<OperatorCacheLookup, LedgerError> {
        let cache_key = key.digest()?;
        let rows = self
            .conn
            .query_with_params(
                "SELECT artifact_hash, artifact_len, receipt_json, hit_count \
                 FROM operator_cache WHERE cache_key = ?1",
                &[blob_param(cache_key.as_bytes())],
            )
            .map_err(|e| sql_err("operator_cache lookup", &e))?;
        let Some(row) = rows.first() else {
            return Ok(OperatorCacheLookup::Miss);
        };

        let zero_hash = || ContentHash::from_slice(&[0u8; 32]).expect("32-byte zero hash");
        let expected_hash = match row.get(0) {
            Some(SqliteValue::Blob(b)) => match ContentHash::from_slice(b) {
                Some(h) => h,
                None => {
                    return Ok(OperatorCacheLookup::Corrupt {
                        cache_key,
                        expected_hash: zero_hash(),
                        observed_hash: None,
                        reason: "malformed 32-byte artifact_hash in operator_cache".to_string(),
                    });
                }
            },
            _ => {
                return Ok(OperatorCacheLookup::Corrupt {
                    cache_key,
                    expected_hash: zero_hash(),
                    observed_hash: None,
                    reason: "non-blob artifact_hash in operator_cache".to_string(),
                });
            }
        };
        let expected_len = row_u64(row, 1, "operator_cache.artifact_len")?;
        let receipt_json = row_text(row, 2, "operator_cache.receipt_json")?;
        let prev_hits = row_u64(row, 3, "operator_cache.hit_count")?;

        let Some(receipt) = OperatorCacheReceipt::from_canonical_json(&receipt_json) else {
            return Ok(OperatorCacheLookup::Corrupt {
                cache_key,
                expected_hash,
                observed_hash: None,
                reason: "operator_cache receipt_json failed canonical decode".to_string(),
            });
        };

        let bytes = match self.get_artifact_bounded(&expected_hash, expected_len) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => {
                return Ok(OperatorCacheLookup::Corrupt {
                    cache_key,
                    expected_hash,
                    observed_hash: None,
                    reason: format!(
                        "referenced artifact {} missing from artifacts table",
                        expected_hash.to_hex()
                    ),
                });
            }
            Err(LedgerError::Corrupt { detail, .. }) => {
                return Ok(OperatorCacheLookup::Corrupt {
                    cache_key,
                    expected_hash,
                    observed_hash: None,
                    reason: format!("artifact storage corruption: {detail}"),
                });
            }
            Err(LedgerError::ArtifactReadLimit {
                limit, observed, ..
            }) => {
                return Ok(OperatorCacheLookup::Corrupt {
                    cache_key,
                    expected_hash,
                    observed_hash: None,
                    reason: format!(
                        "artifact length mismatch before read: indexed {limit} bytes, stored {observed} bytes"
                    ),
                });
            }
            Err(other) => return Err(other),
        };

        let observed_hash = hash_bytes(&bytes);
        if observed_hash != expected_hash {
            return Ok(OperatorCacheLookup::Corrupt {
                cache_key,
                expected_hash,
                observed_hash: Some(observed_hash),
                reason: format!(
                    "BLAKE3 mismatch: expected {}, observed {}",
                    expected_hash.to_hex(),
                    observed_hash.to_hex()
                ),
            });
        }
        if bytes.len() as u64 != expected_len {
            return Ok(OperatorCacheLookup::Corrupt {
                cache_key,
                expected_hash,
                observed_hash: Some(observed_hash),
                reason: format!(
                    "byte length mismatch: expected {expected_len}, observed {}",
                    bytes.len()
                ),
            });
        }

        let now = self.next_monotone_cache_access_ns();
        let new_hits = if self
            .conn
            .execute_with_params(
                "UPDATE operator_cache SET last_accessed_at = ?1, hit_count = hit_count + 1 \
                 WHERE cache_key = ?2",
                &[SqliteValue::Integer(now), blob_param(cache_key.as_bytes())],
            )
            .is_ok()
        {
            prev_hits.saturating_add(1)
        } else {
            prev_hits
        };

        Ok(OperatorCacheLookup::Hit(OperatorCacheHit {
            cache_key,
            artifact_hash: expected_hash,
            bytes,
            receipt,
            hit_count: new_hits,
        }))
    }

    /// Store `bytes` and `receipt` under `key` subject to `policy`, enforcing
    /// deterministic LRU eviction on entry count and aggregate bytes.
    ///
    /// Payloads exceeding `policy.max_entry_bytes` (or when caching is disabled
    /// by zero limits) cleanly bypass admission with `stored: false`.
    ///
    /// # Errors
    /// [`LedgerError::Invalid`] if `key` or `receipt` is invalid, or storage errors.
    pub fn put_operator_cache(
        &self,
        key: &OperatorCacheKey,
        bytes: &[u8],
        receipt: &OperatorCacheReceipt,
        policy: &OperatorCachePolicy,
    ) -> Result<OperatorCachePutReport, LedgerError> {
        let cache_key = key.digest()?;
        let receipt_json = receipt.to_canonical_json()?;
        let artifact_hash = hash_bytes(bytes);
        let payload_len = bytes.len() as u64;

        if policy.max_entries == 0
            || policy.max_total_bytes == 0
            || payload_len > policy.max_entry_bytes
            || payload_len > policy.max_total_bytes
        {
            return Ok(OperatorCachePutReport {
                cache_key,
                artifact_hash,
                stored: false,
                evicted_entries: 0,
                evicted_bytes: 0,
            });
        }

        let put_receipt = self.put_artifact(OPERATOR_CACHE_ARTIFACT_KIND, bytes, None)?;
        if put_receipt.deduped {
            // Confirm an already-stored artifact row has not been corrupted in place
            // before indexing it as a valid cache entry.
            match self.get_artifact(&artifact_hash) {
                Ok(Some(existing))
                    if existing.len() as u64 == payload_len
                        && hash_bytes(&existing) == artifact_hash => {}
                _ => {
                    return Ok(OperatorCachePutReport {
                        cache_key,
                        artifact_hash,
                        stored: false,
                        evicted_entries: 0,
                        evicted_bytes: 0,
                    });
                }
            }
        }

        let now = self.next_monotone_cache_access_ns();
        let owns_txn = !self.in_transaction();
        if owns_txn {
            self.begin()?;
        }
        let outcome = (|| -> Result<(usize, u64), LedgerError> {
            self.conn
                .execute_with_params(
                    "INSERT INTO operator_cache(
                        cache_key, operator_kind, operator_version,
                        artifact_hash, artifact_len, receipt_json,
                        created_at, last_accessed_at, hit_count
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 0)
                     ON CONFLICT(cache_key) DO UPDATE SET
                        operator_kind = excluded.operator_kind,
                        operator_version = excluded.operator_version,
                        artifact_hash = excluded.artifact_hash,
                        artifact_len = excluded.artifact_len,
                        receipt_json = excluded.receipt_json,
                        last_accessed_at = excluded.last_accessed_at,
                        hit_count = 0",
                    &[
                        blob_param(cache_key.as_bytes()),
                        text_param(&key.operator_kind),
                        SqliteValue::Integer(i64::from(key.operator_version)),
                        blob_param(artifact_hash.as_bytes()),
                        SqliteValue::Integer(i64::try_from(payload_len).unwrap_or(i64::MAX)),
                        text_param(&receipt_json),
                        SqliteValue::Integer(now),
                        SqliteValue::Integer(now),
                    ],
                )
                .map_err(|e| sql_err("operator_cache upsert", &e))?;
            self.enforce_operator_cache_policy(policy, Some(&cache_key))
        })();

        match (outcome, owns_txn) {
            (Ok((evicted_entries, evicted_bytes)), true) => {
                self.commit()?;
                Ok(OperatorCachePutReport {
                    cache_key,
                    artifact_hash,
                    stored: true,
                    evicted_entries,
                    evicted_bytes,
                })
            }
            (Ok((evicted_entries, evicted_bytes)), false) => Ok(OperatorCachePutReport {
                cache_key,
                artifact_hash,
                stored: true,
                evicted_entries,
                evicted_bytes,
            }),
            (Err(e), true) => {
                let _ = self.rollback();
                Err(e)
            }
            (Err(e), false) => Err(e),
        }
    }

    /// Delete one entry from the `operator_cache` index (leaving underlying
    /// content-addressed artifacts for explicit GC if unreferenced elsewhere).
    ///
    /// # Errors
    /// [`LedgerError::Invalid`] if `key` is malformed, or SQL errors.
    pub fn invalidate_operator_cache(&self, key: &OperatorCacheKey) -> Result<bool, LedgerError> {
        let cache_key = key.digest()?;
        self.delete_operator_cache_by_digest(&cache_key)
    }

    fn delete_operator_cache_by_digest(
        &self,
        cache_key: &ContentHash,
    ) -> Result<bool, LedgerError> {
        let deleted = self
            .conn
            .execute_with_params(
                "DELETE FROM operator_cache WHERE cache_key = ?1",
                &[blob_param(cache_key.as_bytes())],
            )
            .map_err(|e| sql_err("operator_cache delete", &e))?;
        Ok(deleted > 0)
    }

    /// Look up `key` before running `compute`. On a verified hit, returns the
    /// exact cached bytes without invoking `compute`. On a miss or corrupted
    /// artifact, invokes `compute`, recomputes, and best-effort stores the
    /// refreshed result.
    ///
    /// Because the cache is strictly an optimization, cache read/write errors
    /// never fail the caller; only `compute` failures propagate as `Err(E)`.
    ///
    /// # Errors
    /// Returns `Err(E)` only if `compute()` itself fails.
    pub fn get_or_compute_operator<F, E>(
        &self,
        key: &OperatorCacheKey,
        policy: &OperatorCachePolicy,
        compute: F,
    ) -> Result<OperatorCacheOutcome, E>
    where
        F: FnOnce() -> Result<(Vec<u8>, OperatorCacheReceipt), E>,
    {
        let mut corrupt_info: Option<(ContentHash, Option<ContentHash>)> = None;

        if let Ok(lookup) = self.lookup_operator_cache(key) {
            match lookup {
                OperatorCacheLookup::Hit(hit) => {
                    let saved_compute_ns = hit.receipt.compute_cost_ns;
                    return Ok(OperatorCacheOutcome {
                        cache_key: hit.cache_key,
                        artifact_hash: hit.artifact_hash,
                        bytes: hit.bytes,
                        receipt: hit.receipt,
                        resolution: OperatorCacheResolution::Hit {
                            saved_compute_ns,
                            hit_count: hit.hit_count,
                        },
                    });
                }
                OperatorCacheLookup::Miss => {}
                OperatorCacheLookup::Corrupt {
                    cache_key,
                    expected_hash,
                    observed_hash,
                    ..
                } => {
                    let _ = self.delete_operator_cache_by_digest(&cache_key);
                    corrupt_info = Some((expected_hash, observed_hash));
                }
            }
        }

        let (bytes, receipt) = compute()?;
        let artifact_hash = hash_bytes(&bytes);
        let cache_key = key
            .digest()
            .unwrap_or_else(|_| ContentHash::from_slice(&[0u8; 32]).expect("32-byte zero hash"));
        let (stored, evicted_entries) = match self.put_operator_cache(key, &bytes, &receipt, policy)
        {
            Ok(report) => (report.stored, report.evicted_entries),
            Err(_) => (false, 0),
        };

        let resolution = match corrupt_info {
            Some((expected_hash, observed_hash)) => OperatorCacheResolution::CorruptRecomputed {
                expected_hash,
                observed_hash,
                stored,
            },
            None => OperatorCacheResolution::MissComputed {
                stored,
                evicted_entries,
            },
        };

        Ok(OperatorCacheOutcome {
            cache_key,
            artifact_hash,
            bytes,
            receipt,
            resolution,
        })
    }

    /// Return aggregate statistics across all currently indexed cache entries.
    ///
    /// # Errors
    /// SQL errors from FrankenSQLite.
    pub fn operator_cache_stats(&self) -> Result<OperatorCacheStats, LedgerError> {
        let rows = self
            .conn
            .query("SELECT artifact_len, hit_count, receipt_json FROM operator_cache")
            .map_err(|e| sql_err("operator_cache stats", &e))?;
        let mut stats = OperatorCacheStats::default();
        for row in &rows {
            let len = row_u64(row, 0, "operator_cache.artifact_len")?;
            let hits = row_u64(row, 1, "operator_cache.hit_count")?;
            let receipt_json = row_text(row, 2, "operator_cache.receipt_json")?;
            stats.entry_count = stats.entry_count.saturating_add(1);
            stats.total_bytes = stats.total_bytes.saturating_add(len);
            stats.total_hits = stats.total_hits.saturating_add(hits);
            if let Some(receipt) = OperatorCacheReceipt::from_canonical_json(&receipt_json) {
                stats.total_saved_compute_ns = stats
                    .total_saved_compute_ns
                    .saturating_add(receipt.compute_cost_ns.saturating_mul(hits));
            }
        }
        Ok(stats)
    }

    /// Evict oldest entries by `(last_accessed_at ASC, cache_key ASC)` until
    /// entry count and total bytes both fit within `policy`, preserving
    /// `protected` (the entry just inserted).
    fn enforce_operator_cache_policy(
        &self,
        policy: &OperatorCachePolicy,
        protected: Option<&ContentHash>,
    ) -> Result<(usize, u64), LedgerError> {
        let rows = self
            .conn
            .query(
                "SELECT cache_key, artifact_len FROM operator_cache \
                 ORDER BY last_accessed_at ASC, cache_key ASC",
            )
            .map_err(|e| sql_err("operator_cache lru scan", &e))?;
        let mut entries: Vec<(ContentHash, u64)> = Vec::with_capacity(rows.len());
        let mut total_bytes = 0u64;
        for row in &rows {
            let Some(SqliteValue::Blob(b)) = row.get(0) else {
                continue;
            };
            let Some(h) = ContentHash::from_slice(b) else {
                continue;
            };
            let len = row_u64(row, 1, "operator_cache.artifact_len")?;
            total_bytes = total_bytes.saturating_add(len);
            entries.push((h, len));
        }

        let mut remaining_entries = entries.len();
        let mut evicted_entries = 0usize;
        let mut evicted_bytes = 0u64;

        for (digest, len) in entries {
            if remaining_entries <= policy.max_entries && total_bytes <= policy.max_total_bytes {
                break;
            }
            if protected == Some(&digest) {
                continue;
            }
            let _ = self.delete_operator_cache_by_digest(&digest)?;
            remaining_entries = remaining_entries.saturating_sub(1);
            total_bytes = total_bytes.saturating_sub(len);
            evicted_entries += 1;
            evicted_bytes = evicted_bytes.saturating_add(len);
        }
        Ok((evicted_entries, evicted_bytes))
    }

    /// Return a strictly increasing access timestamp (`max(now_wall_ns(), max_existing + 1)`)
    /// so deterministic LRU ordering never breaks on sub-nanosecond bursts or clock jumps.
    fn next_monotone_cache_access_ns(&self) -> i64 {
        let wall = now_wall_ns();
        let max_seen = self
            .conn
            .query("SELECT COALESCE(MAX(last_accessed_at), 0) FROM operator_cache")
            .ok()
            .and_then(|rows| rows.first().and_then(|r| r.get(0)).cloned())
            .and_then(|v| match v {
                SqliteValue::Integer(n) => Some(n),
                _ => None,
            })
            .unwrap_or(0);
        wall.max(max_seen.saturating_add(1))
    }
}

fn validate_nonempty_bounded(
    field: &str,
    value: &str,
    max_bytes: usize,
) -> Result<(), LedgerError> {
    if value.is_empty() {
        return Err(LedgerError::Invalid {
            field: field.to_string(),
            problem: "must be non-empty".to_string(),
        });
    }
    if value.len() > max_bytes {
        return Err(LedgerError::Invalid {
            field: field.to_string(),
            problem: format!("{} bytes exceeds {max_bytes}-byte limit", value.len()),
        });
    }
    Ok(())
}

fn hash_len_prefixed(hasher: &mut Blake3, bytes: &[u8]) {
    let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    hasher.update(&len.to_le_bytes());
    hasher.update(bytes);
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn parse_json_string(raw: &str) -> Option<String> {
    let s = raw.trim().strip_prefix('"')?.strip_suffix('"')?;
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next()? {
            '"' => out.push('"'),
            '\\' => out.push('\\'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'u' => {
                let hex: String = (0..4).map(|_| chars.next()).collect::<Option<_>>()?;
                let code = u32::from_str_radix(&hex, 16).ok()?;
                out.push(char::from_u32(code)?);
            }
            _ => return None,
        }
    }
    Some(out)
}

fn split_top_level_json_fields(inner: &str) -> Option<Vec<(String, &str)>> {
    let mut fields = Vec::new();
    let bytes = inner.as_bytes();
    let mut start = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut parts = Vec::new();

    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
        } else if b == b'"' {
            in_string = true;
        } else if b == b',' {
            parts.push(&inner[start..i]);
            start = i + 1;
        }
    }
    if in_string {
        return None;
    }
    if start < inner.len() {
        parts.push(&inner[start..]);
    }
    for part in parts {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let colon = find_unquoted_colon(p)?;
        let key = parse_json_string(p[..colon].trim())?;
        let val = p[colon + 1..].trim();
        fields.push((key, val));
    }
    Some(fields)
}

fn find_unquoted_colon(s: &str) -> Option<usize> {
    let mut in_string = false;
    let mut escaped = false;
    for (i, b) in s.bytes().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
        } else if b == b'"' {
            in_string = true;
        } else if b == b':' {
            return Some(i);
        }
    }
    None
}
