//! Pin-respecting, byte-budgeted S3-FIFO eviction cache (Yang et al., SOSP '23)
//! for `fs-recompute` parameter sweeps and design-space scans.
//!
//! Parameter sweeps generate many one-hit-wonder artifacts interspersed with
//! repeatedly reused upstream geometry, mesh, and factorization nodes. Plain
//! FIFO or LRU suffers severe scan pollution when a large sweep evicts hot
//! shared dependencies. S3-FIFO eliminates scan pollution with three bounded
//! FIFO queues:
//! - **Small queue (`S`)**: holds newly admitted entries (default 10% of byte
//!   capacity) with a saturated 2-bit access counter (`freq in 0..=3`).
//! - **Main queue (`M`)**: holds promoted entries (remaining 90% of byte
//!   capacity) with second-chance reinsertion decrementing `freq`.
//! - **Ghost queue (`G`)**: stores keys recently evicted from `S` with
//!   `freq == 0`; if a ghost key returns, it is promoted directly to `M`.
//!
//! Pinning contract (shared with [`crate::Store`]): pinned keys (evidence
//! packages, contracts) are NEVER evicted; if pinned bytes alone exceed
//! `max_bytes`, admission refuses with [`S3FifoError::CacheFullOfPins`].

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};

use crate::PinReason;
use fs_ledger::ContentHash;

/// Maximum saturated access frequency counter per S3-FIFO entry.
pub const MAX_S3FIFO_FREQ: u8 = 3;

/// Typed refusal surface for [`S3FifoCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum S3FifoError {
    /// Byte budget must be strictly positive and `small_ratio_pct` in `1..=50`.
    InvalidConfig,
    /// Single item exceeds the total cache byte budget.
    EntryExceedsBudget {
        /// Size of the rejected entry [bytes].
        entry_bytes: usize,
        /// Configured cache ceiling [bytes].
        max_bytes: usize,
    },
    /// Pinned entries alone do not leave room for the requested insertion.
    CacheFullOfPins {
        /// Bytes currently locked by pinned entries.
        pinned_bytes: usize,
        /// Additional bytes needed by the incoming entry.
        requested_bytes: usize,
        /// Configured cache ceiling [bytes].
        max_bytes: usize,
    },
    /// Key was not found in the cache when pinning or updating.
    UnknownKey(ContentHash),
}

impl core::fmt::Display for S3FifoError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "s3-fifo cache: {self:?}")
    }
}

impl std::error::Error for S3FifoError {}

/// Explicit byte-budget configuration for [`S3FifoCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct S3FifoConfig {
    /// Total byte capacity across Small + Main queues (`> 0`).
    pub max_bytes: usize,
    /// Percentage of `max_bytes` targeted for the Small probationary queue (`1..=50`, default `10`).
    pub small_ratio_pct: usize,
    /// Maximum number of ghost keys retained for scan-resistance re-admission (`>= 1`).
    pub max_ghost_keys: usize,
}

impl S3FifoConfig {
    /// Standard S3-FIFO layout (10% Small, 90% Main, bounded ghost list).
    #[must_use]
    pub const fn new(max_bytes: usize, max_ghost_keys: usize) -> Self {
        Self {
            max_bytes,
            small_ratio_pct: 10,
            max_ghost_keys,
        }
    }

    /// Validate configuration bounds.
    ///
    /// # Errors
    /// Returns [`S3FifoError::InvalidConfig`] on zero capacity or bad ratios.
    pub fn validate(self) -> Result<Self, S3FifoError> {
        if self.max_bytes == 0
            || self.small_ratio_pct == 0
            || self.small_ratio_pct > 50
            || self.max_ghost_keys == 0
        {
            return Err(S3FifoError::InvalidConfig);
        }
        Ok(self)
    }

    #[inline]
    fn small_target_bytes(self) -> usize {
        ((self.max_bytes.saturating_mul(self.small_ratio_pct)) / 100).max(1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueueKind {
    Small,
    Main,
}

#[derive(Debug, Clone)]
struct Entry<V> {
    value: V,
    bytes: usize,
    freq: u8,
    queue: QueueKind,
    pins: Vec<PinReason>,
}

/// Summary statistics for comparing S3-FIFO hit ratio and evictions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct S3FifoStats {
    /// Successful lookups.
    pub hits: u64,
    /// Missed lookups.
    pub misses: u64,
    /// Promotions from Small (or Ghost re-admission) into Main.
    pub promotions: u64,
    /// Unpinned entries evicted from Small or Main.
    pub evictions: u64,
    /// Current resident bytes in Small queue.
    pub small_bytes: usize,
    /// Current resident bytes in Main queue.
    pub main_bytes: usize,
    /// Current pinned bytes across Small + Main.
    pub pinned_bytes: usize,
    /// Current key count in Ghost queue.
    pub ghost_len: usize,
}

/// Deterministic, pin-respecting, byte-budgeted S3-FIFO cache keyed by
/// [`ContentHash`].
#[derive(Debug, Clone)]
pub struct S3FifoCache<V> {
    config: S3FifoConfig,
    entries: BTreeMap<[u8; 32], Entry<V>>,
    small: VecDeque<[u8; 32]>,
    main: VecDeque<[u8; 32]>,
    ghost: VecDeque<[u8; 32]>,
    ghost_set: BTreeMap<[u8; 32], ()>,
    small_bytes: usize,
    main_bytes: usize,
    pinned_bytes: usize,
    hits: u64,
    misses: u64,
    promotions: u64,
    evictions: u64,
}

impl<V> S3FifoCache<V> {
    /// Create a validated empty S3-FIFO cache.
    ///
    /// # Errors
    /// Returns [`S3FifoError::InvalidConfig`] on invalid config.
    pub fn new(config: S3FifoConfig) -> Result<Self, S3FifoError> {
        let config = config.validate()?;
        Ok(Self {
            config,
            entries: BTreeMap::new(),
            small: VecDeque::new(),
            main: VecDeque::new(),
            ghost: VecDeque::new(),
            ghost_set: BTreeMap::new(),
            small_bytes: 0,
            main_bytes: 0,
            pinned_bytes: 0,
            hits: 0,
            misses: 0,
            promotions: 0,
            evictions: 0,
        })
    }

    /// Number of resident entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total resident bytes (`small_bytes + main_bytes <= max_bytes`).
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.small_bytes + self.main_bytes
    }

    /// Live cache statistics.
    #[must_use]
    pub fn stats(&self) -> S3FifoStats {
        S3FifoStats {
            hits: self.hits,
            misses: self.misses,
            promotions: self.promotions,
            evictions: self.evictions,
            small_bytes: self.small_bytes,
            main_bytes: self.main_bytes,
            pinned_bytes: self.pinned_bytes,
            ghost_len: self.ghost.len(),
        }
    }

    /// Look up `key`, incrementing its saturated S3-FIFO access frequency on hit.
    pub fn get(&mut self, key: &ContentHash) -> Option<&V> {
        let k = *key.as_bytes();
        if let Some(entry) = self.entries.get_mut(&k) {
            self.hits = self.hits.saturating_add(1);
            entry.freq = entry.freq.saturating_add(1).min(MAX_S3FIFO_FREQ);
            return Some(&entry.value);
        }
        self.misses = self.misses.saturating_add(1);
        None
    }

    /// Inspect without mutating access counters or hit/miss stats.
    #[must_use]
    pub fn peek(&self, key: &ContentHash) -> Option<&V> {
        self.entries.get(key.as_bytes()).map(|e| &e.value)
    }

    /// Pin a resident entry so S3-FIFO eviction can never discard it.
    ///
    /// # Errors
    /// Returns [`S3FifoError::UnknownKey`] if `key` is not resident.
    pub fn pin(&mut self, key: &ContentHash, reason: PinReason) -> Result<(), S3FifoError> {
        let k = *key.as_bytes();
        let entry = self
            .entries
            .get_mut(&k)
            .ok_or(S3FifoError::UnknownKey(*key))?;
        let was_pinned = !entry.pins.is_empty();
        if !entry.pins.contains(&reason) {
            entry.pins.push(reason);
            entry.pins.sort();
            if !was_pinned {
                self.pinned_bytes = self.pinned_bytes.saturating_add(entry.bytes);
            }
        }
        Ok(())
    }

    /// Insert or refresh an entry of `bytes` size, evicting unpinned entries
    /// via S3-FIFO until the byte budget is satisfied. Returns the hashes of
    /// entries evicted during this insertion.
    ///
    /// # Errors
    /// Returns [`S3FifoError::EntryExceedsBudget`] or
    /// [`S3FifoError::CacheFullOfPins`] without corrupting resident state.
    pub fn insert(
        &mut self,
        key: ContentHash,
        value: V,
        bytes: usize,
    ) -> Result<Vec<ContentHash>, S3FifoError> {
        let entry_bytes = bytes.max(1);
        if entry_bytes > self.config.max_bytes {
            return Err(S3FifoError::EntryExceedsBudget {
                entry_bytes,
                max_bytes: self.config.max_bytes,
            });
        }
        let k = *key.as_bytes();

        // Update in place if already resident.
        if let Some(existing) = self.entries.get(&k) {
            let old_bytes = existing.bytes;
            let is_pinned = !existing.pins.is_empty();
            let projected_pinned = if is_pinned {
                self.pinned_bytes.saturating_sub(old_bytes).saturating_add(entry_bytes)
            } else {
                self.pinned_bytes.saturating_add(entry_bytes)
            };
            if projected_pinned > self.config.max_bytes {
                return Err(S3FifoError::CacheFullOfPins {
                    pinned_bytes: self.pinned_bytes,
                    requested_bytes: entry_bytes,
                    max_bytes: self.config.max_bytes,
                });
            }
            let delta_need = entry_bytes.saturating_sub(old_bytes);
            let evicted = self.evict_until_fits(delta_need, Some(k))?;
            let entry = self.entries.get_mut(&k).expect("key still resident");
            match entry.queue {
                QueueKind::Small => {
                    self.small_bytes = self.small_bytes.saturating_sub(old_bytes) + entry_bytes;
                }
                QueueKind::Main => {
                    self.main_bytes = self.main_bytes.saturating_sub(old_bytes) + entry_bytes;
                }
            }
            if is_pinned {
                self.pinned_bytes = self.pinned_bytes.saturating_sub(old_bytes) + entry_bytes;
            }
            entry.value = value;
            entry.bytes = entry_bytes;
            entry.freq = entry.freq.saturating_add(1).min(MAX_S3FIFO_FREQ);
            return Ok(evicted);
        }

        // Check pin headroom before modifying queues.
        if self.pinned_bytes.saturating_add(entry_bytes) > self.config.max_bytes {
            return Err(S3FifoError::CacheFullOfPins {
                pinned_bytes: self.pinned_bytes,
                requested_bytes: entry_bytes,
                max_bytes: self.config.max_bytes,
            });
        }

        let evicted = self.evict_until_fits(entry_bytes, None)?;

        let in_ghost = self.ghost_set.remove(&k).is_some();
        let queue = if in_ghost {
            self.promotions = self.promotions.saturating_add(1);
            self.main.push_back(k);
            self.main_bytes += entry_bytes;
            QueueKind::Main
        } else {
            self.small.push_back(k);
            self.small_bytes += entry_bytes;
            QueueKind::Small
        };

        self.entries.insert(
            k,
            Entry {
                value,
                bytes: entry_bytes,
                freq: 0,
                queue,
                pins: Vec::new(),
            },
        );
        Ok(evicted)
    }

    fn evict_until_fits(
        &mut self,
        incoming_bytes: usize,
        protected: Option<[u8; 32]>,
    ) -> Result<Vec<ContentHash>, S3FifoError> {
        let mut evicted = Vec::new();
        while self.total_bytes().saturating_add(incoming_bytes) > self.config.max_bytes {
            let small_target = self.config.small_target_bytes();
            let try_small_first = self.small_bytes >= small_target && !self.small.is_empty();
            let did = if try_small_first {
                self.evict_one_from_small(protected, &mut evicted)
                    || self.evict_one_from_main(protected, &mut evicted)
            } else {
                self.evict_one_from_main(protected, &mut evicted)
                    || self.evict_one_from_small(protected, &mut evicted)
            };
            if !did {
                return Err(S3FifoError::CacheFullOfPins {
                    pinned_bytes: self.pinned_bytes,
                    requested_bytes: incoming_bytes,
                    max_bytes: self.config.max_bytes,
                });
            }
        }
        Ok(evicted)
    }

    fn evict_one_from_small(
        &mut self,
        protected: Option<[u8; 32]>,
        evicted: &mut Vec<ContentHash>,
    ) -> bool {
        let max_scans = self.small.len();
        for _ in 0..max_scans {
            let Some(k) = self.small.pop_front() else {
                return false;
            };
            let Some(entry) = self.entries.get_mut(&k) else {
                continue;
            };
            if entry.queue != QueueKind::Small {
                continue;
            }
            let pinned = !entry.pins.is_empty() || protected == Some(k);
            if pinned {
                // Pinned entries never leave the cache; move out of the small
                // probationary lane into main so they don't choke S.
                let b = entry.bytes;
                entry.queue = QueueKind::Main;
                self.small_bytes = self.small_bytes.saturating_sub(b);
                self.main_bytes += b;
                self.main.push_back(k);
                continue;
            }
            if entry.freq > 0 {
                // Accessed at least once in Small -> promote to Main!
                let b = entry.bytes;
                entry.freq = entry.freq.saturating_sub(1);
                entry.queue = QueueKind::Main;
                self.small_bytes = self.small_bytes.saturating_sub(b);
                self.main_bytes += b;
                self.main.push_back(k);
                self.promotions = self.promotions.saturating_add(1);
                // Keep Main within capacity on promotion if possible.
                continue;
            }
            // freq == 0 and unpinned: one-hit-wonder -> evict and record in Ghost!
            let removed = self.entries.remove(&k).expect("entry present");
            self.small_bytes = self.small_bytes.saturating_sub(removed.bytes);
            self.push_ghost(k);
            self.evictions = self.evictions.saturating_add(1);
            evicted.push(ContentHash(k));
            return true;
        }
        false
    }

    fn evict_one_from_main(
        &mut self,
        protected: Option<[u8; 32]>,
        evicted: &mut Vec<ContentHash>,
    ) -> bool {
        // An unpinned entry has freq <= MAX_S3FIFO_FREQ (3), so at most
        // (MAX_S3FIFO_FREQ + 1) * main.len() pops are needed to find a victim.
        let max_scans = self.main.len().saturating_mul(usize::from(MAX_S3FIFO_FREQ) + 2);
        for _ in 0..max_scans {
            let Some(k) = self.main.pop_front() else {
                return false;
            };
            let Some(entry) = self.entries.get_mut(&k) else {
                continue;
            };
            if entry.queue != QueueKind::Main {
                continue;
            }
            let pinned = !entry.pins.is_empty() || protected == Some(k);
            if pinned {
                self.main.push_back(k);
                continue;
            }
            if entry.freq > 0 {
                entry.freq -= 1;
                self.main.push_back(k);
                continue;
            }
            let removed = self.entries.remove(&k).expect("entry present");
            self.main_bytes = self.main_bytes.saturating_sub(removed.bytes);
            self.evictions = self.evictions.saturating_add(1);
            evicted.push(ContentHash(k));
            return true;
        }
        false
    }

    fn push_ghost(&mut self, k: [u8; 32]) {
        if self.ghost_set.contains_key(&k) {
            return;
        }
        while self.ghost.len() >= self.config.max_ghost_keys {
            if let Some(old) = self.ghost.pop_front() {
                self.ghost_set.remove(&old);
            }
        }
        self.ghost.push_back(k);
        self.ghost_set.insert(k, ());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_ledger::hash_bytes;

    fn key_n(n: u64) -> ContentHash {
        hash_bytes(&n.to_le_bytes())
    }

    #[test]
    fn s3fifo_beats_plain_fifo_on_scan_heavy_parameter_sweep() {
        // Workload: 12 hot shared upstream geometry/factorization artifacts
        // interleaved with 160 one-hit-wonder parameter-sweep leaf results.
        // Cache capacity = 20 items (each 100 bytes -> 2000 bytes).
        let cap_items = 20usize;
        let item_bytes = 100usize;
        let mut s3 =
            S3FifoCache::<u64>::new(S3FifoConfig::new(cap_items * item_bytes, 64)).unwrap();

        // Plain FIFO baseline with identical capacity.
        let mut fifo_q: VecDeque<[u8; 32]> = VecDeque::new();
        let mut fifo_map: BTreeMap<[u8; 32], u64> = BTreeMap::new();
        let mut fifo_hits = 0u64;

        // Warm the 12 hot artifacts (2 hits each so S3-FIFO promotes them to Main).
        for round in 0..2 {
            for hot in 0..12u64 {
                let kh = key_n(hot);
                if s3.get(&kh).is_none() {
                    s3.insert(kh, hot, item_bytes).unwrap();
                }
                let kb = *kh.as_bytes();
                if fifo_map.contains_key(&kb) {
                    if round > 0 {
                        fifo_hits += 1;
                    }
                } else {
                    if fifo_q.len() >= cap_items {
                        if let Some(old) = fifo_q.pop_front() {
                            fifo_map.remove(&old);
                        }
                    }
                    fifo_q.push_back(kb);
                    fifo_map.insert(kb, hot);
                }
            }
        }
        let s3_hits_before = s3.stats().hits;
        let fifo_hits_before = fifo_hits;

        // Stream 160 one-hit-wonder sweep leaves, accessing hot shared artifacts every 2 steps.
        for step in 0..160u64 {
            let scan_k = key_n(10_000 + step);
            if s3.get(&scan_k).is_none() {
                s3.insert(scan_k, step, item_bytes).unwrap();
            }
            let scan_b = *scan_k.as_bytes();
            if fifo_map.contains_key(&scan_b) {
                fifo_hits += 1;
            } else {
                if fifo_q.len() >= cap_items {
                    if let Some(old) = fifo_q.pop_front() {
                        fifo_map.remove(&old);
                    }
                }
                fifo_q.push_back(scan_b);
                fifo_map.insert(scan_b, step);
            }

            if step % 2 == 0 {
                let hot_id = (step / 2) % 12;
                let hk = key_n(hot_id);
                if s3.get(&hk).is_none() {
                    s3.insert(hk, hot_id, item_bytes).unwrap();
                }
                let hb = *hk.as_bytes();
                if fifo_map.contains_key(&hb) {
                    fifo_hits += 1;
                } else {
                    if fifo_q.len() >= cap_items {
                        if let Some(old) = fifo_q.pop_front() {
                            fifo_map.remove(&old);
                        }
                    }
                    fifo_q.push_back(hb);
                    fifo_map.insert(hb, hot_id);
                }
            }
        }

        let s3_scan_hits = s3.stats().hits - s3_hits_before;
        let fifo_scan_hits = fifo_hits - fifo_hits_before;
        assert!(
            s3_scan_hits >= fifo_scan_hits + 40,
            "S3-FIFO ({s3_scan_hits} hits) should crush plain FIFO ({fifo_scan_hits} hits) under sweep scan pollution"
        );
        assert!(s3.total_bytes() <= cap_items * item_bytes);
    }

    #[test]
    fn s3fifo_never_evicts_pinned_evidence_and_refuses_when_full_of_pins() {
        let mut cache = S3FifoCache::<u64>::new(S3FifoConfig::new(300, 16)).unwrap();
        let k1 = key_n(1);
        let k2 = key_n(2);
        let k3 = key_n(3);
        let k4 = key_n(4);

        cache.insert(k1, 1, 100).unwrap();
        cache
            .pin(&k1, PinReason::EvidencePackage("pkg-1".to_string()))
            .unwrap();
        cache.insert(k2, 2, 100).unwrap();
        cache
            .pin(&k2, PinReason::Contract("contract-1".to_string()))
            .unwrap();
        cache.insert(k3, 3, 100).unwrap();
        // k3 is unpinned, so k4 evicts k3 and keeps pinned k1, k2 intact!
        let evicted = cache.insert(k4, 4, 100).unwrap();
        assert_eq!(evicted, vec![k3]);
        assert!(cache.peek(&k1).is_some());
        assert!(cache.peek(&k2).is_some());
        assert!(cache.peek(&k4).is_some());

        // Pin k4 too -> cache is 100% pinned -> inserting k5 MUST refuse cleanly!
        cache
            .pin(&k4, PinReason::EvidencePackage("pkg-4".to_string()))
            .unwrap();
        let err = cache.insert(key_n(5), 5, 100).unwrap_err();
        assert_eq!(
            err,
            S3FifoError::CacheFullOfPins {
                pinned_bytes: 300,
                requested_bytes: 100,
                max_bytes: 300,
            }
        );
    }
}
