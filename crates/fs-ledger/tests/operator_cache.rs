//! Tests for content-addressed operator caching (`frankensim-rc-1109-root-3gc12.15.3`):
//! - Hit equals recompute bitwise across deterministic runs
//! - Changing any single key ingredient forces a cache miss
//! - Corrupted stored artifact is rejected (never served) and transparently recomputed
//! - LRU eviction policy bounds entries and bytes, allowing GC to reclaim evicted artifacts
//! - Multi-operator "instrument page" (BEM skin load, receiver transfer, block exponential,
//!   component-mode basis) skips every cached operator on the second run and records time saved

use std::sync::atomic::{AtomicUsize, Ordering};

use fs_ledger::{
    ContentHash, Ledger, OPERATOR_KIND_BEM_RECEIVER_TRANSFER, OPERATOR_KIND_BEM_SKIN_LOAD,
    OPERATOR_KIND_COMPONENT_MODE_BASIS, OPERATOR_KIND_EXACT_LINEAR_EXPONENTIAL, OperatorCacheKey,
    OperatorCacheLookup, OperatorCachePolicy, OperatorCacheReceipt, OperatorCacheResolution,
    OperatorPrecision, decode_f64_slice_le, encode_f64_slice_le, hash_bytes,
};

fn base_key() -> OperatorCacheKey {
    OperatorCacheKey {
        operator_kind: OPERATOR_KIND_BEM_SKIN_LOAD.to_string(),
        operator_version: 1,
        geometry_fingerprint: hash_bytes(b"cello-top-plate-mesh-v3"),
        material_state_hash: hash_bytes(b"sitka-spruce-orthotropic-card-r1"),
        medium_state_hash: hash_bytes(b"air-293.15K-101325Pa-rh50"),
        discretization_grid_hash: hash_bytes(b"bem-p1-freqs-65Hz..4000Hz-128pts"),
        precision: OperatorPrecision::F64,
        kernel_code_id: "fs-bem::skin_load@0.1.0#det-v1".to_string(),
    }
}

fn sample_receipt(cost_ns: u64) -> OperatorCacheReceipt {
    OperatorCacheReceipt {
        compute_cost_ns: cost_ns,
        error_estimate: 1.25e-8,
        machine_fingerprint: "x86_64-avx2-det".to_string(),
        deterministic: true,
    }
}

/// Deterministic synthetic exact-linear 2x2 block exponential `exp(dt * A)`
/// computed directly via 16-term Taylor series for bitwise identity checks.
fn compute_block_exp_2x2(a: [f64; 4], dt: f64) -> Vec<u8> {
    let mut sum = [1.0, 0.0, 0.0, 1.0];
    let mut term = [1.0, 0.0, 0.0, 1.0];
    for k in 1..=20 {
        let s = dt / (k as f64);
        term = [
            s * (term[0] * a[0] + term[1] * a[2]),
            s * (term[0] * a[1] + term[1] * a[3]),
            s * (term[2] * a[0] + term[3] * a[2]),
            s * (term[2] * a[1] + term[3] * a[3]),
        ];
        for i in 0..4 {
            sum[i] += term[i];
        }
    }
    encode_f64_slice_le(&sum)
}

#[test]
fn hit_equals_recompute_bitwise_and_skips_recomputation() {
    let ledger = Ledger::open(":memory:").expect("open ledger");
    let policy = OperatorCachePolicy::default();
    let mut key = base_key();
    key.operator_kind = OPERATOR_KIND_EXACT_LINEAR_EXPONENTIAL.to_string();

    let mat = [-0.4, 12.5, -12.5, -0.4];
    let dt = 1.0 / 48_000.0;
    let calls = AtomicUsize::new(0);

    let first = ledger
        .get_or_compute_operator(&key, &policy, || -> Result<_, &'static str> {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok((compute_block_exp_2x2(mat, dt), sample_receipt(850_000)))
        })
        .expect("first run");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(matches!(
        first.resolution,
        OperatorCacheResolution::MissComputed { stored: true, .. }
    ));

    let second = ledger
        .get_or_compute_operator(&key, &policy, || -> Result<_, &'static str> {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok((compute_block_exp_2x2(mat, dt), sample_receipt(850_000)))
        })
        .expect("second run");
    assert_eq!(calls.load(Ordering::SeqCst), 1, "hit must not recompute");
    assert_eq!(
        second.resolution,
        OperatorCacheResolution::Hit {
            saved_compute_ns: 850_000,
            hit_count: 1,
        }
    );

    // Bitwise identical to fresh recomputation!
    let recomputed = compute_block_exp_2x2(mat, dt);
    assert_eq!(second.bytes, recomputed);
    assert_eq!(first.bytes, second.bytes);
    let decoded = decode_f64_slice_le(&second.bytes).expect("decode f64");
    let expected = decode_f64_slice_le(&recomputed).expect("decode recomputed");
    for (a, b) in decoded.iter().zip(&expected) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn changing_any_single_key_ingredient_causes_a_cache_miss() {
    let ledger = Ledger::open(":memory:").expect("open ledger");
    let policy = OperatorCachePolicy::default();
    let base = base_key();
    let payload = encode_f64_slice_le(&[1.0, -2.5, 3.75, 0.125]);
    ledger
        .put_operator_cache(&base, &payload, &sample_receipt(10_000), &policy)
        .expect("seed base entry");

    // Mutate each of the 8 key ingredients independently and assert every single one misses.
    let mut variants: Vec<(&str, OperatorCacheKey)> = Vec::new();
    {
        let mut k = base.clone();
        k.operator_kind = OPERATOR_KIND_BEM_RECEIVER_TRANSFER.to_string();
        variants.push(("operator_kind", k));
    }
    {
        let mut k = base.clone();
        k.operator_version += 1;
        variants.push(("operator_version", k));
    }
    {
        let mut k = base.clone();
        k.geometry_fingerprint = hash_bytes(b"cello-top-plate-mesh-v4");
        variants.push(("geometry_fingerprint", k));
    }
    {
        let mut k = base.clone();
        k.material_state_hash = hash_bytes(b"sitka-spruce-orthotropic-card-r2");
        variants.push(("material_state_hash", k));
    }
    {
        let mut k = base.clone();
        k.medium_state_hash = hash_bytes(b"air-298.15K-101325Pa-rh50");
        variants.push(("medium_state_hash", k));
    }
    {
        let mut k = base.clone();
        k.discretization_grid_hash = hash_bytes(b"bem-p1-freqs-65Hz..4000Hz-256pts");
        variants.push(("discretization_grid_hash", k));
    }
    {
        let mut k = base.clone();
        k.precision = OperatorPrecision::DoubleDouble;
        variants.push(("precision", k));
    }
    {
        let mut k = base.clone();
        k.kernel_code_id = "fs-bem::skin_load@0.1.1#det-v1".to_string();
        variants.push(("kernel_code_id", k));
    }

    let base_digest = base.digest().expect("base digest");
    for (field, variant) in variants {
        assert_ne!(
            variant.digest().expect("variant digest"),
            base_digest,
            "mutating {field} must change cache key digest"
        );
        assert!(
            matches!(
                ledger.lookup_operator_cache(&variant).expect("lookup"),
                OperatorCacheLookup::Miss
            ),
            "mutating {field} must miss cache"
        );
    }
}

#[test]
fn corrupted_artifact_is_rejected_and_transparently_recomputed() {
    let tmp = std::env::temp_dir().join(format!(
        "fs-ledger-opcache-corrupt-{}.db",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp);
    let tmp_str = tmp.to_str().expect("utf8 path");
    let ledger = Ledger::open(tmp_str).expect("open file ledger");
    let policy = OperatorCachePolicy::default();
    let key = base_key();
    let expected_bytes = encode_f64_slice_le(&[42.0, -17.25, 0.5, 99.125]);
    let expected_hash = hash_bytes(&expected_bytes);

    let report = ledger
        .put_operator_cache(&key, &expected_bytes, &sample_receipt(500_000), &policy)
        .expect("store operator");
    assert!(report.stored);
    assert_eq!(report.artifact_hash, expected_hash);
    drop(ledger);

    // Corrupt a payload byte directly in the underlying SQLite artifacts row
    // while keeping its stored hash key unchanged (simulating silent storage bitrot).
    let raw = fsqlite::AsyncConnection::open_sync(tmp_str).expect("open raw");
    let mut tampered = expected_bytes.clone();
    tampered[0] ^= 0xFF;
    let tampered_hash = hash_bytes(&tampered);
    raw.execute_with_params_sync(
        "UPDATE artifacts SET bytes = ?1 WHERE hash = ?2",
        &[
            fsqlite::SqliteValue::Blob(tampered.into()),
            fsqlite::SqliteValue::Blob(expected_hash.as_bytes().to_vec().into()),
        ],
    )
    .expect("inject bitrot");
    drop(raw);

    let ledger = Ledger::open(tmp_str).expect("reopen ledger");
    // Direct lookup MUST detect hash mismatch and refuse to serve corrupted bytes.
    let lookup = ledger.lookup_operator_cache(&key).expect("lookup");
    assert!(
        matches!(
            &lookup,
            OperatorCacheLookup::Corrupt {
                expected_hash: e,
                observed_hash: o,
                reason,
                ..
            } if *e == expected_hash
                && (*o == Some(tampered_hash) || reason.contains(&tampered_hash.to_hex()))
        ),
        "expected Corrupt detection naming tampered hash {}, got {lookup:?}",
        tampered_hash.to_hex()
    );

    // get_or_compute_operator MUST reject the corrupt row and regenerate exact bytes.
    let recomputes = AtomicUsize::new(0);
    let recovered = ledger
        .get_or_compute_operator(&key, &policy, || -> Result<_, &'static str> {
            recomputes.fetch_add(1, Ordering::SeqCst);
            Ok((expected_bytes.clone(), sample_receipt(500_000)))
        })
        .expect("recompute on corruption");
    assert_eq!(recomputes.load(Ordering::SeqCst), 1);
    assert_eq!(recovered.bytes, expected_bytes);
    assert!(matches!(
        recovered.resolution,
        OperatorCacheResolution::CorruptRecomputed {
            expected_hash: e,
            stored: false,
            ..
        } if e == expected_hash
    ));

    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
    let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
}

#[test]
fn lru_eviction_and_gc_reclamation_respect_policy_and_instrument_page_skips_second_run() {
    let ledger = Ledger::open(":memory:").expect("open ledger");

    // 1. Instrument page workflow: 4 invariant operators (BEM skin load, BEM receiver transfer,
    //    exact-linear block exponential, component-mode basis).
    let page_ops: [(&str, u64, Vec<f64>); 4] = [
        (
            OPERATOR_KIND_BEM_SKIN_LOAD,
            34_800_000_000,
            vec![1.1, 2.2, 3.3, 4.4],
        ),
        (
            OPERATOR_KIND_BEM_RECEIVER_TRANSFER,
            4_200_000_000,
            vec![0.5, -0.25, 0.75, 1.0],
        ),
        (
            OPERATOR_KIND_EXACT_LINEAR_EXPONENTIAL,
            95_000_000,
            vec![0.99, 0.01, -0.01, 0.99],
        ),
        (
            OPERATOR_KIND_COMPONENT_MODE_BASIS,
            610_000_000,
            vec![0.707, 0.707, -0.707, 0.707],
        ),
    ];

    let policy = OperatorCachePolicy::default();
    let compute_calls = AtomicUsize::new(0);

    // First run: all 4 operators miss and compute.
    for (kind, cost_ns, vals) in &page_ops {
        let mut k = base_key();
        k.operator_kind = (*kind).to_string();
        let out = ledger
            .get_or_compute_operator(&k, &policy, || -> Result<_, &'static str> {
                compute_calls.fetch_add(1, Ordering::SeqCst);
                Ok((encode_f64_slice_le(vals), sample_receipt(*cost_ns)))
            })
            .expect("first page run");
        assert!(matches!(
            out.resolution,
            OperatorCacheResolution::MissComputed { stored: true, .. }
        ));
    }
    assert_eq!(compute_calls.load(Ordering::SeqCst), 4);

    // Live cached artifacts are protected from GC.
    let gc_protected = ledger.gc_unreferenced_artifacts(false).expect("gc");
    assert_eq!(gc_protected.deleted, 0);

    // Second run of the exact same instrument page: skips EVERY cached operator & records time saved!
    let mut total_saved_ns = 0u64;
    for (kind, cost_ns, vals) in &page_ops {
        let mut k = base_key();
        k.operator_kind = (*kind).to_string();
        let out = ledger
            .get_or_compute_operator(&k, &policy, || -> Result<_, &'static str> {
                compute_calls.fetch_add(1, Ordering::SeqCst);
                Ok((encode_f64_slice_le(vals), sample_receipt(*cost_ns)))
            })
            .expect("second page run");
        match out.resolution {
            OperatorCacheResolution::Hit {
                saved_compute_ns,
                hit_count,
            } => {
                assert_eq!(saved_compute_ns, *cost_ns);
                assert_eq!(hit_count, 1);
                total_saved_ns += saved_compute_ns;
            }
            other => panic!("expected Hit on second run for {kind}, got {other:?}"),
        }
        assert_eq!(out.bytes, encode_f64_slice_le(vals));
    }
    assert_eq!(
        compute_calls.load(Ordering::SeqCst),
        4,
        "zero recomputations on second run"
    );
    let expected_saved: u64 = page_ops.iter().map(|(_, c, _)| *c).sum();
    assert_eq!(total_saved_ns, expected_saved);

    let stats = ledger.operator_cache_stats().expect("stats");
    assert_eq!(stats.entry_count, 4);
    assert_eq!(stats.total_hits, 4);
    assert_eq!(stats.total_saved_compute_ns, expected_saved);

    // 2. Tight policy enforces LRU eviction and allows GC to reclaim evicted artifacts.
    let tight = OperatorCachePolicy {
        max_entries: 2,
        max_total_bytes: 64,
        max_entry_bytes: 32,
    };
    let mut k5 = base_key();
    k5.operator_version = 99;
    let put5 = ledger
        .put_operator_cache(
            &k5,
            &encode_f64_slice_le(&[9.0, 8.0, 7.0, 6.0]),
            &sample_receipt(100),
            &tight,
        )
        .expect("put with eviction");
    assert!(put5.stored);
    assert_eq!(put5.evicted_entries, 3);
    assert_eq!(ledger.operator_cache_stats().unwrap().entry_count, 2);

    // Oversized operator cleanly bypasses cache without error.
    let mut huge_k = base_key();
    huge_k.operator_version = 100;
    let huge_put = ledger
        .put_operator_cache(&huge_k, &[0u8; 64], &sample_receipt(100), &tight)
        .expect("oversized bypass");
    assert!(!huge_put.stored);

    // Evicted artifacts are now reclaimable by GC!
    let gc_after = ledger
        .gc_unreferenced_artifacts(false)
        .expect("gc after eviction");
    assert_eq!(gc_after.deleted, 3);
    let _ = ContentHash::from_slice(&[0u8; 32]);
}

#[test]
fn receipt_json_rejects_duplicate_keys_and_inconsistent_bits_and_lru_is_monotone() {
    // 1. Negative zero normalizes to +0.0 across canonical JSON round-trip.
    let mut r = sample_receipt(100);
    r.error_estimate = -0.0;
    let json = r.to_canonical_json().expect("canonical json");
    let decoded = OperatorCacheReceipt::from_canonical_json(&json).expect("decode -0.0");
    assert_eq!(decoded.error_estimate.to_bits(), 0.0_f64.to_bits());

    // 2. Duplicate keys must be rejected.
    let dup = format!("{},\"tolerance\":1e-9}}", &json[..json.len() - 1]);
    assert!(
        OperatorCacheReceipt::from_canonical_json(&dup).is_none(),
        "duplicate key in canonical receipt must fail"
    );

    // 3. Contradictory error_estimate vs error_estimate_bits must be rejected.
    let bad_bits = json.replace(
        "\"error_estimate_bits\":0",
        &format!("\"error_estimate_bits\":{}", 1.0_f64.to_bits()),
    );
    assert_ne!(bad_bits, json);
    assert!(
        OperatorCacheReceipt::from_canonical_json(&bad_bits).is_none(),
        "mismatched error_estimate vs error_estimate_bits must fail"
    );

    // 4. Deterministic monotone LRU: touching entry A after inserting A and B keeps A alive
    //    when inserting C under max_entries = 2, even in a sub-nanosecond burst.
    let ledger = Ledger::open(":memory:").expect("open ledger");
    let policy = OperatorCachePolicy {
        max_entries: 2,
        max_total_bytes: 1024,
        max_entry_bytes: 256,
    };
    let mut ka = base_key();
    ka.operator_version = 1;
    let mut kb = base_key();
    kb.operator_version = 2;
    let mut kc = base_key();
    kc.operator_version = 3;

    ledger
        .put_operator_cache(
            &ka,
            &encode_f64_slice_le(&[1.0]),
            &sample_receipt(10),
            &policy,
        )
        .unwrap();
    ledger
        .put_operator_cache(
            &kb,
            &encode_f64_slice_le(&[2.0]),
            &sample_receipt(10),
            &policy,
        )
        .unwrap();
    // Touch A so A becomes strictly more recent than B.
    assert!(matches!(
        ledger.lookup_operator_cache(&ka).unwrap(),
        OperatorCacheLookup::Hit(ref hit) if hit.hit_count == 1
    ));
    // Inserting C with capacity 2 must evict B, NOT A!
    let put_c = ledger
        .put_operator_cache(
            &kc,
            &encode_f64_slice_le(&[3.0]),
            &sample_receipt(10),
            &policy,
        )
        .unwrap();
    assert_eq!(put_c.evicted_entries, 1);
    assert!(matches!(
        ledger.lookup_operator_cache(&ka).unwrap(),
        OperatorCacheLookup::Hit { .. }
    ));
    assert!(matches!(
        ledger.lookup_operator_cache(&kb).unwrap(),
        OperatorCacheLookup::Miss
    ));
}
