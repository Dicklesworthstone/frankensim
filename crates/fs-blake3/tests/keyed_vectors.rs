//! Official BLAKE3 keyed-mode conformance tests (WI-FS-129).
//!
//! Validates `fs_blake3::{Key, KeyLengthError, KeyedHasher, hash_keyed}`
//! against the verbatim official `BLAKE3-team/BLAKE3`
//! `test_vectors/test_vectors.json` fixture committed alongside its
//! `PROVENANCE` record, across chunk and tree boundaries (`0..=102400`),
//! compared on the fixed 32-byte default output (first 64 lowercase hex chars
//! of each extended output).

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use fs_blake3::{
    ContentHash, Key, KeyLengthError, KeyedHasher, hash_bytes, hash_domain, hash_keyed,
};

struct OfficialCase {
    input_len: usize,
    hash_hex_32: String,
    keyed_hash_hex_32: String,
    derive_key_hex_32: String,
}

struct OfficialVectors {
    key: String,
    context_string: String,
    cases: Vec<OfficialCase>,
}

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn fixture_dir() -> PathBuf {
    crate_dir()
        .join("tests")
        .join("fixtures")
        .join("blake3_test_vectors")
}

fn load_provenance() -> BTreeMap<String, String> {
    let path = fixture_dir().join("PROVENANCE");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
    let mut map = BTreeMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let (k, v) = trimmed
            .split_once('=')
            .unwrap_or_else(|| panic!("malformed PROVENANCE line: {trimmed:?}"));
        let prev = map.insert(k.trim().to_owned(), v.trim().to_owned());
        assert!(prev.is_none(), "duplicate PROVENANCE key: {k}");
    }
    map
}

fn verify_fixture_bytes(bytes: &[u8], prov: &BTreeMap<String, String>) -> Result<String, String> {
    let expected_len: usize = prov
        .get("file_bytes")
        .ok_or_else(|| "PROVENANCE missing file_bytes".to_owned())?
        .parse()
        .map_err(|err| format!("invalid file_bytes in PROVENANCE: {err}"))?;
    if bytes.len() != expected_len {
        return Err(format!(
            "fixture byte length mismatch: expected {expected_len}, got {}",
            bytes.len()
        ));
    }
    let expected_blake3 = prov
        .get("blake3")
        .ok_or_else(|| "PROVENANCE missing blake3".to_owned())?;
    let actual_blake3 = hash_bytes(bytes).to_hex();
    if &actual_blake3 != expected_blake3 {
        return Err(format!(
            "fixture BLAKE3 mismatch: expected {expected_blake3}, computed {actual_blake3}"
        ));
    }
    Ok(actual_blake3)
}

fn extract_json_string(line: &str, key: &str) -> Option<String> {
    let prefix = format!("\"{key}\": \"");
    let rest = line.trim().strip_prefix(&prefix)?;
    let raw = rest
        .strip_suffix("\",")
        .or_else(|| rest.strip_suffix('"'))?;
    Some(raw.to_owned())
}

fn extract_json_usize(line: &str, key: &str) -> Option<usize> {
    let prefix = format!("\"{key}\": ");
    let rest = line.trim().strip_prefix(&prefix)?;
    let digits = rest.strip_suffix(',').unwrap_or(rest);
    digits.parse().ok()
}

fn parse_official_vectors(text: &str) -> OfficialVectors {
    let mut key: Option<String> = None;
    let mut context_string: Option<String> = None;
    let mut cases = Vec::new();

    let mut cur_len: Option<usize> = None;
    let mut cur_hash: Option<String> = None;
    let mut cur_keyed: Option<String> = None;
    let mut cur_derive: Option<String> = None;

    for line in text.lines() {
        if key.is_none()
            && let Some(val) = extract_json_string(line, "key")
        {
            key = Some(val);
            continue;
        }
        if context_string.is_none()
            && let Some(val) = extract_json_string(line, "context_string")
        {
            context_string = Some(val);
            continue;
        }
        if let Some(n) = extract_json_usize(line, "input_len") {
            assert!(cur_len.is_none(), "nested or incomplete case before {n}");
            cur_len = Some(n);
            continue;
        }
        if let Some(h) = extract_json_string(line, "hash") {
            assert!(h.len() >= 64, "hash hex too short: {}", h.len());
            cur_hash = Some(h[..64].to_owned());
            continue;
        }
        if let Some(k) = extract_json_string(line, "keyed_hash") {
            assert!(k.len() >= 64, "keyed_hash hex too short: {}", k.len());
            cur_keyed = Some(k[..64].to_owned());
            continue;
        }
        if let Some(d) = extract_json_string(line, "derive_key") {
            assert!(d.len() >= 64, "derive_key hex too short: {}", d.len());
            cur_derive = Some(d[..64].to_owned());
            continue;
        }
        if cur_len.is_some() && cur_hash.is_some() && cur_keyed.is_some() && cur_derive.is_some() {
            cases.push(OfficialCase {
                input_len: cur_len.take().expect("checked is_some"),
                hash_hex_32: cur_hash.take().expect("checked is_some"),
                keyed_hash_hex_32: cur_keyed.take().expect("checked is_some"),
                derive_key_hex_32: cur_derive.take().expect("checked is_some"),
            });
        }
    }

    assert!(
        cur_len.is_none() && cur_hash.is_none() && cur_keyed.is_none() && cur_derive.is_none(),
        "trailing incomplete case in test_vectors.json"
    );

    OfficialVectors {
        key: key.expect("test_vectors.json must contain top-level key"),
        context_string: context_string
            .expect("test_vectors.json must contain top-level context_string"),
        cases,
    }
}

fn load_verified_vectors() -> (OfficialVectors, String) {
    let prov = load_provenance();
    let fixture_path = fixture_dir().join("test_vectors.json");
    let raw = fs::read(&fixture_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", fixture_path.display()));
    let blake3_hex = verify_fixture_bytes(&raw, &prov)
        .unwrap_or_else(|err| panic!("PROVENANCE verification failed: {err}"));
    let text = String::from_utf8(raw).expect("test_vectors.json is UTF-8");
    let vectors = parse_official_vectors(&text);
    let expected_cases: usize = prov["cases"]
        .parse()
        .expect("PROVENANCE cases must parse as usize");
    assert_eq!(vectors.cases.len(), expected_cases);
    (vectors, blake3_hex)
}

fn make_pattern_input(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i % 251) as u8).collect()
}

fn check_keyed_case(key: &Key, input: &[u8], expected_hex_32: &str) -> Result<ContentHash, String> {
    let expected = ContentHash::from_hex(expected_hex_32)
        .ok_or_else(|| format!("invalid expected 32-byte hex: {expected_hex_32:?}"))?;
    let computed = hash_keyed(key, input);
    if computed != expected {
        return Err(format!(
            "keyed_hash mismatch for input_len={}: expected_first_32={}, computed_first_32={}",
            input.len(),
            expected.to_hex(),
            computed.to_hex(),
        ));
    }
    Ok(computed)
}

#[test]
fn official_vector_fixture_matches_pinned_provenance_digest() {
    let prov = load_provenance();
    for required in [
        "source_repo",
        "source_path",
        "upstream_commit",
        "source_url",
        "sha256",
        "blake3",
        "file_bytes",
        "cases",
    ] {
        assert!(
            prov.get(required).is_some_and(|v| !v.is_empty()),
            "PROVENANCE missing required key {required}"
        );
    }

    let (vectors, digest) = load_verified_vectors();
    assert_eq!(vectors.key, "whats the Elvish word for friend");
    assert_eq!(vectors.key.len(), Key::LEN);
    assert_eq!(
        vectors.context_string,
        "BLAKE3 2019-12-27 16:29:52 test vectors context"
    );
    assert_eq!(vectors.cases.len(), 35);

    let lengths: Vec<usize> = vectors.cases.iter().map(|c| c.input_len).collect();
    for boundary in [
        0usize, 1, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 2048, 2049, 3072, 3073, 4096, 4097,
        8192, 8193, 16384, 31744, 102_400,
    ] {
        assert!(
            lengths.contains(&boundary),
            "expected official boundary length {boundary} in fixture"
        );
    }
    eprintln!(
        "WI_FS_129_PROVENANCE branch=accepted cases={} fixture_blake3={} upstream_commit={}",
        vectors.cases.len(),
        digest,
        prov["upstream_commit"],
    );
}

#[test]
fn all_official_keyed_vectors_match_first_32_bytes_across_chunk_and_tree_boundaries() {
    let (vectors, digest) = load_verified_vectors();
    let key = Key::try_from(vectors.key.as_bytes()).expect("official key is exactly 32 bytes");

    for case in &vectors.cases {
        let input = make_pattern_input(case.input_len);
        let computed = check_keyed_case(&key, &input, &case.keyed_hash_hex_32)
            .unwrap_or_else(|err| panic!("{err} (fixture_blake3={digest})"));
        assert_eq!(computed.to_hex(), case.keyed_hash_hex_32);
    }
    eprintln!(
        "WI_FS_129_KEYED_VECTORS branch=accepted passed={}/{} max_input_len={} fixture_blake3={}",
        vectors.cases.len(),
        vectors.cases.len(),
        vectors.cases.last().map_or(0, |c| c.input_len),
        digest,
    );
}

#[test]
fn streaming_keyed_hasher_matches_one_shot_across_arbitrary_splits() {
    let (vectors, _) = load_verified_vectors();
    let key = Key::try_from(vectors.key.as_bytes()).expect("official key is 32 bytes");

    for case in &vectors.cases {
        let input = make_pattern_input(case.input_len);
        let expected = ContentHash::from_hex(&case.keyed_hash_hex_32).expect("valid hex");
        assert_eq!(hash_keyed(&key, &input), expected);

        // Two-way splits across block, chunk, and tree edges with empty chunks interspersed.
        let mut splits = vec![0usize, case.input_len];
        for candidate in [
            1usize,
            2,
            7,
            63,
            64,
            65,
            127,
            128,
            129,
            1023,
            1024,
            1025,
            2048,
            2049,
            4096,
            4097,
            8192,
            8193,
            case.input_len / 2,
            case.input_len.saturating_sub(1),
        ] {
            if candidate <= case.input_len && !splits.contains(&candidate) {
                splits.push(candidate);
            }
        }
        for split in splits {
            let mut hasher = KeyedHasher::new(&key);
            hasher.update(&[]);
            hasher.update(&input[..split]);
            let mid = hasher.finalize();
            assert_eq!(
                mid,
                hash_keyed(&key, &input[..split]),
                "interleaved prefix finalize mismatch len={} split={}",
                case.input_len,
                split
            );
            hasher.update(&[]);
            hasher.update(&input[split..]);
            hasher.update(&[]);
            assert_eq!(
                hasher.finalize(),
                expected,
                "two-way split mismatch len={} split={}",
                case.input_len,
                split
            );
            assert_eq!(
                hasher.finalize(),
                expected,
                "repeated finalize mismatch len={} split={}",
                case.input_len,
                split
            );
        }

        // Fixed and prime-stride multi-chunk streaming.
        let strides: &[usize] = if case.input_len <= 4097 {
            &[1, 3, 7, 63, 64, 65, 1023, 1024, 1025]
        } else {
            &[7, 63, 1023, 1024, 1025, 4099]
        };
        for &stride in strides {
            let mut hasher = KeyedHasher::new(&key);
            for chunk in input.chunks(stride) {
                hasher.update(chunk);
            }
            assert_eq!(
                hasher.finalize(),
                expected,
                "stride streaming mismatch len={} stride={}",
                case.input_len,
                stride
            );
        }
    }

    // `core::fmt::Write` parity.
    let mut writer = KeyedHasher::new(&key);
    write!(writer, "alpha:{}:omega", 123_456u64).expect("fmt::Write is infallible");
    assert_eq!(writer.finalize(), hash_keyed(&key, b"alpha:123456:omega"));
}

#[test]
fn key_type_enforces_exact_32_bytes_and_redacts_debug() {
    assert_eq!(Key::LEN, 32);

    let raw = [0x5Au8; 32];
    let from_bytes = Key::from_bytes(raw);
    let from_into: Key = raw.into();
    let from_slice = Key::from_slice(&raw).expect("32-byte slice must succeed");
    let from_try = Key::try_from(raw.as_slice()).expect("32-byte TryFrom must succeed");
    assert_eq!(from_bytes, from_into);
    assert_eq!(from_bytes, from_slice);
    assert_eq!(from_bytes, from_try);
    assert_eq!(from_bytes.as_bytes(), &raw);

    for bad_len in [0usize, 1, 2, 15, 16, 31, 33, 48, 64, 128] {
        let buf = vec![0x3Cu8; bad_len];
        assert!(
            Key::from_slice(&buf).is_none(),
            "from_slice must refuse length {bad_len}"
        );
        let err: KeyLengthError = match Key::try_from(buf.as_slice()) {
            Ok(_) => panic!("TryFrom must refuse length {bad_len}"),
            Err(err) => err,
        };
        assert_eq!(err.expected(), 32);
        assert_eq!(err.actual(), bad_len);
        assert!(err.to_string().contains(&bad_len.to_string()));
    }

    let secret = Key::from_bytes(*b"whats the Elvish word for friend");
    let dbg_key = format!("{secret:?}");
    assert_eq!(dbg_key, "Key([REDACTED])");
    assert!(!dbg_key.contains("Elvish"));
    assert!(!dbg_key.contains("7768"));

    let dbg_hasher = format!("{:?}", KeyedHasher::new(&secret));
    assert_eq!(dbg_hasher, "KeyedHasher([REDACTED])");
}

#[test]
fn keyed_mode_separates_from_plain_and_derive_key_and_preserves_existing_vectors() {
    let (vectors, _) = load_verified_vectors();
    let key = Key::try_from(vectors.key.as_bytes()).expect("official key is 32 bytes");

    for case in &vectors.cases {
        let input = make_pattern_input(case.input_len);
        let plain = hash_bytes(&input);
        let derived = hash_domain(&vectors.context_string, &input);
        let derived_with_key_str = hash_domain(&vectors.key, &input);
        let keyed = hash_keyed(&key, &input);

        // Existing plain and derive-key official vectors remain bit-identical.
        assert_eq!(
            plain.to_hex(),
            case.hash_hex_32,
            "plain hash vector changed at len={}",
            case.input_len
        );
        assert_eq!(
            derived.to_hex(),
            case.derive_key_hex_32,
            "derive-key vector changed at len={}",
            case.input_len
        );

        // Keyed output differs from plain and derive-key outputs for the same input.
        assert_ne!(
            keyed, plain,
            "keyed output collided with plain hash at len={}",
            case.input_len
        );
        assert_ne!(
            keyed, derived,
            "keyed output collided with derive-key output at len={}",
            case.input_len
        );
        assert_ne!(
            keyed, derived_with_key_str,
            "keyed output collided with hash_domain(key, input) at len={}",
            case.input_len
        );
    }
}

#[test]
fn planted_negative_controls_fail_on_key_input_or_expected_mutation() {
    let prov = load_provenance();
    let (vectors, _) = load_verified_vectors();
    let official_key_bytes = *b"whats the Elvish word for friend";
    let key = Key::from_bytes(official_key_bytes);

    // 1. Flip 1 bit in key -> must fail official keyed vectors on empty, single-chunk, and multi-chunk cases.
    let mut bad_key_bytes = official_key_bytes;
    bad_key_bytes[0] ^= 0x01;
    let bad_key = Key::from_bytes(bad_key_bytes);
    for target_len in [0usize, 1024, 1025, 102_400] {
        let case = vectors
            .cases
            .iter()
            .find(|c| c.input_len == target_len)
            .expect("boundary length present");
        let input = make_pattern_input(target_len);
        let err = check_keyed_case(&bad_key, &input, &case.keyed_hash_hex_32)
            .expect_err("1-bit key flip must fail keyed vector check");
        assert!(err.contains("keyed_hash mismatch"));
    }

    // 2. Flip 1 bit in input at chunk/tree boundaries -> must fail.
    let multi = vectors
        .cases
        .iter()
        .find(|c| c.input_len == 2049)
        .expect("2049 case present");
    for flip_pos in [0usize, 1023, 1024, 2048] {
        let mut mutated = make_pattern_input(multi.input_len);
        mutated[flip_pos] ^= 0x80;
        let err = check_keyed_case(&key, &mutated, &multi.keyed_hash_hex_32)
            .expect_err("1-bit input flip must fail keyed vector check");
        assert!(err.contains("keyed_hash mismatch"));
    }

    // 3. Flip 1 hex nibble in expected output -> must fail.
    let case_1025 = vectors
        .cases
        .iter()
        .find(|c| c.input_len == 1025)
        .expect("1025 case present");
    let mut bad_expected = case_1025.keyed_hash_hex_32.clone();
    let last_char = bad_expected.pop().expect("non-empty hex");
    bad_expected.push(if last_char == '0' { '1' } else { '0' });
    let err = check_keyed_case(&key, &make_pattern_input(1025), &bad_expected)
        .expect_err("1-nibble expected flip must fail keyed vector check");
    assert!(err.contains("keyed_hash mismatch"));

    // 4. Flip 1 byte in committed fixture bytes -> PROVENANCE digest check must fail.
    let mut mutated_fixture =
        fs::read(fixture_dir().join("test_vectors.json")).expect("read fixture");
    mutated_fixture[0] ^= 0x01;
    let err = verify_fixture_bytes(&mutated_fixture, &prov)
        .expect_err("mutated fixture must fail PROVENANCE digest verification");
    assert!(err.contains("BLAKE3 mismatch"));
}

#[test]
fn contract_no_claim_list_keeps_kdf_and_xof_and_drops_general_keyed_hashing() {
    // Compile-time signature check: keyed mode returns fixed 32-byte ContentHash (no XOF).
    let _one_shot: fn(&Key, &[u8]) -> ContentHash = hash_keyed;
    let _stream_finalize: fn(&KeyedHasher) -> ContentHash = KeyedHasher::finalize;

    let contract_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("CONTRACT.md");
    let contract = fs::read_to_string(&contract_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", contract_path.display()));
    let no_claim_section = contract
        .split_once("## No-claim boundaries")
        .map(|(_, tail)| tail)
        .expect("CONTRACT.md must contain a '## No-claim boundaries' section");

    let lower = no_claim_section.to_ascii_lowercase();
    assert!(
        lower.contains("kdf"),
        "CONTRACT.md no-claim section must still name public KDF API"
    );
    assert!(
        lower.contains("xof"),
        "CONTRACT.md no-claim section must still name extended (XOF) output"
    );
    assert!(
        !lower.contains("keyed hashing"),
        "CONTRACT.md no-claim section must no longer list general-purpose keyed hashing: {no_claim_section}"
    );
    eprintln!(
        "WI_FS_129_CONTRACT_NOCLAIM branch=accepted kdf=present xof=present general_keyed_hashing=absent"
    );
}
