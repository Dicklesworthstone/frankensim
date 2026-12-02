//! Integration tests for scene schema `frankensim.system.v1` (WI-FS-081):
//! explicit `matdb` and `card_hash` card references, `fs_qty` unit checking,
//! echoed element IDs and duplicate-ID refusal, `v0` deprecation policy and
//! unknown-schema refusal, CLI `--json` placement, and byte-identical replay.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_blake3::hash_domain;
use fs_evidence::ValidityDomain;
use fs_matdb::{
    InterpolationPolicy, MaterialStateId, NormalizedMaterialCardPack, NormalizedPack,
    PropertyClaim, PropertyKey, PropertyValue, Provenance, UncertaintyModel,
};
use fs_matdb_store::{CatalogPack, MaterialStore};
use fs_qty::Dims;

const SCENE_DIGEST_DOMAIN: &str = "org.frankensim.fs-cli.system-scene.source.v1";

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Minimal strict RFC 8259 JSON parser (zero external deps, duplicate-key strict)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[Self]> {
        match self {
            Self::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    fn as_obj(&self) -> Option<&BTreeMap<String, Self>> {
        match self {
            Self::Obj(o) => Some(o),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&Self> {
        self.as_obj()?.get(key)
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected string at {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(byte) = self.peek() {
            match byte {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    self.parse_escape(&mut out)?;
                }
                0x00..=0x1F => {
                    return Err(format!("raw control character in string at {}", self.pos));
                }
                _ => {
                    let rest = std::str::from_utf8(&self.bytes[self.pos..])
                        .map_err(|e| format!("invalid UTF-8 at {}: {e}", self.pos))?;
                    let ch = rest.chars().next().ok_or("unexpected end of string")?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err("unterminated string".to_owned())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or("truncated unicode escape")?;
        let hex = std::str::from_utf8(slice).map_err(|e| e.to_string())?;
        let unit = u16::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
        self.pos += 4;
        Ok(unit)
    }

    fn parse_escape(&mut self, out: &mut String) -> Result<(), String> {
        let Some(esc) = self.peek() else {
            return Err("unterminated escape".to_owned());
        };
        self.pos += 1;
        match esc {
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'/' => out.push('/'),
            b'b' => out.push('\u{0008}'),
            b'f' => out.push('\u{000C}'),
            b'n' => out.push('\n'),
            b'r' => out.push('\r'),
            b't' => out.push('\t'),
            b'u' => {
                let unit = self.parse_hex4()?;
                let ch = if (0xD800..=0xDBFF).contains(&unit) {
                    if !self.bytes[self.pos..].starts_with(b"\\u") {
                        return Err("unpaired high surrogate".to_owned());
                    }
                    self.pos += 2;
                    let low = self.parse_hex4()?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err("invalid low surrogate".to_owned());
                    }
                    let code =
                        0x10000 + ((u32::from(unit) - 0xD800) << 10) + (u32::from(low) - 0xDC00);
                    char::from_u32(code).ok_or("invalid unicode scalar")?
                } else if (0xDC00..=0xDFFF).contains(&unit) {
                    return Err("unpaired low surrogate".to_owned());
                } else {
                    char::from_u32(u32::from(unit)).ok_or("invalid unicode scalar")?
                };
                out.push(ch);
            }
            other => return Err(format!("invalid escape byte {other}")),
        }
        Ok(())
    }

    fn parse_num(&mut self) -> Result<f64, String> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        text.parse::<f64>().map_err(|e| format!("{text:?}: {e}"))
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(JsonVal::Bool(true))
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(JsonVal::Bool(false))
            }
            Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(JsonVal::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_num().map(JsonVal::Num),
            other => Err(format!("unexpected token {other:?} at {}", self.pos)),
        }
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_val()?;
            if map.insert(key.clone(), val).is_some() {
                return Err(format!("duplicate key {key:?}"));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
            }
        }
    }
}

fn parse_json(input: &str) -> JsonVal {
    let mut parser = JsonParser::new(input);
    let val = parser
        .parse_val()
        .unwrap_or_else(|e| panic!("JSON parse failed: {e}\ninput: {input}"));
    parser.skip_ws();
    assert_eq!(
        parser.pos,
        parser.bytes.len(),
        "trailing bytes after JSON value in: {input}"
    );
    val
}

// ---------------------------------------------------------------------------
// Path, scratch, and binary helpers
// ---------------------------------------------------------------------------

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/system_scene_v1")
        .join(name)
}

fn example_path(rel: &str) -> PathBuf {
    repo_root().join("examples/system").join(rel)
}

fn make_scratch_dir(label: &str) -> PathBuf {
    let id = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir()
        .join("fs_cli_system_scene_v1")
        .join(format!("{}-{}-{label}", std::process::id(), id));
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn copy_demo_packs(dir: &Path) -> (NormalizedMaterialCardPack, NormalizedMaterialCardPack) {
    let ni_bytes =
        std::fs::read(example_path("nickel200/nickel-200-annealed.fsmcdpk")).expect("read ni");
    let st_bytes =
        std::fs::read(example_path("steel316/stainless-316-nasa.fsmcdpk")).expect("read st");
    std::fs::write(dir.join("nickel-200-annealed.fsmcdpk"), &ni_bytes).expect("write ni");
    std::fs::write(dir.join("stainless-316-nasa.fsmcdpk"), &st_bytes).expect("write st");
    let ni = NormalizedMaterialCardPack::from_bytes(&ni_bytes).expect("decode ni");
    let st = NormalizedMaterialCardPack::from_bytes(&st_bytes).expect("decode st");
    (ni, st)
}

fn local_card_refs_scene() -> String {
    std::fs::read_to_string(fixture_path("card_refs.json"))
        .expect("read card_refs.json")
        .replace(
            "../../../../examples/system/nickel200/nickel-200-annealed.fsmcdpk",
            "nickel-200-annealed.fsmcdpk",
        )
        .replace(
            "../../../../examples/system/steel316/stainless-316-nasa.fsmcdpk",
            "stainless-316-nasa.fsmcdpk",
        )
}

fn run_bin(args: &[&str]) -> (i32, Vec<u8>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(args)
        .output()
        .expect("spawn frankensim");
    (
        out.status.code().unwrap_or(-1),
        out.stdout,
        String::from_utf8(out.stderr).expect("utf8 stderr"),
    )
}

fn assert_refused_diag(scene_path: &Path, expected_code: &str, expected_field: &str) -> JsonVal {
    let path_str = scene_path.to_str().expect("utf8 path");
    let (code, stdout, stderr) = run_bin(&["system", path_str, "--json"]);
    assert_eq!(code, 3, "expected exit 3 for {path_str}, stderr={stderr}");
    assert!(
        stdout.is_empty(),
        "expected empty stdout on refusal for {path_str}"
    );
    let diag = parse_json(&stderr);
    assert_eq!(
        diag.get("schema").and_then(JsonVal::as_str),
        Some("frankensim.system.diagnostic.v0")
    );
    assert_eq!(
        diag.get("code").and_then(JsonVal::as_str),
        Some(expected_code),
        "stderr={stderr}"
    );
    assert_eq!(
        diag.get("field").and_then(JsonVal::as_str),
        Some(expected_field),
        "stderr={stderr}"
    );
    diag
}

fn assert_v1_matches_v0(v0_path: &Path, v1_path: &Path, checks: &[(&str, &str)]) {
    let (c0, out0, err0) = run_bin(&["system", v0_path.to_str().unwrap(), "--json"]);
    let (c1, out1, err1) = run_bin(&["system", v1_path.to_str().unwrap(), "--json"]);
    assert_eq!(c0, 0, "v0 failed for {}: {err0}", v0_path.display());
    assert_eq!(c1, 0, "v1 failed for {}: {err1}", v1_path.display());
    assert!(
        err0.is_empty() && err1.is_empty(),
        "err0={err0} err1={err1}"
    );

    let r0 = parse_json(std::str::from_utf8(&out0).unwrap());
    let r1 = parse_json(std::str::from_utf8(&out1).unwrap());
    let e0 = r0.get("elements").and_then(JsonVal::as_arr).unwrap();
    let e1 = r1.get("elements").and_then(JsonVal::as_arr).unwrap();
    for &(elem, field) in checks {
        let a = find_by_key(e0, "name", elem)
            .get("state")
            .and_then(|s| s.get(field))
            .and_then(JsonVal::as_f64)
            .unwrap();
        let b = find_by_key(e1, "id", elem)
            .get("state")
            .and_then(|s| s.get(field))
            .and_then(JsonVal::as_f64)
            .unwrap();
        assert!(
            (a - b).abs() <= 1e-11 * a.abs().max(1.0),
            "{elem}.{field} mismatch: v0={a} vs v1={b}"
        );
    }
    let s0 = r0
        .get("totals")
        .and_then(|t| t.get("stored_change_j"))
        .and_then(JsonVal::as_f64)
        .unwrap();
    let s1 = r1
        .get("totals")
        .and_then(|t| t.get("stored_change_j"))
        .and_then(JsonVal::as_f64)
        .unwrap();
    assert!(
        (s0 - s1).abs() <= 1e-11 * s0.abs().max(1.0),
        "stored_change_j mismatch: v0={s0} vs v1={s1}"
    );
}

fn find_by_key<'a>(arr: &'a [JsonVal], key: &str, expected: &str) -> &'a JsonVal {
    arr.iter()
        .find(|item| item.get(key).and_then(JsonVal::as_str) == Some(expected))
        .unwrap_or_else(|| panic!("missing entry with {key}={expected:?} in {arr:?}"))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn v1_scene_resolves_matdb_and_card_hash_references_to_content_identities() {
    let fixture = fixture_path("card_refs.json");
    let scene_bytes = std::fs::read(&fixture).expect("read fixture");
    let expected_digest = hash_domain(SCENE_DIGEST_DOMAIN, &scene_bytes).to_hex();

    let ni_pack = NormalizedMaterialCardPack::from_bytes(
        &std::fs::read(example_path("nickel200/nickel-200-annealed.fsmcdpk")).expect("read ni"),
    )
    .expect("decode ni");
    let st_pack = NormalizedMaterialCardPack::from_bytes(
        &std::fs::read(example_path("steel316/stainless-316-nasa.fsmcdpk")).expect("read st"),
    )
    .expect("decode st");

    let (code, stdout, stderr) = run_bin(&["--json", "system", fixture.to_str().unwrap()]);
    assert_eq!(code, 0, "stderr={stderr}");
    assert!(stderr.is_empty(), "expected empty stderr, got {stderr}");

    let report = parse_json(std::str::from_utf8(&stdout).expect("utf8 stdout"));
    assert_eq!(
        report.get("schema").and_then(JsonVal::as_str),
        Some("frankensim.system.result.v1")
    );
    assert_eq!(
        report.get("scene_schema").and_then(JsonVal::as_str),
        Some("frankensim.system.v1")
    );
    assert_eq!(
        report.get("scene_digest").and_then(JsonVal::as_str),
        Some(expected_digest.as_str())
    );
    let time_s = report
        .get("time_s")
        .and_then(JsonVal::as_f64)
        .expect("time_s");
    assert!((time_s - 2.0).abs() < 1e-12, "time_s={time_s}");
    let steps = report
        .get("steps")
        .and_then(JsonVal::as_f64)
        .expect("steps");
    assert!(steps >= 4.0, "expected >= 4 steps, got {steps}");

    let refs = report
        .get("card_references")
        .and_then(JsonVal::as_arr)
        .expect("card_references array");
    assert_eq!(refs.len(), 2);
    let mats = report
        .get("materials")
        .and_then(JsonVal::as_arr)
        .expect("materials array");
    assert_eq!(mats.len(), 2);

    assert_card_ref_matches(refs, mats, "nickel_wire", "matdb", &ni_pack);
    assert_card_ref_matches(refs, mats, "steel_wall", "card_hash", &st_pack);

    // Verify physical sanity and energy conservation.
    let elems = report
        .get("elements")
        .and_then(JsonVal::as_arr)
        .expect("elements");
    let core_temp = find_by_key(elems, "id", "core")
        .get("state")
        .and_then(|s| s.get("temperature_k"))
        .and_then(JsonVal::as_f64)
        .expect("core temperature_k");
    assert!(
        core_temp > 293.15 && core_temp < 400.0,
        "core temperature out of expected heated span: {core_temp}"
    );
    let residual = report
        .get("totals")
        .and_then(|t| t.get("energy_residual_j"))
        .and_then(JsonVal::as_f64)
        .expect("energy_residual_j");
    assert!(
        residual.abs() < 1e-6,
        "energy residual too large: {residual}"
    );
}

fn assert_card_ref_matches(
    refs: &[JsonVal],
    mats: &[JsonVal],
    material: &str,
    expected_ref_kind: &str,
    pack: &NormalizedMaterialCardPack,
) {
    let entry = find_by_key(refs, "material", material);
    assert_eq!(
        entry.get("ref_kind").and_then(JsonVal::as_str),
        Some(expected_ref_kind)
    );
    assert_eq!(
        entry.get("pack_id").and_then(JsonVal::as_str),
        Some(pack.pack_id())
    );
    assert_eq!(
        entry.get("card_hash").and_then(JsonVal::as_str),
        Some(pack.card().content_hash().to_hex().as_str())
    );
    assert_eq!(
        entry.get("pack_hash").and_then(JsonVal::as_str),
        Some(pack.content_hash().to_hex().as_str())
    );
    let mat = find_by_key(mats, "name", material);
    assert_eq!(mat.get("card_hash"), entry.get("card_hash"));
    assert_eq!(mat.get("pack_hash"), entry.get("pack_hash"));
}

#[test]
fn v1_scene_resolves_cards_from_sealed_matdb_store() {
    let fixture = fixture_path("card_refs.json");
    let (fc, fout, ferr) = run_bin(&["--json", "system", fixture.to_str().unwrap()]);
    assert_eq!(fc, 0, "fixture failed: {ferr}");
    let pack_report = parse_json(std::str::from_utf8(&fout).expect("utf8"));
    let expected_temp = find_by_key(
        pack_report
            .get("elements")
            .and_then(JsonVal::as_arr)
            .unwrap(),
        "id",
        "core",
    )
    .get("state")
    .and_then(|s| s.get("temperature_k"))
    .and_then(JsonVal::as_f64)
    .unwrap();

    let dir = make_scratch_dir("sealed_store");
    let (ni_pack, st_pack) = copy_demo_packs(&dir);
    let store_path = dir.join("catalog.sqlite");
    let store = MaterialStore::open(store_path.to_str().unwrap()).expect("open store");
    store
        .ingest_bundle(&[
            CatalogPack::MaterialCard(ni_pack.clone()),
            CatalogPack::MaterialCard(st_pack.clone()),
        ])
        .expect("ingest bundle");
    store.seal_corpus().expect("seal corpus");
    drop(store);

    let store_scene = local_card_refs_scene().replace(
        "\"packs\": [\n      \"nickel-200-annealed.fsmcdpk\",\n      \"stainless-316-nasa.fsmcdpk\"\n    ]",
        "\"stores\": [\"catalog.sqlite\"]",
    );
    let store_scene_path = dir.join("store_scene.json");
    std::fs::write(&store_scene_path, store_scene).expect("write store_scene");

    let (sc, sout, serr) = run_bin(&["system", store_scene_path.to_str().unwrap(), "--json"]);
    assert_eq!(sc, 0, "store scene failed: {serr}");
    let store_report = parse_json(std::str::from_utf8(&sout).expect("utf8"));
    let refs = store_report
        .get("card_references")
        .and_then(JsonVal::as_arr)
        .unwrap();
    let mats = store_report
        .get("materials")
        .and_then(JsonVal::as_arr)
        .unwrap();
    assert_card_ref_matches(refs, mats, "nickel_wire", "matdb", &ni_pack);
    assert_card_ref_matches(refs, mats, "steel_wall", "card_hash", &st_pack);

    let store_temp = find_by_key(
        store_report
            .get("elements")
            .and_then(JsonVal::as_arr)
            .unwrap(),
        "id",
        "core",
    )
    .get("state")
    .and_then(|s| s.get("temperature_k"))
    .and_then(JsonVal::as_f64)
    .unwrap();
    assert!((store_temp - expected_temp).abs() < 1e-12);
}

#[test]
fn unknown_card_hash_matdb_name_and_mismatched_pin_refuse_with_named_diagnostics() {
    assert_refused_diag(
        &fixture_path("unknown_hash.json"),
        "system-card-unknown-hash",
        "materials.steel_wall.card_hash",
    );

    let dir = make_scratch_dir("card_ref_refusals");
    let (ni_pack, st_pack) = copy_demo_packs(&dir);
    let base = local_card_refs_scene();
    let st_card_hex = st_pack.card().content_hash().to_hex();

    let cases: &[(&str, String, &str, &str)] = &[
        (
            "unknown_matdb.json",
            base.replace(
                "nickel-200-annealed-special-metals-2006",
                "no-such-matdb-pack",
            ),
            "system-card-unknown-matdb",
            "materials.nickel_wire.matdb",
        ),
        (
            "malformed_hash.json",
            base.replace(&st_card_hex, "NOT-A-VALID-64-HEX-DIGEST"),
            "system-card-hash-invalid",
            "materials.steel_wall.card_hash",
        ),
        (
            "pack_hash_as_card_hash.json",
            base.replace(&st_card_hex, &st_pack.content_hash().to_hex()),
            "system-card-unknown-hash",
            "materials.steel_wall.card_hash",
        ),
        (
            "pin_mismatch.json",
            base.replace(
                "\"matdb\": \"nickel-200-annealed-special-metals-2006\",",
                &format!(
                    "\"matdb\": \"nickel-200-annealed-special-metals-2006\",\n      \"card_hash\": \"{st_card_hex}\","
                ),
            ),
            "system-card-ref-mismatch",
            "materials.nickel_wire.card_hash",
        ),
        (
            "missing_card_ref.json",
            base.replace("\"matdb\": \"nickel-200-annealed-special-metals-2006\",", ""),
            "system-card-ref",
            "materials.nickel_wire",
        ),
    ];
    for (filename, content, code, field) in cases {
        let path = dir.join(filename);
        std::fs::write(&path, content).unwrap();
        assert_refused_diag(&path, code, field);
    }

    // Matching matdb + card_hash pin on the same material succeeds.
    let double_pinned = dir.join("double_pinned.json");
    std::fs::write(
        &double_pinned,
        base.replace(
            "\"matdb\": \"nickel-200-annealed-special-metals-2006\",",
            &format!(
                "\"matdb\": \"nickel-200-annealed-special-metals-2006\",\n      \"card_hash\": \"{}\",",
                ni_pack.card().content_hash().to_hex()
            ),
        ),
    )
    .unwrap();
    let (ok_code, _, ok_err) = run_bin(&[
        "system",
        double_pinned.to_str().unwrap(),
        "--validate",
        "--json",
    ]);
    assert_eq!(ok_code, 0, "double-pinned valid card failed: {ok_err}");
}

#[test]
fn missing_or_dimensionally_wrong_units_are_refused_with_named_diagnostics() {
    assert_refused_diag(
        &fixture_path("bad_unit.json"),
        "system-unit-dimension",
        "scene.duration",
    );

    let dir = make_scratch_dir("unit_refusals");
    let _ = copy_demo_packs(&dir);
    let base = local_card_refs_scene();

    let cases: &[(&str, String, &str, &str)] = &[
        (
            "bare_number_duration.json",
            base.replace("\"duration\": \"2 s\"", "\"duration\": 2.0"),
            "system-unit-missing",
            "scene.duration",
        ),
        (
            "unitless_string_step.json",
            base.replace("\"step\": \"500 ms\"", "\"step\": \"0.5\""),
            "system-unit-missing",
            "scene.step",
        ),
        (
            "structured_missing_unit.json",
            base.replace(
                "\"area\": {\"value\": 2.0e-7, \"unit\": \"m^2\"}",
                "\"area\": {\"value\": 2.0e-7}",
            ),
            "system-unit-missing",
            "elements.wire.area.unit",
        ),
        (
            "structured_empty_unit.json",
            base.replace(
                "\"area\": {\"value\": 2.0e-7, \"unit\": \"m^2\"}",
                "\"area\": {\"value\": 2.0e-7, \"unit\": \"\"}",
            ),
            "system-unit-missing",
            "elements.wire.area.unit",
        ),
        (
            "unknown_unit.json",
            base.replace("\"duration\": \"2 s\"", "\"duration\": \"2 furlongs\""),
            "system-unit-invalid",
            "scene.duration",
        ),
        (
            "wrong_dim_length.json",
            base.replace("\"length\": \"1 m\"", "\"length\": \"1 kg\""),
            "system-unit-dimension",
            "elements.wire.length",
        ),
        (
            "wrong_dim_prescribe.json",
            base.replace("\"temperature\": \"300 K\"", "\"temperature\": \"300 Pa\""),
            "system-unit-dimension",
            "connections[3].temperature",
        ),
        (
            "v0_bare_si_field.json",
            base.replace("\"duration\": \"2 s\"", "\"duration_s\": 2.0"),
            "system-unit-missing",
            "scene.duration_s",
        ),
    ];

    for (filename, content, expected_code, expected_field) in cases {
        let path = dir.join(filename);
        std::fs::write(&path, content).unwrap();
        assert_refused_diag(&path, expected_code, expected_field);
    }
}

#[test]
fn run_output_echoes_every_element_id_and_duplicate_element_id_is_refused() {
    let fixture = fixture_path("card_refs.json");
    let (code, stdout, stderr) = run_bin(&["system", fixture.to_str().unwrap(), "--json"]);
    assert_eq!(code, 0, "stderr={stderr}");
    let report = parse_json(std::str::from_utf8(&stdout).unwrap());

    let echoed_ids: Vec<&str> = report
        .get("element_ids")
        .and_then(JsonVal::as_arr)
        .expect("element_ids")
        .iter()
        .map(|v| v.as_str().expect("string id"))
        .collect();
    assert_eq!(echoed_ids, vec!["wire", "core", "wall"]);

    let element_obj_ids: Vec<&str> = report
        .get("elements")
        .and_then(JsonVal::as_arr)
        .expect("elements")
        .iter()
        .map(|el| {
            let id = el.get("id").and_then(JsonVal::as_str).expect("element.id");
            let name = el
                .get("name")
                .and_then(JsonVal::as_str)
                .expect("element.name");
            assert_eq!(id, name);
            id
        })
        .collect();
    assert_eq!(element_obj_ids, echoed_ids);

    // Negative controls: duplicate ID in array form, duplicate key in object form, and invalid '.'.
    let dir = make_scratch_dir("element_ids");
    let _ = copy_demo_packs(&dir);
    let base = local_card_refs_scene();

    let dup_arr = dir.join("dup_array_id.json");
    std::fs::write(
        &dup_arr,
        base.replace("\"id\": \"core\"", "\"id\": \"wire\""),
    )
    .unwrap();
    let (vc, _, verr) = run_bin(&["system", dup_arr.to_str().unwrap(), "--validate", "--json"]);
    assert_eq!(vc, 3, "expected --validate refusal on duplicate id: {verr}");
    let vdiag = parse_json(&verr);
    assert_eq!(
        vdiag.get("code").and_then(JsonVal::as_str),
        Some("system-duplicate-element-id")
    );
    assert_refused_diag(&dup_arr, "system-duplicate-element-id", "elements[1].id");

    let dup_obj = dir.join("dup_object_id.json");
    std::fs::write(
        &dup_obj,
        r#"{
          "schema": "frankensim.system.v1",
          "duration": "1 s",
          "step": "0.5 s",
          "elements": {
            "m": {"kind": "mass", "mass": "1 kg"},
            "m": {"kind": "mass", "mass": "2 kg"}
          },
          "connections": []
        }"#,
    )
    .unwrap();
    let (oc, _, oerr) = run_bin(&["system", dup_obj.to_str().unwrap(), "--validate", "--json"]);
    assert_eq!(oc, 3, "expected duplicate object key refusal: {oerr}");
    assert!(oerr.contains("duplicate key"), "stderr={oerr}");

    let dotted_id = dir.join("dotted_id.json");
    std::fs::write(
        &dotted_id,
        base.replace("\"id\": \"wire\"", "\"id\": \"wire.1\""),
    )
    .unwrap();
    assert_refused_diag(&dotted_id, "system-element-id", "elements[0].id");
}

#[test]
fn unknown_schema_refuses_and_v0_follows_documented_deprecation_policy() {
    let dir = make_scratch_dir("schema_versions");
    let _ = copy_demo_packs(&dir);
    let base = local_card_refs_scene();

    let unknown = dir.join("unknown_schema.json");
    std::fs::write(
        &unknown,
        base.replace("frankensim.system.v1", "frankensim.system.v99"),
    )
    .unwrap();
    assert_refused_diag(&unknown, "system-schema-version", "scene.schema");

    let missing_schema = dir.join("missing_schema.json");
    std::fs::write(
        &missing_schema,
        r#"{"duration":"1 s","step":"0.5 s","elements":[],"connections":[]}"#,
    )
    .unwrap();
    assert_refused_diag(&missing_schema, "system-schema-version", "scene.schema");

    // v0 compatibility mode: runs cleanly with result.v0 and empty stderr,
    // and --validate --json marks deprecated: true.
    let v0_example = example_path("hydraulic_accumulator.json");
    let (rc, rout, rerr) = run_bin(&["system", v0_example.to_str().unwrap(), "--json"]);
    assert_eq!(rc, 0, "v0 run failed: {rerr}");
    assert!(rerr.is_empty(), "v0 run must keep stderr empty: {rerr}");
    let v0_report = parse_json(std::str::from_utf8(&rout).unwrap());
    assert_eq!(
        v0_report.get("schema").and_then(JsonVal::as_str),
        Some("frankensim.system.result.v0")
    );

    let (vc, vout, verr) = run_bin(&[
        "system",
        v0_example.to_str().unwrap(),
        "--validate",
        "--json",
    ]);
    assert_eq!(vc, 0, "v0 validate failed: {verr}");
    assert!(verr.is_empty());
    let v0_val = parse_json(std::str::from_utf8(&vout).unwrap());
    assert_eq!(
        v0_val.get("scene_schema").and_then(JsonVal::as_str),
        Some("frankensim.system.v0")
    );
    assert_eq!(v0_val.get("valid").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        v0_val.get("deprecated").and_then(JsonVal::as_bool),
        Some(true)
    );

    // Frozen v0 policy: v1-only top-level fields are refused on v0 scenes.
    let v0_with_v1_field = dir.join("v0_frozen.json");
    let raw_v0 = std::fs::read_to_string(&v0_example).unwrap();
    std::fs::write(
        &v0_with_v1_field,
        raw_v0.replace(
            "\"schema\": \"frankensim.system.v0\",",
            "\"schema\": \"frankensim.system.v0\", \"card_catalog\": {},",
        ),
    )
    .unwrap();
    let (fc, _, ferr) = run_bin(&["system", v0_with_v1_field.to_str().unwrap(), "--json"]);
    assert_eq!(fc, 3, "frozen v0 must refuse card_catalog: {ferr}");
    assert!(ferr.contains("card_catalog"), "stderr={ferr}");
}

#[test]
fn cli_flag_order_and_repeated_validation_and_run_outputs_are_byte_identical() {
    let fixture = fixture_path("card_refs.json");
    let path_str = fixture.to_str().unwrap();

    // Run outputs: --json before system vs after scene path, plus repeat.
    let (c1, out1, err1) = run_bin(&["--json", "system", path_str]);
    let (c2, out2, err2) = run_bin(&["system", path_str, "--json"]);
    let (c3, out3, err3) = run_bin(&["system", path_str, "--json"]);
    assert_eq!((c1, c2, c3), (0, 0, 0), "stderrs: {err1} | {err2} | {err3}");
    assert!(err1.is_empty() && err2.is_empty() && err3.is_empty());
    assert_eq!(out1, out2, "--json before vs after scene path differed");
    assert_eq!(out2, out3, "repeated run outputs were not byte-identical");

    // Validation outputs: --json before system vs after scene path, plus repeat.
    let (v1, vout1, verr1) = run_bin(&["--json", "system", path_str, "--validate"]);
    let (v2, vout2, verr2) = run_bin(&["system", path_str, "--validate", "--json"]);
    let (v3, vout3, verr3) = run_bin(&["system", path_str, "--validate", "--json"]);
    assert_eq!(
        (v1, v2, v3),
        (0, 0, 0),
        "stderrs: {verr1} | {verr2} | {verr3}"
    );
    assert!(verr1.is_empty() && verr2.is_empty() && verr3.is_empty());
    assert_eq!(vout1, vout2, "validation --json placement differed");
    assert_eq!(
        vout2, vout3,
        "repeated validation outputs were not byte-identical"
    );

    let val_doc = parse_json(std::str::from_utf8(&vout1).unwrap());
    assert_eq!(
        val_doc.get("schema").and_then(JsonVal::as_str),
        Some("frankensim.system.validation.v1")
    );
    assert_eq!(
        val_doc.get("deprecated").and_then(JsonVal::as_bool),
        Some(false)
    );

    // Leading unknown option before the scene path must refuse with exit 2 (usage).
    let (uc, _, uerr) = run_bin(&["system", "--bogus", path_str, "--json"]);
    assert_eq!(uc, 2, "expected usage exit 2, got {uc}, stderr={uerr}");
}

#[test]
fn unit_conversions_match_si_v0_physics_quantitatively() {
    let dir = make_scratch_dir("unit_equivalence");
    let v1_scene_path = dir.join("hydraulic_v1.json");
    std::fs::write(
        &v1_scene_path,
        r#"{
          "schema": "frankensim.system.v1",
          "units": {"system": "SI"},
          "duration": "2000 ms",
          "step": "1 ms",
          "elements": [
            {"id": "store", "kind": "accumulator", "capacitance": "1e-9 m^3/Pa", "volume": "200 mL"},
            {"id": "drain", "kind": "hydraulic_resistor", "resistance": "1 GPa*s/m^3"},
            {"id": "supply", "kind": "flow_source", "flow": "-0.1 L/s"},
            {"id": "oil", "kind": "heat_capacity", "capacity": "50 J/K", "temperature": "26.85 degC"}
          ],
          "connections": [
            {"common_effort": ["store.p", "drain.a", "supply.p"]},
            {"prescribe": "drain.b", "pressure": "0 kPa"},
            {"route": "drain.heat", "to": [["oil.heat", 1.0]]}
          ]
        }"#,
    )
    .unwrap();

    let v0_path = example_path("hydraulic_accumulator.json");
    let (c0, out0, err0) = run_bin(&["system", v0_path.to_str().unwrap(), "--json"]);
    let (c1, out1, err1) = run_bin(&["system", v1_scene_path.to_str().unwrap(), "--json"]);
    assert_eq!(c0, 0, "v0 failed: {err0}");
    assert_eq!(c1, 0, "v1 failed: {err1}");

    let r0 = parse_json(std::str::from_utf8(&out0).unwrap());
    let r1 = parse_json(std::str::from_utf8(&out1).unwrap());

    let e0 = r0.get("elements").and_then(JsonVal::as_arr).unwrap();
    let e1 = r1.get("elements").and_then(JsonVal::as_arr).unwrap();
    for (elem, field) in [
        ("store", "volume_m3"),
        ("store", "pressure_pa"),
        ("oil", "temperature_k"),
    ] {
        let a = find_by_key(e0, "name", elem)
            .get("state")
            .and_then(|s| s.get(field))
            .and_then(JsonVal::as_f64)
            .unwrap();
        let b = find_by_key(e1, "id", elem)
            .get("state")
            .and_then(|s| s.get(field))
            .and_then(JsonVal::as_f64)
            .unwrap();
        assert!(
            (a - b).abs() <= 1e-11 * a.abs().max(1.0),
            "{elem}.{field} mismatch: v0={a} vs v1={b}"
        );
    }
    let s0 = r0
        .get("totals")
        .and_then(|t| t.get("stored_change_j"))
        .and_then(JsonVal::as_f64)
        .unwrap();
    let s1 = r1
        .get("totals")
        .and_then(|t| t.get("stored_change_j"))
        .and_then(JsonVal::as_f64)
        .unwrap();
    assert!((s0 - s1).abs() <= 1e-11 * s0.abs().max(1.0), "{s0} vs {s1}");
}

#[test]
fn card_catalog_conflicts_and_system_ledger_routing_work_for_v1() {
    let dir = make_scratch_dir("conflict_and_ledger");
    let (ni_pack, _) = copy_demo_packs(&dir);

    // Build a distinct pack with the same pack_id but a different MaterialStateId.
    let mut alt_state: MaterialStateId = ni_pack.card().id().clone();
    alt_state.process = "cold-worked-conflict-fixture".to_owned();
    let alt_pack =
        NormalizedMaterialCardPack::new(alt_state, ni_pack.claims_pack().clone()).expect("alt");
    std::fs::write(dir.join("nickel-conflict.fsmcdpk"), alt_pack.to_bytes()).unwrap();

    let conflict_scene = local_card_refs_scene().replace(
        "\"stainless-316-nasa.fsmcdpk\"",
        "\"stainless-316-nasa.fsmcdpk\", \"nickel-conflict.fsmcdpk\"",
    );
    let conflict_path = dir.join("conflict.json");
    std::fs::write(&conflict_path, conflict_scene).unwrap();
    assert_refused_diag(
        &conflict_path,
        "system-card-catalog-conflict",
        "scene.card_catalog",
    );

    // Ledger routing (`frankensim --json run <v1-scene> <ledger.db>`).
    let ledger_path = dir.join("v1_run.db");
    let fixture = fixture_path("card_refs.json");
    let (lc, lout, lerr) = run_bin(&[
        "--json",
        "run",
        fixture.to_str().unwrap(),
        ledger_path.to_str().unwrap(),
    ]);
    assert_eq!(lc, 0, "ledger run of v1 scene failed: {lerr}");
    let ldoc = parse_json(std::str::from_utf8(&lout).unwrap());
    assert_eq!(
        ldoc.get("status").and_then(JsonVal::as_str),
        Some("completed")
    );
    assert_eq!(ldoc.get("checker").and_then(JsonVal::as_str), Some("pass"));
    assert!(
        ldoc.get("run")
            .and_then(JsonVal::as_str)
            .is_some_and(|id| id.starts_with("system-")),
        "expected system-<hash> run id: {ldoc:?}"
    );
}

const TORSION_V0_SCENE: &str = r#"{
  "schema": "frankensim.system.v0",
  "duration_s": 0.2,
  "step_s": 0.002,
  "elements": {
    "wheel": {"kind": "inertia", "inertia_kg_m2": 0.002},
    "wire": {
      "kind": "torsion_spring",
      "stiffness_n_m_rad": 5.0,
      "cubic_n_m_rad3": 2.0,
      "twist_rad": 0.3141592653589793
    },
    "motor": {"kind": "torque", "torque_n_m": 0.4}
  },
  "connections": [
    {"join": ["wheel.p", "wire.a", "motor.p"]},
    {"prescribe": "wire.b", "angular_velocity_rad_s": 0}
  ]
}"#;

const TORSION_V1_SCENE: &str = r#"{
  "schema": "frankensim.system.v1",
  "duration": "200 ms",
  "step": "2 ms",
  "elements": [
    {"id": "wheel", "kind": "inertia", "inertia": "2 g*m^2"},
    {
      "id": "wire",
      "kind": "torsion_spring",
      "stiffness": "5 N*m/rad",
      "cubic": "2 N*m/rad^3",
      "twist": "18 deg"
    },
    {"id": "motor", "kind": "torque", "torque": "400 mN*m"}
  ],
  "connections": [
    {"join": ["wheel.p", "wire.a", "motor.p"]},
    {"prescribe": "wire.b", "angular_velocity": "0 rad/s"}
  ]
}"#;

#[test]
fn torsion_spring_twist_and_cubic_lower_and_match_v0_physics() {
    let dir = make_scratch_dir("torsion_spring_v1");
    let v0_path = dir.join("torsion_v0.json");
    let v1_path = dir.join("torsion_v1.json");
    std::fs::write(&v0_path, TORSION_V0_SCENE).unwrap();
    std::fs::write(&v1_path, TORSION_V1_SCENE).unwrap();
    assert_v1_matches_v0(
        &v0_path,
        &v1_path,
        &[
            ("wheel", "angle_rad"),
            ("wheel", "angular_velocity_rad_s"),
            ("wire", "twist_rad"),
        ],
    );

    let cases: &[(&str, String, &str, &str)] = &[
        (
            "bare_twist_rad.json",
            TORSION_V1_SCENE.replace("\"twist\": \"18 deg\"", "\"twist_rad\": 0.1"),
            "system-unit-missing",
            "elements.wire.twist_rad",
        ),
        (
            "bare_cubic.json",
            TORSION_V1_SCENE.replace("\"cubic\": \"2 N*m/rad^3\"", "\"cubic_n_m_rad3\": 2.0"),
            "system-unit-missing",
            "elements.wire.cubic_n_m_rad3",
        ),
        (
            "wrong_dim_twist.json",
            TORSION_V1_SCENE.replace("\"twist\": \"18 deg\"", "\"twist\": \"0.1 m\""),
            "system-unit-dimension",
            "elements.wire.twist",
        ),
        (
            "wrong_dim_cubic.json",
            TORSION_V1_SCENE.replace("\"cubic\": \"2 N*m/rad^3\"", "\"cubic\": \"2 N/m^3\""),
            "system-unit-dimension",
            "elements.wire.cubic",
        ),
    ];
    for (filename, content, code, field) in cases {
        let path = dir.join(filename);
        std::fs::write(&path, content).unwrap();
        assert_refused_diag(&path, code, field);
    }

    // Legacy mis-mapped `angle` key must not silently lower onto `torsion_spring`.
    let bad_angle = dir.join("torsion_angle_key.json");
    std::fs::write(
        &bad_angle,
        TORSION_V1_SCENE.replace("\"twist\": \"18 deg\"", "\"angle\": \"18 deg\""),
    )
    .unwrap();
    let (rc, _, err) = run_bin(&["system", bad_angle.to_str().unwrap(), "--json"]);
    assert_eq!(rc, 3, "torsion_spring.angle must refuse, stderr={err}");
}

const GAS_V0_SCENE: &str = r#"{
  "schema": "frankensim.system.v0",
  "duration_s": 0.1,
  "step_s": 0.01,
  "elements": {
    "high": {
      "kind": "gas_volume",
      "gas_constant_j_kg_k": 287.0,
      "heat_capacity_ratio": 1.4,
      "volume_m3": 2.0e-3,
      "pressure_pa": 6.0e5,
      "temperature_k": 293.15
    },
    "low": {
      "kind": "gas_volume",
      "gas_constant_j_kg_k": 287.0,
      "heat_capacity_ratio": 1.4,
      "volume_m3": 2.0e-3,
      "pressure_pa": 1.0e5,
      "temperature_k": 293.15
    },
    "valve": {"kind": "restriction", "conductance_kg_s_pa": 1.0e-9}
  },
  "connections": [
    {"join": ["high.stream", "valve.a"]},
    {"join": ["low.stream", "valve.b"]},
    {"prescribe": "high.heat", "heat_rate_w": 0},
    {"prescribe": "low.heat", "heat_rate_w": 0}
  ]
}"#;

const GAS_V1_REST_SCENE: &str = r#"{
  "schema": "frankensim.system.v1",
  "duration": "100 ms",
  "step": "10 ms",
  "elements": [
    {
      "id": "high",
      "kind": "gas_volume",
      "gas_constant": "287 J/kg/K",
      "heat_capacity_ratio": 1.4,
      "volume": "2 L",
      "pressure": "600 kPa",
      "temperature": "20 degC"
    },
    {
      "id": "low",
      "kind": "gas_volume",
      "gas_constant": "287 J/kg/K",
      "heat_capacity_ratio": 1.4,
      "volume": "2 L",
      "pressure": "100 kPa",
      "temperature": "20 degC"
    },
    {"id": "valve", "kind": "restriction", "conductance": "1 g/s/MPa"}
  ],
  "connections": [
    {"join": ["high.stream", "valve.a"]},
    {"join": ["low.stream", "valve.b"]},
    {"prescribe": "high.heat", "heat_rate": "0 W"},
    {"prescribe": "low.heat", "heat_rate": "0 W"}
  ]
}"#;

fn assert_gas_and_restriction_lowerings(dir: &Path) {
    let v0_path = dir.join("gas_v0.json");
    let v1_rest_path = dir.join("gas_v1_rest.json");
    let v1_mod_path = dir.join("gas_v1_mod.json");
    let v1_mod = GAS_V1_REST_SCENE
        .replace(
            "{\"id\": \"valve\", \"kind\": \"restriction\", \"conductance\": \"1 g/s/MPa\"}",
            "{\"id\": \"valve\", \"kind\": \"modulated_restriction\", \"conductance\": \"2 g/s/MPa\"}",
        )
        .replace(
            "{\"join\": [\"low.stream\", \"valve.b\"]},",
            "{\"join\": [\"low.stream\", \"valve.b\"]},\n    {\"prescribe\": \"valve.opening\", \"opening\": 0.5},",
        );
    std::fs::write(&v0_path, GAS_V0_SCENE).unwrap();
    std::fs::write(&v1_rest_path, GAS_V1_REST_SCENE).unwrap();
    std::fs::write(&v1_mod_path, &v1_mod).unwrap();

    let gas_checks = &[
        ("high", "pressure_pa"),
        ("high", "temperature_k"),
        ("low", "pressure_pa"),
    ];
    assert_v1_matches_v0(&v0_path, &v1_rest_path, gas_checks);
    assert_v1_matches_v0(&v0_path, &v1_mod_path, gas_checks);

    for (name, body, code, field) in [
        (
            "gas_bare_pressure.json",
            GAS_V1_REST_SCENE.replace("\"pressure\": \"600 kPa\"", "\"pressure_pa\": 600000.0"),
            "system-unit-missing",
            "elements.high.pressure_pa",
        ),
        (
            "gas_bare_r.json",
            GAS_V1_REST_SCENE.replacen(
                "\"gas_constant\": \"287 J/kg/K\"",
                "\"gas_constant_j_kg_k\": 287.0",
                1,
            ),
            "system-unit-missing",
            "elements.high.gas_constant_j_kg_k",
        ),
        (
            "rest_bare_cond.json",
            GAS_V1_REST_SCENE.replace(
                "\"conductance\": \"1 g/s/MPa\"",
                "\"conductance_kg_s_pa\": 1e-9",
            ),
            "system-unit-missing",
            "elements.valve.conductance_kg_s_pa",
        ),
        (
            "mod_rest_wrong_dim.json",
            v1_mod.replace(
                "\"conductance\": \"2 g/s/MPa\"",
                "\"conductance\": \"2 W/K\"",
            ),
            "system-unit-dimension",
            "elements.valve.conductance",
        ),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, body).unwrap();
        assert_refused_diag(&p, code, field);
    }
}

const GAP_V1_SCENE: &str = r#"{
  "schema": "frankensim.system.v1",
  "duration": "1000 ms",
  "step": "62.5 ms",
  "elements": [
    {
      "id": "field",
      "kind": "gap_capacitor",
      "epsilon_area": "1500 mF*m",
      "gap_limits": ["500 mm", "1500 mm"],
      "gap": "100 cm",
      "charge": "1200 mC"
    },
    {"id": "body", "kind": "mass", "mass": "2000 g", "position": "1000 mm"},
    {"id": "push", "kind": "force", "force": "50 mN"},
    {"id": "load", "kind": "resistor_branch", "resistance": "800 mOhm"},
    {"id": "case", "kind": "heat_capacity", "capacity": "1 kJ/K", "temperature": "26.85 degC"}
  ],
  "connections": [
    {"join": ["body.p", {"port": "field.gap", "ratio": -1}, "push.p"]},
    {"common_effort": ["field.field", "load.a"]},
    {"prescribe": "load.b", "voltage": "0 V"},
    {"route": "load.heat", "to": [["case.heat", 1.0]]}
  ]
}"#;

const NONLINEAR_RLC_V1_SCENE: &str = r#"{
  "schema": "frankensim.system.v1",
  "duration": "500 ms",
  "step": "0.5 ms",
  "sample_every": "5 ms",
  "elements": [
    {
      "id": "capacitor",
      "kind": "nonlinear_capacitor",
      "charge_voltage_curve": [
        ["-40 mC", "-6 V"], ["-20 mC", "-2 V"], ["0 C", "0 V"],
        ["20 mC", "2 V"], ["40 mC", "6 V"]
      ],
      "charge": "32 mC"
    },
    {
      "id": "coil",
      "kind": "nonlinear_inductor",
      "flux_current_curve": [
        ["-100 mWb", "-3 A"], ["-50 mWb", "-1 A"], ["0 Wb", "0 A"],
        ["50 mWb", "1 A"], ["100 mWb", "3 A"]
      ],
      "flux": "-40 mWb"
    },
    {"id": "load", "kind": "resistor_branch", "resistance": "10 Ohm"},
    {"id": "source", "kind": "current_source", "current": "-50 mA"},
    {"id": "case", "kind": "heat_capacity", "capacity": "10 J/K", "temperature": "300 K"}
  ],
  "connections": [
    {"common_effort": ["capacitor.p", "coil.p", "load.a", "source.p"]},
    {"prescribe": "load.b", "voltage": "0 V"},
    {"route": "load.heat", "to": [["case.heat", 1.0]]}
  ]
}"#;

const HEAT_NODE_V1_SCENE: &str = r#"{
  "schema": "frankensim.system.v1",
  "duration": "200 s",
  "step": "500 ms",
  "sample_every": "20 s",
  "elements": [
    {"id": "pad", "kind": "heat_capacity", "capacity": "50 J/K", "temperature": "400 K"},
    {"id": "disc", "kind": "heat_capacity", "capacity": "120 J/K", "temperature": "300 K"},
    {"id": "plane", "kind": "heat_node", "conductances": ["2000 mW/K", "6 W/K"], "temperature": "325 K"},
    {"id": "rubbing", "kind": "heater", "power": "30 W"}
  ],
  "connections": [
    {"join": ["pad.heat", "plane.body0"]},
    {"join": ["disc.heat", "plane.body1"]},
    {"join": ["plane.source", "rubbing.heat"]}
  ]
}"#;

const RADIATIVE_V1_SCENE: &str = r#"{
  "schema": "frankensim.system.v1",
  "duration": "4 s",
  "step": "125 ms",
  "sample_every": "500 ms",
  "elements": [
    {"id": "hot", "kind": "heat_capacity", "capacity": "1 kJ/K", "temperature": "600 K"},
    {"id": "cold", "kind": "heat_capacity", "capacity": "2 kJ/K", "temperature": "300 K"},
    {"id": "exchange", "kind": "gray_radiation", "area": "2500 cm^2", "emissivity_a": 0.8, "emissivity_b": 0.6}
  ],
  "connections": [
    {"join": ["hot.heat", "exchange.a"]},
    {"join": ["cold.heat", "exchange.b"]}
  ]
}"#;

fn assert_gap_and_route_lowerings(dir: &Path) {
    let gap_path = dir.join("gap_v1.json");
    std::fs::write(&gap_path, GAP_V1_SCENE).unwrap();
    assert_v1_matches_v0(
        &example_path("gap_capacitor.json"),
        &gap_path,
        &[("field", "gap_m"), ("field", "charge_c")],
    );

    let route_rest = dir.join("gap_route_rest.json");
    std::fs::write(
        &route_rest,
        GAP_V1_SCENE.replace(
            "{\"route\": \"load.heat\", \"to\": [[\"case.heat\", 1.0]]}",
            "{\"route\": \"load.heat\", \"to\": [[\"case.heat\", 0.5]], \"rest\": {\"sink\": \"ambient\", \"temperature\": \"26.85 degC\"}}",
        ),
    )
    .unwrap();
    let (rc, _, err) = run_bin(&["system", route_rest.to_str().unwrap(), "--json"]);
    assert_eq!(rc, 0, "route rest.temperature failed: {err}");

    let route_bare = dir.join("gap_route_bare_k.json");
    std::fs::write(
        &route_bare,
        GAP_V1_SCENE.replace(
            "{\"route\": \"load.heat\", \"to\": [[\"case.heat\", 1.0]]}",
            "{\"route\": \"load.heat\", \"to\": [[\"case.heat\", 0.5]], \"rest\": {\"sink\": \"ambient\", \"temperature_k\": 300.0}}",
        ),
    )
    .unwrap();
    assert_refused_diag(
        &route_bare,
        "system-unit-missing",
        "connections[3].rest.temperature_k",
    );

    let gap_bare_limits = dir.join("gap_bare_limits.json");
    std::fs::write(
        &gap_bare_limits,
        GAP_V1_SCENE.replace(
            "\"gap_limits\": [\"500 mm\", \"1500 mm\"]",
            "\"gap_limits_m\": [0.5, 1.5]",
        ),
    )
    .unwrap();
    assert_refused_diag(
        &gap_bare_limits,
        "system-unit-missing",
        "elements.field.gap_limits_m",
    );
}

fn assert_nonlinear_rlc_and_thermal_lowerings(dir: &Path) {
    let rlc_path = dir.join("rlc_v1.json");
    std::fs::write(&rlc_path, NONLINEAR_RLC_V1_SCENE).unwrap();
    assert_v1_matches_v0(
        &example_path("nonlinear_rlc.json"),
        &rlc_path,
        &[("coil", "flux_wb"), ("capacitor", "charge_c")],
    );

    let heat_path = dir.join("heat_node_v1.json");
    std::fs::write(&heat_path, HEAT_NODE_V1_SCENE).unwrap();
    assert_v1_matches_v0(
        &example_path("heated_plane.json"),
        &heat_path,
        &[("pad", "temperature_k"), ("disc", "temperature_k")],
    );

    // Gray radiation retains non-SI `emissivity_a` without false-positive `_a` refusal.
    let rad_path = dir.join("radiative_v1.json");
    std::fs::write(&rad_path, RADIATIVE_V1_SCENE).unwrap();
    assert_v1_matches_v0(
        &example_path("radiative_exchange.json"),
        &rad_path,
        &[("hot", "temperature_k"), ("cold", "temperature_k")],
    );

    for (name, body, code, field) in [
        (
            "rlc_bare_flux.json",
            NONLINEAR_RLC_V1_SCENE.replace("\"flux\": \"-40 mWb\"", "\"flux_wb\": -0.04"),
            "system-unit-missing",
            "elements.coil.flux_wb",
        ),
        (
            "rlc_bare_knot.json",
            NONLINEAR_RLC_V1_SCENE.replace("[\"-100 mWb\", \"-3 A\"]", "[-0.1, -3.0]"),
            "system-unit-missing",
            "elements.coil.flux_current_curve[0][0]",
        ),
        (
            "heat_bare_conds.json",
            HEAT_NODE_V1_SCENE.replace(
                "\"conductances\": [\"2000 mW/K\", \"6 W/K\"]",
                "\"conductances_w_k\": [2.0, 6.0]",
            ),
            "system-unit-missing",
            "elements.plane.conductances_w_k",
        ),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, body).unwrap();
        assert_refused_diag(&p, code, field);
    }
}

#[test]
fn completed_element_lowerings_validate_and_run_and_bare_si_keys_refuse() {
    let dir = make_scratch_dir("completed_lowerings");
    assert_gas_and_restriction_lowerings(&dir);
    assert_gap_and_route_lowerings(&dir);
    assert_nonlinear_rlc_and_thermal_lowerings(&dir);

    // Unmapped element kinds must refuse bare SI-suffixed keys (top-level and nested) per D6.
    for (name, elem_json, code, field) in [
        (
            "unmapped_friction.json",
            r#"{"id": "f", "kind": "friction_interface", "normal_n": 10.0, "law": {"coulomb": {"static_mu": 0.3, "kinetic_mu": 0.2}}}"#,
            "system-unit-missing",
            "elements.f.normal_n",
        ),
        (
            "unmapped_modal_top.json",
            r#"{"id": "m", "kind": "modal_structure", "sample_rate_hz": 1000.0, "modes": [], "attachments": {}}"#,
            "system-unit-missing",
            "elements.m.sample_rate_hz",
        ),
        (
            "unmapped_modal_nested.json",
            r#"{"id": "m", "kind": "modal_structure", "modes": [{"frequency_hz": 100.0, "damping_ratio": 0.01}], "attachments": {}}"#,
            "system-unit-missing",
            "elements.m.modes[0].frequency_hz",
        ),
        (
            "unmapped_timeline.json",
            r#"{"id": "tl", "kind": "thermal_timeline", "max_step_s": 0.01, "laws": [], "cells": []}"#,
            "system-unit-missing",
            "elements.tl.max_step_s",
        ),
    ] {
        let path = dir.join(name);
        std::fs::write(
            &path,
            format!(
                r#"{{"schema":"frankensim.system.v1","duration":"1 s","step":"100 ms","elements":[{elem_json}],"connections":[]}}"#
            ),
        )
        .unwrap();
        assert_refused_diag(&path, code, field);
    }
}

fn assert_material_state_unit_guards(dir: &Path, base: &str) {
    let last_ni_state =
        r#"{"name": "source-constant-heat-treatment-known", "value": "0", "kind": "dimensional"}"#;
    for (filename, content, code, field) in [
        (
            "state_bare_semantic.json",
            base.replace(
                last_ni_state,
                &format!(
                    r#"{last_ni_state},
        {{"name": "pressure", "value": "101325", "kind": "pressure"}}"#
                ),
            ),
            "system-unit-missing",
            "materials.nickel_wire.state[5].value",
        ),
        (
            "state_bare_legacy.json",
            base.replace(
                last_ni_state,
                &format!(
                    r#"{last_ni_state},
        {{"name": "normal_pressure", "value": "313000", "kind": "legacy"}}"#
                ),
            ),
            "system-unit-missing",
            "materials.nickel_wire.state[5].value",
        ),
        (
            "state_bare_undeclared_dim.json",
            base.replace(
                last_ni_state,
                &format!(
                    r#"{last_ni_state},
        {{"name": "pressure", "value": "101325", "kind": "dimensional"}}"#
                ),
            ),
            "system-unit-missing",
            "materials.nickel_wire.state[5].value",
        ),
        (
            "state_wrong_type_bool.json",
            base.replacen(r#""value": "1""#, r#""value": true"#, 1),
            "system-unit-invalid",
            "materials.nickel_wire.state[0].value",
        ),
        (
            "state_invalid_unit.json",
            base.replacen(r#""value": "1""#, r#""value": "100 furlongs""#, 1),
            "system-unit-invalid",
            "materials.nickel_wire.state[0].value",
        ),
        (
            "state_underflow_zero.json",
            base.replacen(r#""value": "1""#, r#""value": "1e-400""#, 1),
            "system-unit-invalid",
            "materials.nickel_wire.state[0].value",
        ),
        (
            "state_subnormal.json",
            base.replacen(r#""value": "1""#, r#""value": "1e-320""#, 1),
            "system-unit-invalid",
            "materials.nickel_wire.state[0].value",
        ),
        (
            "state_overflow_inf.json",
            base.replacen(r#""value": "1""#, r#""value": "1e400""#, 1),
            "system-unit-invalid",
            "materials.nickel_wire.state[0].value",
        ),
        (
            "state_dim_mismatch.json",
            base.replace(
                last_ni_state,
                &format!(
                    r#"{last_ni_state},
        {{"name": "pressure", "value": "300 K", "kind": "pressure"}}"#
                ),
            ),
            "system-unit-dimension",
            "materials.nickel_wire.state[5].value",
        ),
    ] {
        let p = dir.join(filename);
        std::fs::write(&p, content).unwrap();
        assert_refused_diag(&p, code, field);
    }
}

fn assert_store_caps_and_non_duplicated_diags(
    dir: &Path,
    base: &str,
    ni_pack: NormalizedMaterialCardPack,
    st_pack: NormalizedMaterialCardPack,
) {
    let store_path = dir.join("cap_catalog.sqlite");
    let store = MaterialStore::open(store_path.to_str().unwrap()).expect("open store");
    store
        .ingest_bundle(&[
            CatalogPack::MaterialCard(ni_pack),
            CatalogPack::MaterialCard(st_pack),
        ])
        .expect("ingest");
    store.seal_corpus().expect("seal");
    drop(store);
    let many_packs = std::iter::repeat_n("\"nickel-200-annealed.fsmcdpk\"", 127)
        .collect::<Vec<_>>()
        .join(", ");
    let store_cap_scene = base.replace(
        "\"packs\": [\n      \"nickel-200-annealed.fsmcdpk\",\n      \"stainless-316-nasa.fsmcdpk\"\n    ]",
        &format!("\"packs\": [{many_packs}],\n    \"stores\": [\"cap_catalog.sqlite\"]"),
    );
    let store_cap_path = dir.join("store_pack_count_overflow.json");
    std::fs::write(&store_cap_path, store_cap_scene).unwrap();
    assert_refused_diag(
        &store_cap_path,
        "system-card-catalog",
        "scene.card_catalog.stores[0]",
    );

    for (filename, content, code, field, forbidden_dup) in [
        (
            "missing_catalog_pack.json",
            base.replace("nickel-200-annealed.fsmcdpk", "missing-pack.fsmcdpk"),
            "system-card-catalog",
            "scene.card_catalog.packs[0]",
            "scene.card_catalog.packs[0]: scene.card_catalog.packs[0]",
        ),
        (
            "missing_direct_pack.json",
            base.replace(
                "\"matdb\": \"nickel-200-annealed-special-metals-2006\"",
                "\"pack\": \"missing-direct.fsmcdpk\"",
            ),
            "system-card-ref",
            "materials.nickel_wire.pack",
            "materials.nickel_wire.pack: materials.nickel_wire.pack",
        ),
        (
            "bad_material_phase.json",
            base.replacen("\"phase\": \"solid\"", "\"phase\": \"plasma\"", 1),
            "system-material-prepare",
            "materials.nickel_wire.phase",
            "materials.nickel_wire: materials.nickel_wire",
        ),
    ] {
        let path = dir.join(filename);
        std::fs::write(&path, content).unwrap();
        let diag = assert_refused_diag(&path, code, field);
        let msg = diag.get("message").and_then(JsonVal::as_str).unwrap();
        assert!(!msg.contains(forbidden_dup), "duplicated prefix in {msg}");
    }
}

fn assert_mixed_bounds_only_card_refuses_bare_state(
    dir: &Path,
    base: &str,
    ni_pack: &NormalizedMaterialCardPack,
) {
    let orig_claims_pack = ni_pack.claims_pack();
    let mut mixed_claims = orig_claims_pack.claims().clone();
    mixed_claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("legacy-bounds-only-flag", Dims::NONE),
            value: PropertyValue::Scalar {
                value: 1.0,
                dims: Dims::NONE,
            },
            validity: ValidityDomain::unconstrained().with("engineering-reference-model", 0.0, 1.0),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance: Provenance {
                source: "planted mixed-card regression fixture".to_owned(),
                license: "MIT".to_owned(),
                artifact: None,
            },
        })
        .expect("insert bounds-only claim");
    let mixed_claims_pack = NormalizedPack::new(
        "mixed-bounds-only-nickel",
        orig_claims_pack.compiler(),
        orig_claims_pack.source_artifact(),
        orig_claims_pack.redistribution_terms(),
        mixed_claims,
        Vec::new(),
        Vec::new(),
    )
    .expect("build mixed claims pack");
    let mixed_pack =
        NormalizedMaterialCardPack::new(ni_pack.card().id().clone(), mixed_claims_pack)
            .expect("build mixed material card pack");
    std::fs::write(
        dir.join("nickel-mixed-bounds-only.fsmcdpk"),
        mixed_pack.to_bytes(),
    )
    .expect("write mixed pack");

    let mixed_scene = base
        .replace(
            "nickel-200-annealed.fsmcdpk",
            "nickel-mixed-bounds-only.fsmcdpk",
        )
        .replace(
            "nickel-200-annealed-special-metals-2006",
            "mixed-bounds-only-nickel",
        );
    let mixed_path = dir.join("mixed_bounds_only_card.json");
    std::fs::write(&mixed_path, mixed_scene).unwrap();
    assert_refused_diag(
        &mixed_path,
        "system-unit-missing",
        "materials.nickel_wire.state[0].value",
    );
}

#[test]
fn material_state_unit_guards_store_caps_and_non_duplicated_diagnostics() {
    // Fix 9: verify UTF-8 multi-byte characters and UTF-16 surrogate pairs decode cleanly.
    let utf8_doc = parse_json(r#"{"unit":"50 µF","dash":"a–b","emoji":"\uD83D\uDE00"}"#);
    assert_eq!(
        utf8_doc.get("unit").and_then(JsonVal::as_str),
        Some("50 µF")
    );
    assert_eq!(utf8_doc.get("dash").and_then(JsonVal::as_str), Some("a–b"));
    assert_eq!(utf8_doc.get("emoji").and_then(JsonVal::as_str), Some("😀"));

    let dir = make_scratch_dir("state_caps_and_diags");
    let (ni_pack, st_pack) = copy_demo_packs(&dir);
    let base = local_card_refs_scene();
    assert_material_state_unit_guards(&dir, &base);
    assert_mixed_bounds_only_card_refuses_bare_state(&dir, &base, &ni_pack);
    assert_store_caps_and_non_duplicated_diags(&dir, &base, ni_pack, st_pack);
}
