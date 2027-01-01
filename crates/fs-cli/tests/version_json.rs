//! Conformance tests for `frankensim --version --json` binary pinning data
//! (WI-FS-086).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use fs_cli::version_info::{
    BuildInputs, SourceProvenance, VERSION_SCHEMA, build_identity, current_build_identity,
    render_json,
};
use fs_cli::{exit, run};

// Independent BLAKE3 derive-key KATs computed off-repo by BOTH `b3sum 1.8.7`
// (`--derive-key org.frankensim.fs-cli.version-build-hash.v1`) and Python
// `blake3 1.0.11`, never from `fs-blake3` or `fs-cli`.
const KAT_CLEAN_DEFAULT: &str = "a37bb9be3c3ccfee4a4b85c93fa57ce9d61ae875520617ce558f6e22d0da6301";
const KAT_DIRTY_DEFAULT: &str = "197dc82bc25511212623194e930b91edecc2908bd0aabcb073c14234d90bd822";
const KAT_CLEAN_NO_FEATURES: &str =
    "1b924ccb4c457bd365c2e710241951d960e75e7c3a9eb3d60e03b5f68089dd9b";
const KAT_UNAVAILABLE_SOURCE: &str =
    "877dab5d7b6667f49b02ec183751a2042ccd87516ce2c5a434a0d69bcfdac9d8";

const SAMPLE_COMMIT: &str = "448fefc685000000000000000000000000000000";
/// A lock file and its `b3sum`, computed outside this workspace.
const SAMPLE_LOCK: &str = "{\"lock_hash\":\"0123456789abcdef\",\"libraries\":[]}\n";
const SAMPLE_LOCK_BLAKE3: &str =
    "blake3:a1640d3ceba1b4ad158c0105b8dac1363055d2eef52a3b6d17ff695e7858816b";
const SAMPLE_TOOLCHAIN: &str = "rustc 1.99.0-nightly (3659db0d3 2026-07-05)";

fn sample_inputs(dirty: Option<bool>, provenance: SourceProvenance) -> BuildInputs {
    BuildInputs {
        package: "fs-cli".to_owned(),
        version: "0.0.1".to_owned(),
        commit: match provenance {
            SourceProvenance::Unavailable => None,
            SourceProvenance::Git | SourceProvenance::Env => Some(SAMPLE_COMMIT.to_owned()),
        },
        dirty,
        source_provenance: provenance,
        toolchain: SAMPLE_TOOLCHAIN.to_owned(),
        toolchain_channel: Some("nightly-2026-07-06".to_owned()),
        target: "x86_64-unknown-linux-gnu".to_owned(),
        profile: "debug".to_owned(),
        opt_level: "0".to_owned(),
        features: vec![
            "thermal-verification".to_owned(),
            "cooling-design".to_owned(),
        ],
        constellation_lock: SAMPLE_LOCK.to_owned(),
    }
}

fn is_lower_hex(value: &str, expected_len: usize) -> bool {
    value.len() == expected_len
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_valid_git_oid(value: &str) -> bool {
    is_lower_hex(value, 40) || is_lower_hex(value, 64)
}

// ---------------------------------------------------------------------------
// Strict zero-dependency JSON parser for verifying a single JSON object.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum JsonValue {
    Null,
    Bool(bool),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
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
        while matches!(self.bytes.get(self.pos), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        match self.peek() {
            Some(actual) if actual == expected => {
                self.pos += 1;
                Ok(())
            }
            other => Err(format!(
                "expected byte '{}' at offset {}, got {other:?}",
                expected as char, self.pos
            )),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(byte) = self.peek() {
            self.pos += 1;
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .peek()
                        .ok_or_else(|| "unterminated escape in JSON string".to_owned())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'u' => {
                            let hex = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| "truncated \\u escape".to_owned())?;
                            let text = std::str::from_utf8(hex).map_err(|e| e.to_string())?;
                            let code = u32::from_str_radix(text, 16).map_err(|e| e.to_string())?;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| format!("invalid scalar \\u{text}"))?;
                            out.push(ch);
                            self.pos += 4;
                        }
                        other => return Err(format!("invalid escape \\{}", other as char)),
                    }
                }
                other if other < 0x20 => {
                    return Err(format!("unescaped control byte 0x{other:02x}"));
                }
                _ => {
                    let start = self.pos - 1;
                    let rest = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|e| format!("invalid utf-8: {e}"))?;
                    let ch = rest.chars().next().expect("non-empty slice");
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err("unterminated JSON string".to_owned())
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'{') => self.parse_object().map(JsonValue::Object),
            Some(b'[') => self.parse_array().map(JsonValue::Array),
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(JsonValue::Null)
            }
            other => Err(format!(
                "unexpected token at offset {}: {other:?}",
                self.pos
            )),
        }
    }

    fn parse_array(&mut self) -> Result<Vec<JsonValue>, String> {
        self.expect_byte(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(items);
                }
                other => return Err(format!("expected ',' or ']', got {other:?}")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<BTreeMap<String, JsonValue>, String> {
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(map);
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let value = self.parse_value()?;
            if map.insert(key.clone(), value).is_some() {
                return Err(format!("duplicate JSON key `{key}`"));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(map);
                }
                other => return Err(format!("expected ',' or '}}', got {other:?}")),
            }
        }
    }
}

fn parse_single_json_object(input: &str) -> BTreeMap<String, JsonValue> {
    let mut parser = JsonParser::new(input);
    let value = parser
        .parse_value()
        .unwrap_or_else(|err| panic!("invalid JSON `{input}`: {err}"));
    parser.skip_ws();
    assert_eq!(
        parser.pos,
        parser.bytes.len(),
        "unexpected trailing bytes after JSON object in `{input}`"
    );
    match value {
        JsonValue::Object(map) => map,
        other => panic!("expected one JSON object, got {other:?}"),
    }
}

fn run_binary(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(args)
        .output()
        .expect("failed to execute frankensim binary")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn version_json_parses_as_one_object_with_all_required_non_empty_fields() {
    let output = run(["--version".to_owned(), "--json".to_owned()]);
    assert_eq!(output.exit_code, exit::SUCCESS);
    assert!(
        output.stderr.is_empty(),
        "expected empty stderr, got {:?}",
        output.stderr
    );
    assert_eq!(
        output.stdout.lines().count(),
        1,
        "expected single-line JSON output, got {:?}",
        output.stdout
    );

    let obj = parse_single_json_object(&output.stdout);
    assert_eq!(obj["schema"].as_str(), Some(VERSION_SCHEMA));
    assert_eq!(obj["package"].as_str(), Some("fs-cli"));
    assert!(!obj["version"].as_str().expect("version string").is_empty());
    assert!(!obj["commit"].as_str().expect("commit string").is_empty());
    assert!(
        matches!(obj["dirty"], JsonValue::Bool(_) | JsonValue::Null),
        "dirty must be bool or null, got {:?}",
        obj["dirty"]
    );
    assert!(
        matches!(
            obj["source_provenance"].as_str(),
            Some("git" | "env" | "unavailable")
        ),
        "unexpected source_provenance {:?}",
        obj["source_provenance"]
    );
    let toolchain = obj["toolchain"].as_str().expect("toolchain string");
    assert!(
        toolchain.starts_with("rustc "),
        "unexpected toolchain `{toolchain}`"
    );
    assert!(!obj["target"].as_str().expect("target string").is_empty());
    assert!(!obj["profile"].as_str().expect("profile string").is_empty());
    assert!(
        !obj["opt_level"]
            .as_str()
            .expect("opt_level string")
            .is_empty()
    );

    let features = obj["features"].as_array().expect("features array");
    let feature_names: Vec<&str> = features
        .iter()
        .map(|item| item.as_str().expect("feature string"))
        .collect();
    let mut expected_features: Vec<&str> = Vec::new();
    if cfg!(feature = "cooling-design") {
        expected_features.push("cooling-design");
    }
    if cfg!(feature = "sdf3-study") {
        expected_features.push("sdf3-study");
    }
    if cfg!(feature = "structure") {
        expected_features.push("structure");
    }
    if cfg!(feature = "thermal-verification") {
        expected_features.push("thermal-verification");
    }
    assert_eq!(
        feature_names, expected_features,
        "features must match the exact enabled fs-cli capability features in sorted order"
    );

    let build_hash = obj["build_hash"].as_str().expect("build_hash string");
    assert!(
        is_lower_hex(build_hash, 64),
        "build_hash must be 64 lowercase hex chars, got `{build_hash}`"
    );

    // Flag order and short alias agree byte-for-byte.
    assert_eq!(
        run(["--json".to_owned(), "--version".to_owned()]),
        output,
        "`--json --version` must match `--version --json`"
    );
    assert_eq!(
        run(["-V".to_owned(), "--json".to_owned()]),
        output,
        "`-V --json` must match `--version --json`"
    );

    // Extra positional argument with `--version` is rejected as usage error.
    let bad = run([
        "--version".to_owned(),
        "--json".to_owned(),
        "unexpected".to_owned(),
    ]);
    assert_eq!(bad.exit_code, exit::USAGE);
    assert!(!bad.stderr.is_empty());
}

#[test]
fn identity_builder_sets_dirty_true_for_uncommitted_changes_and_false_for_clean_tree() {
    let clean = build_identity(&sample_inputs(Some(false), SourceProvenance::Git));
    let clean_env = build_identity(&sample_inputs(Some(false), SourceProvenance::Env));
    let dirty = build_identity(&sample_inputs(Some(true), SourceProvenance::Git));

    assert_eq!(clean.commit, SAMPLE_COMMIT);
    assert_eq!(clean.dirty, Some(false));
    assert_eq!(clean.source_provenance, SourceProvenance::Git);
    assert_eq!(clean.build_hash, KAT_CLEAN_DEFAULT);
    assert_eq!(
        clean_env.build_hash, clean.build_hash,
        "same tree built via .git and forwarded env vars must produce the same build_hash"
    );
    assert_eq!(clean_env.source_provenance, SourceProvenance::Env);

    assert_eq!(dirty.commit, SAMPLE_COMMIT);
    assert_eq!(dirty.dirty, Some(true));
    assert_eq!(dirty.source_provenance, SourceProvenance::Git);
    assert_eq!(dirty.build_hash, KAT_DIRTY_DEFAULT);
    assert_ne!(clean.build_hash, dirty.build_hash);

    let clean_obj = parse_single_json_object(&render_json(&clean));
    let dirty_obj = parse_single_json_object(&render_json(&dirty));
    assert_eq!(clean_obj["dirty"].as_bool(), Some(false));
    assert_eq!(dirty_obj["dirty"].as_bool(), Some(true));
    assert_eq!(clean_obj["commit"].as_str(), Some(SAMPLE_COMMIT));
    assert_eq!(dirty_obj["commit"].as_str(), Some(SAMPLE_COMMIT));
}

#[test]
fn identity_builder_reports_unknown_without_faking_when_git_unavailable() {
    let unavailable = build_identity(&sample_inputs(None, SourceProvenance::Unavailable));
    assert_eq!(unavailable.commit, "unknown");
    assert_eq!(unavailable.dirty, None);
    assert_eq!(unavailable.source_provenance, SourceProvenance::Unavailable);
    assert_eq!(unavailable.build_hash, KAT_UNAVAILABLE_SOURCE);
    assert_ne!(unavailable.build_hash, KAT_CLEAN_DEFAULT);
    assert_ne!(unavailable.build_hash, KAT_DIRTY_DEFAULT);

    let obj = parse_single_json_object(&render_json(&unavailable));
    assert_eq!(obj["commit"].as_str(), Some("unknown"));
    assert_eq!(obj["dirty"], JsonValue::Null);
    assert_eq!(obj["source_provenance"].as_str(), Some("unavailable"));

    // Partial or contradictory inputs fail closed to unknown/null rather than
    // fabricating a clean flag.
    let mut partial = sample_inputs(None, SourceProvenance::Git);
    partial.commit = Some(SAMPLE_COMMIT.to_owned());
    let resolved = build_identity(&partial);
    assert_eq!(resolved.commit, "unknown");
    assert_eq!(resolved.dirty, None);
    assert_eq!(resolved.source_provenance, SourceProvenance::Unavailable);
}

#[test]
fn different_feature_sets_report_those_features_and_different_build_hashes() {
    let mut default_a = sample_inputs(Some(false), SourceProvenance::Git);
    default_a.features = vec![
        "thermal-verification".to_owned(),
        "cooling-design".to_owned(),
    ];
    let mut default_b = sample_inputs(Some(false), SourceProvenance::Git);
    default_b.features = vec![
        "cooling-design".to_owned(),
        "thermal-verification".to_owned(),
        "cooling-design".to_owned(),
    ];
    let id_a = build_identity(&default_a);
    let id_b = build_identity(&default_b);
    assert_eq!(
        id_a.features,
        vec![
            "cooling-design".to_owned(),
            "thermal-verification".to_owned()
        ]
    );
    assert_eq!(id_a, id_b);
    assert_eq!(id_a.build_hash, KAT_CLEAN_DEFAULT);

    let mut no_features = sample_inputs(Some(false), SourceProvenance::Git);
    no_features.features.clear();
    let id_none = build_identity(&no_features);
    assert!(id_none.features.is_empty());
    assert_eq!(id_none.build_hash, KAT_CLEAN_NO_FEATURES);
    assert_ne!(id_none.build_hash, id_a.build_hash);

    let mut single_feature = sample_inputs(Some(false), SourceProvenance::Git);
    single_feature.features = vec!["cooling-design".to_owned()];
    let id_single = build_identity(&single_feature);
    assert_eq!(id_single.features, vec!["cooling-design".to_owned()]);
    assert_ne!(id_single.build_hash, id_a.build_hash);
    assert_ne!(id_single.build_hash, id_none.build_hash);

    let mut extra_feature = sample_inputs(Some(false), SourceProvenance::Git);
    extra_feature.features.push("sdf3-study".to_owned());
    let id_extra = build_identity(&extra_feature);
    assert_eq!(
        id_extra.features,
        vec![
            "cooling-design".to_owned(),
            "sdf3-study".to_owned(),
            "thermal-verification".to_owned(),
        ]
    );
    assert_ne!(id_extra.build_hash, id_a.build_hash);

    // Length framing prevents concatenation collisions across feature names.
    let mut split_1 = sample_inputs(Some(false), SourceProvenance::Git);
    split_1.features = vec!["ab".to_owned(), "c".to_owned()];
    let mut split_2 = sample_inputs(Some(false), SourceProvenance::Git);
    split_2.features = vec!["a".to_owned(), "bc".to_owned()];
    assert_ne!(
        build_identity(&split_1).build_hash,
        build_identity(&split_2).build_hash
    );
}

#[test]
fn the_lock_file_and_the_lock_hash_are_separate_identities() {
    let sample = build_identity(&sample_inputs(Some(false), SourceProvenance::Git));
    assert_eq!(sample.constellation_lock_blake3, SAMPLE_LOCK_BLAKE3);
    assert_eq!(
        sample.constellation_lock_hash.as_deref(),
        Some("0123456789abcdef")
    );

    // An edit outside what lock_hash covers moves only the file's digest.
    let mut noted = sample_inputs(Some(false), SourceProvenance::Git);
    noted.constellation_lock = SAMPLE_LOCK.replace("[]", "[ ]");
    let noted = build_identity(&noted);
    assert_ne!(noted.constellation_lock_blake3, SAMPLE_LOCK_BLAKE3);
    assert_eq!(
        noted.constellation_lock_hash,
        sample.constellation_lock_hash
    );

    // A lock that states no hash reports none.
    let mut unreadable = sample_inputs(Some(false), SourceProvenance::Git);
    unreadable.constellation_lock = "not a lock".to_owned();
    let unreadable = parse_single_json_object(&render_json(&build_identity(&unreadable)));
    assert_eq!(unreadable["constellation_lock_hash"], JsonValue::Null);

    // The binary reports the lock of the tree it was built from.
    let lock = include_str!("../../../constellation.lock");
    let stated = lock
        .split_once("\"lock_hash\": \"")
        .and_then(|(_, rest)| rest.split_once('"'))
        .expect("constellation.lock states a lock_hash")
        .0;
    let reported = run(["--version".to_owned(), "--json".to_owned()]);
    let reported = parse_single_json_object(&reported.stdout);
    assert_eq!(reported["constellation_lock_hash"].as_str(), Some(stated));
}

#[test]
fn version_json_exits_zero_and_writes_nothing_to_stderr() {
    let out = run_binary(&["--version", "--json"]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "expected exit 0, stderr={:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "expected empty stderr, got {:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("stdout must be UTF-8");
    let expected = render_json(&current_build_identity());
    assert_eq!(stdout, expected);
    let _ = parse_single_json_object(&stdout);

    // Plain `--version` also exits 0 with empty stderr and non-empty text.
    let text_out = run_binary(&["--version"]);
    assert_eq!(text_out.status.code(), Some(0));
    assert!(text_out.stderr.is_empty());
    let text = String::from_utf8(text_out.stdout).expect("text stdout must be UTF-8");
    assert!(text.starts_with("frankensim "), "unexpected text `{text}`");
}

#[test]
fn two_invocations_of_same_binary_print_byte_identical_output() {
    let first = run_binary(&["--version", "--json"]);
    let second = run_binary(&["--version", "--json"]);
    assert_eq!(first.status.code(), Some(0));
    assert_eq!(second.status.code(), Some(0));
    assert!(first.stderr.is_empty());
    assert!(second.stderr.is_empty());
    assert_eq!(
        first.stdout, second.stdout,
        "repeated invocations of `frankensim --version --json` must be byte-identical"
    );
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().and_then(|raw| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    })
}

fn require_provenance_enabled() -> bool {
    non_empty_env("FRANKENSIM_VERSION_REQUIRE_PROVENANCE")
        .is_some_and(|val| val == "1" || val.eq_ignore_ascii_case("true"))
}

fn verify_git_provenance(workspace_root: &Path, commit: &str, dirty: bool) {
    assert!(
        workspace_root.join(".git").exists(),
        "binary reported source_provenance=\"git\", but workspace root has no .git; \
         cannot verify git provenance"
    );
    let head = Command::new("git")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .arg("-C")
        .arg(workspace_root)
        .args(["rev-parse", "--verify", "--quiet", "HEAD"])
        .output()
        .expect("git rev-parse HEAD");
    assert!(head.status.success());
    let expected_commit = String::from_utf8(head.stdout)
        .expect("utf8 head")
        .trim()
        .to_owned();
    assert_eq!(commit, expected_commit);

    let status = Command::new("git")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .arg("-C")
        .arg(workspace_root)
        .args(["status", "--porcelain"])
        .output()
        .expect("git status --porcelain");
    assert!(status.status.success());
    let expected_dirty = !status.stdout.is_empty();
    assert_eq!(dirty, expected_dirty);
}

#[test]
fn binary_commit_and_dirty_match_build_tree_and_catch_unknown_source() {
    let out = run_binary(&["--version", "--json"]);
    assert_eq!(out.status.code(), Some(0));
    assert!(out.stderr.is_empty());
    let stdout = String::from_utf8(out.stdout).expect("stdout must be UTF-8");
    let obj = parse_single_json_object(&stdout);

    let commit = obj["commit"].as_str().expect("commit string");
    let provenance = obj["source_provenance"]
        .as_str()
        .expect("source_provenance string");
    let env_commit = non_empty_env("FRANKENSIM_BUILD_COMMIT");
    let env_dirty = non_empty_env("FRANKENSIM_BUILD_DIRTY");
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let has_git = workspace_root.join(".git").exists();

    match provenance {
        "unavailable" => {
            assert_eq!(commit, "unknown");
            assert_eq!(obj["dirty"], JsonValue::Null);
            assert!(
                !require_provenance_enabled()
                    && env_commit.is_none()
                    && env_dirty.is_none()
                    && !has_git,
                "binary reported unavailable source provenance despite strict enforcement or \
                 available build provenance (require_provenance={}, has_env_commit={}, \
                 has_env_dirty={}, has_git={}). Forward FRANKENSIM_BUILD_COMMIT and \
                 FRANKENSIM_BUILD_DIRTY via RCH_ENV_ALLOWLIST.",
                require_provenance_enabled(),
                env_commit.is_some(),
                env_dirty.is_some(),
                has_git,
            );
        }
        "env" => {
            assert!(
                is_valid_git_oid(commit),
                "env provenance must report a valid git OID, got {commit:?}"
            );
            let dirty = obj["dirty"].as_bool().expect("dirty must be a boolean");
            let expected_commit = env_commit.expect(
                "binary reported source_provenance=\"env\", but FRANKENSIM_BUILD_COMMIT is \
                 missing or empty in the test process; cannot verify env provenance",
            );
            let expected_dirty_raw = env_dirty.expect(
                "binary reported source_provenance=\"env\", but FRANKENSIM_BUILD_DIRTY is \
                 missing or empty in the test process; cannot verify env provenance",
            );
            assert_eq!(commit, expected_commit);
            let expected_dirty = match expected_dirty_raw.as_str() {
                "true" => true,
                "false" => false,
                other => panic!("invalid FRANKENSIM_BUILD_DIRTY `{other}`"),
            };
            assert_eq!(dirty, expected_dirty);
        }
        "git" => {
            assert!(
                is_valid_git_oid(commit),
                "git provenance must report a valid git OID, got {commit:?}"
            );
            let dirty = obj["dirty"].as_bool().expect("dirty must be a boolean");
            verify_git_provenance(workspace_root, commit, dirty);
        }
        other => panic!("unexpected source_provenance `{other}`"),
    }
}

/// A build whose features leave the solver out still answers `structure-run`, by refusing it.
#[cfg(not(feature = "structure"))]
#[test]
fn structure_run_names_the_feature_that_this_build_lacks() {
    let out_dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("structure-not-built-{}", std::process::id()));
    let output = run([
        "--json".to_owned(),
        "structure-run".to_owned(),
        "request.json".to_owned(),
        out_dir.display().to_string(),
    ]);
    assert_eq!(output.exit_code, exit::UNAVAILABLE);
    let printed = format!("{}{}", output.stdout, output.stderr);
    assert!(
        printed.contains("cli-structure-feature-disabled"),
        "{printed}"
    );
    assert!(printed.contains("--features structure"), "{printed}");
    assert!(!out_dir.exists());
}
