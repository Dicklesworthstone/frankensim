//! Deterministic binary-pinning identity for `frankensim --version --json`
//! (WI-FS-086).
//!
//! Emits a single deterministic JSON object (or plain-text summary for
//! `--version` without `--json`) carrying the running binary's commit, dirty
//! flag, source provenance, toolchain, target, build profile, enabled Cargo
//! capability features, and domain-separated BLAKE3 `build_hash`.
//!
//! When built without `.git` access and without explicit
//! `FRANKENSIM_BUILD_COMMIT` / `FRANKENSIM_BUILD_DIRTY` build-environment
//! overrides (for example, an unassisted remote RCH build whose transfer rules
//! exclude `.git/`), `commit` is reported honestly as `"unknown"`, `dirty` is
//! `null`, and `source_provenance` is `"unavailable"`. No commit hash or dirty
//! state is ever fabricated.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use fs_blake3::{hash_bytes, hash_domain};

use crate::json_read::JsonValue;
use crate::{CommandOutput, exit};

/// JSON schema identifier for `frankensim --version --json`.
pub const VERSION_SCHEMA: &str = "frankensim.cli.version.v1";

/// Domain tag for the BLAKE3 derive-key `build_hash` digest.
pub const VERSION_BUILD_HASH_DOMAIN: &str = "org.frankensim.fs-cli.version-build-hash.v1";

/// Where the binary's git commit and dirty state were observed at build time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceProvenance {
    /// Observed directly from `.git` at the workspace root during compilation.
    Git,
    /// Supplied explicitly via validated `FRANKENSIM_BUILD_COMMIT` and
    /// `FRANKENSIM_BUILD_DIRTY` build environment variables.
    Env,
    /// Neither `.git` nor explicit build-environment overrides were available
    /// at build time; `commit` is `"unknown"` and `dirty` is `None`.
    Unavailable,
}

impl SourceProvenance {
    /// Stable lowercase wire token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Git => "git",
            Self::Env => "env",
            Self::Unavailable => "unavailable",
        }
    }

    fn parse(raw: &str) -> Self {
        match raw {
            "git" => Self::Git,
            "env" => Self::Env,
            _ => Self::Unavailable,
        }
    }
}

/// Pure, injectable build-time inputs used to construct a [`BuildIdentity`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildInputs {
    /// Cargo package name (for example `"fs-cli"`).
    pub package: String,
    /// Cargo package version (for example `"0.0.1"`).
    pub version: String,
    /// Git commit OID when known, or `None` when source provenance is
    /// unavailable at build time.
    pub commit: Option<String>,
    /// Whether `git status --porcelain` was non-empty at build time, or `None`
    /// when source provenance is unavailable.
    pub dirty: Option<bool>,
    /// Where `commit` and `dirty` originated.
    pub source_provenance: SourceProvenance,
    /// Exact `rustc --version` string captured at build time.
    pub toolchain: String,
    /// Pinned channel from `rust-toolchain.toml`, if present.
    pub toolchain_channel: Option<String>,
    /// Cargo target triple (for example `"x86_64-unknown-linux-gnu"`).
    pub target: String,
    /// Cargo build profile (for example `"debug"` or `"release"`).
    pub profile: String,
    /// Cargo optimization level (for example `"0"` or `"3"`).
    pub opt_level: String,
    /// Enabled Cargo capability features (canonicalized to sorted unique order).
    pub features: Vec<String>,
    /// Text of the `constellation.lock` present at build time.
    pub constellation_lock: String,
}

/// Resolved, deterministic binary pinning identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildIdentity {
    /// Schema identifier ([`VERSION_SCHEMA`]).
    pub schema: &'static str,
    /// Cargo package name.
    pub package: String,
    /// Cargo package version.
    pub version: String,
    /// Git commit OID or `"unknown"` when unavailable.
    pub commit: String,
    /// Dirty flag (`Some(true)` / `Some(false)` when known, `None` -> JSON
    /// `null` when unavailable).
    pub dirty: Option<bool>,
    /// Provenance of `commit` and `dirty`.
    pub source_provenance: SourceProvenance,
    /// Exact `rustc --version` string.
    pub toolchain: String,
    /// Pinned channel from `rust-toolchain.toml`, if present.
    pub toolchain_channel: Option<String>,
    /// Cargo target triple.
    pub target: String,
    /// Cargo build profile.
    pub profile: String,
    /// Cargo optimization level.
    pub opt_level: String,
    /// Sorted, deduplicated enabled Cargo capability features.
    pub features: Vec<String>,
    /// 64-character lowercase hex BLAKE3 build hash over the length-framed
    /// identity fields under [`VERSION_BUILD_HASH_DOMAIN`].
    pub build_hash: String,
    /// `blake3:<hex>` of the bytes of `constellation.lock`.
    pub constellation_lock_blake3: String,
    /// The lock's own `lock_hash`, which covers only each sibling's name,
    /// version and commit; `None` when the file does not state one.
    pub constellation_lock_hash: Option<String>,
}

/// Construct a deterministic [`BuildIdentity`] from explicit [`BuildInputs`].
///
/// Features are sorted and deduplicated so caller order never perturbs the
/// rendered JSON or `build_hash`. If `commit` or `dirty` is absent (or
/// `source_provenance` is [`SourceProvenance::Unavailable`]), `commit` is
/// normalized to `"unknown"`, `dirty` to `None`, and `source_provenance` to
/// [`SourceProvenance::Unavailable`].
#[must_use]
pub fn build_identity(inputs: &BuildInputs) -> BuildIdentity {
    let (commit, dirty, source_provenance) = match (
        inputs.source_provenance,
        inputs.commit.as_deref().filter(|value| !value.is_empty()),
        inputs.dirty,
    ) {
        (SourceProvenance::Git | SourceProvenance::Env, Some(sha), Some(is_dirty))
            if sha != "unknown" =>
        {
            (sha.to_owned(), Some(is_dirty), inputs.source_provenance)
        }
        _ => ("unknown".to_owned(), None, SourceProvenance::Unavailable),
    };

    let features: Vec<String> = inputs
        .features
        .iter()
        .filter(|feature| !feature.is_empty())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let toolchain_channel = inputs
        .toolchain_channel
        .as_deref()
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);

    let build_hash = compute_build_hash(
        inputs,
        &commit,
        dirty,
        toolchain_channel.as_deref().unwrap_or(""),
        &features,
    );

    BuildIdentity {
        schema: VERSION_SCHEMA,
        package: inputs.package.clone(),
        version: inputs.version.clone(),
        commit,
        dirty,
        source_provenance,
        toolchain: inputs.toolchain.clone(),
        toolchain_channel,
        target: inputs.target.clone(),
        profile: inputs.profile.clone(),
        opt_level: inputs.opt_level.clone(),
        features,
        build_hash,
        constellation_lock_blake3: format!(
            "blake3:{}",
            hash_bytes(inputs.constellation_lock.as_bytes()).to_hex()
        ),
        constellation_lock_hash: JsonValue::parse(&inputs.constellation_lock)
            .ok()
            .and_then(|lock| lock.str_field("lock_hash").map(ToOwned::to_owned)),
    }
}

/// Build inputs embedded into the running binary at compile time by `build.rs`.
#[must_use]
pub fn current_build_inputs() -> BuildInputs {
    let raw_commit = env!("FRANKENSIM_VERSION_COMMIT");
    let raw_dirty = env!("FRANKENSIM_VERSION_DIRTY");
    let provenance = SourceProvenance::parse(env!("FRANKENSIM_VERSION_SOURCE_PROVENANCE"));

    let commit = if raw_commit.is_empty() || raw_commit == "unknown" {
        None
    } else {
        Some(raw_commit.to_owned())
    };
    let dirty = match raw_dirty {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    };
    let raw_channel = env!("FRANKENSIM_VERSION_TOOLCHAIN_CHANNEL");
    let toolchain_channel = if raw_channel.is_empty() {
        None
    } else {
        Some(raw_channel.to_owned())
    };
    let features = env!("FRANKENSIM_VERSION_FEATURES")
        .split(',')
        .filter(|item| !item.is_empty())
        .map(ToOwned::to_owned)
        .collect();

    BuildInputs {
        package: env!("CARGO_PKG_NAME").to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        commit,
        dirty,
        source_provenance: provenance,
        toolchain: env!("FRANKENSIM_VERSION_TOOLCHAIN").to_owned(),
        toolchain_channel,
        target: env!("FRANKENSIM_VERSION_TARGET").to_owned(),
        profile: env!("FRANKENSIM_VERSION_PROFILE").to_owned(),
        opt_level: env!("FRANKENSIM_VERSION_OPT_LEVEL").to_owned(),
        features,
        constellation_lock: include_str!("../../../constellation.lock").to_owned(),
    }
}

/// Resolved [`BuildIdentity`] of the running binary.
#[must_use]
pub fn current_build_identity() -> BuildIdentity {
    build_identity(&current_build_inputs())
}

/// Render a [`BuildIdentity`] as a single deterministic JSON object line.
#[must_use]
pub fn render_json(identity: &BuildIdentity) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("{\"schema\":");
    push_json_str(&mut out, identity.schema);
    out.push_str(",\"package\":");
    push_json_str(&mut out, &identity.package);
    out.push_str(",\"version\":");
    push_json_str(&mut out, &identity.version);
    out.push_str(",\"commit\":");
    push_json_str(&mut out, &identity.commit);
    out.push_str(",\"dirty\":");
    match identity.dirty {
        Some(true) => out.push_str("true"),
        Some(false) => out.push_str("false"),
        None => out.push_str("null"),
    }
    out.push_str(",\"source_provenance\":");
    push_json_str(&mut out, identity.source_provenance.as_str());
    out.push_str(",\"toolchain\":");
    push_json_str(&mut out, &identity.toolchain);
    out.push_str(",\"toolchain_channel\":");
    match &identity.toolchain_channel {
        Some(channel) => push_json_str(&mut out, channel),
        None => out.push_str("null"),
    }
    out.push_str(",\"target\":");
    push_json_str(&mut out, &identity.target);
    out.push_str(",\"profile\":");
    push_json_str(&mut out, &identity.profile);
    out.push_str(",\"opt_level\":");
    push_json_str(&mut out, &identity.opt_level);
    out.push_str(",\"features\":[");
    for (index, feature) in identity.features.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        push_json_str(&mut out, feature);
    }
    out.push_str("],\"build_hash\":");
    push_json_str(&mut out, &identity.build_hash);
    out.push_str(",\"constellation_lock_blake3\":");
    push_json_str(&mut out, &identity.constellation_lock_blake3);
    out.push_str(",\"constellation_lock_hash\":");
    match &identity.constellation_lock_hash {
        Some(hash) => push_json_str(&mut out, hash),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
    out
}

/// Render a [`BuildIdentity`] as deterministic plain text for `--version`.
#[must_use]
pub fn render_text(identity: &BuildIdentity) -> String {
    let dirty_label = match identity.dirty {
        Some(true) => "dirty",
        Some(false) => "clean",
        None => "unknown",
    };
    let features = if identity.features.is_empty() {
        "none".to_owned()
    } else {
        identity.features.join(",")
    };
    format!(
        "frankensim {} ({} {}, provenance={}, target={}, profile={}, features={}, build_hash={})\n",
        identity.version,
        identity.commit,
        dirty_label,
        identity.source_provenance.as_str(),
        identity.target,
        identity.profile,
        features,
        identity.build_hash,
    )
}

pub(crate) fn run(json: bool) -> CommandOutput {
    let identity = current_build_identity();
    let stdout = if json {
        render_json(&identity)
    } else {
        render_text(&identity)
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

fn compute_build_hash(
    inputs: &BuildInputs,
    commit: &str,
    dirty: Option<bool>,
    toolchain_channel: &str,
    features: &[String],
) -> String {
    let dirty_token = match dirty {
        Some(true) => "true",
        Some(false) => "false",
        None => "unknown",
    };
    let feature_count = u32::try_from(features.len()).expect("feature count fits u32");
    let feature_count_bytes = feature_count.to_le_bytes();
    let total_fields = u32::try_from(11 + features.len()).expect("field count fits u32");

    let mut preimage = Vec::with_capacity(256);
    preimage.extend_from_slice(&total_fields.to_le_bytes());
    for field in [
        VERSION_SCHEMA.as_bytes(),
        inputs.package.as_bytes(),
        inputs.version.as_bytes(),
        commit.as_bytes(),
        dirty_token.as_bytes(),
        inputs.toolchain.as_bytes(),
        toolchain_channel.as_bytes(),
        inputs.target.as_bytes(),
        inputs.profile.as_bytes(),
        inputs.opt_level.as_bytes(),
        &feature_count_bytes,
    ] {
        push_framed_field(&mut preimage, field);
    }
    for feature in features {
        push_framed_field(&mut preimage, feature.as_bytes());
    }
    hash_domain(VERSION_BUILD_HASH_DOMAIN, &preimage).to_hex()
}

fn push_framed_field(out: &mut Vec<u8>, bytes: &[u8]) {
    let len = u32::try_from(bytes.len()).expect("field length fits u32");
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
}

fn push_json_str(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if control <= '\u{1f}' => {
                let _ = write!(out, "\\u{:04x}", u32::from(control));
            }
            other => out.push(other),
        }
    }
    out.push('"');
}
