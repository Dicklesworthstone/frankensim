//! Replay identity + checkpoint/artifact schema freeze (bead
//! `frankensim-wf-root-guzez.1.9.4`, leaf of E0.9a): typed safe-Rust
//! transcription of the frozen identity/replay/checkpoint contract
//! `data/wright-flyer/replay-identity-schema-v1.json` (bead `.1.9.1`).
//!
//! Byte-exact fidelity to the frozen formulas is the contract here, so this
//! module mints ids through [`fs_blake3::hash_domain`] over explicit canonical
//! preimages — matching `fs-mbd::state_replay` (`INPUT_TRACE_DOMAIN`) and
//! [`crate::checkpoint::SUBSYSTEM_DIGEST_DOMAIN`].
//!
//! Frozen surfaces transcribed by this module:
//! - [`HexId64`]: inline 64-byte lowercase hexadecimal content-identity value
//!   (no heap allocation, no `unsafe`, fail-closed at cap 64 and cap+1 65).
//! - [`RunIdentityBasisV1`] (exact 7 closed fields in frozen order) +
//!   `RunIntentId = H("fs-flyer/run-intent/v1", canonical(basis))` +
//!   pre-execution cache key `RunSpecId = H("fs-flyer/run-spec/v1", ...)`
//!   (excludes `accepted_tick0_state_digest`).
//! - [`InputTraceV1`] + [`ResolvedAppliedEventV1`] +
//!   `InputTraceId = H("fs-flyer/applied-input-trace/v1", schema_id || extent || events)`
//!   (trace extent is part of the hash domain; byte-exact with
//!   `fs-mbd::state_replay::InputTrace::trace_id`).
//! - Final two-input `RunId = H("fs-flyer/run/v1", raw32(RunIntentId) || raw32(InputTraceId))`
//!   and [`RunAnchorV1`] (`Intent | Final`, `0x01`/`0x02` tagged 33-byte frames;
//!   no provisional id is ever relabeled).
//! - Complete [`CheckpointStateV1`] (all 14 base state groups + all 8 Round-3
//!   S-05 algorithmic-history items, every field required and non-empty;
//!   missing, unknown, duplicate, or reordered fields refuse fail-closed) +
//!   `CheckpointId = H("fs-flyer/checkpoint/v1", anchor || tick || schema_id || canonical(state))`.
//! - [`ArtifactClosureManifestV1`] (`ArtifactId` over the complete §4.4 physics
//!   execution closure), [`RetentionClassV1`] (permanent vs ephemeral tagging),
//!   [`ArchiveObjectHeaderV1`] (host-ABI manifest identity binding + local
//!   content-addressed path layout), and mirror-divergence refusal pair
//!   ([`verify_mirror_agreement`], [`verify_archive_copy_bytes`]).
//!
//! Hostile-twin coverage at this layer (execution-level sandbox/backward-playback
//! twins belong to E0.9c): corrupted (bit-flipped, truncated, trailing-byte,
//! reordered-field, wrong-version, wrong-magic) canonical frames refuse with
//! typed [`Refusal`] codes at cap AND cap+1.
//!
//! Migration semantics: every serialized form here is `v1` (`no-predecessor`)
//! and registered in `schema-policy.json`. Any incompatible change mints a `v2`
//! beside it; `v1` bytes are never silently reinterpreted.

use core::fmt;

use crate::refusal::{Refusal, refuse};
use fs_blake3::{ContentHash, hash_bytes, hash_domain};

// ---------------------------------------------------------------------------
// Version constants (registered frozen schemas — see schema-policy.json)
// ---------------------------------------------------------------------------

/// Identity-basis schema version (frozen `flyer.replay-identity-basis`, v1,
/// `no-predecessor`). Any change mints a v2 schema beside this one.
pub const RUN_IDENTITY_BASIS_SCHEMA_VERSION_V1: u32 = 1;
/// Applied input-trace canonical frame schema version (frozen
/// `flyer.input-trace`, v1, `no-predecessor`).
pub const INPUT_TRACE_SCHEMA_VERSION_V1: u32 = 1;
/// Complete checkpoint-state frame schema version (frozen
/// `flyer.checkpoint-state-frame`, v1, `no-predecessor`).
pub const CHECKPOINT_STATE_FRAME_SCHEMA_VERSION_V1: u32 = 1;
/// Artifact execution-closure manifest schema version (frozen
/// `flyer.artifact-execution-closure`, v1, `no-predecessor`).
pub const ARTIFACT_CLOSURE_MANIFEST_SCHEMA_VERSION_V1: u32 = 1;
/// Local archive-object header wire version (bound to
/// [`ARTIFACT_CLOSURE_MANIFEST_SCHEMA_VERSION_V1`]).
pub const ARCHIVE_OBJECT_HEADER_SCHEMA_VERSION_V1: u32 = 1;

// ---------------------------------------------------------------------------
// Frozen hash domains & schema ids (transcribed from replay-identity-schema-v1.json)
// ---------------------------------------------------------------------------

/// Frozen JSON contract schema identifier from
/// `data/wright-flyer/replay-identity-schema-v1.json`.
pub const REPLAY_IDENTITY_JSON_SCHEMA_ID_V1: &str =
    "org.frankensim.wright-flyer.replay-identity-schema.v1";
/// Frozen domain separator: `RunIntentId`.
pub const RUN_INTENT_DOMAIN_V1: &str = "fs-flyer/run-intent/v1";
/// Frozen domain separator: final two-input `RunId`.
pub const RUN_ID_DOMAIN_V1: &str = "fs-flyer/run/v1";
/// Frozen domain separator: `RunSpecId` pre-execution cache key.
pub const RUN_SPEC_DOMAIN_V1: &str = "fs-flyer/run-spec/v1";
/// Frozen domain separator: `InputTraceId` (exact match with
/// `fs-mbd::state_replay::INPUT_TRACE_DOMAIN`).
pub const INPUT_TRACE_DOMAIN_V1: &str = "fs-flyer/applied-input-trace/v1";
/// Frozen `InputTraceV1` schema id embedded in `InputTraceId` preimages
/// (exact match with `fs-mbd::state_replay::INPUT_TRACE_SCHEMA_ID`).
pub const INPUT_TRACE_SCHEMA_ID_V1: &str = "org.frankensim.wright-flyer.input-trace.v1";
/// Frozen domain separator: `CheckpointId`.
pub const CHECKPOINT_ID_DOMAIN_V1: &str = "fs-flyer/checkpoint/v1";
/// Domain separator for the complete physics execution-closure `ArtifactId`
/// (plan §4.4 table).
pub const ARTIFACT_ID_DOMAIN_V1: &str = "fs-flyer/artifact/v1";
/// Domain separator for local archive-object header identity digests.
pub const ARCHIVE_OBJECT_DOMAIN_V1: &str = "fs-flyer/archive-object/v1";

const BASIS_FRAME_INTEGRITY_DOMAIN_V1: &str = "fs-flyer/run-identity-basis-frame/v1";
const TRACE_FRAME_INTEGRITY_DOMAIN_V1: &str = "fs-flyer/input-trace-frame/v1";
const CHECKPOINT_FRAME_INTEGRITY_DOMAIN_V1: &str = "fs-flyer/checkpoint-state-frame/v1";
const CLOSURE_FRAME_INTEGRITY_DOMAIN_V1: &str = "fs-flyer/artifact-closure-frame/v1";
const ARCHIVE_FRAME_INTEGRITY_DOMAIN_V1: &str = "fs-flyer/archive-object-frame/v1";

/// Magic prologue of canonical `RunIdentityBasisV1` bytes.
const BASIS_MAGIC: &[u8] = b"fs-flyer-run-identity-basis-v1\n";
/// Magic prologue of canonical pre-execution (`RunSpecId`) projection bytes.
const SPEC_MAGIC: &[u8] = b"fs-flyer-run-spec-v1\n";
/// Magic prologue of canonical `InputTraceV1` bytes.
const TRACE_MAGIC: &[u8] = b"fs-flyer-input-trace-v1\n";
/// Magic prologue of canonical `CheckpointStateV1` bytes.
const STATE_MAGIC: &[u8] = b"fs-flyer-checkpoint-state-v1\n";
/// Magic prologue of canonical `ArtifactClosureManifestV1` bytes.
const CLOSURE_MAGIC: &[u8] = b"fs-flyer-artifact-closure-v1\n";
/// Magic prologue of canonical `ArchiveObjectHeaderV1` bytes.
const ARCHIVE_OBJECT_MAGIC: &[u8] = b"fs-flyer-archive-object-v1\n";

/// Trailing BLAKE3 integrity digest length in bytes.
const INTEGRITY_DIGEST_LEN: usize = 32;

/// Exact byte length of one canonical [`RunAnchorV1`] frame (`0x01|0x02 || raw32`).
pub const RUN_ANCHOR_BYTES_V1: usize = 33;

/// Maximum resolved applied events permitted in one [`InputTraceV1`].
pub const MAX_INPUT_TRACE_EVENTS_V1: usize = 65_536;

/// Exact maximum byte length of one canonical [`InputTraceV1`] frame
/// (at [`MAX_INPUT_TRACE_EVENTS_V1`] events).
pub const MAX_INPUT_TRACE_FRAME_BYTES_V1: usize = TRACE_MAGIC.len()
    + 4
    + 4
    + INPUT_TRACE_SCHEMA_ID_V1.len()
    + 4
    + 4
    + MAX_INPUT_TRACE_EVENTS_V1 * 20
    + INTEGRITY_DIGEST_LEN;

/// Maximum byte length of any single field payload inside [`CheckpointStateV1`].
pub const MAX_CHECKPOINT_FIELD_BYTES_V1: usize = 65_536;

/// Maximum total byte length of one canonical [`CheckpointStateV1`] frame (1 MiB).
pub const MAX_CHECKPOINT_STATE_BYTES_V1: usize = 1_048_576;

/// Maximum byte length of one local archive object payload (64 MiB).
pub const MAX_ARCHIVE_OBJECT_BYTES_V1: u64 = 64 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Frozen field-name tables (transcribed verbatim from replay-identity-schema-v1.json)
// ---------------------------------------------------------------------------

/// Frozen field names of [`RunIdentityBasisV1`] in exact canonical order.
pub const RUN_IDENTITY_BASIS_V1_FIELD_NAMES: [&str; 7] = [
    "physical_scenario_id",
    "model_id",
    "artifact_id",
    "physical_uncertainty_realization_id",
    "model_uncertainty_realization_id",
    "accepted_tick0_state_digest",
    "input_trace_schema_id",
];

/// Number of base physical/runtime state groups in [`CheckpointStateV1`].
pub const CHECKPOINT_STATE_V1_BASE_FIELD_COUNT: usize = 14;
/// Number of required Round-3 S-05 algorithmic-history items in [`CheckpointStateV1`].
pub const CHECKPOINT_STATE_V1_ALGORITHMIC_HISTORY_COUNT: usize = 8;
/// Total number of required fields in [`CheckpointStateV1`] (`14 + 8 = 22`).
pub const CHECKPOINT_STATE_V1_FIELD_COUNT: usize =
    CHECKPOINT_STATE_V1_BASE_FIELD_COUNT + CHECKPOINT_STATE_V1_ALGORITHMIC_HISTORY_COUNT;

/// Frozen field names of [`CheckpointStateV1`] in exact canonical order
/// (transcribed verbatim from `checkpoint_state_v1_fields` in
/// `data/wright-flyer/replay-identity-schema-v1.json`).
pub const CHECKPOINT_STATE_V1_FIELD_NAMES: [&str; CHECKPOINT_STATE_V1_FIELD_COUNT] = [
    "rigid_body",
    "rail_contact",
    "canard_mechanical",
    "warp_rudder_mechanical",
    "aero_memory",
    "separation_state",
    "bound_circulation",
    "physical_wake_and_core_state",
    "rotor_engine_drivetrain",
    "pilot_perception_controller",
    "atmosphere_modal_ou_state",
    "rng_stream_counter_manifest",
    "work_ledgers",
    "subsystem_digests",
    "algorithmic_history:nonlinear_continuation_branch_and_last_accepted_iterate",
    "algorithmic_history:reduced_wake_scheduling_state",
    "algorithmic_history:prop_coupling_predictor_and_relaxation_history",
    "algorithmic_history:wake_feedback_predictor",
    "algorithmic_history:pruning_audit_schedule_status",
    "algorithmic_history:tangent_plane_filter_and_hysteresis_state",
    "algorithmic_history:integer_ratio_schedule_phases",
    "algorithmic_history:admission_certificate_states",
];

/// Frozen field names of [`ArtifactClosureManifestV1`] in exact canonical order.
pub const ARTIFACT_CLOSURE_V1_FIELD_NAMES: [&str; 8] = [
    "physics_binary_digest",
    "physics_js_glue_digest",
    "host_import_impl_digest",
    "host_abi_memory_layout_digest",
    "schema_adapters_digest",
    "det_math_tables_digest",
    "physics_data_manifest_digest",
    "toolchain_build_lock_digest",
];

const fn fixed_labeled_hex_frame_len(magic_len: usize, names: &[&str]) -> usize {
    let mut total = magic_len + 4 + INTEGRITY_DIGEST_LEN;
    let mut i = 0;
    while i < names.len() {
        total += 4 + names[i].len() + 64;
        i += 1;
    }
    total
}

/// Exact canonical byte length of one [`RunIdentityBasisV1`] frame.
pub const BASIS_CANONICAL_BYTES_V1: usize =
    fixed_labeled_hex_frame_len(BASIS_MAGIC.len(), &RUN_IDENTITY_BASIS_V1_FIELD_NAMES);

/// Exact canonical byte length of one [`ArtifactClosureManifestV1`] frame.
pub const ARTIFACT_CLOSURE_CANONICAL_BYTES_V1: usize =
    fixed_labeled_hex_frame_len(CLOSURE_MAGIC.len(), &ARTIFACT_CLOSURE_V1_FIELD_NAMES);

/// Exact canonical byte length of one [`ArchiveObjectHeaderV1`] frame.
pub const ARCHIVE_OBJECT_CANONICAL_BYTES_V1: usize =
    ARCHIVE_OBJECT_MAGIC.len() + 4 + 64 + 64 + 8 + 1 + INTEGRITY_DIGEST_LEN;

// ---------------------------------------------------------------------------
// HexId64 — inline, safe, zero-allocation 64-char lowercase hex digest
// ---------------------------------------------------------------------------

/// A validated lowercase 64-hex-character content identity stored inline in 64
/// ASCII bytes (zero heap allocation, zero `unsafe`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HexId64([u8; 64]);

impl fmt::Debug for HexId64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("HexId64").field(&self.as_str()).finish()
    }
}

impl fmt::Display for HexId64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl HexId64 {
    /// Validate and copy one lowercase 64-hex identity string into inline storage.
    ///
    /// # Errors
    /// - `hexid-over-cap` when `s.len() > 64` (cap+1 test surface)
    /// - `hexid-under-cap` when `s.len() < 64`
    /// - `hexid-case` when any ASCII uppercase hex digit appears
    /// - `hexid-not-literal` when any non-hex character appears
    pub fn new(s: &str) -> Result<Self, Refusal> {
        let bytes = s.as_bytes();
        if bytes.len() > 64 {
            return Err(hexp_err("hexid-over-cap"));
        }
        if bytes.len() < 64 {
            return Err(hexp_err("hexid-under-cap"));
        }
        let mut out = [0u8; 64];
        for (dst, &c) in out.iter_mut().zip(bytes.iter()) {
            if !(c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
                if c.is_ascii_uppercase() {
                    return Err(hexp_err("hexid-case"));
                }
                return Err(hexp_err("hexid-not-literal"));
            }
            *dst = c;
        }
        Ok(Self(out))
    }

    /// Construct from raw 32-byte digest material (lowercase hex encoding).
    #[must_use]
    pub const fn from_raw(raw: [u8; 32]) -> Self {
        const HEXD: &[u8; 16] = b"0123456789abcdef";
        let mut out = [0u8; 64];
        let mut i = 0;
        while i < 32 {
            out[2 * i] = HEXD[(raw[i] >> 4) as usize];
            out[2 * i + 1] = HEXD[(raw[i] & 0x0f) as usize];
            i += 1;
        }
        Self(out)
    }

    /// Construct from an [`fs_blake3::ContentHash`].
    #[must_use]
    pub const fn from_content_hash(hash: ContentHash) -> Self {
        Self::from_raw(hash.0)
    }

    /// Lowercase ASCII hex representation (always 64 bytes).
    #[must_use]
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.0).unwrap_or("")
    }

    /// Underlying validated 64 ASCII hex bytes.
    #[must_use]
    pub const fn as_hex_bytes(&self) -> &[u8; 64] {
        &self.0
    }

    /// Raw 32 digest bytes decoded from the validated lowercase hex literal.
    #[must_use]
    pub const fn as_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let mut i = 0;
        while i < 32 {
            let hi = hex_val(self.0[2 * i]);
            let lo = hex_val(self.0[2 * i + 1]);
            out[i] = (hi << 4) | lo;
            i += 1;
        }
        out
    }

    /// Convert to [`fs_blake3::ContentHash`].
    #[must_use]
    pub const fn to_content_hash(&self) -> ContentHash {
        ContentHash(self.as_bytes())
    }
}

fn hexp_err(code: &'static str) -> Refusal {
    refuse(
        code,
        format!("identity literal rejected ({code}); require exactly 64 lowercase hex chars"),
        "pass digest.to_hex() output unchanged (lowercase, 64 chars)",
    )
}

const fn hex_val(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => 0,
    }
}

// ---------------------------------------------------------------------------
// Shared fail-closed binary frame helpers
// ---------------------------------------------------------------------------

fn read_u32_le(bytes: &[u8], cursor: &mut usize, trunc_code: &'static str) -> Result<u32, Refusal> {
    let end = cursor.saturating_add(4);
    let Some(slice) = bytes.get(*cursor..end) else {
        return Err(refuse(
            trunc_code,
            format!("unexpected end of frame while reading u32 at offset {}", *cursor),
            "re-serialize from the typed v1 producer; never truncate canonical frames",
        ));
    };
    *cursor = end;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(bytes: &[u8], cursor: &mut usize, trunc_code: &'static str) -> Result<u64, Refusal> {
    let end = cursor.saturating_add(8);
    let Some(slice) = bytes.get(*cursor..end) else {
        return Err(refuse(
            trunc_code,
            format!("unexpected end of frame while reading u64 at offset {}", *cursor),
            "re-serialize from the typed v1 producer; never truncate canonical frames",
        ));
    };
    *cursor = end;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_exact_slice<'a>(
    bytes: &'a [u8],
    cursor: &mut usize,
    len: usize,
    trunc_code: &'static str,
) -> Result<&'a [u8], Refusal> {
    let end = cursor.saturating_add(len);
    let Some(slice) = bytes.get(*cursor..end) else {
        return Err(refuse(
            trunc_code,
            format!(
                "unexpected end of frame while reading {len} bytes at offset {} (total {})",
                *cursor,
                bytes.len()
            ),
            "re-serialize from the typed v1 producer; never truncate canonical frames",
        ));
    };
    *cursor = end;
    Ok(slice)
}

fn write_labeled_hex_field(out: &mut Vec<u8>, name: &str, id: &HexId64) {
    let name_len = u32::try_from(name.len()).expect("frozen v1 field name fits in u32");
    out.extend_from_slice(&name_len.to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(id.as_hex_bytes());
}

fn read_labeled_hex_field(
    bytes: &[u8],
    cursor: &mut usize,
    expected_name: &'static str,
    known_names: &[&str],
    order_code: &'static str,
    unknown_code: &'static str,
    trunc_code: &'static str,
) -> Result<HexId64, Refusal> {
    let name_len = read_u32_le(bytes, cursor, trunc_code)? as usize;
    let name_bytes = read_exact_slice(bytes, cursor, name_len, trunc_code)?;
    let name = core::str::from_utf8(name_bytes).map_err(|_| {
        refuse(
            unknown_code,
            format!("non-UTF-8 field name where {expected_name:?} was expected"),
            "emit canonical UTF-8 field names in frozen v1 order",
        )
    })?;
    if name != expected_name {
        if known_names.contains(&name) {
            return Err(refuse(
                order_code,
                format!("field {name:?} appeared out of canonical order; expected {expected_name:?}"),
                "serialize fields in the exact frozen v1 order",
            ));
        }
        return Err(refuse(
            unknown_code,
            format!("unknown field {name:?}; expected {expected_name:?}"),
            "do not inject unapproved fields into frozen v1 frames",
        ));
    }
    let hex_bytes = read_exact_slice(bytes, cursor, 64, trunc_code)?;
    let hex_str = core::str::from_utf8(hex_bytes).map_err(|_| {
        let mut e = hexp_err("hexid-not-literal");
        e.message = format!("{expected_name}: {}", e.message);
        e
    })?;
    HexId64::new(hex_str).map_err(|mut e| {
        e.message = format!("{expected_name}: {}", e.message);
        e
    })
}

fn verify_frame_integrity(
    bytes: &[u8],
    body_end: usize,
    domain: &str,
    integrity_code: &'static str,
) -> Result<(), Refusal> {
    let expected_digest = hash_domain(domain, &bytes[..body_end]);
    let observed_digest = &bytes[body_end..body_end + INTEGRITY_DIGEST_LEN];
    if observed_digest != expected_digest.as_bytes() {
        return Err(refuse(
            integrity_code,
            format!(
                "frame integrity digest mismatch under {domain}: expected {}, observed {}",
                expected_digest.to_hex(),
                HexId64::from_raw(copy_32(observed_digest)).as_str()
            ),
            "canonical bytes were corrupted (bit flip or splice); restore from verified archive",
        ));
    }
    Ok(())
}

fn copy_32(slice: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&slice[..32]);
    out
}

// ---------------------------------------------------------------------------
// RunIdentityBasisV1
// ---------------------------------------------------------------------------

/// The closed `RunIdentityBasisV1` preimage (frozen artifact §run_identity_basis_v1):
/// seven fields, minted only AFTER prelaunch closes and tick 0 is frozen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunIdentityBasisV1 {
    /// Scenario identity (aircraft design, site, initial conditions, weather
    /// distribution, pilot hypothesis, launch system).
    pub physical_scenario_id: HexId64,
    /// Model identity (tier, approximations/fast modes + parameters,
    /// correction-table selections, discretizations, timestep, solver modes).
    pub model_id: HexId64,
    /// Complete physics execution closure identity (see
    /// [`ArtifactClosureManifestV1`]).
    pub artifact_id: HexId64,
    /// Physical uncertainty realization (wind, temperature, pilot mass...).
    pub physical_uncertainty_realization_id: HexId64,
    /// Separate model-uncertainty realization — model deficiency can never
    /// masquerade as weather (Round-4 P-09 separation law).
    pub model_uncertainty_realization_id: HexId64,
    /// Digest of the mode-complete tick-0 state at prelaunch close.
    pub accepted_tick0_state_digest: HexId64,
    /// Input-trace schema id digest (`INPUT_TRACE_SCHEMA_ID_V1` identity).
    pub input_trace_schema_id: HexId64,
}

impl RunIdentityBasisV1 {
    /// Canonical self-framing serialization (deterministic, order-frozen,
    /// integrity-checked).
    #[must_use]
    pub fn canonical_bytes_v1(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(BASIS_CANONICAL_BYTES_V1);
        out.extend_from_slice(BASIS_MAGIC);
        out.extend_from_slice(&RUN_IDENTITY_BASIS_SCHEMA_VERSION_V1.to_le_bytes());
        let ids = [
            &self.physical_scenario_id,
            &self.model_id,
            &self.artifact_id,
            &self.physical_uncertainty_realization_id,
            &self.model_uncertainty_realization_id,
            &self.accepted_tick0_state_digest,
            &self.input_trace_schema_id,
        ];
        for (name, id) in RUN_IDENTITY_BASIS_V1_FIELD_NAMES.iter().zip(ids.iter()) {
            write_labeled_hex_field(&mut out, name, id);
        }
        let digest = hash_domain(BASIS_FRAME_INTEGRITY_DOMAIN_V1, &out);
        out.extend_from_slice(digest.as_bytes());
        out
    }

    /// Fail-closed decoder for canonical `RunIdentityBasisV1` bytes.
    ///
    /// # Errors
    /// - `basis-input-over-cap`: more than [`BASIS_CANONICAL_BYTES_V1`] bytes (cap+1)
    /// - `basis-byte-length-mismatch`: truncated frame
    /// - `basis-magic-mismatch`: wrong v1 prologue
    /// - `basis-version-mismatch`: unsupported schema version integer
    /// - `basis-field-order-mismatch` / `basis-field-unknown`: reordered or foreign field
    /// - per-field `hexid-*` errors tagged with the field name
    /// - `basis-integrity-mismatch`: bit-flipped frame failing BLAKE3 integrity verification
    pub fn parse_canonical_v1(bytes: &[u8]) -> Result<Self, Refusal> {
        let expect = BASIS_CANONICAL_BYTES_V1;
        if bytes.len() > expect {
            return Err(refuse(
                "basis-input-over-cap",
                format!("basis input {} bytes exceeds cap {expect}", bytes.len()),
                "truncate upstream copy streams before decode; decode accepts exactly one basis",
            ));
        }
        if bytes.len() < expect {
            return Err(refuse(
                "basis-byte-length-mismatch",
                format!("canonical basis must be {expect} bytes, got {}", bytes.len()),
                "re-serialize from the typed basis; never splice or truncate frames",
            ));
        }
        if &bytes[..BASIS_MAGIC.len()] != BASIS_MAGIC {
            return Err(refuse(
                "basis-magic-mismatch",
                "canonical basis prologue does not match the frozen v1 magic".to_owned(),
                "decode only bytes emitted by RunIdentityBasisV1::canonical_bytes_v1",
            ));
        }
        let mut cursor = BASIS_MAGIC.len();
        let version = read_u32_le(bytes, &mut cursor, "basis-byte-length-mismatch")?;
        if version != RUN_IDENTITY_BASIS_SCHEMA_VERSION_V1 {
            return Err(refuse(
                "basis-version-mismatch",
                format!(
                    "expected RunIdentityBasisV1 version {RUN_IDENTITY_BASIS_SCHEMA_VERSION_V1}, got {version}"
                ),
                "v1 has no predecessor and refuses other versions rather than reinterpreting",
            ));
        }
        let mut decoded = [HexId64::from_raw([0u8; 32]); 7];
        for (slot, &expected_name) in decoded
            .iter_mut()
            .zip(RUN_IDENTITY_BASIS_V1_FIELD_NAMES.iter())
        {
            *slot = read_labeled_hex_field(
                bytes,
                &mut cursor,
                expected_name,
                &RUN_IDENTITY_BASIS_V1_FIELD_NAMES,
                "basis-field-order-mismatch",
                "basis-field-unknown",
                "basis-byte-length-mismatch",
            )?;
        }
        if cursor + INTEGRITY_DIGEST_LEN != bytes.len() {
            return Err(refuse(
                "basis-byte-length-mismatch",
                format!(
                    "basis frame ended at offset {cursor}, expected {}",
                    bytes.len() - INTEGRITY_DIGEST_LEN
                ),
                "re-serialize from RunIdentityBasisV1::canonical_bytes_v1",
            ));
        }
        verify_frame_integrity(
            bytes,
            cursor,
            BASIS_FRAME_INTEGRITY_DOMAIN_V1,
            "basis-integrity-mismatch",
        )?;
        Ok(Self {
            physical_scenario_id: decoded[0],
            model_id: decoded[1],
            artifact_id: decoded[2],
            physical_uncertainty_realization_id: decoded[3],
            model_uncertainty_realization_id: decoded[4],
            accepted_tick0_state_digest: decoded[5],
            input_trace_schema_id: decoded[6],
        })
    }

    /// Mint `RunIntentId = H("fs-flyer/run-intent/v1", canonical(basis))`.
    /// Legal only AFTER prelaunch closes and tick 0 is frozen.
    #[must_use]
    pub fn run_intent_id_v1(&self) -> ContentHash {
        hash_domain(RUN_INTENT_DOMAIN_V1, &self.canonical_bytes_v1())
    }

    /// Mint the pre-execution `RunSpecId` cache-key projection: the six basis
    /// fields that exist before tick 0 (explicitly excluding
    /// `accepted_tick0_state_digest`) plus `input_policy_id`.
    #[must_use]
    pub fn run_spec_id_v1(&self, input_policy_id: &HexId64) -> ContentHash {
        let mut preimage = Vec::with_capacity(SPEC_MAGIC.len() + 7 * 64);
        preimage.extend_from_slice(SPEC_MAGIC);
        preimage.extend_from_slice(self.physical_scenario_id.as_hex_bytes());
        preimage.extend_from_slice(self.model_id.as_hex_bytes());
        preimage.extend_from_slice(self.artifact_id.as_hex_bytes());
        preimage.extend_from_slice(self.physical_uncertainty_realization_id.as_hex_bytes());
        preimage.extend_from_slice(self.model_uncertainty_realization_id.as_hex_bytes());
        preimage.extend_from_slice(self.input_trace_schema_id.as_hex_bytes());
        preimage.extend_from_slice(input_policy_id.as_hex_bytes());
        hash_domain(RUN_SPEC_DOMAIN_V1, &preimage)
    }
}

// ---------------------------------------------------------------------------
// InputTraceV1 (extent-bearing canonical applied-input trace)
// ---------------------------------------------------------------------------

/// One resolved applied control event (no acquisition-clock metadata — those
/// live exclusively in the replay attachment per Round-4 S-01 / Round-5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedAppliedEventV1 {
    /// Control channel index.
    pub channel: u32,
    /// Simulation tick at which the event takes effect.
    pub applied_tick: u32,
    /// Dense 0-based ordinal within `applied_tick`.
    pub ordinal_within_tick: u32,
    /// Finite quantized control value.
    pub quantized_value: f64,
}

/// Closed applied-input trace (`InputTraceV1` from `replay-identity-schema-v1.json`).
///
/// The trace extent `end_tick_exclusive` is part of the hash domain: two
/// event-free traces that stop at different ticks produce distinct
/// `InputTraceId`s.
#[derive(Clone, Debug, PartialEq)]
pub struct InputTraceV1 {
    /// Declared input-trace schema id (must equal [`INPUT_TRACE_SCHEMA_ID_V1`]).
    pub input_trace_schema_id: String,
    /// One past the last simulated tick (part of the hash domain).
    pub end_tick_exclusive: u32,
    /// Ordered resolved applied events.
    pub events: Vec<ResolvedAppliedEventV1>,
}

impl InputTraceV1 {
    /// Construct a trace using the frozen [`INPUT_TRACE_SCHEMA_ID_V1`].
    #[must_use]
    pub fn new(end_tick_exclusive: u32, events: Vec<ResolvedAppliedEventV1>) -> Self {
        Self {
            input_trace_schema_id: INPUT_TRACE_SCHEMA_ID_V1.to_owned(),
            end_tick_exclusive,
            events,
        }
    }

    /// Validate schema id, event-count cap (cap vs cap+1), extent bounds,
    /// finite canonical values, and strict `(applied_tick, ordinal_within_tick)`
    /// ordering with dense 0-based per-tick ordinals.
    ///
    /// # Errors
    /// `trace-schema-mismatch`, `trace-events-over-cap`, `trace-extent-invalid`,
    /// `trace-value-nonfinite`, `trace-value-noncanonical`, `trace-order-invalid`.
    pub fn admit(&self) -> Result<(), Refusal> {
        if self.input_trace_schema_id != INPUT_TRACE_SCHEMA_ID_V1 {
            return Err(refuse(
                "trace-schema-mismatch",
                format!(
                    "expected input_trace_schema_id {INPUT_TRACE_SCHEMA_ID_V1:?}, got {:?}",
                    self.input_trace_schema_id
                ),
                "use INPUT_TRACE_SCHEMA_ID_V1; v1 refuses unknown or foreign trace schemas",
            ));
        }
        if self.events.len() > MAX_INPUT_TRACE_EVENTS_V1 {
            return Err(refuse(
                "trace-events-over-cap",
                format!(
                    "input trace has {} events, exceeding cap {MAX_INPUT_TRACE_EVENTS_V1}",
                    self.events.len()
                ),
                "bound applied input traces to MAX_INPUT_TRACE_EVENTS_V1",
            ));
        }
        let mut prev: Option<(u32, u32)> = None;
        for event in &self.events {
            if event.applied_tick >= self.end_tick_exclusive {
                return Err(refuse(
                    "trace-extent-invalid",
                    format!(
                        "event at tick {} lies outside trace extent {}",
                        event.applied_tick, self.end_tick_exclusive
                    ),
                    "extend end_tick_exclusive or drop out-of-extent events",
                ));
            }
            if !event.quantized_value.is_finite() {
                return Err(refuse(
                    "trace-value-nonfinite",
                    format!("non-finite quantized_value on channel {}", event.channel),
                    "quantized control values must be finite IEEE-754 floats",
                ));
            }
            if event.quantized_value.to_bits() == (-0.0_f64).to_bits() {
                return Err(refuse(
                    "trace-value-noncanonical",
                    format!("negative zero (-0.0) on channel {} is non-canonical", event.channel),
                    "canonicalize -0.0 to +0.0 before sealing InputTraceV1",
                ));
            }
            match prev {
                None => {
                    if event.ordinal_within_tick != 0 {
                        return Err(refuse(
                            "trace-order-invalid",
                            format!(
                                "first event at tick {} must carry ordinal 0, got {}",
                                event.applied_tick, event.ordinal_within_tick
                            ),
                            "assign dense 0-based ordinals per tick",
                        ));
                    }
                }
                Some((pt, po)) => {
                    let valid = (event.applied_tick > pt && event.ordinal_within_tick == 0)
                        || (event.applied_tick == pt
                            && po.checked_add(1) == Some(event.ordinal_within_tick));
                    if !valid {
                        return Err(refuse(
                            "trace-order-invalid",
                            format!(
                                "event (tick {}, ord {}) after (tick {pt}, ord {po}) breaks canonical order",
                                event.applied_tick, event.ordinal_within_tick
                            ),
                            "sort events by (applied_tick, ordinal_within_tick) with dense 0-based ordinals per tick",
                        ));
                    }
                }
            }
            prev = Some((event.applied_tick, event.ordinal_within_tick));
        }
        Ok(())
    }

    /// Mint the frozen `InputTraceId` using the exact byte-for-byte preimage
    /// shared with `fs-mbd::state_replay::InputTrace::trace_id`:
    /// `H("fs-flyer/applied-input-trace/v1", schema_id || end_tick_exclusive || events)`.
    ///
    /// # Errors
    /// Propagates any [`Self::admit`] refusal.
    pub fn trace_id_v1(&self) -> Result<ContentHash, Refusal> {
        self.admit()?;
        let mut payload =
            Vec::with_capacity(self.input_trace_schema_id.len() + 4 + 20 * self.events.len());
        payload.extend_from_slice(self.input_trace_schema_id.as_bytes());
        payload.extend_from_slice(&self.end_tick_exclusive.to_le_bytes());
        for e in &self.events {
            payload.extend_from_slice(&e.channel.to_le_bytes());
            payload.extend_from_slice(&e.applied_tick.to_le_bytes());
            payload.extend_from_slice(&e.ordinal_within_tick.to_le_bytes());
            payload.extend_from_slice(&e.quantized_value.to_bits().to_le_bytes());
        }
        Ok(hash_domain(INPUT_TRACE_DOMAIN_V1, &payload))
    }

    /// Canonical self-framing serialization for `InputTraceV1`.
    ///
    /// # Errors
    /// Propagates any [`Self::admit`] refusal.
    pub fn canonical_bytes_v1(&self) -> Result<Vec<u8>, Refusal> {
        self.admit()?;
        let schema_bytes = self.input_trace_schema_id.as_bytes();
        let total_len = TRACE_MAGIC.len()
            + 4
            + 4
            + schema_bytes.len()
            + 4
            + 4
            + 20 * self.events.len()
            + INTEGRITY_DIGEST_LEN;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(TRACE_MAGIC);
        out.extend_from_slice(&INPUT_TRACE_SCHEMA_VERSION_V1.to_le_bytes());
        let schema_len =
            u32::try_from(schema_bytes.len()).expect("frozen v1 input trace schema id fits in u32");
        let event_count =
            u32::try_from(self.events.len()).expect("admitted event count fits in u32");
        out.extend_from_slice(&schema_len.to_le_bytes());
        out.extend_from_slice(schema_bytes);
        out.extend_from_slice(&self.end_tick_exclusive.to_le_bytes());
        out.extend_from_slice(&event_count.to_le_bytes());
        for e in &self.events {
            out.extend_from_slice(&e.channel.to_le_bytes());
            out.extend_from_slice(&e.applied_tick.to_le_bytes());
            out.extend_from_slice(&e.ordinal_within_tick.to_le_bytes());
            out.extend_from_slice(&e.quantized_value.to_bits().to_le_bytes());
        }
        let digest = hash_domain(TRACE_FRAME_INTEGRITY_DOMAIN_V1, &out);
        out.extend_from_slice(digest.as_bytes());
        Ok(out)
    }

    /// Fail-closed decoder for canonical `InputTraceV1` bytes.
    ///
    /// # Errors
    /// `trace-input-over-cap`, `trace-magic-mismatch`, `trace-version-mismatch`,
    /// `trace-truncated`, `trace-trailing-bytes`, `trace-integrity-mismatch`,
    /// plus all [`Self::admit`] refusals.
    #[allow(clippy::too_many_lines)] // one linear fail-closed frame decoder
    pub fn parse_canonical_v1(bytes: &[u8]) -> Result<Self, Refusal> {
        if bytes.len() > MAX_INPUT_TRACE_FRAME_BYTES_V1 {
            return Err(refuse(
                "trace-input-over-cap",
                format!(
                    "input trace frame {} bytes exceeds cap {MAX_INPUT_TRACE_FRAME_BYTES_V1}",
                    bytes.len()
                ),
                "bound serialized InputTraceV1 frames to MAX_INPUT_TRACE_FRAME_BYTES_V1",
            ));
        }
        if bytes.len() < TRACE_MAGIC.len() + 16 + INTEGRITY_DIGEST_LEN {
            return Err(refuse(
                "trace-truncated",
                format!("input trace frame too short ({} bytes)", bytes.len()),
                "re-serialize from InputTraceV1::canonical_bytes_v1",
            ));
        }
        if &bytes[..TRACE_MAGIC.len()] != TRACE_MAGIC {
            return Err(refuse(
                "trace-magic-mismatch",
                "input trace prologue does not match frozen v1 magic".to_owned(),
                "decode only bytes emitted by InputTraceV1::canonical_bytes_v1",
            ));
        }
        let mut cursor = TRACE_MAGIC.len();
        let version = read_u32_le(bytes, &mut cursor, "trace-truncated")?;
        if version != INPUT_TRACE_SCHEMA_VERSION_V1 {
            return Err(refuse(
                "trace-version-mismatch",
                format!("expected InputTraceV1 version {INPUT_TRACE_SCHEMA_VERSION_V1}, got {version}"),
                "v1 has no predecessor and refuses other versions",
            ));
        }
        let schema_len = read_u32_le(bytes, &mut cursor, "trace-truncated")? as usize;
        if schema_len > INPUT_TRACE_SCHEMA_ID_V1.len() + 64 {
            return Err(refuse(
                "trace-schema-mismatch",
                format!("input_trace_schema_id length {schema_len} exceeds bound"),
                "use INPUT_TRACE_SCHEMA_ID_V1",
            ));
        }
        let schema_raw = read_exact_slice(bytes, &mut cursor, schema_len, "trace-truncated")?;
        let input_trace_schema_id = core::str::from_utf8(schema_raw)
            .map_err(|_| {
                refuse(
                    "trace-schema-mismatch",
                    "input_trace_schema_id is not valid UTF-8".to_owned(),
                    "use INPUT_TRACE_SCHEMA_ID_V1",
                )
            })?
            .to_owned();
        let end_tick_exclusive = read_u32_le(bytes, &mut cursor, "trace-truncated")?;
        let event_count = read_u32_le(bytes, &mut cursor, "trace-truncated")? as usize;
        if event_count > MAX_INPUT_TRACE_EVENTS_V1 {
            return Err(refuse(
                "trace-events-over-cap",
                format!("declared event_count {event_count} exceeds cap {MAX_INPUT_TRACE_EVENTS_V1}"),
                "bound applied input traces to MAX_INPUT_TRACE_EVENTS_V1",
            ));
        }
        let mut events = Vec::with_capacity(event_count);
        for _ in 0..event_count {
            let channel = read_u32_le(bytes, &mut cursor, "trace-truncated")?;
            let applied_tick = read_u32_le(bytes, &mut cursor, "trace-truncated")?;
            let ordinal_within_tick = read_u32_le(bytes, &mut cursor, "trace-truncated")?;
            let bits = read_u64_le(bytes, &mut cursor, "trace-truncated")?;
            events.push(ResolvedAppliedEventV1 {
                channel,
                applied_tick,
                ordinal_within_tick,
                quantized_value: f64::from_bits(bits),
            });
        }
        let remaining = bytes.len().saturating_sub(cursor);
        if remaining < INTEGRITY_DIGEST_LEN {
            return Err(refuse(
                "trace-truncated",
                format!("missing integrity digest ({remaining} trailing bytes)"),
                "restore complete frame from InputTraceV1::canonical_bytes_v1",
            ));
        }
        if remaining > INTEGRITY_DIGEST_LEN {
            return Err(refuse(
                "trace-trailing-bytes",
                format!(
                    "input trace frame contains {} unexpected trailing bytes",
                    remaining - INTEGRITY_DIGEST_LEN
                ),
                "strip trailing bytes; decode accepts exactly one trace frame",
            ));
        }
        let trace = Self {
            input_trace_schema_id,
            end_tick_exclusive,
            events,
        };
        trace.admit()?;
        verify_frame_integrity(
            bytes,
            cursor,
            TRACE_FRAME_INTEGRITY_DOMAIN_V1,
            "trace-integrity-mismatch",
        )?;
        Ok(trace)
    }
}

// ---------------------------------------------------------------------------
// Two-input final RunId + RunAnchorV1
// ---------------------------------------------------------------------------

/// Mint the final `RunId = H("fs-flyer/run/v1", RunIntentId, InputTraceId)`.
///
/// The pinned two-input preimage is the raw 32-byte intent digest followed by
/// the raw 32-byte trace digest (64 bytes total; never "hash of the quintuple").
///
/// # Errors
/// `run-id-intent-required` / `run-id-trace-required` on malformed hex.
pub fn mint_run_id_v1(
    run_intent_id_hex: &str,
    input_trace_id_hex: &str,
) -> Result<ContentHash, Refusal> {
    let intent = HexId64::new(run_intent_id_hex).map_err(|_| {
        refuse(
            "run-id-intent-required",
            "RunIntentId input is not 64 lowercase hex chars".to_owned(),
            "mint via RunIdentityBasisV1::run_intent_id_v1 first",
        )
    })?;
    let trace = HexId64::new(input_trace_id_hex).map_err(|_| {
        refuse(
            "run-id-trace-required",
            "InputTraceId input is not 64 lowercase hex chars".to_owned(),
            "mint via fs_evidence::replay_identity::InputTraceV1::trace_id_v1 or fs_mbd::state_replay::InputTrace::trace_id",
        )
    })?;
    Ok(mint_run_id_v1_ids(&intent, &trace))
}

/// Typed infallibly-validated counterpart to [`mint_run_id_v1`].
#[must_use]
pub fn mint_run_id_v1_ids(run_intent_id: &HexId64, input_trace_id: &HexId64) -> ContentHash {
    let mut preimage = [0u8; 64];
    preimage[..32].copy_from_slice(&run_intent_id.as_bytes());
    preimage[32..].copy_from_slice(&input_trace_id.as_bytes());
    hash_domain(RUN_ID_DOMAIN_V1, &preimage)
}

/// Binding target for active subordinate objects (frozen lifecycle):
/// provisional-but-committed intent, or the final persisted run id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunAnchorV1 {
    /// Active phase: bound to `RunIntentId`.
    Intent(HexId64),
    /// Finalized run: bound to `RunId`; final persisted objects mint NEW
    /// final ids downstream (no relabeling).
    Final(HexId64),
}

impl RunAnchorV1 {
    /// Anchor preimage bytes: `0x01 || raw32` for intents, `0x02 || raw32` for
    /// finals (`0x00` reserved against all-zero confusion).
    #[must_use]
    pub const fn anchor_bytes(&self) -> [u8; RUN_ANCHOR_BYTES_V1] {
        let (tag, id) = match self {
            Self::Intent(id) => (0x01u8, id),
            Self::Final(id) => (0x02u8, id),
        };
        let raw = id.as_bytes();
        let mut out = [0u8; RUN_ANCHOR_BYTES_V1];
        out[0] = tag;
        let mut i = 0;
        while i < 32 {
            out[1 + i] = raw[i];
            i += 1;
        }
        out
    }

    /// Fail-closed decoder for 33-byte [`RunAnchorV1`] frames.
    ///
    /// # Errors
    /// `anchor-input-over-cap` (`len > 33`), `anchor-byte-length-mismatch`
    /// (`len < 33`), `anchor-tag-invalid` (tag not `0x01` or `0x02`).
    pub fn parse_anchor_bytes(bytes: &[u8]) -> Result<Self, Refusal> {
        if bytes.len() > RUN_ANCHOR_BYTES_V1 {
            return Err(refuse(
                "anchor-input-over-cap",
                format!(
                    "anchor frame {} bytes exceeds cap {RUN_ANCHOR_BYTES_V1}",
                    bytes.len()
                ),
                "pass exactly one 33-byte RunAnchorV1 frame",
            ));
        }
        if bytes.len() < RUN_ANCHOR_BYTES_V1 {
            return Err(refuse(
                "anchor-byte-length-mismatch",
                format!(
                    "anchor frame must be {RUN_ANCHOR_BYTES_V1} bytes, got {}",
                    bytes.len()
                ),
                "emit via RunAnchorV1::anchor_bytes",
            ));
        }
        let id = HexId64::from_raw(copy_32(&bytes[1..33]));
        match bytes[0] {
            0x01 => Ok(Self::Intent(id)),
            0x02 => Ok(Self::Final(id)),
            other => Err(refuse(
                "anchor-tag-invalid",
                format!("anchor frame tag 0x{other:02x} is invalid; expected 0x01|0x02"),
                "emit via RunAnchorV1::anchor_bytes",
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Complete CheckpointStateV1 (14 base groups + 8 Round-3 S-05 algorithmic history)
// ---------------------------------------------------------------------------

/// Complete v1 checkpoint frame: all 14 base state groups plus all 8 Round-3
/// S-05 algorithmic-history items capable of changing the next tick.
///
/// Every field is REQUIRED and must be non-empty (`1..=MAX_CHECKPOINT_FIELD_BYTES_V1`);
/// missing, unknown, duplicate, or reordered fields refuse fail-closed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointStateV1 {
    /// 1/22: Rigid-body pose, velocity, and mass state.
    pub rigid_body: Vec<u8>,
    /// 2/22: Launch-rail / ground contact state.
    pub rail_contact: Vec<u8>,
    /// 3/22: Canard linkage and actuator mechanical state.
    pub canard_mechanical: Vec<u8>,
    /// 4/22: Wing-warp and rudder mechanical state.
    pub warp_rudder_mechanical: Vec<u8>,
    /// 5/22: Unsteady aerodynamic memory states.
    pub aero_memory: Vec<u8>,
    /// 6/22: Boundary-layer / stall separation state.
    pub separation_state: Vec<u8>,
    /// 7/22: Bound circulation vector state.
    pub bound_circulation: Vec<u8>,
    /// 8/22: Physical wake filaments/vortices and core radii state.
    pub physical_wake_and_core_state: Vec<u8>,
    /// 9/22: Propeller, chain, and engine drivetrain state.
    pub rotor_engine_drivetrain: Vec<u8>,
    /// 10/22: Pilot perception and controller state.
    pub pilot_perception_controller: Vec<u8>,
    /// 11/22: Atmosphere modal Ornstein-Uhlenbeck state.
    pub atmosphere_modal_ou_state: Vec<u8>,
    /// 12/22: Counter-based RNG stream / counter manifest.
    pub rng_stream_counter_manifest: Vec<u8>,
    /// 13/22: Bounded work ledgers.
    pub work_ledgers: Vec<u8>,
    /// 14/22: Per-subsystem determinism digests.
    pub subsystem_digests: Vec<u8>,
    /// 15/22 (S-05 1/8): Nonlinear continuation branch and last accepted iterate.
    pub algorithmic_history_nonlinear_continuation_branch_and_last_accepted_iterate: Vec<u8>,
    /// 16/22 (S-05 2/8): Reduced-wake scheduling state.
    pub algorithmic_history_reduced_wake_scheduling_state: Vec<u8>,
    /// 17/22 (S-05 3/8): Prop-coupling predictor and relaxation history.
    pub algorithmic_history_prop_coupling_predictor_and_relaxation_history: Vec<u8>,
    /// 18/22 (S-05 4/8): Wake-feedback predictor state.
    pub algorithmic_history_wake_feedback_predictor: Vec<u8>,
    /// 19/22 (S-05 5/8): Pruning-audit schedule and status.
    pub algorithmic_history_pruning_audit_schedule_status: Vec<u8>,
    /// 20/22 (S-05 6/8): Tangent-plane filter and hysteresis state.
    pub algorithmic_history_tangent_plane_filter_and_hysteresis_state: Vec<u8>,
    /// 21/22 (S-05 7/8): Integer-ratio schedule phases.
    pub algorithmic_history_integer_ratio_schedule_phases: Vec<u8>,
    /// 22/22 (S-05 8/8): Admission-certificate states.
    pub algorithmic_history_admission_certificate_states: Vec<u8>,
}

impl CheckpointStateV1 {
    /// Borrow all 22 required payloads in exact frozen order
    /// ([`CHECKPOINT_STATE_V1_FIELD_NAMES`]).
    #[must_use]
    pub fn ordered_fields(&self) -> [(&'static str, &[u8]); CHECKPOINT_STATE_V1_FIELD_COUNT] {
        [
            (CHECKPOINT_STATE_V1_FIELD_NAMES[0], &self.rigid_body),
            (CHECKPOINT_STATE_V1_FIELD_NAMES[1], &self.rail_contact),
            (CHECKPOINT_STATE_V1_FIELD_NAMES[2], &self.canard_mechanical),
            (CHECKPOINT_STATE_V1_FIELD_NAMES[3], &self.warp_rudder_mechanical),
            (CHECKPOINT_STATE_V1_FIELD_NAMES[4], &self.aero_memory),
            (CHECKPOINT_STATE_V1_FIELD_NAMES[5], &self.separation_state),
            (CHECKPOINT_STATE_V1_FIELD_NAMES[6], &self.bound_circulation),
            (CHECKPOINT_STATE_V1_FIELD_NAMES[7], &self.physical_wake_and_core_state),
            (CHECKPOINT_STATE_V1_FIELD_NAMES[8], &self.rotor_engine_drivetrain),
            (CHECKPOINT_STATE_V1_FIELD_NAMES[9], &self.pilot_perception_controller),
            (CHECKPOINT_STATE_V1_FIELD_NAMES[10], &self.atmosphere_modal_ou_state),
            (CHECKPOINT_STATE_V1_FIELD_NAMES[11], &self.rng_stream_counter_manifest),
            (CHECKPOINT_STATE_V1_FIELD_NAMES[12], &self.work_ledgers),
            (CHECKPOINT_STATE_V1_FIELD_NAMES[13], &self.subsystem_digests),
            (
                CHECKPOINT_STATE_V1_FIELD_NAMES[14],
                &self.algorithmic_history_nonlinear_continuation_branch_and_last_accepted_iterate,
            ),
            (
                CHECKPOINT_STATE_V1_FIELD_NAMES[15],
                &self.algorithmic_history_reduced_wake_scheduling_state,
            ),
            (
                CHECKPOINT_STATE_V1_FIELD_NAMES[16],
                &self.algorithmic_history_prop_coupling_predictor_and_relaxation_history,
            ),
            (
                CHECKPOINT_STATE_V1_FIELD_NAMES[17],
                &self.algorithmic_history_wake_feedback_predictor,
            ),
            (
                CHECKPOINT_STATE_V1_FIELD_NAMES[18],
                &self.algorithmic_history_pruning_audit_schedule_status,
            ),
            (
                CHECKPOINT_STATE_V1_FIELD_NAMES[19],
                &self.algorithmic_history_tangent_plane_filter_and_hysteresis_state,
            ),
            (
                CHECKPOINT_STATE_V1_FIELD_NAMES[20],
                &self.algorithmic_history_integer_ratio_schedule_phases,
            ),
            (
                CHECKPOINT_STATE_V1_FIELD_NAMES[21],
                &self.algorithmic_history_admission_certificate_states,
            ),
        ]
    }

    /// Construct from an exact 22-slot ordered payload array.
    fn from_ordered_slots(slots: [Vec<u8>; CHECKPOINT_STATE_V1_FIELD_COUNT]) -> Self {
        let [
            rigid_body,
            rail_contact,
            canard_mechanical,
            warp_rudder_mechanical,
            aero_memory,
            separation_state,
            bound_circulation,
            physical_wake_and_core_state,
            rotor_engine_drivetrain,
            pilot_perception_controller,
            atmosphere_modal_ou_state,
            rng_stream_counter_manifest,
            work_ledgers,
            subsystem_digests,
            algorithmic_history_nonlinear_continuation_branch_and_last_accepted_iterate,
            algorithmic_history_reduced_wake_scheduling_state,
            algorithmic_history_prop_coupling_predictor_and_relaxation_history,
            algorithmic_history_wake_feedback_predictor,
            algorithmic_history_pruning_audit_schedule_status,
            algorithmic_history_tangent_plane_filter_and_hysteresis_state,
            algorithmic_history_integer_ratio_schedule_phases,
            algorithmic_history_admission_certificate_states,
        ] = slots;
        Self {
            rigid_body,
            rail_contact,
            canard_mechanical,
            warp_rudder_mechanical,
            aero_memory,
            separation_state,
            bound_circulation,
            physical_wake_and_core_state,
            rotor_engine_drivetrain,
            pilot_perception_controller,
            atmosphere_modal_ou_state,
            rng_stream_counter_manifest,
            work_ledgers,
            subsystem_digests,
            algorithmic_history_nonlinear_continuation_branch_and_last_accepted_iterate,
            algorithmic_history_reduced_wake_scheduling_state,
            algorithmic_history_prop_coupling_predictor_and_relaxation_history,
            algorithmic_history_wake_feedback_predictor,
            algorithmic_history_pruning_audit_schedule_status,
            algorithmic_history_tangent_plane_filter_and_hysteresis_state,
            algorithmic_history_integer_ratio_schedule_phases,
            algorithmic_history_admission_certificate_states,
        }
    }

    /// Validate completeness (every one of the 22 fields non-empty) and bounds
    /// (per-field cap and total frame cap).
    ///
    /// # Errors
    /// `checkpoint-field-missing`, `checkpoint-field-over-cap`,
    /// `checkpoint-input-over-cap`.
    pub fn admit(&self) -> Result<usize, Refusal> {
        let mut total = STATE_MAGIC.len() + 4 + 4 + INTEGRITY_DIGEST_LEN;
        for (name, payload) in self.ordered_fields() {
            if payload.is_empty() {
                return Err(refuse(
                    "checkpoint-field-missing",
                    format!("required checkpoint field {name:?} is empty"),
                    "populate all 14 base state groups and all 8 S-05 algorithmic-history items",
                ));
            }
            if payload.len() > MAX_CHECKPOINT_FIELD_BYTES_V1 {
                return Err(refuse(
                    "checkpoint-field-over-cap",
                    format!(
                        "checkpoint field {name:?} is {} bytes, exceeding cap {MAX_CHECKPOINT_FIELD_BYTES_V1}",
                        payload.len()
                    ),
                    "bound each checkpoint field payload to MAX_CHECKPOINT_FIELD_BYTES_V1",
                ));
            }
            total = total
                .saturating_add(4)
                .saturating_add(name.len())
                .saturating_add(4)
                .saturating_add(payload.len());
        }
        if total > MAX_CHECKPOINT_STATE_BYTES_V1 {
            return Err(refuse(
                "checkpoint-input-over-cap",
                format!(
                    "canonical checkpoint frame would be {total} bytes, exceeding cap {MAX_CHECKPOINT_STATE_BYTES_V1}"
                ),
                "bound total CheckpointStateV1 frame to MAX_CHECKPOINT_STATE_BYTES_V1",
            ));
        }
        Ok(total)
    }

    /// Canonical self-framing serialization of [`CheckpointStateV1`].
    ///
    /// # Errors
    /// Propagates [`Self::admit`] refusals.
    pub fn canonical_bytes_v1(&self) -> Result<Vec<u8>, Refusal> {
        let total = self.admit()?;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(STATE_MAGIC);
        out.extend_from_slice(&CHECKPOINT_STATE_FRAME_SCHEMA_VERSION_V1.to_le_bytes());
        let field_count =
            u32::try_from(CHECKPOINT_STATE_V1_FIELD_COUNT).expect("22 checkpoint fields fit in u32");
        out.extend_from_slice(&field_count.to_le_bytes());
        for (name, payload) in self.ordered_fields() {
            let name_len = u32::try_from(name.len()).expect("frozen checkpoint field name fits in u32");
            let payload_len = u32::try_from(payload.len()).expect("admitted payload fits in u32");
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&payload_len.to_le_bytes());
            out.extend_from_slice(payload);
        }
        let digest = hash_domain(CHECKPOINT_FRAME_INTEGRITY_DOMAIN_V1, &out);
        out.extend_from_slice(digest.as_bytes());
        Ok(out)
    }

    /// Fail-closed decoder for canonical [`CheckpointStateV1`] frames.
    ///
    /// # Errors
    /// - `checkpoint-input-over-cap` (`len > MAX_CHECKPOINT_STATE_BYTES_V1`)
    /// - `checkpoint-truncated` / `checkpoint-trailing-bytes`
    /// - `checkpoint-magic-mismatch` / `checkpoint-version-mismatch`
    /// - `checkpoint-field-count-mismatch` (missing or extra algorithmic history)
    /// - `checkpoint-field-order-mismatch` / `checkpoint-field-duplicate` /
    ///   `checkpoint-field-unknown` / `checkpoint-field-missing` /
    ///   `checkpoint-field-over-cap`
    /// - `checkpoint-integrity-mismatch` (bit-flip anywhere in the frame)
    #[allow(clippy::too_many_lines)] // one linear fail-closed 22-field frame decoder
    pub fn parse_canonical_v1(bytes: &[u8]) -> Result<Self, Refusal> {
        if bytes.len() > MAX_CHECKPOINT_STATE_BYTES_V1 {
            return Err(refuse(
                "checkpoint-input-over-cap",
                format!(
                    "checkpoint frame {} bytes exceeds cap {MAX_CHECKPOINT_STATE_BYTES_V1}",
                    bytes.len()
                ),
                "bound CheckpointStateV1 frames to MAX_CHECKPOINT_STATE_BYTES_V1",
            ));
        }
        if bytes.len() < STATE_MAGIC.len() + 8 + INTEGRITY_DIGEST_LEN {
            return Err(refuse(
                "checkpoint-truncated",
                format!("checkpoint frame too short ({} bytes)", bytes.len()),
                "re-serialize from CheckpointStateV1::canonical_bytes_v1",
            ));
        }
        if &bytes[..STATE_MAGIC.len()] != STATE_MAGIC {
            return Err(refuse(
                "checkpoint-magic-mismatch",
                "checkpoint prologue does not match frozen v1 magic".to_owned(),
                "decode only bytes emitted by CheckpointStateV1::canonical_bytes_v1",
            ));
        }
        let mut cursor = STATE_MAGIC.len();
        let version = read_u32_le(bytes, &mut cursor, "checkpoint-truncated")?;
        if version != CHECKPOINT_STATE_FRAME_SCHEMA_VERSION_V1 {
            return Err(refuse(
                "checkpoint-version-mismatch",
                format!(
                    "expected CheckpointStateV1 version {CHECKPOINT_STATE_FRAME_SCHEMA_VERSION_V1}, got {version}"
                ),
                "v1 has no predecessor and refuses other versions",
            ));
        }
        let field_count = read_u32_le(bytes, &mut cursor, "checkpoint-truncated")? as usize;
        if field_count != CHECKPOINT_STATE_V1_FIELD_COUNT {
            return Err(refuse(
                "checkpoint-field-count-mismatch",
                format!(
                    "expected exactly {CHECKPOINT_STATE_V1_FIELD_COUNT} required checkpoint fields (14 base + 8 algorithmic history), got {field_count}"
                ),
                "include every base group and all 8 S-05 algorithmic-history fields; partial checkpoints are forbidden",
            ));
        }
        let mut seen = [false; CHECKPOINT_STATE_V1_FIELD_COUNT];
        let mut slots: [Vec<u8>; CHECKPOINT_STATE_V1_FIELD_COUNT] =
            core::array::from_fn(|_| Vec::new());
        for (idx, &expected_name) in CHECKPOINT_STATE_V1_FIELD_NAMES.iter().enumerate() {
            let name_len = read_u32_le(bytes, &mut cursor, "checkpoint-truncated")? as usize;
            let name_raw = read_exact_slice(bytes, &mut cursor, name_len, "checkpoint-truncated")?;
            let name = core::str::from_utf8(name_raw).map_err(|_| {
                refuse(
                    "checkpoint-field-unknown",
                    format!("non-UTF-8 checkpoint field name at slot {idx}"),
                    "emit frozen UTF-8 checkpoint field names",
                )
            })?;
            if name != expected_name {
                if let Some(known_idx) = CHECKPOINT_STATE_V1_FIELD_NAMES
                    .iter()
                    .position(|&candidate| candidate == name)
                {
                    if seen[known_idx] {
                        return Err(refuse(
                            "checkpoint-field-duplicate",
                            format!("duplicate checkpoint field {name:?} at slot {idx}"),
                            "each of the 22 frozen checkpoint fields must appear exactly once",
                        ));
                    }
                    return Err(refuse(
                        "checkpoint-field-order-mismatch",
                        format!(
                            "checkpoint field {name:?} appeared at slot {idx}; expected {expected_name:?}"
                        ),
                        "serialize checkpoint fields in exact frozen v1 order",
                    ));
                }
                return Err(refuse(
                    "checkpoint-field-unknown",
                    format!("unknown checkpoint field {name:?} at slot {idx}"),
                    "only the 22 frozen CheckpointStateV1 fields are admitted",
                ));
            }
            seen[idx] = true;
            let payload_len = read_u32_le(bytes, &mut cursor, "checkpoint-truncated")? as usize;
            if payload_len == 0 {
                return Err(refuse(
                    "checkpoint-field-missing",
                    format!("required checkpoint field {expected_name:?} has empty payload"),
                    "populate every required checkpoint field",
                ));
            }
            if payload_len > MAX_CHECKPOINT_FIELD_BYTES_V1 {
                return Err(refuse(
                    "checkpoint-field-over-cap",
                    format!(
                        "checkpoint field {expected_name:?} payload {payload_len} exceeds cap {MAX_CHECKPOINT_FIELD_BYTES_V1}"
                    ),
                    "bound each checkpoint field payload to MAX_CHECKPOINT_FIELD_BYTES_V1",
                ));
            }
            let payload =
                read_exact_slice(bytes, &mut cursor, payload_len, "checkpoint-truncated")?;
            slots[idx] = payload.to_vec();
        }
        let remaining = bytes.len().saturating_sub(cursor);
        if remaining < INTEGRITY_DIGEST_LEN {
            return Err(refuse(
                "checkpoint-truncated",
                format!("missing checkpoint integrity digest ({remaining} trailing bytes)"),
                "restore complete frame from CheckpointStateV1::canonical_bytes_v1",
            ));
        }
        if remaining > INTEGRITY_DIGEST_LEN {
            return Err(refuse(
                "checkpoint-trailing-bytes",
                format!(
                    "checkpoint frame contains {} unexpected trailing bytes",
                    remaining - INTEGRITY_DIGEST_LEN
                ),
                "strip trailing bytes; decode accepts exactly one checkpoint frame",
            ));
        }
        verify_frame_integrity(
            bytes,
            cursor,
            CHECKPOINT_FRAME_INTEGRITY_DOMAIN_V1,
            "checkpoint-integrity-mismatch",
        )?;
        Ok(Self::from_ordered_slots(slots))
    }

    /// Mint `CheckpointId = H("fs-flyer/checkpoint/v1", RunAnchor, tick, checkpoint_schema_id, canonical(CheckpointStateV1))`.
    ///
    /// # Errors
    /// Propagates [`Self::canonical_bytes_v1`] refusals.
    pub fn checkpoint_id_v1(
        &self,
        anchor: &RunAnchorV1,
        tick: u64,
        checkpoint_schema_id: &HexId64,
    ) -> Result<ContentHash, Refusal> {
        let state_bytes = self.canonical_bytes_v1()?;
        let mut preimage = Vec::with_capacity(RUN_ANCHOR_BYTES_V1 + 8 + 32 + state_bytes.len());
        preimage.extend_from_slice(&anchor.anchor_bytes());
        preimage.extend_from_slice(&tick.to_le_bytes());
        preimage.extend_from_slice(&checkpoint_schema_id.as_bytes());
        preimage.extend_from_slice(&state_bytes);
        Ok(hash_domain(CHECKPOINT_ID_DOMAIN_V1, &preimage))
    }
}

// ---------------------------------------------------------------------------
// ArtifactClosureManifestV1, RetentionClassV1, ArchiveObjectHeaderV1, Mirror pair
// ---------------------------------------------------------------------------

/// Complete §4.4 physics execution-closure ingredient manifest used to mint
/// `ArtifactId`. Pure rendering assets stay outside this closure under
/// `PresentationId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArtifactClosureManifestV1 {
    /// Content digest of the physics wasm/native executable binary.
    pub physics_binary_digest: HexId64,
    /// Content digest of physics-affecting JS glue (or empty-glue digest for native-only).
    pub physics_js_glue_digest: HexId64,
    /// Content digest of deterministic host-import implementation.
    pub host_import_impl_digest: HexId64,
    /// Content digest of the host-ABI and memory-layout contract manifest.
    pub host_abi_memory_layout_digest: HexId64,
    /// Content digest of schema adapters shipped with this executable.
    pub schema_adapters_digest: HexId64,
    /// Content digest of deterministic-math tables.
    pub det_math_tables_digest: HexId64,
    /// Content digest of the complete physics-data manifest.
    pub physics_data_manifest_digest: HexId64,
    /// Content digest of the toolchain and build lockfiles.
    pub toolchain_build_lock_digest: HexId64,
}

impl ArtifactClosureManifestV1 {
    /// Canonical self-framing serialization (deterministic, order-frozen,
    /// integrity-checked).
    #[must_use]
    pub fn canonical_bytes_v1(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(ARTIFACT_CLOSURE_CANONICAL_BYTES_V1);
        out.extend_from_slice(CLOSURE_MAGIC);
        out.extend_from_slice(&ARTIFACT_CLOSURE_MANIFEST_SCHEMA_VERSION_V1.to_le_bytes());
        let ids = [
            &self.physics_binary_digest,
            &self.physics_js_glue_digest,
            &self.host_import_impl_digest,
            &self.host_abi_memory_layout_digest,
            &self.schema_adapters_digest,
            &self.det_math_tables_digest,
            &self.physics_data_manifest_digest,
            &self.toolchain_build_lock_digest,
        ];
        for (name, id) in ARTIFACT_CLOSURE_V1_FIELD_NAMES.iter().zip(ids.iter()) {
            write_labeled_hex_field(&mut out, name, id);
        }
        let digest = hash_domain(CLOSURE_FRAME_INTEGRITY_DOMAIN_V1, &out);
        out.extend_from_slice(digest.as_bytes());
        out
    }

    /// Fail-closed decoder for canonical [`ArtifactClosureManifestV1`] bytes.
    ///
    /// # Errors
    /// `closure-input-over-cap`, `closure-byte-length-mismatch`,
    /// `closure-magic-mismatch`, `closure-version-mismatch`,
    /// `closure-field-order-mismatch`, `closure-field-unknown`,
    /// field-tagged `hexid-*`, `closure-integrity-mismatch`.
    pub fn parse_canonical_v1(bytes: &[u8]) -> Result<Self, Refusal> {
        let expect = ARTIFACT_CLOSURE_CANONICAL_BYTES_V1;
        if bytes.len() > expect {
            return Err(refuse(
                "closure-input-over-cap",
                format!("artifact closure input {} bytes exceeds cap {expect}", bytes.len()),
                "decode accepts exactly one ArtifactClosureManifestV1 frame",
            ));
        }
        if bytes.len() < expect {
            return Err(refuse(
                "closure-byte-length-mismatch",
                format!(
                    "canonical artifact closure must be {expect} bytes, got {}",
                    bytes.len()
                ),
                "re-serialize from ArtifactClosureManifestV1::canonical_bytes_v1",
            ));
        }
        if &bytes[..CLOSURE_MAGIC.len()] != CLOSURE_MAGIC {
            return Err(refuse(
                "closure-magic-mismatch",
                "artifact closure prologue does not match frozen v1 magic".to_owned(),
                "decode only bytes emitted by ArtifactClosureManifestV1::canonical_bytes_v1",
            ));
        }
        let mut cursor = CLOSURE_MAGIC.len();
        let version = read_u32_le(bytes, &mut cursor, "closure-byte-length-mismatch")?;
        if version != ARTIFACT_CLOSURE_MANIFEST_SCHEMA_VERSION_V1 {
            return Err(refuse(
                "closure-version-mismatch",
                format!(
                    "expected ArtifactClosureManifestV1 version {ARTIFACT_CLOSURE_MANIFEST_SCHEMA_VERSION_V1}, got {version}"
                ),
                "v1 has no predecessor and refuses other versions",
            ));
        }
        let mut decoded = [HexId64::from_raw([0u8; 32]); 8];
        for (slot, &expected_name) in decoded
            .iter_mut()
            .zip(ARTIFACT_CLOSURE_V1_FIELD_NAMES.iter())
        {
            *slot = read_labeled_hex_field(
                bytes,
                &mut cursor,
                expected_name,
                &ARTIFACT_CLOSURE_V1_FIELD_NAMES,
                "closure-field-order-mismatch",
                "closure-field-unknown",
                "closure-byte-length-mismatch",
            )?;
        }
        if cursor + INTEGRITY_DIGEST_LEN != bytes.len() {
            return Err(refuse(
                "closure-byte-length-mismatch",
                format!(
                    "artifact closure ended at offset {cursor}, expected {}",
                    bytes.len() - INTEGRITY_DIGEST_LEN
                ),
                "re-serialize from ArtifactClosureManifestV1::canonical_bytes_v1",
            ));
        }
        verify_frame_integrity(
            bytes,
            cursor,
            CLOSURE_FRAME_INTEGRITY_DOMAIN_V1,
            "closure-integrity-mismatch",
        )?;
        Ok(Self {
            physics_binary_digest: decoded[0],
            physics_js_glue_digest: decoded[1],
            host_import_impl_digest: decoded[2],
            host_abi_memory_layout_digest: decoded[3],
            schema_adapters_digest: decoded[4],
            det_math_tables_digest: decoded[5],
            physics_data_manifest_digest: decoded[6],
            toolchain_build_lock_digest: decoded[7],
        })
    }

    /// Mint `ArtifactId = H("fs-flyer/artifact/v1", canonical(manifest))`.
    #[must_use]
    pub fn artifact_id_v1(&self) -> ContentHash {
        hash_domain(ARTIFACT_ID_DOMAIN_V1, &self.canonical_bytes_v1())
    }
}

/// Retention class tag carried by local content-addressed archive objects
/// (plan §4.5 — metadata tagging only; vendor lifecycle/WORM policies live in E0.9b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RetentionClassV1 {
    /// Production, replay-referenced, or receipt-referenced objects: permanent;
    /// retirement requires a signed policy epoch, never an automatic TTL job.
    Permanent = 1,
    /// Unpromoted release candidate (ephemeral, 180-day class).
    ReleaseCandidate180d = 2,
    /// CI candidate (ephemeral, 90-day class).
    CiCandidate90d = 3,
    /// Corrupt upload quarantine (ephemeral, 14 days past incident closure).
    CorruptQuarantine14d = 4,
}

impl RetentionClassV1 {
    /// Wire byte tag (`1..=4`; `0` reserved).
    #[must_use]
    pub const fn tag(self) -> u8 {
        self as u8
    }

    /// Parse wire byte tag fail-closed.
    ///
    /// # Errors
    /// `retention-tag-invalid` on any byte outside `1..=4`.
    pub fn from_tag(tag: u8) -> Result<Self, Refusal> {
        match tag {
            1 => Ok(Self::Permanent),
            2 => Ok(Self::ReleaseCandidate180d),
            3 => Ok(Self::CiCandidate90d),
            4 => Ok(Self::CorruptQuarantine14d),
            _ => Err(refuse(
                "retention-tag-invalid",
                format!("unknown retention class tag {tag}; expected 1..=4"),
                "tag archive objects with RetentionClassV1::{Permanent,ReleaseCandidate180d,CiCandidate90d,CorruptQuarantine14d}",
            )),
        }
    }

    /// `true` iff this object is permanent (immune to ephemeral TTL expiry).
    #[must_use]
    pub const fn is_permanent(self) -> bool {
        matches!(self, Self::Permanent)
    }

    /// `true` iff this object is ephemeral (bounded retention horizon).
    #[must_use]
    pub const fn is_ephemeral(self) -> bool {
        !self.is_permanent()
    }

    /// Declared ephemeral retention horizon in days, or `None` for [`Self::Permanent`].
    #[must_use]
    pub const fn ephemeral_days(self) -> Option<u16> {
        match self {
            Self::Permanent => None,
            Self::ReleaseCandidate180d => Some(180),
            Self::CiCandidate90d => Some(90),
            Self::CorruptQuarantine14d => Some(14),
        }
    }
}

/// Content-addressed local archive object header binding object identity,
/// host-ABI manifest identity, exact byte length, and retention class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchiveObjectHeaderV1 {
    /// BLAKE3 digest of the archived object payload bytes.
    pub object_id: HexId64,
    /// Digest of the host-ABI + memory-layout manifest bound to this object.
    pub host_abi_manifest_digest: HexId64,
    /// Exact payload length in bytes (`1..=MAX_ARCHIVE_OBJECT_BYTES_V1`).
    pub byte_len: u64,
    /// Permanent vs ephemeral retention-class tag.
    pub retention: RetentionClassV1,
}

impl ArchiveObjectHeaderV1 {
    /// Validate bounds (`1..=MAX_ARCHIVE_OBJECT_BYTES_V1`).
    ///
    /// # Errors
    /// `archive-object-empty`, `archive-object-over-cap`.
    pub fn admit(&self) -> Result<(), Refusal> {
        if self.byte_len == 0 {
            return Err(refuse(
                "archive-object-empty",
                "archive object byte_len must be >= 1".to_owned(),
                "do not publish zero-byte archive objects",
            ));
        }
        if self.byte_len > MAX_ARCHIVE_OBJECT_BYTES_V1 {
            return Err(refuse(
                "archive-object-over-cap",
                format!(
                    "archive object byte_len {} exceeds cap {MAX_ARCHIVE_OBJECT_BYTES_V1}",
                    self.byte_len
                ),
                "bound archive objects to MAX_ARCHIVE_OBJECT_BYTES_V1",
            ));
        }
        Ok(())
    }

    /// Canonical self-framing serialization of [`ArchiveObjectHeaderV1`].
    ///
    /// # Errors
    /// Propagates [`Self::admit`] refusals.
    pub fn canonical_bytes_v1(&self) -> Result<Vec<u8>, Refusal> {
        self.admit()?;
        let mut out = Vec::with_capacity(ARCHIVE_OBJECT_CANONICAL_BYTES_V1);
        out.extend_from_slice(ARCHIVE_OBJECT_MAGIC);
        out.extend_from_slice(&ARCHIVE_OBJECT_HEADER_SCHEMA_VERSION_V1.to_le_bytes());
        out.extend_from_slice(self.object_id.as_hex_bytes());
        out.extend_from_slice(self.host_abi_manifest_digest.as_hex_bytes());
        out.extend_from_slice(&self.byte_len.to_le_bytes());
        out.push(self.retention.tag());
        let digest = hash_domain(ARCHIVE_FRAME_INTEGRITY_DOMAIN_V1, &out);
        out.extend_from_slice(digest.as_bytes());
        Ok(out)
    }

    /// Fail-closed decoder for canonical [`ArchiveObjectHeaderV1`] bytes.
    ///
    /// # Errors
    /// `archive-header-over-cap`, `archive-header-length-mismatch`,
    /// `archive-header-magic-mismatch`, `archive-header-version-mismatch`,
    /// `hexid-*`, `retention-tag-invalid`, `archive-object-empty`,
    /// `archive-object-over-cap`, `archive-header-integrity-mismatch`.
    pub fn parse_canonical_v1(bytes: &[u8]) -> Result<Self, Refusal> {
        let expect = ARCHIVE_OBJECT_CANONICAL_BYTES_V1;
        if bytes.len() > expect {
            return Err(refuse(
                "archive-header-over-cap",
                format!(
                    "archive object header {} bytes exceeds cap {expect}",
                    bytes.len()
                ),
                "decode accepts exactly one ArchiveObjectHeaderV1 frame",
            ));
        }
        if bytes.len() < expect {
            return Err(refuse(
                "archive-header-length-mismatch",
                format!(
                    "archive object header must be {expect} bytes, got {}",
                    bytes.len()
                ),
                "re-serialize from ArchiveObjectHeaderV1::canonical_bytes_v1",
            ));
        }
        if &bytes[..ARCHIVE_OBJECT_MAGIC.len()] != ARCHIVE_OBJECT_MAGIC {
            return Err(refuse(
                "archive-header-magic-mismatch",
                "archive object header prologue does not match frozen v1 magic".to_owned(),
                "decode only bytes emitted by ArchiveObjectHeaderV1::canonical_bytes_v1",
            ));
        }
        let mut cursor = ARCHIVE_OBJECT_MAGIC.len();
        let version = read_u32_le(bytes, &mut cursor, "archive-header-length-mismatch")?;
        if version != ARCHIVE_OBJECT_HEADER_SCHEMA_VERSION_V1 {
            return Err(refuse(
                "archive-header-version-mismatch",
                format!(
                    "expected ArchiveObjectHeaderV1 version {ARCHIVE_OBJECT_HEADER_SCHEMA_VERSION_V1}, got {version}"
                ),
                "v1 has no predecessor and refuses other versions",
            ));
        }
        let object_hex = core::str::from_utf8(read_exact_slice(
            bytes,
            &mut cursor,
            64,
            "archive-header-length-mismatch",
        )?)
        .map_err(|_| hexp_err("hexid-not-literal"))?;
        let object_id = HexId64::new(object_hex)?;
        let abi_hex = core::str::from_utf8(read_exact_slice(
            bytes,
            &mut cursor,
            64,
            "archive-header-length-mismatch",
        )?)
        .map_err(|_| hexp_err("hexid-not-literal"))?;
        let host_abi_manifest_digest = HexId64::new(abi_hex)?;
        let byte_len = read_u64_le(bytes, &mut cursor, "archive-header-length-mismatch")?;
        let retention = RetentionClassV1::from_tag(bytes[cursor])?;
        cursor += 1;
        let header = Self {
            object_id,
            host_abi_manifest_digest,
            byte_len,
            retention,
        };
        header.admit()?;
        verify_frame_integrity(
            bytes,
            cursor,
            ARCHIVE_FRAME_INTEGRITY_DOMAIN_V1,
            "archive-header-integrity-mismatch",
        )?;
        Ok(header)
    }

    /// Domain-separated content identity of this archive-object header.
    ///
    /// # Errors
    /// Propagates [`Self::canonical_bytes_v1`] refusals.
    pub fn header_id_v1(&self) -> Result<ContentHash, Refusal> {
        Ok(hash_domain(
            ARCHIVE_OBJECT_DOMAIN_V1,
            &self.canonical_bytes_v1()?,
        ))
    }

    /// Deterministic local content-addressed archive relative path
    /// `objects/<2-hex-shard>/<64-hex>.bin`.
    #[must_use]
    pub fn local_relative_path(&self) -> String {
        let hex = self.object_id.as_str();
        format!("objects/{}/{hex}.bin", &hex[..2])
    }

    /// Parse and validate a local content-addressed archive relative path,
    /// refusing traversal, wrong shard prefix, or malformed object hex.
    ///
    /// # Errors
    /// `archive-path-invalid`, `archive-path-shard-mismatch`, `hexid-*`.
    pub fn parse_local_relative_path(path: &str) -> Result<HexId64, Refusal> {
        if path.contains('\\') || path.contains("..") || path.starts_with('/') {
            return Err(refuse(
                "archive-path-invalid",
                format!("unsafe or non-relative archive path {path:?}"),
                "use ArchiveObjectHeaderV1::local_relative_path (`objects/<hh>/<hex64>.bin`)",
            ));
        }
        let Some(rest) = path.strip_prefix("objects/") else {
            return Err(refuse(
                "archive-path-invalid",
                format!("archive path {path:?} must begin with \"objects/\""),
                "use ArchiveObjectHeaderV1::local_relative_path",
            ));
        };
        let Some((shard, file)) = rest.split_once('/') else {
            return Err(refuse(
                "archive-path-invalid",
                format!("archive path {path:?} missing shard directory"),
                "use ArchiveObjectHeaderV1::local_relative_path",
            ));
        };
        if shard.len() != 2 || file.contains('/') {
            return Err(refuse(
                "archive-path-invalid",
                format!("archive path {path:?} must have exact shape objects/<hh>/<hex64>.bin"),
                "use ArchiveObjectHeaderV1::local_relative_path",
            ));
        }
        let Some(hex_stem) = file.strip_suffix(".bin") else {
            return Err(refuse(
                "archive-path-invalid",
                format!("archive path {path:?} must end with \".bin\""),
                "use ArchiveObjectHeaderV1::local_relative_path",
            ));
        };
        let id = HexId64::new(hex_stem)?;
        if &id.as_str()[..2] != shard {
            return Err(refuse(
                "archive-path-shard-mismatch",
                format!(
                    "archive path shard {shard:?} disagrees with object digest prefix {:?}",
                    &id.as_str()[..2]
                ),
                "store object under objects/<first-2-hex>/<hex64>.bin",
            ));
        }
        Ok(id)
    }
}

/// Receipt proving a primary copy and mirror copy of one logical object agree
/// on exact content digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MirrorPairReceiptV1 {
    /// Expected logical content digest.
    pub logical_object_id: HexId64,
    /// Observed digest from the primary content-addressed copy.
    pub primary_digest: HexId64,
    /// Observed digest from the mirror content-addressed copy.
    pub mirror_digest: HexId64,
}

/// Mirror-divergence detector: verifies that two retained copies of one logical
/// content-addressed object match each other AND the declared logical id.
///
/// # Errors
/// - `mirror-digest-divergence` when primary and mirror digests disagree
/// - `mirror-logical-digest-mismatch` when both copies match each other but
///   disagree with `logical_object_id`
pub fn verify_mirror_agreement(
    logical_object_id: &HexId64,
    primary_digest: &HexId64,
    mirror_digest: &HexId64,
) -> Result<MirrorPairReceiptV1, Refusal> {
    if primary_digest != mirror_digest {
        return Err(refuse(
            "mirror-digest-divergence",
            format!(
                "mirror divergence for logical object {}: primary {} != mirror {}",
                logical_object_id.as_str(),
                primary_digest.as_str(),
                mirror_digest.as_str()
            ),
            "quarantine the diverging copy and re-verify both against the signed manifest",
        ));
    }
    if primary_digest != logical_object_id {
        return Err(refuse(
            "mirror-logical-digest-mismatch",
            format!(
                "primary and mirror both hashed to {}, disagreeing with logical object {}",
                primary_digest.as_str(),
                logical_object_id.as_str()
            ),
            "reject both copies; neither matches the declared logical content address",
        ));
    }
    Ok(MirrorPairReceiptV1 {
        logical_object_id: *logical_object_id,
        primary_digest: *primary_digest,
        mirror_digest: *mirror_digest,
    })
}

/// Hash raw primary and mirror byte payloads (enforcing `1..=MAX_ARCHIVE_OBJECT_BYTES_V1`)
/// and run [`verify_mirror_agreement`].
///
/// # Errors
/// `archive-object-empty`, `archive-object-over-cap`,
/// `mirror-digest-divergence`, `mirror-logical-digest-mismatch`.
pub fn verify_archive_copy_bytes(
    logical_object_id: &HexId64,
    primary_bytes: &[u8],
    mirror_bytes: &[u8],
) -> Result<MirrorPairReceiptV1, Refusal> {
    for (role, payload) in [("primary", primary_bytes), ("mirror", mirror_bytes)] {
        if payload.is_empty() {
            return Err(refuse(
                "archive-object-empty",
                format!("{role} archive copy is empty"),
                "provide non-empty archived payload bytes",
            ));
        }
        if (payload.len() as u64) > MAX_ARCHIVE_OBJECT_BYTES_V1 {
            return Err(refuse(
                "archive-object-over-cap",
                format!(
                    "{role} archive copy {} bytes exceeds cap {MAX_ARCHIVE_OBJECT_BYTES_V1}",
                    payload.len()
                ),
                "bound archived payload bytes to MAX_ARCHIVE_OBJECT_BYTES_V1",
            ));
        }
    }
    let primary = HexId64::from_content_hash(hash_bytes(primary_bytes));
    let mirror = HexId64::from_content_hash(hash_bytes(mirror_bytes));
    verify_mirror_agreement(logical_object_id, &primary, &mirror)
}
