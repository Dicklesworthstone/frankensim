//! Study branching (`frankensim fork`) and content-addressed
//! selective stage recomputation backed by `fs-recompute` and `fs-ledger`
//! (bead `frankensim-rc-1109-root-3gc12.29.30`).
//!
//! Architecture:
//! - Every `solve` and `run` stage computes a canonical `fs_recompute::NodeRecord`
//!   input key over ONLY the inputs that stage physically consumes, plus the code
//!   version hash, seed, and required tolerance.
//! - Stage cache entries live durably in the ledger (`ExtensionTable::Speculation`)
//!   pointing to content-addressed `recompute-stage-payload` artifacts and every
//!   side artifact the stage produced. Every reuse verifies every retained artifact
//!   through `Ledger::get_artifact` and `fs_recompute::artifact_content_hash`; any
//!   missing or corrupted artifact fails closed and triggers recomputation.
//! - The thermal and assembly drivers reuse exact physical inputs. A change
//!   to the applied load needs a new field or trajectory and energy balance.
//! - `frankensim fork <run> [<ledger.db>] --set <name>=<value>...` creates a real
//!   ledger branch via `Ledger::fork`, shares every unchanged artifact by content
//!   hash, records parent-child override lineage for `compare`, and runs only the
//!   affected stages. Merging designs is intentionally omitted and documented in
//!   help text.

#![allow(clippy::result_large_err)]

#[cfg(test)]
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use fs_blake3::{ContentHash, hash_bytes};
use fs_ir::ast::{Node, NodeKind};
use fs_ledger::{
    EdgeRole, ExecMode, ExtensionTable, FiveExplicits, Ledger, MAIN_BRANCH, OpOutcome,
};
use fs_mesh::AuditedLabeledTetComplex;
use fs_project::spec::{
    ProjectSpec, ThermalBoundaryCondition, dims,
};
use fs_qty::QtyAny;
#[cfg(test)]
use fs_recompute::invalidate::{Edge, RecomputeReason, Verdict, apply_plan, plan};
use fs_recompute::{NodeRecord, ParamValue, SkipDecision, Store, artifact_content_hash};

use crate::assembly_run::AssemblyAnalysisMode;
use crate::cards::{CardPackKind, CardPackSet};
use crate::import::json_string;
use crate::json_read::JsonValue;
use crate::report::open_export_ledger;
use crate::solve::{SOLVE_DRIVER_VERSION, SolveOutcome, SolveRefusal, SolveRunId, SolveRunStatus};
use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, admit_card_packs, escape_text, exit,
    push_json_string, refusal,
};

pub(crate) const FORK_USAGE: &str = "fork <run-id> [<ledger.db>] --set <name>=<value>... [--materials <pack>]... [--interfaces <pack>]... [--branch <name>] [--force-reuse <stage>]... [--force-slack-reuse]";

pub(crate) const MERGE_OMITTED_NOTE: &str = "Merging forked designs is intentionally omitted; each fork remains an independent branch until a real user workflow asks for design merging.";

pub(crate) const FORK_HELP: &str = "\
Usage:
  frankensim [--json] fork <run-id> [<ledger.db>] --set <name>=<value>... [options]

Branch a completed solve or assembly run in the ledger, override one or more
inputs, and recompute the stages affected by those changes. Every unchanged
artifact (meshes, cards, receipts, solutions) is shared
by content hash.

Options:
  --set <name>=<value>       Override an input (repeatable). Thermal solve keys:
                             power[.<region>], duty[.<region>], inlet[.<branch>],
                             fan-speed[.<bank>], fan-curve-pressure[.<bank>],
                             fan-curve-flow[.<bank>], fan-efficiency, vent-area[.<region>],
                             leakage-area, ambient-lo, ambient-hi, pressure,
                             conductivity-tolerance[.<region>], material-temp-lo,
                             material-temp-hi, surface-offset, assign-offset,
                             limit[.<qoi>], margin[.<qoi>], tolerance-rel,
                             accuracy-rel, fidelity, budget-time, budget-memory,
                             seed, name.
                             Assembly keys: source.<name>, joint.<name>.<field>,
                             part.<name>.<field>, requirement.<name>.limit,
                             limit, horizon, dt, seed, wall.
  --ledger <ledger.db>       Explicit ledger path (or pass positionally).
  --materials <pack>         Replace/add a material card pack on the fork.
  --interfaces <pack>        Replace/add an interface card pack on the fork.
  --branch <name>            Explicit ledger branch name (default: auto-named).
  --force-reuse <stage>      Require a valid cached result for <stage>.
  --force-slack-reuse        Require a reusable conduction field or assembly
                             trajectory. Changed loads require a fresh solve.

Note on design merging:
  Merging forked designs is intentionally omitted; each fork remains an
  independent branch until a real user workflow asks for design merging.
";

const RECOMPUTE_ENTRY_SCHEMA: &str = "frankensim.cli.recompute-entry.v1";
#[cfg(test)]
const RECOMPUTE_FAMILY_SCHEMA: &str = "frankensim.cli.recompute-family.v1";
const RECOMPUTE_MESH_SCHEMA: &str = "frankensim.cli.recompute-mesh.v1";
const FORK_LINEAGE_SCHEMA: &str = "frankensim.cli.fork-lineage.v1";
const CONSTELLATION_LOCK_BYTES: &[u8] = include_bytes!("../../../constellation.lock");
#[cfg(test)]
const MAX_FAMILY_CANDIDATES: usize = 16;

// ---------------------------------------------------------------------------
// 1. Lossless exact-bits binary encoding helpers (zero unsafe, zero serde)
// ---------------------------------------------------------------------------

pub(crate) struct BinEnc {
    buf: Vec<u8>,
}

impl BinEnc {
    pub(crate) fn new(magic: &[u8; 8]) -> Self {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(magic);
        Self { buf }
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    pub(crate) fn put_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub(crate) fn put_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    pub(crate) fn put_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(crate) fn put_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(crate) fn put_i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(crate) fn put_usize(&mut self, v: usize) {
        self.put_u64(v as u64);
    }

    pub(crate) fn put_f64(&mut self, v: f64) {
        self.put_u64(v.to_bits());
    }

    pub(crate) fn put_bytes(&mut self, b: &[u8]) {
        self.put_u64(b.len() as u64);
        self.buf.extend_from_slice(b);
    }

    pub(crate) fn put_str(&mut self, s: &str) {
        self.put_bytes(s.as_bytes());
    }

    pub(crate) fn put_hash(&mut self, h: &ContentHash) {
        self.buf.extend_from_slice(h.as_bytes());
    }
}

pub(crate) struct BinDec<'a> {
    rest: &'a [u8],
}

impl<'a> BinDec<'a> {
    pub(crate) fn new(bytes: &'a [u8], expected_magic: &[u8; 8]) -> Result<Self, String> {
        if bytes.len() < 8 || &bytes[..8] != expected_magic {
            return Err("invalid binary cache header".to_string());
        }
        Ok(Self { rest: &bytes[8..] })
    }

    pub(crate) fn finish(self) -> Result<(), String> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err("trailing bytes in binary cache payload".to_string())
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.rest.len() < n {
            return Err("truncated binary cache payload".to_string());
        }
        let (head, tail) = self.rest.split_at(n);
        self.rest = tail;
        Ok(head)
    }

    pub(crate) fn get_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn get_bool(&mut self) -> Result<bool, String> {
        match self.get_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(format!("invalid bool tag {other}")),
        }
    }

    pub(crate) fn get_u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn get_u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub(crate) fn get_i64(&mut self) -> Result<i64, String> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub(crate) fn get_usize(&mut self, cap: usize) -> Result<usize, String> {
        let n = usize::try_from(self.get_u64()?).map_err(|_| "length overflow".to_string())?;
        if n > cap {
            return Err(format!("decoded count {n} exceeds cap {cap}"));
        }
        Ok(n)
    }

    pub(crate) fn get_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.get_u64()?))
    }

    pub(crate) fn get_bytes(&mut self, cap: usize) -> Result<Vec<u8>, String> {
        let n = self.get_usize(cap)?;
        Ok(self.take(n)?.to_vec())
    }

    pub(crate) fn get_str(&mut self, cap: usize) -> Result<String, String> {
        let b = self.get_bytes(cap)?;
        String::from_utf8(b).map_err(|_| "invalid UTF-8 in binary cache payload".to_string())
    }

    pub(crate) fn get_hash(&mut self) -> Result<ContentHash, String> {
        let b = self.take(32)?;
        ContentHash::from_slice(b).ok_or_else(|| "invalid hash bytes".to_string())
    }
}

// ---------------------------------------------------------------------------
// 2. Options, records, and CLI rendering for stage recomputation
// ---------------------------------------------------------------------------

/// Policy governing selective stage reuse for one `solve`, `run`, or `fork` invocation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecomputeOptions {
    /// Refuse with `cli-recompute-insufficient-slack` on a required cache miss.
    pub force_reuse_stages: BTreeSet<String>,
    /// Require a verified hit for the conduction field or assembly trajectory.
    pub force_slack_reuse: bool,
}

impl RecomputeOptions {
    /// A forced stage name must have a cache lookup in this pipeline.
    pub(crate) fn validate_stages(&self, assembly: bool) -> Result<(), SolveRefusal> {
        let stages: &[&str] = if assembly {
            &["lower", "plan", "run", "probe"]
        } else {
            &[
                "import-verify",
                "assign",
                "material-resolve",
                "flow-network",
                "conduction",
                "qoi",
            ]
        };
        if let Some(stage) = self
            .force_reuse_stages
            .iter()
            .find(|s| !stages.contains(&s.as_str()))
        {
            return Err(SolveRefusal::plain(
                "cli-recompute-stage",
                format!("this pipeline cannot reuse stage `{stage}`"),
                format!("use --force-reuse with one of {}", stages.join(", ")),
            ));
        }
        Ok(())
    }

    /// Whether the caller explicitly requires `stage` to be reused.
    #[must_use]
    pub fn stage_reuse_forced(&self, stage: &str) -> bool {
        self.force_reuse_stages.contains(stage)
    }
}

/// How a single stage was satisfied.
#[derive(Debug, Clone, PartialEq)]
pub enum StageRecomputeDisposition {
    /// Identical input hash, code version, and tolerance satisfied.
    ReusedExact {
        /// Run id that originally produced the cached stage.
        source_run: String,
    },
    /// Inputs moved slightly; retained `fs-recompute` slack proved the cached
    /// output still satisfies the tolerance within `margin`.
    ReusedSlack {
        /// Run id that originally produced the cached stage.
        source_run: String,
        /// Certified upper bound on output difference (`bound`).
        margin: f64,
        /// Remaining slack after burning `margin`.
        slack_left: f64,
        /// Physical unit of `margin` and `slack_left`.
        unit: String,
        /// Verified-color `fs-recompute` certificate JSON row.
        certificate_row: String,
    },
    /// Stage executed freshly.
    Ran {
        /// Why it executed (`miss`, `input-changed`, `tolerance-tightened`,
        /// `bound-exceeds-slack`, `corrupted-artifact`, `always-seal`, etc.).
        reason: String,
    },
}

/// Structured recompute log entry for one stage.
#[derive(Debug, Clone, PartialEq)]
pub struct StageRecomputeRecord {
    /// Stage name (`import-verify`, `flow-network`, `conduction`, `run`, ...).
    pub stage: String,
    /// Canonical `fs_recompute::NodeRecord` input hash (64-hex BLAKE3).
    pub input_hash: String,
    /// Reused (exact or slack) or freshly executed.
    pub disposition: StageRecomputeDisposition,
    /// Remaining slack (`required_tolerance - achieved_error - burned`), when applicable.
    pub slack: Option<f64>,
    /// Measured wall seconds saved by reusing the cached stage (0.0 when run).
    pub seconds_saved: f64,
    /// Whether the volumetric mesh inside `conduction` was reused from ledger cache.
    pub mesh_reused: bool,
    /// Measured wall seconds saved by reusing the volumetric mesh.
    pub mesh_seconds_saved: f64,
}

impl StageRecomputeRecord {
    /// Whether this stage was reused (exact or slack).
    #[must_use]
    pub fn is_reused(&self) -> bool {
        !matches!(self.disposition, StageRecomputeDisposition::Ran { .. })
    }

    /// Short mode label (`exact`, `slack`, or `run`).
    #[must_use]
    pub fn mode_label(&self) -> &'static str {
        match self.disposition {
            StageRecomputeDisposition::ReusedExact { .. } => "exact",
            StageRecomputeDisposition::ReusedSlack { .. } => "slack",
            StageRecomputeDisposition::Ran { .. } => "run",
        }
    }

    /// Reason label.
    #[must_use]
    pub fn reason_label(&self) -> &str {
        match &self.disposition {
            StageRecomputeDisposition::ReusedExact { .. } => "exact-input-hash",
            StageRecomputeDisposition::ReusedSlack { .. } => "slack-certified",
            StageRecomputeDisposition::Ran { reason } => reason.as_str(),
        }
    }
}

/// Total wall seconds saved across stages and cached volumetric meshes.
#[must_use]
pub fn total_seconds_saved(records: &[StageRecomputeRecord]) -> f64 {
    records
        .iter()
        .map(|r| r.seconds_saved + r.mesh_seconds_saved)
        .sum()
}

/// Human-readable one-line summary printed on `solve`, `run`, and `fork`.
#[must_use]
pub fn recompute_summary_line(records: &[StageRecomputeRecord]) -> String {
    let total = records.len();
    let reused: Vec<String> = records
        .iter()
        .filter_map(|r| match &r.disposition {
            StageRecomputeDisposition::ReusedExact { .. } => Some(r.stage.clone()),
            StageRecomputeDisposition::ReusedSlack { margin, unit, .. } => {
                Some(format!("{}[slack<={margin:.4e}{unit}]", r.stage))
            }
            StageRecomputeDisposition::Ran { .. } => None,
        })
        .collect();
    let mesh_reused = records.iter().any(|r| r.mesh_reused);
    let saved = total_seconds_saved(records);
    let names = if reused.is_empty() {
        "none".to_string()
    } else {
        reused.join(",")
    };
    if mesh_reused {
        format!(
            "{names} ({}/{total} stages reused; mesh=reused; saved={saved:.4}s)",
            reused.len()
        )
    } else {
        format!(
            "{names} ({}/{total} stages reused; saved={saved:.4}s)",
            reused.len()
        )
    }
}

/// Format per-stage recompute lines for text output (`stage`, `input_hash`,
/// `reused`/`run`, `slack`, `margin`, `seconds_saved`).
#[must_use]
pub fn format_recompute_log_text(records: &[StageRecomputeRecord]) -> String {
    let mut out = String::new();
    if records.is_empty() {
        return out;
    }
    let _ = writeln!(out, "reused_stages={}", recompute_summary_line(records));
    let _ = writeln!(
        out,
        "recompute_seconds_saved={:.6}",
        total_seconds_saved(records)
    );
    for (idx, r) in records.iter().enumerate() {
        let slack_s = r
            .slack
            .filter(|v| v.is_finite())
            .map_or_else(|| "none".to_string(), |v| format!("{v:.6e}"));
        let disp = match &r.disposition {
            StageRecomputeDisposition::ReusedExact { source_run } => {
                format!("reused(exact) source_run={}", &source_run[..12.min(source_run.len())])
            }
            StageRecomputeDisposition::ReusedSlack {
                source_run,
                margin,
                slack_left,
                unit,
                ..
            } => format!(
                "reused(slack) margin={margin:.6e}{unit} slack_left={slack_left:.6e}{unit} source_run={}",
                &source_run[..12.min(source_run.len())]
            ),
            StageRecomputeDisposition::Ran { reason } => format!("run reason={reason}"),
        };
        let mesh_note = if r.mesh_reused {
            format!(" mesh=reused mesh_saved_s={:.6}", r.mesh_seconds_saved)
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "recompute.{idx}=stage={} input_hash={} disposition={disp} slack={slack_s} seconds_saved={:.6}{mesh_note}",
            r.stage, r.input_hash, r.seconds_saved
        );
    }
    out
}

/// Append canonical JSON recompute fields into an open JSON object (after a prior field).
pub(crate) fn push_recompute_json_fields(out: &mut String, records: &[StageRecomputeRecord]) {
    if records.is_empty() {
        return;
    }
    out.push_str(",\"reused_stages\":[");
    let mut first = true;
    for r in records.iter().filter(|r| r.is_reused()) {
        if !first {
            out.push(',');
        }
        first = false;
        push_json_string(out, &r.stage);
    }
    let mesh_reused = records.iter().any(|r| r.mesh_reused);
    let saved = total_seconds_saved(records);
    let _ = write!(
        out,
        "],\"mesh_reused\":{mesh_reused},\"total_seconds_saved\":{saved:.6},\"recompute_summary\":"
    );
    push_json_string(out, &recompute_summary_line(records));
    out.push_str(",\"recompute_log\":[");
    for (idx, r) in records.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"stage\":");
        push_json_string(out, &r.stage);
        out.push_str(",\"input_hash\":");
        push_json_string(out, &r.input_hash);
        let _ = write!(out, ",\"reused\":{},\"mode\":", r.is_reused());
        push_json_string(out, r.mode_label());
        out.push_str(",\"reason\":");
        push_json_string(out, r.reason_label());
        if let Some(slack) = r.slack.filter(|v| v.is_finite()) {
            let _ = write!(out, ",\"slack\":{slack:.12e}");
        } else {
            out.push_str(",\"slack\":null");
        }
        match &r.disposition {
            StageRecomputeDisposition::ReusedSlack {
                source_run,
                margin,
                slack_left,
                unit,
                ..
            } => {
                let _ = write!(
                    out,
                    ",\"slack_margin\":{margin:.12e},\"slack_left\":{slack_left:.12e},\"slack_unit\":"
                );
                push_json_string(out, unit);
                out.push_str(",\"source_run\":");
                push_json_string(out, source_run);
            }
            StageRecomputeDisposition::ReusedExact { source_run } => {
                out.push_str(",\"slack_margin\":null,\"slack_left\":null,\"slack_unit\":null,\"source_run\":");
                push_json_string(out, source_run);
            }
            StageRecomputeDisposition::Ran { .. } => {
                out.push_str(",\"slack_margin\":null,\"slack_left\":null,\"slack_unit\":null,\"source_run\":null");
            }
        }
        let _ = write!(
            out,
            ",\"seconds_saved\":{:.6},\"mesh_reused\":{},\"mesh_seconds_saved\":{:.6}}}",
            r.seconds_saved, r.mesh_reused, r.mesh_seconds_saved
        );
    }
    out.push(']');
}

// ---------------------------------------------------------------------------
// 3. Real fs-recompute Store + Invalidation cache over fs-ledger
// ---------------------------------------------------------------------------

/// One retained side artifact referenced by a cached stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StageSideArtifactRef {
    pub(crate) kind: String,
    pub(crate) hash: ContentHash,
    pub(crate) content_hash: ContentHash,
}

/// Durable exact-stage cache index row stored in `ExtensionTable::Speculation`.
#[derive(Debug, Clone)]
pub(crate) struct StoredStageEntry {
    pub(crate) pipeline: String,
    pub(crate) stage: String,
    pub(crate) input_key_hash: ContentHash,
    pub(crate) code_version_hash: ContentHash,
    pub(crate) achieved_error: f64,
    pub(crate) required_tolerance: f64,
    pub(crate) wall_s: f64,
    pub(crate) recorded_by_run: String,
    pub(crate) payload_artifact: ContentHash,
    pub(crate) payload_content_hash: ContentHash,
    pub(crate) side_artifacts: Vec<StageSideArtifactRef>,
}

/// Regression reference for scalar slack accounting. Neither physical
/// driver has a certificate for all fields and ledger entries from a scalar.
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct SlackCandidateEntry {
    pub(crate) exact_key: String,
    pub(crate) recorded_by_run: String,
    pub(crate) scalar_inputs: Vec<(String, f64)>,
    pub(crate) sensitivities: Vec<(String, f64)>,
    pub(crate) achieved_error: f64,
    pub(crate) required_tolerance: f64,
    pub(crate) burned_slack: f64,
    pub(crate) unit: String,
}

/// Result of an exact-stage lookup.
#[derive(Debug)]
pub(crate) enum ExactStageLookup {
    Hit {
        entry: StoredStageEntry,
        payload_bytes: Vec<u8>,
        slack: f64,
    },
    ToleranceTightened {
        deficit: f64,
    },
    Corrupted {
        #[allow(dead_code)]
        detail: String,
    },
    Miss,
}

/// Result of a slack-family lookup.
#[cfg(test)]
#[derive(Debug)]
pub(crate) enum SlackStageLookup {
    Skip {
        entry: StoredStageEntry,
        payload_bytes: Vec<u8>,
        bound: f64,
        slack_left: f64,
        unit: String,
        certificate_row: String,
    },
    InsufficientSlack {
        bound: f64,
        available_slack: f64,
        unit: String,
        reason: String,
    },
    Corrupted {
        #[allow(dead_code)]
        detail: String,
    },
    Miss,
}

/// Include the same build identity as `--version`, even when this executable
/// has the same size and timestamp as one built with different features.
/// File metadata also catches many local rebuilds from a dirty checkout.
/// Read it once so replacing the file during a run cannot split the cache.
fn program_build() -> &'static [u8] {
    static BUILD: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    BUILD.get_or_init(|| {
        let file = std::env::current_exe().and_then(std::fs::metadata).ok();
        build_key(&crate::version_info::current_build_inputs(), file.as_ref())
    })
}

fn build_key(
    inputs: &crate::version_info::BuildInputs,
    file: Option<&std::fs::Metadata>,
) -> Vec<u8> {
    let build = crate::version_info::build_identity(inputs);
    let time = file
        .and_then(|f| f.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
    format!(
        "{} {:?} {time:?}",
        build.build_hash,
        file.map(std::fs::Metadata::len)
    )
    .into_bytes()
}

/// Code version hash for a pipeline stage (binds the build, driver version, constellation lock and stage).
#[must_use]
pub(crate) fn stage_code_version_hash(
    pipeline: &str,
    driver_version: u32,
    stage: &str,
) -> ContentHash {
    code_version_hash_of(program_build(), pipeline, driver_version, stage)
}

fn code_version_hash_of(
    build: &[u8],
    pipeline: &str,
    driver_version: u32,
    stage: &str,
) -> ContentHash {
    let mut buf = b"frankensim-recompute-code-v2\0".to_vec();
    buf.extend_from_slice(hash_bytes(build).as_bytes());
    buf.extend_from_slice(pipeline.as_bytes());
    buf.push(0);
    buf.extend_from_slice(&driver_version.to_le_bytes());
    buf.extend_from_slice(stage.as_bytes());
    buf.push(0);
    buf.extend_from_slice(CONSTELLATION_LOCK_BYTES);
    hash_bytes(&buf)
}

/// Compute a canonical `fs_recompute::NodeRecord` input key hash for one stage.
#[must_use]
pub(crate) fn stage_input_node_record(
    pipeline: &str,
    stage: &str,
    input_hashes: Vec<ContentHash>,
    params: Vec<(String, ParamValue)>,
    code_version_hash: ContentHash,
    rng_seed: u64,
    achieved_error: f64,
    required_tolerance: f64,
) -> NodeRecord {
    NodeRecord {
        op_id: format!("{pipeline}:{stage}"),
        input_hashes,
        params,
        code_version_hash,
        rng_seed,
        achieved_error,
        required_tolerance,
    }
}

/// Compute tolerance-independent input hash (via `NodeRecord::content_hash`).
#[must_use]
pub(crate) fn stage_input_key_hash(
    pipeline: &str,
    stage: &str,
    input_hashes: Vec<ContentHash>,
    params: Vec<(String, ParamValue)>,
    code_version_hash: ContentHash,
    rng_seed: u64,
) -> ContentHash {
    stage_input_node_record(
        pipeline,
        stage,
        input_hashes,
        params,
        code_version_hash,
        rng_seed,
        0.0,
        0.0,
    )
    .content_hash()
}

fn exact_cache_key(pipeline: &str, stage: &str, input_key: &ContentHash) -> String {
    format!("recompute:exact:{pipeline}:{stage}:{}", input_key.to_hex())
}

#[cfg(test)]
fn family_cache_key(pipeline: &str, stage: &str, family_key: &ContentHash) -> String {
    format!(
        "recompute:family:{pipeline}:{stage}:{}",
        family_key.to_hex()
    )
}

fn mesh_cache_key(mesh_key: &ContentHash) -> String {
    let code = stage_code_version_hash("mesh", 0, "volumetricize");
    format!("recompute:mesh:{}:{}", code.to_hex(), mesh_key.to_hex())
}

fn encode_stored_entry_json(entry: &StoredStageEntry) -> String {
    let mut out = String::from("{\"schema\":");
    push_json_string(&mut out, RECOMPUTE_ENTRY_SCHEMA);
    out.push_str(",\"pipeline\":");
    push_json_string(&mut out, &entry.pipeline);
    out.push_str(",\"stage\":");
    push_json_string(&mut out, &entry.stage);
    out.push_str(",\"input_key_hash\":");
    push_json_string(&mut out, &entry.input_key_hash.to_hex());
    out.push_str(",\"code_version_hash\":");
    push_json_string(&mut out, &entry.code_version_hash.to_hex());
    let _ = write!(
        out,
        ",\"achieved_error_bits\":\"{:016x}\",\"required_tolerance_bits\":\"{:016x}\",\"wall_s_bits\":\"{:016x}\",\"recorded_by_run\":",
        entry.achieved_error.to_bits(),
        entry.required_tolerance.to_bits(),
        entry.wall_s.to_bits(),
    );
    push_json_string(&mut out, &entry.recorded_by_run);
    out.push_str(",\"payload_artifact\":");
    push_json_string(&mut out, &entry.payload_artifact.to_hex());
    out.push_str(",\"payload_content_hash\":");
    push_json_string(&mut out, &entry.payload_content_hash.to_hex());
    out.push_str(",\"side_artifacts\":[");
    for (idx, side) in entry.side_artifacts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"kind\":");
        push_json_string(&mut out, &side.kind);
        out.push_str(",\"hash\":");
        push_json_string(&mut out, &side.hash.to_hex());
        out.push_str(",\"content_hash\":");
        push_json_string(&mut out, &side.content_hash.to_hex());
        out.push('}');
    }
    out.push_str("]}");
    out
}

fn parse_u64_hex_field(obj: &JsonValue, key: &str) -> Result<u64, String> {
    let raw = obj
        .str_field(key)
        .ok_or_else(|| format!("missing `{key}`"))?;
    u64::from_str_radix(raw, 16).map_err(|_| format!("invalid hex u64 in `{key}`"))
}

fn parse_hash_field(obj: &JsonValue, key: &str) -> Result<ContentHash, String> {
    let raw = obj
        .str_field(key)
        .ok_or_else(|| format!("missing `{key}`"))?;
    ContentHash::from_hex(raw).ok_or_else(|| format!("invalid hash in `{key}`"))
}

fn decode_stored_entry_json(text: &str) -> Result<StoredStageEntry, String> {
    let root = JsonValue::parse(text).map_err(|e| format!("corrupt cache entry JSON: {e}"))?;
    if root.str_field("schema") != Some(RECOMPUTE_ENTRY_SCHEMA) {
        return Err("unexpected recompute entry schema".to_string());
    }
    let sides_arr = root
        .get("side_artifacts")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing side_artifacts".to_string())?;
    let mut side_artifacts = Vec::with_capacity(sides_arr.len());
    for item in sides_arr {
        side_artifacts.push(StageSideArtifactRef {
            kind: item
                .str_field("kind")
                .ok_or_else(|| "side artifact missing kind".to_string())?
                .to_string(),
            hash: parse_hash_field(item, "hash")?,
            content_hash: parse_hash_field(item, "content_hash")?,
        });
    }
    Ok(StoredStageEntry {
        pipeline: root
            .str_field("pipeline")
            .ok_or_else(|| "missing pipeline".to_string())?
            .to_string(),
        stage: root
            .str_field("stage")
            .ok_or_else(|| "missing stage".to_string())?
            .to_string(),
        input_key_hash: parse_hash_field(&root, "input_key_hash")?,
        code_version_hash: parse_hash_field(&root, "code_version_hash")?,
        achieved_error: f64::from_bits(parse_u64_hex_field(&root, "achieved_error_bits")?),
        required_tolerance: f64::from_bits(parse_u64_hex_field(&root, "required_tolerance_bits")?),
        wall_s: f64::from_bits(parse_u64_hex_field(&root, "wall_s_bits")?),
        recorded_by_run: root
            .str_field("recorded_by_run")
            .ok_or_else(|| "missing recorded_by_run".to_string())?
            .to_string(),
        payload_artifact: parse_hash_field(&root, "payload_artifact")?,
        payload_content_hash: parse_hash_field(&root, "payload_content_hash")?,
        side_artifacts,
    })
}

/// Verify integrity of the cached payload artifact AND every side artifact
/// through `Ledger::get_artifact` and `fs_recompute::artifact_content_hash`.
fn verify_entry_integrity(ledger: &Ledger, entry: &StoredStageEntry) -> Result<Vec<u8>, String> {
    let payload_bytes = match ledger.get_artifact(&entry.payload_artifact) {
        Ok(Some(bytes)) => bytes,
        Ok(None) => {
            return Err(format!(
                "cached payload artifact {} is missing",
                entry.payload_artifact.to_hex()
            ));
        }
        Err(err) => {
            return Err(format!(
                "cached payload artifact {} failed integrity check: {err}",
                entry.payload_artifact.to_hex()
            ));
        }
    };
    if artifact_content_hash(&payload_bytes) != entry.payload_content_hash {
        return Err(format!(
            "cached payload artifact {} content hash mismatch",
            entry.payload_artifact.to_hex()
        ));
    }
    let run = entry.recorded_by_run.as_bytes();
    if !payload_bytes.starts_with(&(run.len() as u64).to_le_bytes())
        || !payload_bytes[8..].starts_with(run)
    {
        return Err("cached payload belongs to a different source run".into());
    }
    for side in &entry.side_artifacts {
        let bytes = match ledger.get_artifact(&side.hash) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => {
                return Err(format!(
                    "retained `{}` artifact {} is missing",
                    side.kind,
                    side.hash.to_hex()
                ));
            }
            Err(err) => {
                return Err(format!(
                    "retained `{}` artifact {} failed integrity check: {err}",
                    side.kind,
                    side.hash.to_hex()
                ));
            }
        };
        if artifact_content_hash(&bytes) != side.content_hash {
            return Err(format!(
                "retained `{}` artifact {} content hash mismatch",
                side.kind,
                side.hash.to_hex()
            ));
        }
    }
    Ok(payload_bytes)
}

/// Look up an exact-input cached stage and validate its tolerance via `fs_recompute::Store::can_skip`
/// and every referenced artifact's byte integrity.
pub(crate) fn lookup_exact_stage(
    ledger: &Ledger,
    pipeline: &str,
    stage: &str,
    input_key: &ContentHash,
    code_version_hash: &ContentHash,
    requested_tolerance: f64,
) -> ExactStageLookup {
    let key = exact_cache_key(pipeline, stage, input_key);
    let Ok(Some(raw)) = ledger.get_extension(ExtensionTable::Speculation, &key) else {
        return ExactStageLookup::Miss;
    };
    let entry = match decode_stored_entry_json(&raw) {
        Ok(entry) => entry,
        Err(detail) => return ExactStageLookup::Corrupted { detail },
    };
    if entry.code_version_hash != *code_version_hash {
        return ExactStageLookup::Miss;
    }
    if entry.pipeline != pipeline || entry.stage != stage || entry.input_key_hash != *input_key {
        return ExactStageLookup::Corrupted {
            detail: "stage cache row does not match its lookup key".into(),
        };
    }
    // Verify artifact integrity BEFORE admitting any skip.
    let payload_bytes = match verify_entry_integrity(ledger, &entry) {
        Ok(bytes) => bytes,
        Err(detail) => return ExactStageLookup::Corrupted { detail },
    };
    // Consult `fs_recompute::Store::can_skip` so tolerance tightening is policed
    // by the authoritative soundness certificate engine.
    let mut store = Store::new();
    let rec = NodeRecord {
        op_id: format!("{pipeline}:{stage}"),
        input_hashes: vec![*input_key],
        params: Vec::new(),
        code_version_hash: *code_version_hash,
        rng_seed: 0,
        achieved_error: entry.achieved_error,
        required_tolerance: entry.required_tolerance,
    };
    if store.put(rec.clone(), &payload_bytes).is_err() {
        return ExactStageLookup::Corrupted {
            detail: "cached stage record failed fs-recompute store admission".to_string(),
        };
    }
    match store.can_skip(&rec, requested_tolerance) {
        SkipDecision::Hit { slack, .. } => ExactStageLookup::Hit {
            entry,
            payload_bytes,
            slack,
        },
        SkipDecision::ToleranceTightened { deficit } => {
            ExactStageLookup::ToleranceTightened { deficit }
        }
        SkipDecision::InvalidTolerance { .. } | SkipDecision::Miss => ExactStageLookup::Miss,
    }
}

/// Record a freshly computed stage into the durable `fs-recompute` ledger cache.
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_stage_entry(
    ledger: &Ledger,
    pipeline: &str,
    stage: &str,
    input_key: ContentHash,
    code_version_hash: ContentHash,
    achieved_error: f64,
    required_tolerance: f64,
    wall_s: f64,
    run_hex: &str,
    payload_bytes: &[u8],
    side_artifacts: &[(String, ContentHash, &[u8])],
) -> Result<String, String> {
    if !achieved_error.is_finite()
        || achieved_error < 0.0
        || !required_tolerance.is_finite()
        || required_tolerance < 0.0
    {
        return Err(format!("invalid error budget for {pipeline} stage {stage}"));
    }
    // Prefix payload with recorded_by_run so recomputing after corrupting an
    // earlier run's payload artifact produces a fresh, non-colliding artifact hash.
    let mut envelope = Vec::with_capacity(64 + payload_bytes.len());
    let run_bytes = run_hex.as_bytes();
    envelope.extend_from_slice(&(run_bytes.len() as u64).to_le_bytes());
    envelope.extend_from_slice(run_bytes);
    envelope.extend_from_slice(payload_bytes);

    let payload_put = ledger
        .put_artifact("recompute-stage-payload", &envelope, None)
        .map_err(|e| format!("storing recompute payload failed: {e}"))?;
    let payload_content_hash = artifact_content_hash(&envelope);

    let mut side_refs = Vec::with_capacity(side_artifacts.len());
    for (kind, hash, bytes) in side_artifacts {
        side_refs.push(StageSideArtifactRef {
            kind: kind.clone(),
            hash: *hash,
            content_hash: artifact_content_hash(bytes),
        });
    }

    let entry = StoredStageEntry {
        pipeline: pipeline.to_string(),
        stage: stage.to_string(),
        input_key_hash: input_key,
        code_version_hash,
        achieved_error,
        required_tolerance,
        wall_s: if wall_s.is_finite() && wall_s >= 0.0 {
            wall_s
        } else {
            0.0
        },
        recorded_by_run: run_hex.to_string(),
        payload_artifact: payload_put.hash,
        payload_content_hash,
        side_artifacts: side_refs,
    };
    let key = exact_cache_key(pipeline, stage, &input_key);
    let json = encode_stored_entry_json(&entry);
    ledger
        .put_extension(ExtensionTable::Speculation, &key, &json)
        .map_err(|e| format!("storing recompute index failed: {e}"))?;
    Ok(key)
}

/// Strip the `recorded_by_run` envelope header from a cached payload artifact.
pub(crate) fn unwrap_stage_payload(envelope: &[u8]) -> Result<&[u8], String> {
    if envelope.len() < 8 {
        return Err("truncated recompute payload envelope".to_string());
    }
    let len = u64::from_le_bytes([
        envelope[0],
        envelope[1],
        envelope[2],
        envelope[3],
        envelope[4],
        envelope[5],
        envelope[6],
        envelope[7],
    ]);
    let len = usize::try_from(len).map_err(|_| "payload envelope length overflow".to_string())?;
    let start = 8usize
        .checked_add(len)
        .ok_or_else(|| "payload envelope offset overflow".to_string())?;
    if start > envelope.len() {
        return Err("corrupt recompute payload envelope length".to_string());
    }
    Ok(&envelope[start..])
}

#[cfg(test)]
fn encode_family_candidates_json(candidates: &[SlackCandidateEntry]) -> String {
    let mut out = String::from("{\"schema\":");
    push_json_string(&mut out, RECOMPUTE_FAMILY_SCHEMA);
    out.push_str(",\"candidates\":[");
    for (i, c) in candidates.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"exact_key\":");
        push_json_string(&mut out, &c.exact_key);
        out.push_str(",\"recorded_by_run\":");
        push_json_string(&mut out, &c.recorded_by_run);
        out.push_str(",\"scalars\":[");
        for (j, (k, v)) in c.scalar_inputs.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str("{\"k\":");
            push_json_string(&mut out, k);
            let _ = write!(out, ",\"bits\":\"{:016x}\"}}", v.to_bits());
        }
        out.push_str("],\"sensitivities\":[");
        for (j, (k, v)) in c.sensitivities.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str("{\"k\":");
            push_json_string(&mut out, k);
            let _ = write!(out, ",\"bits\":\"{:016x}\"}}", v.to_bits());
        }
        let _ = write!(
            out,
            "],\"achieved_error_bits\":\"{:016x}\",\"required_tolerance_bits\":\"{:016x}\",\"burned_slack_bits\":\"{:016x}\",\"unit\":",
            c.achieved_error.to_bits(),
            c.required_tolerance.to_bits(),
            c.burned_slack.to_bits(),
        );
        push_json_string(&mut out, &c.unit);
        out.push('}');
    }
    out.push_str("]}");
    out
}

#[cfg(test)]
fn decode_family_candidates_json(text: &str) -> Result<Vec<SlackCandidateEntry>, String> {
    let root = JsonValue::parse(text).map_err(|e| format!("corrupt family JSON: {e}"))?;
    if root.str_field("schema") != Some(RECOMPUTE_FAMILY_SCHEMA) {
        return Err("unexpected family schema".to_string());
    }
    let arr = root
        .get("candidates")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing candidates array".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let mut scalars = Vec::new();
        for s in item
            .get("scalars")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "missing scalars".to_string())?
        {
            scalars.push((
                s.str_field("k")
                    .ok_or_else(|| "missing scalar k".to_string())?
                    .to_string(),
                f64::from_bits(parse_u64_hex_field(s, "bits")?),
            ));
        }
        let mut sensitivities = Vec::new();
        for s in item
            .get("sensitivities")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "missing sensitivities".to_string())?
        {
            sensitivities.push((
                s.str_field("k")
                    .ok_or_else(|| "missing sensitivity k".to_string())?
                    .to_string(),
                f64::from_bits(parse_u64_hex_field(s, "bits")?),
            ));
        }
        out.push(SlackCandidateEntry {
            exact_key: item
                .str_field("exact_key")
                .ok_or_else(|| "missing exact_key".to_string())?
                .to_string(),
            recorded_by_run: item
                .str_field("recorded_by_run")
                .ok_or_else(|| "missing recorded_by_run".to_string())?
                .to_string(),
            scalar_inputs: scalars,
            sensitivities,
            achieved_error: f64::from_bits(parse_u64_hex_field(item, "achieved_error_bits")?),
            required_tolerance: f64::from_bits(parse_u64_hex_field(
                item,
                "required_tolerance_bits",
            )?),
            burned_slack: f64::from_bits(parse_u64_hex_field(item, "burned_slack_bits")?),
            unit: item
                .str_field("unit")
                .ok_or_else(|| "missing unit".to_string())?
                .to_string(),
        });
    }
    Ok(out)
}

/// Append a slack-eligible stage candidate into the family cache index.
#[cfg(test)]
pub(crate) fn store_slack_candidate(
    ledger: &Ledger,
    pipeline: &str,
    stage: &str,
    family_key: &ContentHash,
    candidate: SlackCandidateEntry,
) -> Result<(), String> {
    let key = family_cache_key(pipeline, stage, family_key);
    let mut existing = ledger
        .get_extension(ExtensionTable::Speculation, &key)
        .ok()
        .flatten()
        .and_then(|raw| decode_family_candidates_json(&raw).ok())
        .unwrap_or_default();
    existing.retain(|c| c.exact_key != candidate.exact_key);
    existing.insert(0, candidate);
    existing.truncate(MAX_FAMILY_CANDIDATES);
    let json = encode_family_candidates_json(&existing);
    ledger
        .put_extension(ExtensionTable::Speculation, &key, &json)
        .map_err(|e| format!("storing slack family index failed: {e}"))
}

/// Evaluate whether any cached candidate in `family_key` can be certified as a
/// sound skip under `fs_recompute::Store` + `fs_recompute::invalidate::plan` +
/// `apply_plan`, verifying artifact integrity and burning absorbed slack.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn lookup_slack_stage(
    ledger: &Ledger,
    pipeline: &str,
    stage: &str,
    family_key: &ContentHash,
    code_version_hash: &ContentHash,
    current_scalars: &[(String, f64)],
    current_required_tolerance: f64,
    current_solver_tol_rel: Option<f64>,
) -> SlackStageLookup {
    let fkey = family_cache_key(pipeline, stage, family_key);
    let Ok(Some(raw)) = ledger.get_extension(ExtensionTable::Speculation, &fkey) else {
        return SlackStageLookup::Miss;
    };
    let mut candidates = match decode_family_candidates_json(&raw) {
        Ok(c) => c,
        Err(detail) => return SlackStageLookup::Corrupted { detail },
    };
    let mut best_insufficient: Option<(f64, f64, String, String)> = None;
    let mut saw_corrupt: Option<String> = None;

    for idx in 0..candidates.len() {
        let cand = &candidates[idx];
        let Ok(Some(entry_raw)) = ledger.get_extension(ExtensionTable::Speculation, &cand.exact_key)
        else {
            continue;
        };
        let entry = match decode_stored_entry_json(&entry_raw) {
            Ok(e) => e,
            Err(detail) => {
                saw_corrupt = Some(detail);
                continue;
            }
        };
        if entry.code_version_hash != *code_version_hash {
            continue;
        }
        // If solver tolerance tightened past what the cached run solved to, refuse slack skip.
        if let Some(req_rel) = current_solver_tol_rel
            && req_rel < entry.required_tolerance
        {
            let deficit = entry.required_tolerance - req_rel;
            best_insufficient = Some((
                deficit,
                0.0,
                "rel".to_string(),
                format!("tolerance-tightened (deficit={deficit:.3e})"),
            ));
            continue;
        }
        // Match scalar coordinates and build a real fs_recompute Store + sensitivity DAG.
        let old_map: BTreeMap<&str, f64> = cand
            .scalar_inputs
            .iter()
            .map(|(k, v)| (k.as_str(), *v))
            .collect();
        let sens_map: BTreeMap<&str, f64> = cand
            .sensitivities
            .iter()
            .map(|(k, v)| (k.as_str(), *v))
            .collect();
        if old_map.len() != current_scalars.len()
            || !current_scalars
                .iter()
                .all(|(k, _)| old_map.contains_key(k.as_str()))
        {
            continue;
        }
        let mut store = Store::new();
        let mut input_hashes = Vec::new();
        let mut perturbations = Vec::new();
        let mut input_sens = Vec::new();
        for (name, new_val) in current_scalars {
            let old_val = old_map[name.as_str()];
            let delta = (*new_val - old_val).abs();
            let in_rec = NodeRecord {
                op_id: format!("input:{pipeline}:{stage}:{name}"),
                input_hashes: Vec::new(),
                params: vec![(name.clone(), ParamValue::f(old_val))],
                code_version_hash: *code_version_hash,
                rng_seed: 0,
                achieved_error: 0.0,
                required_tolerance: 0.0,
            };
            let in_hash = in_rec.content_hash();
            if store.put(in_rec, name.as_bytes()).is_err() {
                continue;
            }
            input_hashes.push(in_hash);
            if delta > 0.0 {
                let l_bound = sens_map.get(name.as_str()).copied().unwrap_or(f64::INFINITY);
                perturbations.push((in_hash, delta));
                input_sens.push((in_hash, l_bound));
            }
        }
        if perturbations.is_empty() {
            continue;
        }
        // Effective tolerance is the tighter of current and candidate tolerance minus prior burns.
        let eff_tol = current_required_tolerance.min(cand.required_tolerance);
        let eff_achieved = cand.achieved_error + cand.burned_slack;
        let stage_rec = NodeRecord {
            op_id: format!("{pipeline}:{stage}"),
            input_hashes,
            params: Vec::new(),
            code_version_hash: *code_version_hash,
            rng_seed: 0,
            achieved_error: eff_achieved,
            required_tolerance: eff_tol,
        };
        let stage_hash = stage_rec.content_hash();
        // Put with canonical payload marker (actual payload integrity verified below).
        if store
            .put(stage_rec, entry.payload_artifact.as_bytes())
            .is_err()
        {
            continue;
        }
        let edges: Vec<Edge> = input_sens
            .iter()
            .map(|&(from, sensitivity)| Edge {
                from,
                to: stage_hash,
                sensitivity,
            })
            .collect();
        let inv_plan = match plan(&store, &edges, &perturbations) {
            Ok(p) => p,
            Err(_) => continue,
        };
        let stage_verdict = inv_plan
            .verdicts()
            .iter()
            .find(|(h, _)| *h == stage_hash)
            .map(|(_, v)| v.clone());
        match stage_verdict {
            Some(Verdict::Skip { bound, slack_left }) => {
                // Verify artifact integrity before honoring any slack skip.
                let payload_bytes = match verify_entry_integrity(ledger, &entry) {
                    Ok(bytes) => bytes,
                    Err(detail) => {
                        saw_corrupt = Some(detail);
                        continue;
                    }
                };
                if apply_plan(&mut store, &inv_plan).is_err() {
                    continue;
                }
                let cert_row = inv_plan
                    .rows()
                    .iter()
                    .find(|row| row.contains("\"verdict\":\"skip\""))
                    .cloned()
                    .unwrap_or_default();
                let unit = cand.unit.clone();
                // Persist burned slack so repeated perturbations cannot launder tolerance.
                candidates[idx].burned_slack += bound;
                let updated_json = encode_family_candidates_json(&candidates);
                let _ = ledger.put_extension(ExtensionTable::Speculation, &fkey, &updated_json);
                return SlackStageLookup::Skip {
                    entry,
                    payload_bytes,
                    bound,
                    slack_left,
                    unit,
                    certificate_row: cert_row,
                };
            }
            Some(Verdict::Recompute { bound, reason }) => {
                let avail = (eff_tol - eff_achieved).max(0.0);
                let reason_str = match reason {
                    RecomputeReason::BoundExceedsSlack => "bound-exceeds-slack",
                    RecomputeReason::TieOnBoundary => "tie-on-boundary",
                    RecomputeReason::NonFiniteSensitivity => "nonfinite-sensitivity",
                    RecomputeReason::NegativeSensitivity => "negative-sensitivity",
                    RecomputeReason::NegativeSlack => "negative-slack",
                    RecomputeReason::SourcePerturbed => "source-perturbed",
                    RecomputeReason::PulledByDescendant => "pulled-by-descendant",
                };
                let replace = best_insufficient
                    .as_ref()
                    .is_none_or(|(b, _, _, _)| bound < *b);
                if replace {
                    best_insufficient = Some((
                        bound,
                        avail,
                        cand.unit.clone(),
                        reason_str.to_string(),
                    ));
                }
            }
            None => {}
        }
    }
    if let Some(detail) = saw_corrupt
        && best_insufficient.is_none()
    {
        return SlackStageLookup::Corrupted { detail };
    }
    if let Some((bound, available_slack, unit, reason)) = best_insufficient {
        return SlackStageLookup::InsufficientSlack {
            bound,
            available_slack,
            unit,
            reason,
        };
    }
    SlackStageLookup::Miss
}

/// Build the structured refusal returned when a caller explicitly forced reuse
/// of a stage that lacks sufficient slack.
#[must_use]
pub(crate) fn insufficient_slack_refusal(
    stage: &'static str,
    run_hex: Option<String>,
    bound: f64,
    available_slack: f64,
    unit: &str,
    reason: &str,
) -> SolveRefusal {
    let detail = if bound.is_finite() && available_slack.is_finite() {
        let deficit = (bound - available_slack).max(0.0);
        format!(
            "perturbation bound {bound:.4e} {unit} exceeds available slack \
             {available_slack:.4e} {unit} (deficit {deficit:.4e} {unit})"
        )
    } else {
        "no valid exact result or certified perturbation bound for these inputs".to_string()
    };
    SolveRefusal {
        code: "cli-recompute-insufficient-slack",
        stage: Some(stage),
        what: format!("forced reuse of stage `{stage}` refused ({reason}): {detail}"),
        fix: format!(
            "omit `--force-reuse {stage}` / `--force-slack-reuse` so `{stage}` recomputes"
        ),
        dependency: None,
        run: run_hex,
        recorded_op: None,
    }
}

// ---------------------------------------------------------------------------
// 4. Persistent ledger-backed volumetric mesh cache
// ---------------------------------------------------------------------------

/// Result of looking up a volumetricized tetrahedral mesh in the ledger cache.
pub(crate) enum MeshCacheLookup {
    Hit {
        audited: AuditedLabeledTetComplex,
        wall_s: f64,
    },
    Corrupted(#[allow(dead_code)] String),
    Miss,
}

/// Look up an audited tetrahedral complex by its canonical mesh input key,
/// verifying byte integrity via `Ledger::get_artifact` and `artifact_content_hash`.
pub(crate) fn lookup_cached_mesh(ledger: &Ledger, mesh_key: &ContentHash) -> MeshCacheLookup {
    let key = mesh_cache_key(mesh_key);
    let Ok(Some(raw)) = ledger.get_extension(ExtensionTable::Speculation, &key) else {
        return MeshCacheLookup::Miss;
    };
    let Ok(root) = JsonValue::parse(&raw) else {
        return MeshCacheLookup::Corrupted("corrupt mesh cache index JSON".to_string());
    };
    if root.str_field("schema") != Some(RECOMPUTE_MESH_SCHEMA) {
        return MeshCacheLookup::Miss;
    }
    let Ok(artifact) = parse_hash_field(&root, "artifact") else {
        return MeshCacheLookup::Corrupted("missing mesh artifact hash".to_string());
    };
    let Ok(expected_content_hash) = parse_hash_field(&root, "content_hash") else {
        return MeshCacheLookup::Corrupted("missing mesh content hash".to_string());
    };
    let wall_s = parse_u64_hex_field(&root, "wall_s_bits")
        .map(f64::from_bits)
        .unwrap_or(0.0);
    let bytes = match ledger.get_artifact(&artifact) {
        Ok(Some(b)) => b,
        Ok(None) => {
            return MeshCacheLookup::Corrupted(format!(
                "cached mesh artifact {} is missing",
                artifact.to_hex()
            ));
        }
        Err(e) => {
            return MeshCacheLookup::Corrupted(format!(
                "cached mesh artifact {} failed integrity check: {e}",
                artifact.to_hex()
            ));
        }
    };
    if artifact_content_hash(&bytes) != expected_content_hash {
        return MeshCacheLookup::Corrupted(format!(
            "cached mesh artifact {} content hash mismatch",
            artifact.to_hex()
        ));
    }
    let inner = match unwrap_stage_payload(&bytes) {
        Ok(b) => b,
        Err(e) => return MeshCacheLookup::Corrupted(e),
    };
    match AuditedLabeledTetComplex::decode_bytes(inner) {
        Ok(audited) => MeshCacheLookup::Hit { audited, wall_s },
        Err(e) => MeshCacheLookup::Corrupted(e),
    }
}

/// Persist an audited tetrahedral complex into the ledger mesh cache.
pub(crate) fn store_cached_mesh(
    ledger: &Ledger,
    mesh_key: &ContentHash,
    run_hex: &str,
    audited: &AuditedLabeledTetComplex,
    wall_s: f64,
) -> Result<ContentHash, String> {
    let encoded = audited.encode_bytes();
    let mut envelope = Vec::with_capacity(8 + run_hex.len() + encoded.len());
    envelope.extend_from_slice(&(run_hex.len() as u64).to_le_bytes());
    envelope.extend_from_slice(run_hex.as_bytes());
    envelope.extend_from_slice(&encoded);
    let put = ledger
        .put_artifact("recompute-mesh-cache", &envelope, None)
        .map_err(|e| format!("storing mesh cache artifact failed: {e}"))?;
    let content_hash = artifact_content_hash(&envelope);
    let mut json = String::from("{\"schema\":");
    push_json_string(&mut json, RECOMPUTE_MESH_SCHEMA);
    json.push_str(",\"artifact\":");
    push_json_string(&mut json, &put.hash.to_hex());
    json.push_str(",\"content_hash\":");
    push_json_string(&mut json, &content_hash.to_hex());
    let _ = write!(
        json,
        ",\"wall_s_bits\":\"{:016x}\",\"recorded_by_run\":",
        wall_s.max(0.0).to_bits()
    );
    push_json_string(&mut json, run_hex);
    json.push('}');
    let key = mesh_cache_key(mesh_key);
    ledger
        .put_extension(ExtensionTable::Speculation, &key, &json)
        .map_err(|e| format!("storing mesh cache index failed: {e}"))?;
    Ok(put.hash)
}

// ---------------------------------------------------------------------------
// 5. Canonical per-stage input hashing for `solve` (7 stages) and `assembly` (6 stages)
// ---------------------------------------------------------------------------

/// Compute stage-specific input hash for `solve` stage `import-verify`.
/// Binds ONLY geometry source identities (excluding surface-offset), assignments,
/// assembly hierarchy, units, seeds, and versions.
#[must_use]
pub(crate) fn solve_import_verify_key(spec: &ProjectSpec) -> ContentHash {
    let mut buf = String::new();
    let _ = write!(buf, "import-verify|");
    if let Some(geom) = &spec.geometry {
        for g in geom {
            let _ = write!(
                buf,
                "g:{}:{}:{:016x}:{};",
                g.role, g.format, g.source_hash, g.parser_version
            );
        }
    }
    let _ = write!(buf, "|a:{:?}", &spec.assignments);
    let _ = write!(buf, "|asm:{:?}", &spec.assembly);
    let _ = write!(buf, "|u:{:?}", &spec.units);
    let _ = write!(buf, "|s:{:?}", &spec.seeds);
    let _ = write!(buf, "|v:{:?}", &spec.versions);
    let code = stage_code_version_hash("solve", SOLVE_DRIVER_VERSION, "import-verify");
    let seed = spec.seeds.as_ref().map_or(0, |s| s.root);
    stage_input_key_hash(
        "solve",
        "import-verify",
        vec![hash_bytes(buf.as_bytes())],
        Vec::new(),
        code,
        seed,
    )
}

/// Compute stage-specific input hash for `solve` stage `assign`.
#[must_use]
pub(crate) fn solve_assign_key(
    spec: &ProjectSpec,
    import_verify_key: ContentHash,
    verified_hashes: &[ContentHash],
) -> ContentHash {
    let mut inputs = vec![import_verify_key];
    inputs.extend_from_slice(verified_hashes);
    let assign_hash = hash_bytes(format!("{:?}|{:?}", &spec.assignments, &spec.assembly).as_bytes());
    inputs.push(assign_hash);
    let code = stage_code_version_hash("solve", SOLVE_DRIVER_VERSION, "assign");
    let seed = spec.seeds.as_ref().map_or(0, |s| s.root);
    stage_input_key_hash("solve", "assign", inputs, Vec::new(), code, seed)
}

/// Compute stage-specific input hash for `solve` stage `material-resolve`.
/// Independent of geometry, power, fan curve, inlet temperature, limits, and budgets.
#[must_use]
pub(crate) fn solve_material_resolve_key(spec: &ProjectSpec, cards: &CardPackSet) -> ContentHash {
    let mat_hash = hash_bytes(
        format!(
            "{:?}|{:?}|{:?}|{:?}",
            &spec.materials, &spec.interface_cards, &spec.perfect_contacts, &spec.assembly
        )
        .as_bytes(),
    );
    let code = stage_code_version_hash("solve", SOLVE_DRIVER_VERSION, "material-resolve");
    let seed = spec.seeds.as_ref().map_or(0, |s| s.root);
    stage_input_key_hash(
        "solve",
        "material-resolve",
        vec![mat_hash, cards.root()],
        Vec::new(),
        code,
        seed,
    )
}

/// Compute stage-specific input hash for `solve` stage `flow-network`.
/// Independent of geometry, assignments, materials, power, inlet temperature,
/// limits, solver tolerance, and budgets.
#[must_use]
pub(crate) fn solve_flow_network_key(spec: &ProjectSpec) -> ContentHash {
    let cooling_slice = spec.cooling.as_ref().map(|c| {
        let has_airflow = c.conduction.as_ref().is_some_and(|cond| {
            cond.boundaries
                .iter()
                .any(|b| matches!(b.condition, ThermalBoundaryCondition::AirflowConvection { .. }))
        });
        format!(
            "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|airflow={has_airflow}",
            &c.fans,
            &c.vents,
            &c.leakage,
            &c.airflow_leakage,
            &c.fan_system,
            &c.fan_efficiency
        )
    });
    let flow_hash = hash_bytes(format!("{:?}|{:?}", cooling_slice, &spec.envelope).as_bytes());
    let code = stage_code_version_hash("solve", SOLVE_DRIVER_VERSION, "flow-network");
    let seed = spec.seeds.as_ref().map_or(0, |s| s.root);
    stage_input_key_hash(
        "solve",
        "flow-network",
        vec![flow_hash],
        Vec::new(),
        code,
        seed,
    )
}

/// Physical inputs for `conduction` and the requested solver tolerance.
#[derive(Debug, Clone)]
pub(crate) struct ConductionStageKeys {
    pub(crate) exact_key: ContentHash,
    pub(crate) code_version_hash: ContentHash,
    pub(crate) solver_tolerance_rel: f64,
}

#[must_use]
pub(crate) fn solve_conduction_keys(
    spec: &ProjectSpec,
    cards: &CardPackSet,
    verified_hashes: &[ContentHash],
    material_key: ContentHash,
    flow_key: ContentHash,
) -> ConductionStageKeys {
    let code = stage_code_version_hash("solve", SOLVE_DRIVER_VERSION, "conduction");
    let seed = spec.seeds.as_ref().map_or(0, |s| s.root);
    let solver_tolerance_rel = spec.solver.as_ref().map_or(1e-6, |s| s.tolerance_rel);
    let accuracy_rel = spec.budgets.as_ref().map_or(0.01, |b| b.accuracy_rel);
    let fidelity = spec
        .solver
        .as_ref()
        .map_or("auto", |s| s.fidelity.as_str());
    let mem_bytes = spec.budgets.as_ref().map_or(0, |b| b.memory_bytes);

    let surface_offsets = spec.geometry.as_ref().map(|gs| {
        gs.iter()
            .map(|g| (&g.role, g.surface_offset.as_ref().map(|o| o.offset_m.to_bits())))
            .collect::<Vec<_>>()
    });

    // The maximum-goal controller and refinement depend on the requested
    // accuracy and region. A limit or reserve edit alone still reuses the
    // field. Adjoint and enclosure requests need their own retained outputs.
    let targets = spec
        .requirements
        .iter()
        .flatten()
        .map(|r| (&r.qoi, &r.region))
        .collect::<Vec<_>>();
    let exact_payload = hash_bytes(
        format!(
            "cond|{:?}|{:?}|{:?}|{:?}|{:?}|{fidelity}|{mem_bytes}|{accuracy_rel:?}|{targets:?}|{:?}",
            &spec.power,
            &spec.cooling.as_ref().and_then(|c| c.conduction.as_ref()),
            &surface_offsets,
            &spec.envelope,
            &spec.assignments,
            &spec.outputs,
        )
        .as_bytes(),
    );

    let mut exact_inputs = vec![material_key, flow_key, cards.root(), exact_payload];
    exact_inputs.extend_from_slice(verified_hashes);

    let exact_key = stage_input_key_hash("solve", "conduction", exact_inputs, Vec::new(), code, seed);

    ConductionStageKeys {
        exact_key,
        code_version_hash: code,
        solver_tolerance_rel,
    }
}

/// Compute stage-specific input hash for `solve` stage `qoi`.
/// Independent of metadata and wall-time budget.
#[must_use]
pub(crate) fn solve_qoi_key(
    spec: &ProjectSpec,
    conduction_solution_artifact: ContentHash,
    conduction_exact_key: ContentHash,
    flow_key: ContentHash,
) -> ContentHash {
    let mem_bytes = spec.budgets.as_ref().map_or(0, |b| b.memory_bytes);
    let qoi_decl = hash_bytes(
        format!(
            "{:?}|{:?}|{:?}|{mem_bytes}",
            &spec.outputs,
            &spec.requirements,
            &spec.cooling.as_ref().and_then(|c| c.fan_efficiency.as_ref()),
        )
        .as_bytes(),
    );
    let code = stage_code_version_hash("solve", SOLVE_DRIVER_VERSION, "qoi");
    let seed = spec.seeds.as_ref().map_or(0, |s| s.root);
    stage_input_key_hash(
        "solve",
        "qoi",
        vec![
            conduction_solution_artifact,
            conduction_exact_key,
            flow_key,
            qoi_decl,
        ],
        Vec::new(),
        code,
        seed,
    )
}

/// Canonical per-stage input hashes for the 6-stage `.fsim` assembly pipeline.
#[derive(Debug, Clone)]
pub(crate) struct AssemblyStageKeys {
    pub(crate) lower_key: ContentHash,
    pub(crate) plan_key: ContentHash,
    pub(crate) run_exact_key: ContentHash,
    pub(crate) code_version_lower: ContentHash,
    pub(crate) code_version_plan: ContentHash,
    pub(crate) code_version_run: ContentHash,
    pub(crate) code_version_probe: ContentHash,
}

/// Partition the assembly so a requirement edit reuses the trace and
/// re-evaluates the probes and their uncertainty budgets.
///
/// `assembly` is the hash of the admitted draft. The lowering receipt names
/// it, and the draft holds the time plan, the seed and the probes, some of
/// which are lowered and recorded during the run. An edit of any of them
/// lowers and runs again.
#[must_use]
pub(crate) fn assembly_stage_keys(
    source_bytes: &[u8],
    assembly: ContentHash,
    packs: &CardPackSet,
    analysis: AssemblyAnalysisMode,
    driver_version: u32,
) -> AssemblyStageKeys {
    let mut structural = String::new();
    let mut time_and_opts = String::new();
    let mut seed_val = 0u64;

    if let Ok(text) = std::str::from_utf8(source_bytes)
        && let Ok(ast) = if text.trim_start().starts_with(['{', '[']) {
            fs_ir::json::parse(text)
        } else {
            fs_ir::sexpr::parse(text)
        }
        && let Some(items) = ast.items()
    {
        for clause in items.iter().skip(2) {
            let head = clause.head().unwrap_or("");
            let printed = fs_ir::sexpr::print(clause).unwrap_or_default();
            match head {
                "seed" => {
                    if let Some(sub) = clause.items()
                        && let Some(Node {
                            kind: NodeKind::Seed(s),
                            ..
                        }) = sub.get(1)
                    {
                        seed_val = *s;
                    }
                }
                "budget" | "capability" | "requirement" | "probe" => {}
                "time-plan" | "analysis-options" => {
                    time_and_opts.push_str(&printed);
                    time_and_opts.push('\n');
                }
                _ => {
                    structural.push_str(&printed);
                    structural.push('\n');
                }
            }
        }
    } else {
        structural = hash_bytes(source_bytes).to_hex();
    }

    let code_lower = stage_code_version_hash("assembly", driver_version, "lower");
    let code_plan = stage_code_version_hash("assembly", driver_version, "plan");
    let code_run = stage_code_version_hash("assembly", driver_version, "run");
    let code_probe = stage_code_version_hash("assembly", driver_version, "probe");

    let struct_hash = hash_bytes(structural.as_bytes());
    let time_hash = hash_bytes(format!("{time_and_opts}|{}", analysis.as_str()).as_bytes());

    let lower_key = stage_input_key_hash(
        "assembly",
        "lower",
        vec![assembly, struct_hash, packs.root()],
        Vec::new(),
        code_lower,
        0,
    );
    let plan_key = stage_input_key_hash(
        "assembly",
        "plan",
        vec![lower_key],
        vec![(
            "analysis".to_string(),
            ParamValue::Str(analysis.as_str().to_string()),
        )],
        code_plan,
        0,
    );
    let run_exact_key = stage_input_key_hash(
        "assembly",
        "run",
        vec![lower_key, plan_key, time_hash],
        Vec::new(),
        code_run,
        seed_val,
    );

    AssemblyStageKeys {
        lower_key,
        plan_key,
        run_exact_key,
        code_version_lower: code_lower,
        code_version_plan: code_plan,
        code_version_run: code_run,
        code_version_probe: code_probe,
    }
}

fn print_ir_node(node: &Node) -> String {
    fs_ir::sexpr::print(node).unwrap_or_default()
}

// ---------------------------------------------------------------------------
// 6. Fork lineage persistence & lookup (using Ledger::fork + Scenarios ext)
// ---------------------------------------------------------------------------

/// One recorded input override applied during `frankensim fork`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForkInputChange {
    /// Override target name (e.g. `"power"`, `"fan-speed"`, `"limit"`).
    pub name: String,
    /// Value on the parent run.
    pub old_value: String,
    /// Value on the forked run.
    pub new_value: String,
}

/// Durable parent->child fork metadata retained in the ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForkLineageRecord {
    pub pipeline: String,
    pub parent_run: String,
    pub child_run: String,
    pub branch_id: i64,
    pub branch_name: String,
    pub parent_branch: i64,
    pub fork_op: Option<i64>,
    pub overrides: Vec<ForkInputChange>,
}

/// Fork relationship resolved for `compare <left> <right>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForkRelation {
    pub parent_run: String,
    pub fork_run: String,
    pub branch_name: String,
    /// Changed inputs oriented from `left` -> `right`.
    pub changed_inputs: Vec<ForkInputChange>,
    /// True when `left == parent` and `right == fork`; false when reversed.
    pub left_is_parent: bool,
}

fn fork_child_key(child_run: &str) -> String {
    format!("fork:child:{child_run}")
}

fn encode_fork_lineage_json(rec: &ForkLineageRecord) -> String {
    let mut out = String::from("{\"schema\":");
    push_json_string(&mut out, FORK_LINEAGE_SCHEMA);
    out.push_str(",\"pipeline\":");
    push_json_string(&mut out, &rec.pipeline);
    out.push_str(",\"parent_run\":");
    push_json_string(&mut out, &rec.parent_run);
    out.push_str(",\"child_run\":");
    push_json_string(&mut out, &rec.child_run);
    let _ = write!(out, ",\"branch_id\":{},\"branch_name\":", rec.branch_id);
    push_json_string(&mut out, &rec.branch_name);
    let _ = write!(out, ",\"parent_branch\":{},\"fork_op\":", rec.parent_branch);
    match rec.fork_op {
        Some(op) => {
            let _ = write!(out, "{op}");
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"overrides\":[");
    for (i, ov) in rec.overrides.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        push_json_string(&mut out, &ov.name);
        out.push_str(",\"old\":");
        push_json_string(&mut out, &ov.old_value);
        out.push_str(",\"new\":");
        push_json_string(&mut out, &ov.new_value);
        out.push('}');
    }
    out.push_str("]}");
    out
}

fn decode_fork_lineage_json(text: &str) -> Option<ForkLineageRecord> {
    let root = JsonValue::parse(text).ok()?;
    if root.str_field("schema") != Some(FORK_LINEAGE_SCHEMA) {
        return None;
    }
    let ov_arr = root.get("overrides").and_then(JsonValue::as_array)?;
    let mut overrides = Vec::with_capacity(ov_arr.len());
    for item in ov_arr {
        overrides.push(ForkInputChange {
            name: item.str_field("name")?.to_string(),
            old_value: item.str_field("old")?.to_string(),
            new_value: item.str_field("new")?.to_string(),
        });
    }
    Some(ForkLineageRecord {
        pipeline: root.str_field("pipeline")?.to_string(),
        parent_run: root.str_field("parent_run")?.to_string(),
        child_run: root.str_field("child_run")?.to_string(),
        branch_id: root.f64_field("branch_id")? as i64,
        branch_name: root.str_field("branch_name")?.to_string(),
        parent_branch: root.f64_field("parent_branch")? as i64,
        fork_op: root.f64_field("fork_op").map(|v| v as i64),
        overrides,
    })
}

/// Record a real `Ledger::fork` branch, a durable fork-lineage operation on that
/// branch, and the `ExtensionTable::Scenarios` index entry for `compare`.
pub(crate) fn record_fork_lineage(
    ledger: &Ledger,
    pipeline: &str,
    parent_run: &str,
    child_run: &str,
    requested_branch_name: Option<&str>,
    overrides: &[ForkInputChange],
) -> Result<ForkLineageRecord, String> {
    // Resolve parent branch (if parent was itself forked, branch from its branch).
    let parent_branch = ledger
        .get_extension(ExtensionTable::Scenarios, &fork_child_key(parent_run))
        .ok()
        .flatten()
        .and_then(|raw| decode_fork_lineage_json(&raw))
        .map_or(MAIN_BRANCH, |r| r.branch_id);

    let existing_count = ledger.branches().map(|b| b.len()).unwrap_or(0);
    let base_name = requested_branch_name.map_or_else(
        || format!("fork-{}-{}", &child_run[..12.min(child_run.len())], existing_count + 1),
        str::to_string,
    );
    let mut branch_name = base_name.clone();
    let mut attempt = 0u32;
    let branch_id = loop {
        match ledger.fork(&branch_name, parent_branch) {
            Ok(id) => break id,
            Err(_) if requested_branch_name.is_none() && attempt < 64 => {
                attempt += 1;
                branch_name = format!("{base_name}-{attempt}");
            }
            Err(e) => return Err(format!("Ledger::fork({branch_name:?}) failed: {e}")),
        }
    };
    let fork_op = ledger
        .branch(branch_id)
        .ok()
        .flatten()
        .and_then(|b| b.fork_op);

    let record = ForkLineageRecord {
        pipeline: pipeline.to_string(),
        parent_run: parent_run.to_string(),
        child_run: child_run.to_string(),
        branch_id,
        branch_name,
        parent_branch,
        fork_op,
        overrides: overrides.to_vec(),
    };
    let json = encode_fork_lineage_json(&record);
    let artifact = ledger
        .put_artifact("fork-lineage", json.as_bytes(), None)
        .map_err(|e| format!("retaining fork-lineage artifact failed: {e}"))?;
    // Record a deterministic op on the forked branch linking the fork lineage artifact.
    let op_ir = format!(
        "{{\"schema\":\"frankensim.cli.fork-op.v1\",\"parent_run\":{},\"child_run\":{},\"branch\":{}}}",
        json_string(parent_run),
        json_string(child_run),
        json_string(&record.branch_name),
    );
    let seed = [0u8; 8];
    let op = ledger
        .begin_op_on(
            branch_id,
            ExecMode::Deterministic,
            None,
            &op_ir,
            &FiveExplicits {
                seed: &seed,
                versions: "{\"fork\":1}",
                budget: "{\"wall_s\":0}",
                capability: "{\"ops\":[\"fork\"]}",
            },
            0,
        )
        .map_err(|e| format!("recording fork op on branch {} failed: {e}", record.branch_id))?;
    let _ = ledger.link(op, &artifact.hash, EdgeRole::Out);
    let _ = ledger.finish_op(op, OpOutcome::Ok, None, 1);

    ledger
        .put_extension(ExtensionTable::Scenarios, &fork_child_key(child_run), &json)
        .map_err(|e| format!("indexing fork lineage failed: {e}"))?;
    Ok(record)
}

/// Look up whether `left_run` and `right_run` have a parent/fork relationship
/// (direct or multi-hop chain) in `ledger`.
#[must_use]
pub(crate) fn lookup_fork_lineage(
    ledger: &Ledger,
    left_run: &str,
    right_run: &str,
) -> Option<ForkRelation> {
    fn walk_ancestry(
        ledger: &Ledger,
        ancestor: &str,
        descendant: &str,
    ) -> Option<(String, Vec<ForkInputChange>)> {
        let mut cursor = descendant.to_string();
        let mut chain: Vec<ForkLineageRecord> = Vec::new();
        for _ in 0..32 {
            let raw = ledger
                .get_extension(ExtensionTable::Scenarios, &fork_child_key(&cursor))
                .ok()??;
            let rec = decode_fork_lineage_json(&raw)?;
            let parent = rec.parent_run.clone();
            chain.push(rec);
            if parent == ancestor {
                chain.reverse();
                let branch_name = chain
                    .last()
                    .map(|r| r.branch_name.clone())
                    .unwrap_or_default();
                // Compose overrides in chronological order, collapsing repeat edits to same key.
                let mut merged: Vec<ForkInputChange> = Vec::new();
                for step in chain {
                    for ov in step.overrides {
                        if let Some(existing) = merged.iter_mut().find(|m| m.name == ov.name) {
                            existing.new_value = ov.new_value;
                        } else {
                            merged.push(ov);
                        }
                    }
                }
                return Some((branch_name, merged));
            }
            cursor = parent;
        }
        None
    }

    if let Some((branch_name, overrides)) = walk_ancestry(ledger, left_run, right_run) {
        return Some(ForkRelation {
            parent_run: left_run.to_string(),
            fork_run: right_run.to_string(),
            branch_name,
            changed_inputs: overrides,
            left_is_parent: true,
        });
    }
    if let Some((branch_name, overrides)) = walk_ancestry(ledger, right_run, left_run) {
        let reversed = overrides
            .into_iter()
            .map(|ov| ForkInputChange {
                name: ov.name,
                old_value: ov.new_value,
                new_value: ov.old_value,
            })
            .collect();
        return Some(ForkRelation {
            parent_run: right_run.to_string(),
            fork_run: left_run.to_string(),
            branch_name,
            changed_inputs: reversed,
            left_is_parent: false,
        });
    }
    None
}

// ---------------------------------------------------------------------------
// 7. `--set <name>=<value>` parsing and application (thermal & assembly)
// ---------------------------------------------------------------------------

/// Parse one `--set <name>=<value>` specification.
pub(crate) fn parse_set_override(raw: &str) -> Result<(String, String), Diagnostic> {
    let Some((name, val)) = raw.split_once('=') else {
        return Err(Diagnostic::new(
            "fork",
            "cli-fork-set-syntax",
            format!("`--set {raw}` must have the form `<name>=<value>`"),
            FORK_USAGE,
        ));
    };
    let name = name.trim();
    let val = val.trim();
    if name.is_empty() || val.is_empty() {
        return Err(Diagnostic::new(
            "fork",
            "cli-fork-set-syntax",
            format!("`--set {raw}` must have non-empty name and value"),
            FORK_USAGE,
        ));
    }
    Ok((name.to_string(), val.to_string()))
}

fn parse_qty_with_dims(raw: &str, expected: fs_qty::Dims, default_unit: &str) -> Result<QtyAny, String> {
    let trimmed = raw.trim();
    if let Ok(v) = trimmed.parse::<f64>()
        && v.is_finite()
    {
        return Ok(QtyAny::new(v, expected));
    }
    let parsed = fs_qty::parse::parse_qty(trimmed).map_err(|e| {
        format!("cannot parse quantity `{raw}` (expected {default_unit}): {e}")
    })?;
    if parsed.dims != expected {
        return Err(format!(
            "quantity `{raw}` has dimensions {}, expected {}",
            parsed.dims.unit_string(),
            expected.unit_string()
        ));
    }
    if !parsed.value.is_finite() {
        return Err(format!("quantity `{raw}` is not finite"));
    }
    Ok(parsed)
}

fn parse_f64_scalar(raw: &str) -> Result<f64, String> {
    let v = raw
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("expected finite number, got `{raw}`"))?;
    if !v.is_finite() {
        return Err(format!("expected finite number, got `{raw}`"));
    }
    Ok(v)
}

fn parse_byte_size(raw: &str) -> Result<u64, String> {
    let s = raw.trim();
    if let Ok(v) = s.parse::<u64>() {
        return Ok(v);
    }
    for (suffix, mult) in [
        ("GiB", 1024u64 * 1024 * 1024),
        ("MiB", 1024u64 * 1024),
        ("KiB", 1024u64),
        ("GB", 1_000_000_000u64),
        ("MB", 1_000_000u64),
        ("KB", 1_000u64),
        ("B", 1u64),
    ] {
        if let Some(num) = s.strip_suffix(suffix)
            && let Ok(v) = num.trim().parse::<u64>()
        {
            return v
                .checked_mul(mult)
                .ok_or_else(|| format!("byte size `{raw}` overflows u64"));
        }
    }
    Err(format!("invalid byte size `{raw}` (use e.g. 128MiB or 134217728)"))
}

fn format_qty(qty: &QtyAny, unit_hint: &str) -> String {
    format!("{} {unit_hint}", qty.value)
}

/// Apply repeatable `--set <name>=<value>` overrides onto a `ProjectSpec`,
/// recording exact `(name, old_value, new_value)` entries and validating the
/// resulting project.
#[allow(clippy::too_many_lines)]
pub(crate) fn apply_project_overrides(
    base: &ProjectSpec,
    overrides: &[(String, String)],
) -> Result<(ProjectSpec, Vec<ForkInputChange>), Diagnostic> {
    let mut spec = base.clone();
    let mut changes = Vec::with_capacity(overrides.len());

    let err = |msg: String| {
        Diagnostic::new("fork", "cli-fork-override", msg, FORK_USAGE)
    };

    for (raw_name, raw_val) in overrides {
        let (key, target) = raw_name
            .split_once('.')
            .map_or((raw_name.as_str(), None), |(k, t)| (k, Some(t)));
        match key {
            "power" => {
                let qty = parse_qty_with_dims(raw_val, dims::POWER, "W").map_err(err)?;
                let rows = spec
                    .power
                    .as_mut()
                    .ok_or_else(|| err("project declares no power section".to_string()))?;
                let mut matched = 0usize;
                let mut old_str = String::new();
                for row in rows.iter_mut() {
                    if target.is_none() || target == Some(row.region.as_str()) {
                        old_str = format_qty(&row.watts, "W");
                        row.watts = qty;
                        matched += 1;
                    }
                }
                if matched == 0 || (target.is_none() && matched != 1) {
                    return Err(err(format!(
                        "`{raw_name}` matched {matched} power row(s); qualify with `power.<region>`"
                    )));
                }
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "W"),
                });
            }
            "duty" => {
                let v = parse_f64_scalar(raw_val).map_err(err)?;
                let rows = spec
                    .power
                    .as_mut()
                    .ok_or_else(|| err("project declares no power section".to_string()))?;
                let mut matched = 0usize;
                let mut old_str = String::new();
                for row in rows.iter_mut() {
                    if target.is_none() || target == Some(row.region.as_str()) {
                        old_str = format!("{}", row.duty);
                        row.duty = v;
                        matched += 1;
                    }
                }
                if matched == 0 || (target.is_none() && matched != 1) {
                    return Err(err(format!("`{raw_name}` matched {matched} duty row(s)")));
                }
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format!("{v}"),
                });
            }
            "inlet" | "inlet-temperature" | "air-inlet-temperature" => {
                let qty = parse_qty_with_dims(raw_val, dims::TEMPERATURE, "K").map_err(err)?;
                let setup = spec
                    .cooling
                    .as_mut()
                    .and_then(|c| c.conduction.as_mut())
                    .ok_or_else(|| err("project declares no cooling.conduction section".to_string()))?;
                let mut matched = 0usize;
                let mut old_str = String::new();
                for b in &mut setup.boundaries {
                    match &mut b.condition {
                        ThermalBoundaryCondition::AirflowConvection {
                            branch,
                            inlet_temperature,
                            ..
                        } if target.is_none() || target == Some(branch.as_str()) => {
                            old_str = format_qty(inlet_temperature, "K");
                            *inlet_temperature = qty;
                            matched += 1;
                        }
                        ThermalBoundaryCondition::Convection {
                            reference_temperature,
                            ..
                        } if target.is_none() || target == Some(b.target.as_str()) => {
                            old_str = format_qty(reference_temperature, "K");
                            *reference_temperature = qty;
                            matched += 1;
                        }
                        ThermalBoundaryCondition::NaturalConvection {
                            ambient_temperature,
                            ..
                        } if target.is_none() || target == Some(b.target.as_str()) => {
                            old_str = format_qty(ambient_temperature, "K");
                            *ambient_temperature = qty;
                            matched += 1;
                        }
                        _ => {}
                    }
                }
                if matched == 0 {
                    return Err(err(format!("`{raw_name}` matched no convection inlet boundary")));
                }
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "K"),
                });
            }
            "fan-speed" | "fan-speed-ratio" => {
                let v = parse_f64_scalar(raw_val).map_err(err)?;
                let fs = spec
                    .cooling
                    .as_mut()
                    .and_then(|c| c.fan_system.as_mut())
                    .ok_or_else(|| err("project declares no fan-system".to_string()))?;
                let mut matched = 0usize;
                let mut old_str = String::new();
                for bank in &mut fs.banks {
                    if target.is_none() || target == Some(bank.bank_id.as_str()) {
                        let (lo, hi) = bank.speed_ratio_domain;
                        if v < lo || v > hi {
                            return Err(err(format!(
                                "fan-speed {v} for bank `{}` is outside declared domain [{lo}, {hi}]",
                                bank.bank_id
                            )));
                        }
                        old_str = format!("{}", bank.speed_ratio);
                        bank.speed_ratio = v;
                        matched += 1;
                    }
                }
                if matched == 0 || (target.is_none() && matched != 1) {
                    return Err(err(format!("`{raw_name}` matched {matched} fan bank(s)")));
                }
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format!("{v}"),
                });
            }
            "fan-curve-pressure" => {
                let qty = parse_qty_with_dims(raw_val, dims::PRESSURE, "Pa").map_err(err)?;
                if qty.value <= 0.0 {
                    return Err(err("fan-curve-pressure must be positive".to_string()));
                }
                let fs = spec
                    .cooling
                    .as_mut()
                    .and_then(|c| c.fan_system.as_mut())
                    .ok_or_else(|| err("project declares no fan-system".to_string()))?;
                let mut matched = 0usize;
                let mut old_str = String::new();
                for bank in &mut fs.banks {
                    if target.is_none() || target == Some(bank.bank_id.as_str()) {
                        let old_stall = bank
                            .curve
                            .points
                            .first()
                            .map(|p| p.static_pressure.value)
                            .unwrap_or(0.0);
                        if old_stall <= 0.0 {
                            return Err(err("fan curve stall pressure is non-positive".to_string()));
                        }
                        old_str = format!("{old_stall} Pa");
                        let scale = qty.value / old_stall;
                        for pt in &mut bank.curve.points {
                            pt.static_pressure.value *= scale;
                        }
                        matched += 1;
                    }
                }
                if matched == 0 || (target.is_none() && matched != 1) {
                    return Err(err(format!("`{raw_name}` matched {matched} fan bank(s)")));
                }
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "Pa"),
                });
            }
            "fan-curve-flow" => {
                let qty = parse_qty_with_dims(raw_val, fs_qty::Dims([3, 0, -1, 0, 0, 0]), "m^3/s")
                    .map_err(err)?;
                if qty.value <= 0.0 {
                    return Err(err("fan-curve-flow must be positive".to_string()));
                }
                let fs = spec
                    .cooling
                    .as_mut()
                    .and_then(|c| c.fan_system.as_mut())
                    .ok_or_else(|| err("project declares no fan-system".to_string()))?;
                let mut matched = 0usize;
                let mut old_str = String::new();
                for bank in &mut fs.banks {
                    if target.is_none() || target == Some(bank.bank_id.as_str()) {
                        let old_free = bank
                            .curve
                            .points
                            .last()
                            .map(|p| p.flow.value)
                            .unwrap_or(0.0);
                        if old_free <= 0.0 {
                            return Err(err("fan curve free-delivery flow is non-positive".to_string()));
                        }
                        old_str = format!("{old_free} m^3/s");
                        let scale = qty.value / old_free;
                        for pt in &mut bank.curve.points {
                            pt.flow.value *= scale;
                        }
                        matched += 1;
                    }
                }
                if matched == 0 || (target.is_none() && matched != 1) {
                    return Err(err(format!("`{raw_name}` matched {matched} fan bank(s)")));
                }
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "m^3/s"),
                });
            }
            "fan-efficiency" => {
                let v = parse_f64_scalar(raw_val).map_err(err)?;
                let eff = spec
                    .cooling
                    .as_mut()
                    .and_then(|c| c.fan_efficiency.as_mut())
                    .ok_or_else(|| err("project declares no fan-efficiency".to_string()))?;
                let old_str = format!("{}", eff.nominal);
                eff.nominal = v;
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format!("{v}"),
                });
            }
            "vent-area" => {
                let qty = parse_qty_with_dims(raw_val, dims::AREA, "m^2").map_err(err)?;
                let cooling = spec
                    .cooling
                    .as_mut()
                    .ok_or_else(|| err("project declares no cooling section".to_string()))?;
                let mut matched = 0usize;
                let mut old_str = String::new();
                for vent in &mut cooling.vents {
                    if target.is_none() || target == Some(vent.region.as_str()) {
                        old_str = format_qty(&vent.area, "m^2");
                        vent.area = qty;
                        matched += 1;
                    }
                }
                if matched == 0 || (target.is_none() && matched != 1) {
                    return Err(err(format!("`{raw_name}` matched {matched} vent(s)")));
                }
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "m^2"),
                });
            }
            "leakage-area" | "airflow-leakage" => {
                let qty = parse_qty_with_dims(raw_val, dims::AREA, "m^2").map_err(err)?;
                let leak = spec
                    .cooling
                    .as_mut()
                    .and_then(|c| c.airflow_leakage.as_mut())
                    .ok_or_else(|| err("project declares no airflow-leakage".to_string()))?;
                let old_str = format_qty(&leak.area, "m^2");
                leak.area = qty;
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "m^2"),
                });
            }
            "ambient-lo" => {
                let qty = parse_qty_with_dims(raw_val, dims::TEMPERATURE, "K").map_err(err)?;
                let env = spec
                    .envelope
                    .as_mut()
                    .ok_or_else(|| err("project declares no envelope".to_string()))?;
                let old_str = format_qty(&env.ambient_lo, "K");
                env.ambient_lo = qty;
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "K"),
                });
            }
            "ambient-hi" => {
                let qty = parse_qty_with_dims(raw_val, dims::TEMPERATURE, "K").map_err(err)?;
                let env = spec
                    .envelope
                    .as_mut()
                    .ok_or_else(|| err("project declares no envelope".to_string()))?;
                let old_str = format_qty(&env.ambient_hi, "K");
                env.ambient_hi = qty;
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "K"),
                });
            }
            "pressure" | "ambient-pressure" => {
                let qty = parse_qty_with_dims(raw_val, dims::PRESSURE, "Pa").map_err(err)?;
                let env = spec
                    .envelope
                    .as_mut()
                    .ok_or_else(|| err("project declares no envelope".to_string()))?;
                let old_str = format_qty(&env.pressure, "Pa");
                env.pressure = qty;
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "Pa"),
                });
            }
            "conductivity-tolerance" => {
                let v = parse_f64_scalar(raw_val).map_err(err)?;
                let mats = spec
                    .materials
                    .as_mut()
                    .ok_or_else(|| err("project declares no materials section".to_string()))?;
                let mut matched = 0usize;
                let mut old_str = String::new();
                for m in mats.iter_mut() {
                    if target.is_none() || target == Some(m.region.as_str()) {
                        let tol = m.conductivity_tolerance.as_mut().ok_or_else(|| {
                            err(format!(
                                "material binding `{}` has no declared conductivity-tolerance",
                                m.region
                            ))
                        })?;
                        old_str = format!("{}", tol.rel);
                        tol.rel = v;
                        matched += 1;
                    }
                }
                if matched == 0 || (target.is_none() && matched != 1) {
                    return Err(err(format!("`{raw_name}` matched {matched} material binding(s)")));
                }
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format!("{v}"),
                });
            }
            "material-temp-lo" | "material-temp-hi" => {
                let qty = parse_qty_with_dims(raw_val, dims::TEMPERATURE, "K").map_err(err)?;
                let mats = spec
                    .materials
                    .as_mut()
                    .ok_or_else(|| err("project declares no materials section".to_string()))?;
                let mut matched = 0usize;
                let mut old_str = String::new();
                for m in mats.iter_mut() {
                    if target.is_none() || target == Some(m.region.as_str()) {
                        if key == "material-temp-lo" {
                            old_str = format_qty(&m.temp_lo, "K");
                            m.temp_lo = qty;
                        } else {
                            old_str = format_qty(&m.temp_hi, "K");
                            m.temp_hi = qty;
                        }
                        matched += 1;
                    }
                }
                if matched == 0 || (target.is_none() && matched != 1) {
                    return Err(err(format!("`{raw_name}` matched {matched} material binding(s)")));
                }
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "K"),
                });
            }
            "surface-offset" | "surface-offset-m" => {
                let qty = parse_qty_with_dims(raw_val, dims::LENGTH, "m").map_err(err)?;
                let geom = spec
                    .geometry
                    .as_mut()
                    .ok_or_else(|| err("project declares no geometry section".to_string()))?;
                let mut matched = 0usize;
                let mut old_str = String::new();
                for g in geom.iter_mut() {
                    if target.is_none() || target == Some(g.role.as_str()) {
                        let off = g.surface_offset.as_mut().ok_or_else(|| {
                            err(format!("geometry `{}` has no declared surface-offset-m", g.role))
                        })?;
                        old_str = format!("{} m", off.offset_m);
                        off.offset_m = qty.value;
                        matched += 1;
                    }
                }
                if matched == 0 || (target.is_none() && matched != 1) {
                    return Err(err(format!("`{raw_name}` matched {matched} geometry row(s)")));
                }
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "m"),
                });
            }
            "assign-offset" => {
                let v = parse_f64_scalar(raw_val).map_err(err)?;
                let assigns = spec
                    .assignments
                    .as_mut()
                    .ok_or_else(|| err("project declares no assignments section".to_string()))?;
                let mut matched = 0usize;
                let mut old_str = String::new();
                for a in assigns.iter_mut() {
                    if (target.is_none() || target == Some(a.target.as_str()))
                        && let fs_io::MeshSelector::HalfSpace { offset, .. } = &mut a.selector
                    {
                        old_str = format!("{offset}");
                        *offset = v;
                        matched += 1;
                    }
                }
                if matched == 0 || (target.is_none() && matched != 1) {
                    return Err(err(format!(
                        "`{raw_name}` matched {matched} half-space assignment(s)"
                    )));
                }
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format!("{v}"),
                });
            }
            "limit" | "requirement-limit" => {
                let qty = parse_qty_with_dims(raw_val, dims::TEMPERATURE, "K").map_err(err)?;
                let reqs = spec
                    .requirements
                    .as_mut()
                    .ok_or_else(|| err("project declares no requirements section".to_string()))?;
                let mut matched = 0usize;
                let mut old_str = String::new();
                for r in reqs.iter_mut() {
                    if target.is_none() || target == Some(r.qoi.as_str()) {
                        old_str = format_qty(&r.limit, "K");
                        r.limit = qty;
                        matched += 1;
                    }
                }
                if matched == 0 || (target.is_none() && matched != 1) {
                    return Err(err(format!("`{raw_name}` matched {matched} requirement(s)")));
                }
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "K"),
                });
            }
            "margin" | "requirement-margin" => {
                let qty = parse_qty_with_dims(raw_val, dims::TEMPERATURE, "K").map_err(err)?;
                let reqs = spec
                    .requirements
                    .as_mut()
                    .ok_or_else(|| err("project declares no requirements section".to_string()))?;
                let mut matched = 0usize;
                let mut old_str = String::new();
                for r in reqs.iter_mut() {
                    if target.is_none() || target == Some(r.qoi.as_str()) {
                        old_str = format_qty(&r.margin, "K");
                        r.margin = qty;
                        matched += 1;
                    }
                }
                if matched == 0 || (target.is_none() && matched != 1) {
                    return Err(err(format!("`{raw_name}` matched {matched} requirement(s)")));
                }
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "K"),
                });
            }
            "tolerance-rel" | "solver-tolerance" => {
                let v = parse_f64_scalar(raw_val).map_err(err)?;
                let solver = spec
                    .solver
                    .as_mut()
                    .ok_or_else(|| err("project declares no solver section".to_string()))?;
                let old_str = format!("{}", solver.tolerance_rel);
                solver.tolerance_rel = v;
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format!("{v}"),
                });
            }
            "fidelity" | "solver-fidelity" => {
                let solver = spec
                    .solver
                    .as_mut()
                    .ok_or_else(|| err("project declares no solver section".to_string()))?;
                let old_str = solver.fidelity.clone();
                solver.fidelity = raw_val.clone();
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: raw_val.clone(),
                });
            }
            "accuracy-rel" => {
                let v = parse_f64_scalar(raw_val).map_err(err)?;
                let budgets = spec
                    .budgets
                    .as_mut()
                    .ok_or_else(|| err("project declares no budgets section".to_string()))?;
                let old_str = format!("{}", budgets.accuracy_rel);
                budgets.accuracy_rel = v;
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format!("{v}"),
                });
            }
            "budget-time" | "solve-time" => {
                let qty = parse_qty_with_dims(raw_val, dims::TIME, "s").map_err(err)?;
                let budgets = spec
                    .budgets
                    .as_mut()
                    .ok_or_else(|| err("project declares no budgets section".to_string()))?;
                let old_str = format_qty(&budgets.solve_time, "s");
                budgets.solve_time = qty;
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format_qty(&qty, "s"),
                });
            }
            "budget-memory" | "memory-bytes" => {
                let bytes = parse_byte_size(raw_val).map_err(err)?;
                let budgets = spec
                    .budgets
                    .as_mut()
                    .ok_or_else(|| err("project declares no budgets section".to_string()))?;
                let old_str = format!("{} B", budgets.memory_bytes);
                budgets.memory_bytes = bytes;
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format!("{bytes} B"),
                });
            }
            "seed" => {
                let s = raw_val
                    .strip_prefix("0x")
                    .map_or_else(|| raw_val.parse::<u64>(), |hex| u64::from_str_radix(hex, 16))
                    .map_err(|_| err(format!("invalid u64 seed `{raw_val}`")))?;
                let seeds = spec
                    .seeds
                    .as_mut()
                    .ok_or_else(|| err("project declares no seeds section".to_string()))?;
                let old_str = format!("0x{:x}", seeds.root);
                seeds.root = s;
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: format!("0x{s:x}"),
                });
            }
            "name" | "metadata" => {
                let meta = spec
                    .metadata
                    .as_mut()
                    .ok_or_else(|| err("project declares no metadata section".to_string()))?;
                let old_str = meta.name.clone();
                meta.name = raw_val.clone();
                changes.push(ForkInputChange {
                    name: raw_name.clone(),
                    old_value: old_str,
                    new_value: raw_val.clone(),
                });
            }
            _ => {
                return Err(err(format!(
                    "unknown `--set` input `{raw_name}`; run `frankensim fork --help` for supported keys"
                )));
            }
        }
    }

    if let Some(finding) = spec.validate().first() {
        return Err(Diagnostic::new(
            "fork",
            "cli-fork-project-invalid",
            format!("forked project failed validation ({}): {}", finding.code, finding.what),
            finding.fix.clone(),
        ));
    }
    Ok((spec, changes))
}

fn parse_ir_value_node(raw: &str, template: &Node) -> Result<Node, String> {
    let parsed = fs_ir::sexpr::parse(raw).map_err(|e| format!("cannot parse `{raw}`: {e}"))?;
    match (&template.kind, &parsed.kind) {
        (NodeKind::Qty { dims, .. }, NodeKind::Qty { value, dims: pd, text }) => {
            if *pd != *dims {
                return Err(format!(
                    "quantity `{raw}` has dimensions {}, expected {}",
                    pd.unit_string(),
                    dims.unit_string()
                ));
            }
            if !value.is_finite() {
                return Err(format!("quantity `{raw}` is not finite"));
            }
            Ok(Node::synthetic(NodeKind::Qty {
                value: *value,
                dims: *dims,
                text: text.clone(),
            }))
        }
        (NodeKind::Qty { dims, .. }, NodeKind::Float(v)) if v.is_finite() => {
            Node::quantity(*v, *dims).map_err(|e| format!("invalid quantity `{raw}`: {e}"))
        }
        (NodeKind::Qty { dims, .. }, NodeKind::Int(v)) => {
            Node::quantity(*v as f64, *dims).map_err(|e| format!("invalid quantity `{raw}`: {e}"))
        }
        (NodeKind::Float(_), NodeKind::Float(v)) if v.is_finite() => {
            Ok(Node::synthetic(NodeKind::Float(*v)))
        }
        (NodeKind::Float(_), NodeKind::Int(v)) => Ok(Node::synthetic(NodeKind::Float(*v as f64))),
        (NodeKind::Int(_), NodeKind::Int(v)) => Ok(Node::synthetic(NodeKind::Int(*v))),
        (NodeKind::Int(_), NodeKind::Float(v)) if v.is_finite() => {
            Ok(Node::synthetic(NodeKind::Int(*v as i64)))
        }
        (NodeKind::Seed(_), NodeKind::Seed(s)) => Ok(Node::synthetic(NodeKind::Seed(*s))),
        (NodeKind::Seed(_), NodeKind::Int(v)) if *v >= 0 => {
            Ok(Node::synthetic(NodeKind::Seed(*v as u64)))
        }
        (NodeKind::Seed(_), NodeKind::Float(v)) if v.is_finite() && *v >= 0.0 => {
            Ok(Node::synthetic(NodeKind::Seed(*v as u64)))
        }
        (NodeKind::Str(_), NodeKind::Str(s)) => Ok(Node::synthetic(NodeKind::Str(s.clone()))),
        (NodeKind::Str(_), NodeKind::Symbol(s)) => Ok(Node::synthetic(NodeKind::Str(s.clone()))),
        _ => Ok(parsed),
    }
}

/// Apply repeatable `--set <name>=<value>` overrides onto an `(assembly ...)` AST.
#[allow(clippy::too_many_lines)]
pub(crate) fn apply_assembly_overrides(
    source_bytes: &[u8],
    overrides: &[(String, String)],
) -> Result<(Vec<u8>, Vec<ForkInputChange>), Diagnostic> {
    let err = |msg: String| Diagnostic::new("fork", "cli-fork-override", msg, FORK_USAGE);
    let text = std::str::from_utf8(source_bytes)
        .map_err(|e| err(format!("retained assembly source is not UTF-8: {e}")))?;
    let ast = if text.trim_start().starts_with(['{', '[']) {
        fs_ir::json::parse(text)
    } else {
        fs_ir::sexpr::parse(text)
    }
    .map_err(|e| err(format!("retained assembly parse failed: {e}")))?;
    let mut items = ast
        .items()
        .ok_or_else(|| err("assembly root must be a list".to_string()))?
        .to_vec();
    let mut changes = Vec::with_capacity(overrides.len());

    for (raw_name, raw_val) in overrides {
        let parts: Vec<&str> = raw_name.split('.').collect();
        let mut matched = 0usize;
        let mut old_str = String::new();
        let mut new_str = String::new();

        match parts.as_slice() {
            ["limit"] => {
                for clause in items.iter_mut().skip(2) {
                    if clause.head() == Some("requirement")
                        && let Some(sub) = clause.items().map(|s| s.to_vec())
                    {
                        let mut sub = sub;
                        for i in 2..sub.len().saturating_sub(1) {
                            if matches!(&sub[i].kind, NodeKind::Keyword(k) if k == "limit") {
                                old_str = print_ir_node(&sub[i + 1]);
                                let nv = parse_ir_value_node(raw_val, &sub[i + 1]).map_err(err)?;
                                new_str = print_ir_node(&nv);
                                sub[i + 1] = nv;
                                matched += 1;
                                break;
                            }
                        }
                        *clause = Node::synthetic(NodeKind::List(sub));
                        if matched == 1 {
                            break;
                        }
                    }
                }
            }
            ["requirement", req_name, "limit"] | ["limit", req_name] => {
                for clause in items.iter_mut().skip(2) {
                    if clause.head() == Some("requirement")
                        && let Some(sub) = clause.items().map(|s| s.to_vec())
                        && matches!(sub.get(1).map(|n| &n.kind), Some(NodeKind::Str(s)) if s == req_name)
                    {
                        let mut sub = sub;
                        for i in 2..sub.len().saturating_sub(1) {
                            if matches!(&sub[i].kind, NodeKind::Keyword(k) if k == "limit") {
                                old_str = print_ir_node(&sub[i + 1]);
                                let nv = parse_ir_value_node(raw_val, &sub[i + 1]).map_err(err)?;
                                new_str = print_ir_node(&nv);
                                sub[i + 1] = nv;
                                matched += 1;
                            }
                        }
                        *clause = Node::synthetic(NodeKind::List(sub));
                    }
                }
            }
            ["source", src_name] => {
                for clause in items.iter_mut().skip(2) {
                    if clause.head() == Some("source")
                        && let Some(sub) = clause.items().map(|s| s.to_vec())
                        && matches!(sub.get(1).map(|n| &n.kind), Some(NodeKind::Str(s)) if s == src_name)
                    {
                        let mut sub = sub;
                        for i in 2..sub.len().saturating_sub(1) {
                            if matches!(&sub[i].kind, NodeKind::Keyword(k) if k == "history")
                                && let Some(hist) = sub[i + 1].items().map(|s| s.to_vec())
                                && hist.len() == 2
                                && matches!(&hist[0].kind, NodeKind::Symbol(s) if s == "constant")
                            {
                                let mut hist = hist;
                                old_str = print_ir_node(&hist[1]);
                                let nv = parse_ir_value_node(raw_val, &hist[1]).map_err(err)?;
                                new_str = print_ir_node(&nv);
                                hist[1] = nv;
                                sub[i + 1] = Node::synthetic(NodeKind::List(hist));
                                matched += 1;
                            }
                        }
                        *clause = Node::synthetic(NodeKind::List(sub));
                    }
                }
            }
            [kind @ ("part" | "joint" | "interface" | "probe"), entity_name, field] => {
                for clause in items.iter_mut().skip(2) {
                    if clause.head() == Some(*kind)
                        && let Some(sub) = clause.items().map(|s| s.to_vec())
                        && matches!(sub.get(1).map(|n| &n.kind), Some(NodeKind::Str(s)) if s == entity_name)
                    {
                        let mut sub = sub;
                        for i in 2..sub.len().saturating_sub(1) {
                            if matches!(&sub[i].kind, NodeKind::Keyword(k) if k == field) {
                                old_str = print_ir_node(&sub[i + 1]);
                                let nv = parse_ir_value_node(raw_val, &sub[i + 1]).map_err(err)?;
                                new_str = print_ir_node(&nv);
                                sub[i + 1] = nv;
                                matched += 1;
                            }
                        }
                        *clause = Node::synthetic(NodeKind::List(sub));
                    }
                }
            }
            ["horizon"] | ["dt"] => {
                let field = parts[0];
                for clause in items.iter_mut().skip(2) {
                    if clause.head() == Some("time-plan")
                        && let Some(sub) = clause.items().map(|s| s.to_vec())
                    {
                        let mut sub = sub;
                        for i in 1..sub.len().saturating_sub(1) {
                            if matches!(&sub[i].kind, NodeKind::Keyword(k) if k == field) {
                                old_str = print_ir_node(&sub[i + 1]);
                                let nv = parse_ir_value_node(raw_val, &sub[i + 1]).map_err(err)?;
                                new_str = print_ir_node(&nv);
                                sub[i + 1] = nv;
                                matched += 1;
                            }
                        }
                        *clause = Node::synthetic(NodeKind::List(sub));
                    }
                }
            }
            ["seed"] => {
                for clause in items.iter_mut().skip(2) {
                    if clause.head() == Some("seed")
                        && let Some(sub) = clause.items().map(|s| s.to_vec())
                        && sub.len() == 2
                    {
                        let mut sub = sub;
                        old_str = print_ir_node(&sub[1]);
                        let nv = parse_ir_value_node(raw_val, &sub[1]).map_err(err)?;
                        new_str = print_ir_node(&nv);
                        sub[1] = nv;
                        matched += 1;
                        *clause = Node::synthetic(NodeKind::List(sub));
                    }
                }
            }
            ["wall"] => {
                for clause in items.iter_mut().skip(2) {
                    if clause.head() == Some("budget")
                        && let Some(sub) = clause.items().map(|s| s.to_vec())
                    {
                        let mut sub = sub;
                        for entry in sub.iter_mut().skip(1) {
                            if entry.head() == Some("wall")
                                && let Some(pair) = entry.items().map(|s| s.to_vec())
                                && pair.len() == 2
                            {
                                let mut pair = pair;
                                old_str = print_ir_node(&pair[1]);
                                let nv = parse_ir_value_node(raw_val, &pair[1]).map_err(err)?;
                                new_str = print_ir_node(&nv);
                                pair[1] = nv;
                                matched += 1;
                                *entry = Node::synthetic(NodeKind::List(pair));
                            }
                        }
                        *clause = Node::synthetic(NodeKind::List(sub));
                    }
                }
            }
            _ => {
                return Err(err(format!(
                    "unknown assembly `--set` target `{raw_name}`; use e.g. `source.<name>=...`, \
                     `joint.<name>.<field>=...`, `requirement.<name>.limit=...`, `limit=...`, `horizon=...`, `seed=...`"
                )));
            }
        }
        if matched == 0 {
            return Err(err(format!(
                "assembly `--set {raw_name}={raw_val}` matched no clause in the retained assembly"
            )));
        }
        changes.push(ForkInputChange {
            name: raw_name.clone(),
            old_value: old_str,
            new_value: new_str,
        });
    }

    let rebuilt = Node::synthetic(NodeKind::List(items));
    let canonical = fs_ir::sexpr::print_checked(&rebuilt)
        .map_err(|e| err(format!("forked assembly canonicalization failed: {e}")))?;
    Ok((canonical.into_bytes(), changes))
}

// ---------------------------------------------------------------------------
// 8. CLI handlers for `frankensim fork` and omitted `merge` refusal
// ---------------------------------------------------------------------------

/// Refusal returned when a caller invokes `frankensim merge`.
#[must_use]
pub(crate) fn merge_omitted_refusal(mode: OutputMode) -> CommandOutput {
    let diag = Diagnostic::new(
        "merge",
        "cli-merge-not-implemented",
        MERGE_OMITTED_NOTE,
        "keep each fork on its own branch and compare runs with `frankensim compare <parent> <fork> <ledger.db>`",
    );
    refusal(mode, exit::USAGE, &diag, None)
}

/// CLI entrypoint for `frankensim fork <run> [<ledger.db>] --set <name>=<value>...`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fork_run_path(
    parent_run_id: &str,
    ledger_path: Option<&Path>,
    overrides: &[(String, String)],
    extra_cards: &[(CardPackKind, PathBuf)],
    branch_name: Option<&str>,
    recompute_opts: RecomputeOptions,
    mode: OutputMode,
) -> CommandOutput {
    if overrides.is_empty() && extra_cards.is_empty() {
        let diag = Diagnostic::new(
            "fork",
            "cli-fork-no-overrides",
            "fork requires at least one `--set <name>=<value>` override or card-pack replacement",
            FORK_USAGE,
        )
        .with_subject(parent_run_id);
        return refusal(mode, exit::USAGE, &diag, None);
    }
    let (ledger, _dir) = match open_export_ledger("fork", parent_run_id, ledger_path, mode) {
        Ok(v) => v,
        Err(out) => return out,
    };

    // Detect whether parent_run_id is an assembly run or a thermal solve run.
    if let Some(asm_inputs) =
        crate::assembly_run::extract_assembly_inputs_from_ledger(&ledger, parent_run_id)
    {
        return fork_assembly_run(
            &ledger,
            parent_run_id,
            asm_inputs,
            overrides,
            extra_cards,
            branch_name,
            recompute_opts,
            mode,
        );
    }

    match crate::solve::extract_solve_inputs_from_ledger(&ledger, parent_run_id) {
        Ok(solve_inputs) => fork_thermal_solve(
            &ledger,
            parent_run_id,
            solve_inputs,
            overrides,
            extra_cards,
            branch_name,
            recompute_opts,
            mode,
        ),
        Err(err) => {
            let diag = Diagnostic::new("fork", err.code, err.what, err.fix)
                .with_subject(parent_run_id);
            refusal(mode, exit::REFUSED, &diag, None)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fork_thermal_solve(
    ledger: &Ledger,
    parent_run_id: &str,
    parent: crate::solve::ExtractedSolveInputs,
    overrides: &[(String, String)],
    extra_cards: &[(CardPackKind, PathBuf)],
    branch_name: Option<&str>,
    recompute_opts: RecomputeOptions,
    mode: OutputMode,
) -> CommandOutput {
    let (mutated_spec, mut changes) = match apply_project_overrides(&parent.project.spec, overrides)
    {
        Ok(v) => v,
        Err(diag) => return refusal(mode, exit::REFUSED, &diag, None),
    };
    let canonical_sexpr = match fs_project::print_sexpr(&mutated_spec) {
        Ok(s) => s,
        Err(e) => {
            let diag = Diagnostic::new(
                "fork",
                "cli-fork-print",
                format!("cannot canonicalize forked project: {e}"),
                FORK_USAGE,
            )
            .with_subject(parent_run_id);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let decoded = match fs_project::parse_sexpr(&canonical_sexpr) {
        Ok(d) => d,
        Err(e) => {
            let diag = Diagnostic::new(
                "fork",
                "cli-fork-reparse",
                format!("forked project failed canonical round-trip: {e}"),
                FORK_USAGE,
            )
            .with_subject(parent_run_id);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    // If geometry assignments changed, re-import from retained raw geometry bytes
    // so the new assignment report is produced cleanly without original disk paths.
    let child_project_hash = hash_bytes(decoded.canonical.as_bytes());
    let parent_import_key = solve_import_verify_key(&parent.project.spec);
    let child_import_key = solve_import_verify_key(&decoded.spec);
    if child_import_key != parent_import_key
        && let Err(diag) =
            crate::solve::reimport_retained_geometry_for_fork(ledger, &decoded.spec, &parent)
    {
        return refusal(mode, exit::REFUSED, &diag, None);
    }

    let cards = if extra_cards.is_empty() {
        parent.cards
    } else {
        let new_cards = match admit_card_packs(extra_cards, mode) {
            Ok(c) => c,
            Err(out) => return out,
        };
        changes.push(ForkInputChange {
            name: "card-packs".to_string(),
            old_value: parent.cards.root().to_hex()[..12].to_string(),
            new_value: new_cards.root().to_hex()[..12].to_string(),
        });
        new_cards
    };

    let child_run = SolveRunId::derive(&decoded, &cards).to_hex();
    // If child_run already completed in this ledger, allow returning cleanly after
    // ensuring fork lineage exists; otherwise run solve with recompute enabled.
    let mut progress = Vec::new();
    let outcome = match crate::solve::solve_project_with_recompute(
        &decoded,
        &cards,
        ledger,
        recompute_opts,
        &mut progress,
    ) {
        Ok(o) => o,
        Err(err) => {
            let code = if err.code == "cli-recompute-insufficient-slack" {
                exit::REFUSED
            } else {
                exit::REFUSED
            };
            let diag = Diagnostic::new("fork", err.code, err.what, err.fix)
                .with_subject(parent_run_id);
            return refusal(mode, code, &diag, None);
        }
    };

    let lineage = match record_fork_lineage(
        ledger,
        "solve",
        parent_run_id,
        &outcome.run,
        branch_name,
        &changes,
    ) {
        Ok(l) => l,
        Err(msg) => {
            let diag = Diagnostic::new("fork", "cli-fork-lineage", msg, FORK_USAGE)
                .with_subject(parent_run_id);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let _ = child_project_hash;
    let _ = child_run;
    render_fork_output("solve", &lineage, &outcome, mode)
}

#[allow(clippy::too_many_arguments)]
fn fork_assembly_run(
    ledger: &Ledger,
    parent_run_id: &str,
    parent: crate::assembly_run::ExtractedAssemblyInputs,
    overrides: &[(String, String)],
    extra_cards: &[(CardPackKind, PathBuf)],
    branch_name: Option<&str>,
    recompute_opts: RecomputeOptions,
    mode: OutputMode,
) -> CommandOutput {
    let (mutated_bytes, mut changes) = match apply_assembly_overrides(&parent.source_bytes, overrides)
    {
        Ok(v) => v,
        Err(diag) => return refusal(mode, exit::REFUSED, &diag, None),
    };
    let cards = if extra_cards.is_empty() {
        parent.cards
    } else {
        let new_cards = match admit_card_packs(extra_cards, mode) {
            Ok(c) => c,
            Err(out) => return out,
        };
        changes.push(ForkInputChange {
            name: "card-packs".to_string(),
            old_value: parent.cards.root().to_hex()[..12].to_string(),
            new_value: new_cards.root().to_hex()[..12].to_string(),
        });
        new_cards
    };

    let mut progress = Vec::new();
    let outcome = match crate::assembly_run::run_assembly_with_recompute(
        &mutated_bytes,
        &cards,
        parent.analysis,
        ledger,
        recompute_opts,
        &mut progress,
    ) {
        Ok(o) => o,
        Err(err) => {
            let diag = Diagnostic::new("fork", err.code, err.what, err.fix)
                .with_subject(parent_run_id);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    let lineage = match record_fork_lineage(
        ledger,
        "assembly",
        parent_run_id,
        &outcome.run,
        branch_name,
        &changes,
    ) {
        Ok(l) => l,
        Err(msg) => {
            let diag = Diagnostic::new("fork", "cli-fork-lineage", msg, FORK_USAGE)
                .with_subject(parent_run_id);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    render_fork_output("assembly", &lineage, &outcome, mode)
}

fn render_fork_output(
    pipeline: &str,
    lineage: &ForkLineageRecord,
    outcome: &SolveOutcome,
    mode: OutputMode,
) -> CommandOutput {
    let status = match outcome.status {
        SolveRunStatus::Completed => "ok",
        SolveRunStatus::BudgetExceeded { .. } => "budget_exceeded",
        SolveRunStatus::Cancelled => "cancelled",
    };
    let exit_code = match outcome.status {
        SolveRunStatus::Completed => exit::SUCCESS,
        SolveRunStatus::BudgetExceeded { .. } => exit::BUDGET,
        SolveRunStatus::Cancelled => exit::CANCELLED,
    };
    let stdout = match mode {
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"fork\",\"status\":");
            push_json_string(&mut out, status);
            out.push_str(",\"pipeline\":");
            push_json_string(&mut out, pipeline);
            out.push_str(",\"parent_run\":");
            push_json_string(&mut out, &lineage.parent_run);
            out.push_str(",\"run\":");
            push_json_string(&mut out, &outcome.run);
            let _ = write!(out, ",\"branch_id\":{},\"branch_name\":", lineage.branch_id);
            push_json_string(&mut out, &lineage.branch_name);
            out.push_str(",\"changed_inputs\":[");
            for (i, ov) in lineage.overrides.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str("{\"name\":");
                push_json_string(&mut out, &ov.name);
                out.push_str(",\"old\":");
                push_json_string(&mut out, &ov.old_value);
                out.push_str(",\"new\":");
                push_json_string(&mut out, &ov.new_value);
                out.push('}');
            }
            let _ = write!(out, "],\"stages_completed\":{}", outcome.stages.len());
            if let Some(rr) = &outcome.run_receipt {
                out.push_str(",\"run_receipt\":");
                push_json_string(&mut out, rr);
            }
            push_recompute_json_fields(&mut out, &outcome.recompute);
            out.push_str(",\"merge_note\":");
            push_json_string(&mut out, MERGE_OMITTED_NOTE);
            out.push_str("}\n");
            out
        }
        OutputMode::Text => {
            let mut out = format!(
                "status={status}\ncommand=fork\npipeline={pipeline}\nparent_run={}\nrun={}\nbranch_id={}\nbranch_name={}\n",
                lineage.parent_run,
                outcome.run,
                lineage.branch_id,
                escape_text(&lineage.branch_name),
            );
            for (i, ov) in lineage.overrides.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "changed_input.{i}={} {} -> {}",
                    escape_text(&ov.name),
                    escape_text(&ov.old_value),
                    escape_text(&ov.new_value),
                );
            }
            let _ = writeln!(out, "stages_completed={}", outcome.stages.len());
            out.push_str(&format_recompute_log_text(&outcome.recompute));
            out
        }
    };
    CommandOutput {
        exit_code,
        stdout,
        stderr: String::new(),
    }
}

/// Re-stamp top-level `"run"` (and optionally `"project_hash"`) JSON string
/// fields on a cached stage receipt so the receipt carries the new run's exact
/// identity while reusing every computed physical number bit-for-bit.
#[must_use]
pub(crate) fn restamp_receipt_binding(
    receipt_json: &str,
    new_run_hex: &str,
    new_project_hash_hex: Option<&str>,
) -> String {
    let mut out = replace_json_string_field(receipt_json, "\"run\":\"", new_run_hex);
    if let Some(proj) = new_project_hash_hex {
        out = replace_json_string_field(&out, "\"project_hash\":\"", proj);
    }
    out
}

fn replace_json_string_field(src: &str, prefix: &str, new_val: &str) -> String {
    let mut result = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(pos) = rest.find(prefix) {
        let value_start = pos + prefix.len();
        if let Some(end_rel) = rest[value_start..].find('"') {
            result.push_str(&rest[..value_start]);
            result.push_str(new_val);
            rest = &rest[value_start + end_rel..];
        } else {
            break;
        }
    }
    result.push_str(rest);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stage_computed_by_another_build_is_not_reused() {
        let ledger = Ledger::open(":memory:").expect("memory ledger");
        let key = hash_bytes(b"conduction-inputs-v1");
        let code =
            |build: &[u8]| code_version_hash_of(build, "solve", SOLVE_DRIVER_VERSION, "conduction");
        // Same commit, same file metadata, different enabled capability.
        let file = std::env::current_exe().and_then(std::fs::metadata).ok();
        let mut inputs = crate::version_info::current_build_inputs();
        assert_eq!(program_build(), build_key(&inputs, file.as_ref()));
        inputs.features.retain(|feature| feature != "sdf3-study");
        let older = code(&build_key(&inputs, file.as_ref()));
        inputs.features.push("sdf3-study".into());
        let newer = code(&build_key(&inputs, file.as_ref()));
        assert_ne!(older, newer);
        let run = "a".repeat(64);
        store_stage_entry(
            &ledger,
            "solve",
            "conduction",
            key,
            older,
            0.0,
            0.0,
            0.25,
            &run,
            b"by the older build",
            &[],
        )
        .expect("store");
        let look = |code| lookup_exact_stage(&ledger, "solve", "conduction", &key, &code, 0.0);
        assert!(matches!(look(older), ExactStageLookup::Hit { .. }));
        assert!(!matches!(look(newer), ExactStageLookup::Hit { .. }));
    }

    #[test]
    fn conduction_cache_never_scales_a_zero_or_nonlinear_reference_load() {
        let cards = CardPackSet::empty();
        let key = |spec: &ProjectSpec| {
            solve_conduction_keys(
                spec,
                &cards,
                &[],
                solve_material_resolve_key(spec, &cards),
                solve_flow_network_key(spec),
            )
            .exact_key
        };
        for source in [
            include_str!("../../../examples/heatsink-fan/heatsink-fan.fsim"),
            include_str!("../../../examples/heatsink-fan/heatsink-natural.fsim"),
        ] {
            let mut spec = fs_project::parse_sexpr_migrating(source).unwrap().decoded.spec;
            let original = key(&spec);
            spec.power.as_mut().unwrap()[0].watts.value = 0.0;
            let zero = key(&spec);
            assert_ne!(zero, original);
            spec.power.as_mut().unwrap()[0].watts.value = 0.001;
            assert_ne!(key(&spec), zero);
            spec.power.as_mut().unwrap()[0].watts.value = 3.01;
            assert_ne!(key(&spec), original);
        }
    }

    #[test]
    fn missing_error_evidence_never_creates_an_exact_hit() {
        let ledger = Ledger::open(":memory:").unwrap();
        let code = stage_code_version_hash("solve", SOLVE_DRIVER_VERSION, "conduction");
        let key = hash_bytes(b"unquantified");
        for missing in [f64::NAN, f64::INFINITY, -1.0] {
            for (error, tolerance) in [(missing, 1e-6), (0.0, missing)] {
                assert!(
                    store_stage_entry(
                        &ledger,
                        "solve",
                        "conduction",
                        key,
                        code,
                        error,
                        tolerance,
                        0.0,
                        &"c".repeat(64),
                        b"unquantified solution",
                        &[],
                    )
                    .is_err()
                );
                assert!(matches!(
                    lookup_exact_stage(&ledger, "solve", "conduction", &key, &code, 1e-6,),
                    ExactStageLookup::Miss
                ));
            }
        }
    }

    #[test]
    fn exact_lookup_detects_tolerance_tightening_and_artifact_corruption() {
        let ledger = Ledger::open(":memory:").expect("memory ledger");
        let code = stage_code_version_hash("solve", SOLVE_DRIVER_VERSION, "conduction");
        let input_key = hash_bytes(b"conduction-inputs-v1");
        let side_bytes = b"solution-field-bytes-v1";
        let side_put = ledger
            .put_artifact("conduction-solution", side_bytes, None)
            .expect("put side");
        let payload = b"cached-conduction-payload";
        let _ = store_stage_entry(
            &ledger,
            "solve",
            "conduction",
            input_key,
            code,
            1e-6,
            1e-5,
            0.25,
            &"a".repeat(64),
            payload,
            &[("conduction-solution".to_string(), side_put.hash, side_bytes)],
        )
        .expect("store entry");

        // 1. Exact hit at looser/equal tolerance succeeds with positive slack.
        match lookup_exact_stage(&ledger, "solve", "conduction", &input_key, &code, 1e-5) {
            ExactStageLookup::Hit { slack, payload_bytes, .. } => {
                assert!((slack - 9e-6).abs() < 1e-15);
                assert_eq!(unwrap_stage_payload(&payload_bytes).unwrap(), payload);
            }
            other => panic!("expected Hit, got {other:?}"),
        }

        // 2. Tightening tolerance past achieved_error returns ToleranceTightened.
        match lookup_exact_stage(&ledger, "solve", "conduction", &input_key, &code, 1e-7) {
            ExactStageLookup::ToleranceTightened { deficit } => {
                assert!((deficit - 9e-7).abs() < 1e-15);
            }
            other => panic!("expected ToleranceTightened, got {other:?}"),
        }

        // 3. Corrupting the retained side artifact fails closed as Corrupted.
        ledger
            .corrupt_artifact_for_test(&side_put.hash)
            .expect("corrupt side");
        match lookup_exact_stage(&ledger, "solve", "conduction", &input_key, &code, 1e-5) {
            ExactStageLookup::Corrupted { detail } => {
                assert!(detail.contains("integrity") || detail.contains("mismatch"), "{detail}");
            }
            other => panic!("expected Corrupted after tampering, got {other:?}"),
        }
    }

    #[test]
    fn slack_lookup_skips_within_margin_burns_slack_and_refuses_beyond_slack() {
        let ledger = Ledger::open(":memory:").expect("memory ledger");
        let code = stage_code_version_hash("solve", SOLVE_DRIVER_VERSION, "conduction");
        let exact_key_hash = hash_bytes(b"cond-exact-3w");
        let family_key_hash = hash_bytes(b"cond-family");
        let payload = b"cached-3w-conduction";
        let exact_key = store_stage_entry(
            &ledger,
            "solve",
            "conduction",
            exact_key_hash,
            code,
            1e-6,
            1e-6,
            0.40,
            &"b".repeat(64),
            payload,
            &[],
        )
        .expect("store exact");
        store_slack_candidate(
            &ledger,
            "solve",
            "conduction",
            &family_key_hash,
            SlackCandidateEntry {
                exact_key,
                recorded_by_run: "b".repeat(64),
                scalar_inputs: vec![("power_w".to_string(), 3.0)],
                sensitivities: vec![("power_w".to_string(), 3.1)],
                achieved_error: 1e-4,
                required_tolerance: 0.10,
                burned_slack: 0.0,
                unit: "K".to_string(),
            },
        )
        .expect("store family");

        // Small perturbation: ΔP = 0.01 W -> bound = 0.031 K < slack ~0.0999 K -> Skip!
        match lookup_slack_stage(
            &ledger,
            "solve",
            "conduction",
            &family_key_hash,
            &code,
            &[("power_w".to_string(), 3.01)],
            0.10,
            Some(1e-6),
        ) {
            SlackStageLookup::Skip {
                entry,
                payload_bytes,
                bound,
                slack_left,
                unit,
                certificate_row,
            } => {
                assert_eq!(entry.input_key_hash, exact_key_hash);
                assert_eq!(unwrap_stage_payload(&payload_bytes).unwrap(), payload);
                assert!(certificate_row.contains(r#""verdict":"skip""#));
                assert!((bound - 0.031).abs() < 1e-12);
                assert!(slack_left > 0.068 && slack_left < 0.070);
                assert_eq!(unit, "K");
            }
            other => panic!("expected slack Skip, got {other:?}"),
        }

        // Large perturbation: ΔP = 1.0 W -> bound = 3.1 K > slack -> InsufficientSlack!
        match lookup_slack_stage(
            &ledger,
            "solve",
            "conduction",
            &family_key_hash,
            &code,
            &[("power_w".to_string(), 4.0)],
            0.10,
            Some(1e-6),
        ) {
            SlackStageLookup::InsufficientSlack {
                bound,
                available_slack,
                unit,
                reason,
            } => {
                assert!((bound - 3.1).abs() < 1e-12);
                assert!((available_slack - (0.10 - 1e-4 - 0.031)).abs() < 1e-12);
                assert_eq!(unit, "K");
                assert_eq!(reason, "bound-exceeds-slack");
            }
            other => panic!("expected InsufficientSlack, got {other:?}"),
        }
    }

    #[test]
    fn fork_lineage_records_branch_and_resolves_forward_reverse_and_multihop() {
        let ledger = Ledger::open(":memory:").expect("memory ledger");
        let a = "1".repeat(64);
        let b = "2".repeat(64);
        let c = "3".repeat(64);
        let rec1 = record_fork_lineage(
            &ledger,
            "solve",
            &a,
            &b,
            None,
            &[ForkInputChange {
                name: "power".to_string(),
                old_value: "3 W".to_string(),
                new_value: "4 W".to_string(),
            }],
        )
        .expect("fork 1");
        assert!(rec1.branch_id > MAIN_BRANCH);
        let rec2 = record_fork_lineage(
            &ledger,
            "solve",
            &b,
            &c,
            None,
            &[ForkInputChange {
                name: "limit".to_string(),
                old_value: "353.15 K".to_string(),
                new_value: "360 K".to_string(),
            }],
        )
        .expect("fork 2");
        assert_eq!(rec2.parent_branch, rec1.branch_id);

        let rel_fwd = lookup_fork_lineage(&ledger, &a, &b).expect("a->b");
        assert!(rel_fwd.left_is_parent);
        assert_eq!(rel_fwd.changed_inputs.len(), 1);
        assert_eq!(rel_fwd.changed_inputs[0].name, "power");

        let rel_rev = lookup_fork_lineage(&ledger, &b, &a).expect("b->a");
        assert!(!rel_rev.left_is_parent);
        assert_eq!(rel_rev.changed_inputs[0].old_value, "4 W");
        assert_eq!(rel_rev.changed_inputs[0].new_value, "3 W");

        let rel_hop = lookup_fork_lineage(&ledger, &a, &c).expect("a->c");
        assert_eq!(rel_hop.changed_inputs.len(), 2);
        assert_eq!(rel_hop.changed_inputs[0].name, "power");
        assert_eq!(rel_hop.changed_inputs[1].name, "limit");
    }
}
