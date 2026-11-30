//! Deterministic committed JSONL grade ledger (`data/kitchens/grades/<family>/receipt.jsonl`).
//!
//! Serializes every grading run canonically with `grader_version`, SHA-256 digests of grader
//! identity, reference dataset, and holdout manifest, `render_git_sha`, host, command, metrics,
//! dual repeatability rulers, conservation residual audit, all 3 null-baseline margins, and a
//! trailing tamper-evident `receipt_sha256`.

use crate::holdout::ScenarioPartition;
use crate::json::{JsonValue, format_f64_canonical, json_string, parse_json};
use crate::nulls::NullBaselineKind;
use crate::ruler::{ConservationVerdict, GraderRefusal, MetricGrade};
use crate::sha256::sha256_hex;
use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// Schema identifier for Kitchen Ruler JSONL grade receipts.
pub const RECEIPT_SCHEMA: &str = "frankensim-kitchen-grade-receipt-v1";

/// Version string stamped into every receipt emitted by this crate.
pub const GRADER_VERSION: &str = "kitchengrade-1";

/// Qualification rung targeted by the graded run (`KQ0`–`KQ3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualificationTier {
    /// Builds, admits, and conserves (`< 1e-9` energy/mass defect).
    Kq0,
    /// ASTM / ASHRAE / USDA component oracle.
    Kq1,
    /// Held-out component food physics beating all 3 null baselines.
    Kq2,
    /// Blind held-out unseen-meal live kitchen parity beating all 3 null baselines.
    Kq3,
}

impl QualificationTier {
    /// Wire representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Kq0 => "KQ0",
            Self::Kq1 => "KQ1",
            Self::Kq2 => "KQ2",
            Self::Kq3 => "KQ3",
        }
    }

    /// Whether this qualification tier mandates evaluation strictly on locked holdout scenarios.
    #[must_use]
    pub const fn requires_holdout(self) -> bool {
        matches!(self, Self::Kq2 | Self::Kq3)
    }
}

/// Overall scenario grade verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GradeVerdict {
    /// Verified inside strict repeat-trial repeatability, KQ0 conserved, beating all 3 nulls.
    VerifiedInside,
    /// Verified inside cross-load/day loose repeatability, KQ0 conserved, beating all 3 nulls.
    VerifiedLooseOnly,
    /// Physical error fell outside the repeatability ruler(s).
    Outside,
    /// No repeatability ruler was supplied (honest ungraded status, never verified).
    NoRuler,
    /// Candidate failed to strictly beat all three mandatory null baselines.
    FailedNullBaseline,
    /// Candidate violated the `KQ0` energy/mass/elemental conservation residual ceiling.
    ConservationFailed,
    /// Grader refused the run due to sensor/holdout/normalization/input violation (RED).
    Refused,
}

impl GradeVerdict {
    /// Canonical wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VerifiedInside => "verified-inside",
            Self::VerifiedLooseOnly => "verified-loose-only",
            Self::Outside => "outside",
            Self::NoRuler => "no-ruler",
            Self::FailedNullBaseline => "failed-null-baseline",
            Self::ConservationFailed => "conservation-failed",
            Self::Refused => "refused",
        }
    }

    /// True iff this verdict earned a verified grade (`VerifiedInside` or `VerifiedLooseOnly`).
    #[must_use]
    pub const fn is_verified(self) -> bool {
        matches!(self, Self::VerifiedInside | Self::VerifiedLooseOnly)
    }
}

/// Comparison of candidate against one mandatory null baseline.
#[derive(Debug, Clone, PartialEq)]
pub struct NullMargin {
    /// Which null baseline.
    pub kind: NullBaselineKind,
    /// Null baseline primary metric error.
    pub null_primary_error: f64,
    /// Candidate primary metric error.
    pub candidate_primary_error: f64,
    /// Positive margin means candidate beat the null on the primary metric (`null - candidate`).
    pub primary_margin: f64,
    /// Null baseline normalized composite error across all graded metrics.
    pub null_composite_error: f64,
    /// Candidate normalized composite error across all graded metrics.
    pub candidate_composite_error: f64,
    /// Positive margin means candidate beat the null on normalized composite error.
    pub composite_margin: f64,
    /// True strictly iff candidate beat this null on BOTH primary and composite error.
    pub beaten: bool,
}

/// Complete three-null comparison summary.
#[derive(Debug, Clone, PartialEq)]
pub struct NullBaselineSummary {
    /// Null-1 (`static-nameplate`).
    pub static_nameplate: NullMargin,
    /// Null-2 (`lumped-const-h`).
    pub lumped_const_h: NullMargin,
    /// Null-3 (`fldt-stub-v0`).
    pub fldt_stub_v0: NullMargin,
    /// True iff all three mandatory null baselines were strictly beaten.
    pub beats_all_three: bool,
}

/// Provenance context attached to a grade receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradeProvenance {
    /// Commercial kitchen appliance/process family slug.
    pub family: String,
    /// Scenario ID matching `holdout-manifest.json`.
    pub scenario_id: String,
    /// Scenario partition (`calibration` or `holdout`).
    pub partition: ScenarioPartition,
    /// Target qualification rung.
    pub qualification_tier: QualificationTier,
    /// SHA-256 hex digest of grader binary/scripts identity.
    pub grader_sha256: String,
    /// SHA-256 hex digest of immutable reference dataset bytes.
    pub reference_sha256: String,
    /// SHA-256 hex digest of `holdout-manifest.json`.
    pub holdout_manifest_sha256: String,
    /// Git commit SHA of the simulation render being graded.
    pub render_git_sha: String,
    /// Host identifier (anonymized or machine hash, never secret paths).
    pub host: String,
    /// Exact command arguments that produced this grade.
    pub command: Vec<String>,
}

/// Full tamper-evident grade receipt emitted as one JSONL line.
#[derive(Debug, Clone, PartialEq)]
pub struct GradeReceipt {
    /// Provenance metadata.
    pub provenance: GradeProvenance,
    /// Final verdict.
    pub verdict: GradeVerdict,
    /// Explicit red grader refusals (empty when unrefused).
    pub refusals: Vec<GraderRefusal>,
    /// Conservation residual ruler evaluation (if inputs were finite).
    pub conservation: Option<ConservationVerdict>,
    /// Per-metric physical observable errors and dual-ruler verdicts.
    pub metrics: Vec<MetricGrade>,
    /// Mandatory three-null baseline comparison (if evaluation ran).
    pub null_baselines: Option<NullBaselineSummary>,
    /// Deterministic SHA-256 over the canonical receipt payload (excluding this field).
    pub receipt_sha256: String,
}

fn render_opt_f64(val: Option<f64>) -> Result<String, String> {
    match val {
        Some(v) => format_f64_canonical(v),
        None => Ok("null".to_string()),
    }
}

fn render_null_margin(m: &NullMargin) -> Result<String, String> {
    Ok(format!(
        "{{\"null_primary_error\":{},\"candidate_primary_error\":{},\"primary_margin\":{},\
         \"null_composite_error\":{},\"candidate_composite_error\":{},\"composite_margin\":{},\
         \"beaten\":{}}}",
        format_f64_canonical(m.null_primary_error)?,
        format_f64_canonical(m.candidate_primary_error)?,
        format_f64_canonical(m.primary_margin)?,
        format_f64_canonical(m.null_composite_error)?,
        format_f64_canonical(m.candidate_composite_error)?,
        format_f64_canonical(m.composite_margin)?,
        m.beaten,
    ))
}

impl GradeReceipt {
    /// Build canonical receipt payload JSON (excluding `"receipt_sha256"`).
    #[allow(clippy::too_many_lines)]
    pub fn canonical_body_json(&self) -> Result<String, String> {
        let mut out = String::new();
        out.push('{');
        out.push_str("\"schema\":");
        out.push_str(&json_string(RECEIPT_SCHEMA));
        out.push_str(",\"grader_version\":");
        out.push_str(&json_string(GRADER_VERSION));
        out.push_str(",\"family\":");
        out.push_str(&json_string(&self.provenance.family));
        out.push_str(",\"scenario_id\":");
        out.push_str(&json_string(&self.provenance.scenario_id));
        out.push_str(",\"partition\":");
        out.push_str(&json_string(self.provenance.partition.as_str()));
        out.push_str(",\"qualification_tier\":");
        out.push_str(&json_string(self.provenance.qualification_tier.as_str()));
        out.push_str(",\"grader_sha256\":");
        out.push_str(&json_string(&self.provenance.grader_sha256));
        out.push_str(",\"reference_sha256\":");
        out.push_str(&json_string(&self.provenance.reference_sha256));
        out.push_str(",\"holdout_manifest_sha256\":");
        out.push_str(&json_string(&self.provenance.holdout_manifest_sha256));
        out.push_str(",\"render_git_sha\":");
        out.push_str(&json_string(&self.provenance.render_git_sha));
        out.push_str(",\"host\":");
        out.push_str(&json_string(&self.provenance.host));
        out.push_str(",\"command\":[");
        for (i, arg) in self.provenance.command.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&json_string(arg));
        }
        out.push_str("],\"verdict\":");
        out.push_str(&json_string(self.verdict.as_str()));

        out.push_str(",\"refusals\":[");
        for (i, r) in self.refusals.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"code\":");
            out.push_str(&json_string(r.code.as_str()));
            out.push_str(",\"detail\":");
            out.push_str(&json_string(&r.detail));
            out.push('}');
        }
        out.push(']');

        out.push_str(",\"conservation\":");
        match &self.conservation {
            Some(c) => {
                let _ = write!(
                    out,
                    "{{\"energy_residual_rel\":{},\"mass_residual_rel\":{},\
                     \"elemental_residual_rel\":{},\"kq0_limit\":{},\"passed\":{}}}",
                    format_f64_canonical(c.energy_residual_rel)?,
                    format_f64_canonical(c.mass_residual_rel)?,
                    render_opt_f64(c.elemental_residual_rel)?,
                    format_f64_canonical(c.kq0_limit)?,
                    c.passed,
                );
            }
            None => out.push_str("null"),
        }

        out.push_str(",\"metrics\":[");
        for (i, m) in self.metrics.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"name\":{},\"unit\":{},\"candidate_error\":{},\"strict_ruler\":{},\
                 \"loose_ruler\":{},\"ruler_verdict\":{}}}",
                json_string(m.metric.as_str()),
                json_string(m.metric.error_unit()),
                format_f64_canonical(m.candidate_error)?,
                render_opt_f64(m.ruler.strict_bound)?,
                render_opt_f64(m.ruler.loose_bound)?,
                json_string(m.verdict.as_str()),
            );
        }
        out.push(']');

        out.push_str(",\"null_baselines\":");
        match &self.null_baselines {
            Some(nb) => {
                let _ = write!(
                    out,
                    "{{\"static_nameplate\":{},\"lumped_const_h\":{},\"fldt_stub_v0\":{},\
                     \"beats_all_three\":{}}}",
                    render_null_margin(&nb.static_nameplate)?,
                    render_null_margin(&nb.lumped_const_h)?,
                    render_null_margin(&nb.fldt_stub_v0)?,
                    nb.beats_all_three,
                );
            }
            None => out.push_str("null"),
        }
        out.push('}');
        Ok(out)
    }

    /// Compute and stamp the canonical `receipt_sha256` field.
    pub fn seal(&mut self) -> Result<(), String> {
        let body = self.canonical_body_json()?;
        self.receipt_sha256 = sha256_hex(body.as_bytes());
        Ok(())
    }

    /// Serialize this receipt as one single-line deterministic JSONL record.
    pub fn to_jsonl_line(&self) -> Result<String, String> {
        let body = self.canonical_body_json()?;
        let digest = sha256_hex(body.as_bytes());
        if !self.receipt_sha256.is_empty() && self.receipt_sha256 != digest {
            return Err(format!(
                "receipt_sha256 mismatch: stored {} != computed {digest}",
                self.receipt_sha256
            ));
        }
        // Insert trailing `"receipt_sha256"` right before closing brace for deterministic parsing.
        let prefix = body.strip_suffix('}').ok_or_else(|| {
            "internal error: canonical JSON body missing closing brace".to_string()
        })?;
        Ok(format!(
            "{prefix},\"receipt_sha256\":{}}}",
            json_string(&digest)
        ))
    }
}

/// Resolve the standard committed ledger path `data/kitchens/grades/<family>/receipt.jsonl`.
pub fn default_ledger_path(repo_root: &Path, family: &str) -> Result<PathBuf, String> {
    if family.is_empty()
        || !family
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return Err(format!(
            "invalid kitchen family slug {family:?}; must be non-empty lowercase ASCII/digits/hyphens"
        ));
    }
    Ok(repo_root
        .join("data")
        .join("kitchens")
        .join("grades")
        .join(family)
        .join("receipt.jsonl"))
}

/// Append a sealed deterministic receipt line to a JSONL ledger file (creating parents if needed).
pub fn append_receipt_jsonl(ledger_path: &Path, receipt: &GradeReceipt) -> Result<String, String> {
    let line = receipt.to_jsonl_line()?;
    if let Some(parent) = ledger_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            format!(
                "failed to create ledger directory {}: {e}",
                parent.display()
            )
        })?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(ledger_path)
        .map_err(|e| format!("failed to open ledger {}: {e}", ledger_path.display()))?;
    writeln!(file, "{line}")
        .map_err(|e| format!("failed to write ledger {}: {e}", ledger_path.display()))?;
    file.sync_all()
        .map_err(|e| format!("failed to sync ledger {}: {e}", ledger_path.display()))?;
    Ok(line)
}

/// Verify every line of a committed JSONL grade ledger for schema integrity and SHA-256 tamper
/// resistance. Returns the number of verified lines.
pub fn verify_ledger_jsonl(content: &str) -> Result<usize, String> {
    let mut count = 0usize;
    for (idx, raw) in content.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let parsed = parse_json(line).map_err(|e| format!("ledger line {line_no}: {e}"))?;
        let map = parsed
            .as_object()
            .ok_or_else(|| format!("ledger line {line_no}: expected JSON object"))?;
        match map.get("schema").and_then(JsonValue::as_str) {
            Some(RECEIPT_SCHEMA) => {}
            other => {
                return Err(format!(
                    "ledger line {line_no}: unexpected schema {other:?}, expected {RECEIPT_SCHEMA:?}"
                ));
            }
        }
        let recorded_sha = map
            .get("receipt_sha256")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("ledger line {line_no}: missing string \"receipt_sha256\""))?;

        let suffix = format!(",\"receipt_sha256\":\"{recorded_sha}\"}}");
        let Some(prefix) = line.strip_suffix(&suffix) else {
            return Err(format!(
                "ledger line {line_no}: non-canonical trailing receipt_sha256 framing"
            ));
        };
        let reconstructed_body = format!("{prefix}}}");
        let recomputed = sha256_hex(reconstructed_body.as_bytes());
        if recomputed != recorded_sha {
            return Err(format!(
                "ledger line {line_no}: SHA-256 tamper detected (recorded {recorded_sha} != recomputed {recomputed})"
            ));
        }
        count += 1;
    }
    if count == 0 {
        return Err("ledger contains zero receipt lines".to_string());
    }
    Ok(count)
}
