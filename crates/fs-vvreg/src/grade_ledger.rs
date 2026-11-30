//! Committed instrument grade ledger and held-out note split validator
//! (bead `frankensim-rc-1109-root-3gc12.12.4`).
//!
//! Reads and validates `data/instruments/grade-ledger.jsonl`
//! (`frankensim.instrument-grade-ledger.v1`) and
//! `data/instruments/held-out-notes.json`
//! (`frankensim.instrument-held-out-splits.v1`), recomputes every measure's
//! ruler maximum, loose/strict verdict, and per-row tally directly from raw
//! numbers, enforces >= 25% held-out note coverage per multi-note family, and
//! derives family badges with separate tuned-set and held-out scores plus
//! kept/superseded/dropped variant counts.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Repository-relative path to the committed JSONL grade ledger.
pub const GRADE_LEDGER_LOCATOR: &str = "data/instruments/grade-ledger.jsonl";
/// Repository-relative path to the committed per-family held-out note splits.
pub const HELD_OUT_SPLITS_LOCATOR: &str = "data/instruments/held-out-notes.json";
/// Expected schema identifier on every JSONL ledger row.
pub const GRADE_LEDGER_SCHEMA: &str = "frankensim.instrument-grade-ledger.v1";
/// Expected schema identifier on the held-out split manifest.
pub const HELD_OUT_SPLITS_SCHEMA: &str = "frankensim.instrument-held-out-splits.v1";
/// Minimum required fraction of held-out notes on families with at least 2 graded notes.
pub const MIN_HELD_OUT_FRACTION: f64 = 0.25;

/// Evaluation split assignment for one note.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NoteSplit {
    /// Note in the development / tuned set.
    Tuned,
    /// Note held out from variant selection.
    HeldOut,
}

impl NoteSplit {
    /// Canonical JSON spelling.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Tuned => "tuned",
            Self::HeldOut => "held_out",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "tuned" => Some(Self::Tuned),
            "held_out" => Some(Self::HeldOut),
            _ => None,
        }
    }
}

/// Disposition of a graded variant row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum VariantStatus {
    /// Active current render counted in family summaries.
    Kept,
    /// Earlier render replaced by a newer kept render.
    Superseded,
    /// Explicitly rejected variant retained for auditability.
    Dropped,
}

impl VariantStatus {
    /// Canonical JSON spelling.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Kept => "kept",
            Self::Superseded => "superseded",
            Self::Dropped => "dropped",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "kept" => Some(Self::Kept),
            "superseded" => Some(Self::Superseded),
            "dropped" => Some(Self::Dropped),
            _ => None,
        }
    }
}

/// Family badge derived solely from committed grade-ledger rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FamilyBadge {
    /// Outside the real spread (< 50% inside on loose or strict ruler).
    Off,
    /// Partly inside (>= 50% inside, at least one outside).
    Mixed,
    /// Every ruled measure inside the real spread.
    Close,
    /// No ruled measures on graded notes.
    Ungraded,
}

impl FamilyBadge {
    /// Canonical slug matching `apps/instrument-explorer`.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Mixed => "mixed",
            Self::Close => "close",
            Self::Ungraded => "ungraded",
        }
    }

    /// Compute canonical badge from graded note count and loose/strict measure counts.
    #[must_use]
    pub fn from_counts(
        notes: usize,
        loose_inside: usize,
        loose_outside: usize,
        strict_inside: usize,
        strict_outside: usize,
    ) -> Self {
        if notes == 0 || (loose_inside + loose_outside) == 0 {
            return Self::Ungraded;
        }
        let level = |inside: usize, outside: usize| -> Self {
            if outside == 0 {
                Self::Close
            } else if inside >= outside {
                Self::Mixed
            } else {
                Self::Off
            }
        };
        let loose = level(loose_inside, loose_outside);
        if strict_inside + strict_outside > 0 {
            let strict = level(strict_inside, strict_outside);
            if strict < loose { strict } else { loose }
        } else {
            loose
        }
    }
}

/// One ruler-bucket tally (loose or strict).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RulerBucket {
    /// Number of measures inside the real-vs-real ruler.
    pub inside: usize,
    /// Number of measures outside the real-vs-real ruler.
    pub outside: usize,
    /// Number of applicable measures without a ruler.
    pub no_ruler: usize,
}

/// Per-row measure tally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RowTally {
    /// Count of applicable measured metrics.
    pub measures: usize,
    /// Loose real-vs-real ruler counts.
    pub loose: RulerBucket,
    /// Strict same-note ruler counts.
    pub strict: RulerBucket,
}

/// One graded measure inside a ledger row.
#[derive(Debug, Clone, PartialEq)]
pub struct GradeMeasure {
    /// Metric identifier (e.g. `"spec_db"`).
    pub id: String,
    /// Unit string.
    pub unit: String,
    /// Simulation-vs-recording gap, if applicable.
    pub gap: Option<f64>,
    /// Loose real-vs-real distances.
    pub ruler_values: Vec<f64>,
    /// Strict same-note real-vs-real distances.
    pub ruler_strict_values: Vec<f64>,
    /// Largest loose real-vs-real distance.
    pub ruler_max: Option<f64>,
    /// Largest strict real-vs-real distance.
    pub ruler_strict_max: Option<f64>,
    /// Whether `gap <= ruler_max`.
    pub inside_loose: Option<bool>,
    /// Whether `gap <= ruler_strict_max`.
    pub inside_strict: Option<bool>,
    /// Optional non-applicability reason (e.g. unvoiced pitch metrics).
    pub not_applicable: Option<String>,
}

/// One validated row of `data/instruments/grade-ledger.jsonl`.
#[derive(Debug, Clone, PartialEq)]
pub struct GradeLedgerRow {
    /// Unique deterministic row identifier (`family/note_id/variant_id`).
    pub row_id: String,
    /// Instrument family slug.
    pub family: String,
    /// Note identifier within the family.
    pub note_id: String,
    /// Musical note name.
    pub note: String,
    /// Dynamic marking, if present.
    pub dynamic: Option<String>,
    /// Tuned vs held-out split.
    pub split: NoteSplit,
    /// Kept, superseded, or dropped variant status.
    pub variant_status: VariantStatus,
    /// Variant identifier (`"current"` or `"superseded-<UTC>"`).
    pub variant_id: String,
    /// UTC grading timestamp.
    pub graded_utc: String,
    /// Optional UTC rendering timestamp.
    pub rendered_utc: Option<String>,
    /// Git commit SHA of the render.
    pub commit: String,
    /// SHA-256 of the family's description files.
    pub description_hash: String,
    /// Map of card paths to SHA-256 digests.
    pub card_hashes: BTreeMap<String, String>,
    /// Binary identity (`<engine>@<commit>`).
    pub binary_id: String,
    /// Grader version string (`decompose-N/instrgrade-M`).
    pub grader_version: String,
    /// Reference recording identifier, if present.
    pub reference_id: Option<String>,
    /// Individual graded measures.
    pub measures: Vec<GradeMeasure>,
    /// Recomputed tally for this row.
    pub tally: RowTally,
}

/// Per-family held-out note declaration from `data/instruments/held-out-notes.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilySplitSpec {
    /// Number of currently graded notes in the family.
    pub graded_note_count: usize,
    /// Tuned-set note IDs.
    pub tuned: BTreeSet<String>,
    /// Held-out note IDs.
    pub held_out: BTreeSet<String>,
    /// Pre-declared future held-out note IDs (for 1-note families).
    pub predeclared_future_held_out: BTreeSet<String>,
}

/// Parsed held-out split manifest.
#[derive(Debug, Clone, PartialEq)]
pub struct HeldOutSplits {
    /// Declared minimum held-out fraction.
    pub min_held_out_fraction: f64,
    /// Per-family split declarations keyed by family slug.
    pub families: BTreeMap<String, FamilySplitSpec>,
}

/// Aggregated tally and badge for a slice of notes (all, tuned, or held-out).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitSummary {
    /// Number of kept graded notes in this slice.
    pub notes: usize,
    /// Loose inside measures.
    pub inside: usize,
    /// Loose outside measures.
    pub outside: usize,
    /// Strict inside measures.
    pub strict_inside: usize,
    /// Strict outside measures.
    pub strict_outside: usize,
    /// Badge derived solely from this slice's counts.
    pub badge: FamilyBadge,
}

/// Complete capability/site summary for one instrument family derived from the ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyGradeSummary {
    /// Family slug.
    pub family: String,
    /// Overall family badge computed from kept rows.
    pub badge: FamilyBadge,
    /// Combined kept-row summary.
    pub all: SplitSummary,
    /// Tuned-set kept-row summary.
    pub tuned: SplitSummary,
    /// Held-out-set kept-row summary.
    pub held_out: SplitSummary,
    /// Count of kept rows.
    pub variants_kept: usize,
    /// Count of superseded variant rows.
    pub variants_superseded: usize,
    /// Count of dropped variant rows.
    pub variants_dropped: usize,
    /// Distinct grader versions observed on this family.
    pub grader_versions: BTreeSet<String>,
}

/// Validation or parse refusal for the grade ledger or held-out split manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradeLedgerError {
    /// 1-based line number (`0` for whole-file / JSON document errors).
    pub line: usize,
    /// Human-readable refusal detail.
    pub detail: String,
}

impl fmt::Display for GradeLedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line > 0 {
            write!(f, "grade-ledger line {}: {}", self.line, self.detail)
        } else {
            write!(f, "grade-ledger: {}", self.detail)
        }
    }
}

impl std::error::Error for GradeLedgerError {}

fn err(line: usize, detail: impl Into<String>) -> GradeLedgerError {
    GradeLedgerError {
        line,
        detail: detail.into(),
    }
}

/// Parse and validate `data/instruments/held-out-notes.json`.
pub fn parse_held_out_splits(text: &str) -> Result<HeldOutSplits, GradeLedgerError> {
    let val = parse_json(text).map_err(|e| err(0, e))?;
    let root = val
        .as_object()
        .ok_or_else(|| err(0, "held-out splits root must be a JSON object"))?;
    let schema = req_str(root, "schema", 0)?;
    if schema != HELD_OUT_SPLITS_SCHEMA {
        return Err(err(
            0,
            format!("unexpected held-out splits schema `{schema}`"),
        ));
    }
    let min_frac = root
        .get("min_held_out_fraction")
        .and_then(JsonVal::as_f64)
        .ok_or_else(|| err(0, "missing numeric `min_held_out_fraction`"))?;
    if !(min_frac.is_finite() && min_frac >= MIN_HELD_OUT_FRACTION) {
        return Err(err(
            0,
            format!("min_held_out_fraction {min_frac} must be >= {MIN_HELD_OUT_FRACTION}"),
        ));
    }
    let fam_map = root
        .get("families")
        .and_then(JsonVal::as_object)
        .ok_or_else(|| err(0, "missing object `families`"))?;
    let mut families = BTreeMap::new();
    for (fam, fval) in fam_map {
        let fobj = fval
            .as_object()
            .ok_or_else(|| err(0, format!("families.{fam} must be an object")))?;
        let graded_note_count = req_usize(fobj, "graded_note_count", 0)?;
        let tuned = req_string_set(fobj, "tuned", 0)?;
        let held_out = req_string_set(fobj, "held_out", 0)?;
        let predeclared_future_held_out = req_string_set(fobj, "predeclared_future_held_out", 0)?;
        if !tuned.is_disjoint(&held_out) {
            return Err(err(
                0,
                format!("family `{fam}` has overlapping tuned and held_out notes"),
            ));
        }
        let total = tuned.len() + held_out.len();
        if total != graded_note_count {
            return Err(err(
                0,
                format!(
                    "family `{fam}` graded_note_count ({graded_note_count}) != tuned+held_out ({total})"
                ),
            ));
        }
        if total >= 2 && held_out.len().saturating_mul(4) < total {
            return Err(err(
                0,
                format!(
                    "family `{fam}` held_out share {}/{total} is below {MIN_HELD_OUT_FRACTION}",
                    held_out.len()
                ),
            ));
        }
        families.insert(
            fam.clone(),
            FamilySplitSpec {
                graded_note_count,
                tuned,
                held_out,
                predeclared_future_held_out,
            },
        );
    }
    Ok(HeldOutSplits {
        min_held_out_fraction: min_frac,
        families,
    })
}

/// Parse and fail-closed validate `data/instruments/grade-ledger.jsonl` against
/// `splits` (checking schema, uniqueness, split consistency, and exact metric
/// verdict + tally recomputation).
pub fn parse_grade_ledger(
    jsonl: &str,
    splits: &HeldOutSplits,
) -> Result<Vec<GradeLedgerRow>, GradeLedgerError> {
    let mut rows = Vec::new();
    let mut seen_row_ids = BTreeSet::new();
    let mut seen_kept = BTreeSet::new();

    for (idx, raw_line) in jsonl.lines().enumerate() {
        let line_no = idx + 1;
        if raw_line.trim().is_empty() {
            continue;
        }
        let val = parse_json(raw_line).map_err(|e| err(line_no, e))?;
        let obj = val
            .as_object()
            .ok_or_else(|| err(line_no, "row must be a JSON object"))?;

        let schema = req_str(obj, "schema", line_no)?;
        if schema != GRADE_LEDGER_SCHEMA {
            return Err(err(line_no, format!("bad schema `{schema}`")));
        }

        let row_id = req_nonempty_str(obj, "row_id", line_no)?;
        if !seen_row_ids.insert(row_id.clone()) {
            return Err(err(line_no, format!("duplicate row_id `{row_id}`")));
        }
        let family = req_nonempty_str(obj, "family", line_no)?;
        let note_id = req_nonempty_str(obj, "note_id", line_no)?;
        let note = req_nonempty_str(obj, "note", line_no)?;
        let dynamic = opt_str(obj, "dynamic", line_no)?;
        let split_str = req_nonempty_str(obj, "split", line_no)?;
        let split = NoteSplit::parse(&split_str)
            .ok_or_else(|| err(line_no, format!("invalid split `{split_str}`")))?;
        let status_str = req_nonempty_str(obj, "variant_status", line_no)?;
        let variant_status = VariantStatus::parse(&status_str)
            .ok_or_else(|| err(line_no, format!("invalid variant_status `{status_str}`")))?;
        let variant_id = req_nonempty_str(obj, "variant_id", line_no)?;
        let graded_utc = req_nonempty_str(obj, "graded_utc", line_no)?;
        let rendered_utc = opt_str(obj, "rendered_utc", line_no)?;
        let commit = req_nonempty_str(obj, "commit", line_no)?;
        let description_hash = req_nonempty_str(obj, "description_hash", line_no)?;
        let binary_id = req_nonempty_str(obj, "binary_id", line_no)?;
        let grader_version = req_nonempty_str(obj, "grader_version", line_no)?;
        let reference_id = opt_str(obj, "reference_id", line_no)?;

        let card_obj = obj
            .get("card_hashes")
            .and_then(JsonVal::as_object)
            .ok_or_else(|| err(line_no, "missing object `card_hashes`"))?;
        let mut card_hashes = BTreeMap::new();
        for (k, v) in card_obj {
            let s = v
                .as_str()
                .ok_or_else(|| err(line_no, format!("card_hashes[{k}] must be a string")))?;
            if s.trim().is_empty() {
                return Err(err(line_no, format!("card_hashes[{k}] must be non-empty")));
            }
            card_hashes.insert(k.clone(), s.to_owned());
        }

        // Cross-check split assignment against held-out-notes.json.
        let fam_split = splits.families.get(&family).ok_or_else(|| {
            err(
                line_no,
                format!("family `{family}` missing from held-out split manifest"),
            )
        })?;
        let expected_split = if fam_split.held_out.contains(&note_id) {
            NoteSplit::HeldOut
        } else if fam_split.tuned.contains(&note_id) {
            NoteSplit::Tuned
        } else {
            return Err(err(
                line_no,
                format!("note `{family}/{note_id}` absent from held-out split manifest"),
            ));
        };
        if split != expected_split {
            return Err(err(
                line_no,
                format!(
                    "split mismatch for `{family}/{note_id}`: ledger={} vs splits={}",
                    split.tag(),
                    expected_split.tag()
                ),
            ));
        }

        if variant_status == VariantStatus::Kept
            && !seen_kept.insert((family.clone(), note_id.clone()))
        {
            return Err(err(
                line_no,
                format!("duplicate kept row for `{family}/{note_id}`"),
            ));
        }

        let raw_measures = obj
            .get("measures")
            .and_then(JsonVal::as_array)
            .ok_or_else(|| err(line_no, "missing array `measures`"))?;
        if raw_measures.is_empty() {
            return Err(err(line_no, "`measures` must be non-empty"));
        }

        let mut measures = Vec::with_capacity(raw_measures.len());
        let mut seen_measure_ids = BTreeSet::new();
        let mut computed_tally = RowTally::default();
        for mval in raw_measures {
            let mobj = mval
                .as_object()
                .ok_or_else(|| err(line_no, "measure entry must be an object"))?;
            let id = req_nonempty_str(mobj, "id", line_no)?;
            if !seen_measure_ids.insert(id.clone()) {
                return Err(err(line_no, format!("duplicate measure id `{id}`")));
            }
            let unit = req_str(mobj, "unit", line_no)?.to_owned();
            let not_applicable = opt_str(mobj, "not_applicable", line_no)?;
            let gap = opt_f64(mobj, "gap", line_no)?;
            if let Some(g) = gap
                && g < 0.0
            {
                return Err(err(line_no, format!("measure `{id}` has negative gap {g}")));
            }
            let ruler_values = req_nonneg_f64_vec(mobj, "ruler_values", line_no)?;
            let ruler_strict_values = req_nonneg_f64_vec(mobj, "ruler_strict_values", line_no)?;
            let ruler_max = opt_f64(mobj, "ruler_max", line_no)?;
            let ruler_strict_max = opt_f64(mobj, "ruler_strict_max", line_no)?;
            let inside_loose = opt_bool(mobj, "inside_loose", line_no)?;
            let inside_strict = opt_bool(mobj, "inside_strict", line_no)?;

            let exp_max = max_finite(&ruler_values);
            let exp_smax = max_finite(&ruler_strict_values);
            if !opt_f64_eq(ruler_max, exp_max) {
                return Err(err(
                    line_no,
                    format!("measure `{id}` ruler_max {ruler_max:?} != computed {exp_max:?}"),
                ));
            }
            if !opt_f64_eq(ruler_strict_max, exp_smax) {
                return Err(err(
                    line_no,
                    format!(
                        "measure `{id}` ruler_strict_max {ruler_strict_max:?} != computed {exp_smax:?}"
                    ),
                ));
            }
            let exp_in_loose = if not_applicable.is_some() {
                None
            } else {
                match (gap, exp_max) {
                    (Some(g), Some(rm)) => Some(g <= rm),
                    _ => None,
                }
            };
            let exp_in_strict = if not_applicable.is_some() {
                None
            } else {
                match (gap, exp_smax) {
                    (Some(g), Some(sm)) => Some(g <= sm),
                    _ => None,
                }
            };
            if inside_loose != exp_in_loose {
                return Err(err(
                    line_no,
                    format!(
                        "measure `{id}` inside_loose {inside_loose:?} != computed {exp_in_loose:?}"
                    ),
                ));
            }
            if inside_strict != exp_in_strict {
                return Err(err(
                    line_no,
                    format!(
                        "measure `{id}` inside_strict {inside_strict:?} != computed {exp_in_strict:?}"
                    ),
                ));
            }

            if gap.is_some() && not_applicable.is_none() {
                computed_tally.measures += 1;
                match exp_in_loose {
                    Some(true) => computed_tally.loose.inside += 1,
                    Some(false) => computed_tally.loose.outside += 1,
                    None => computed_tally.loose.no_ruler += 1,
                }
                match exp_in_strict {
                    Some(true) => computed_tally.strict.inside += 1,
                    Some(false) => computed_tally.strict.outside += 1,
                    None => computed_tally.strict.no_ruler += 1,
                }
            }

            measures.push(GradeMeasure {
                id,
                unit,
                gap,
                ruler_values,
                ruler_strict_values,
                ruler_max,
                ruler_strict_max,
                inside_loose,
                inside_strict,
                not_applicable,
            });
        }

        let stored_tally = parse_tally(obj, line_no)?;
        if stored_tally != computed_tally {
            return Err(err(
                line_no,
                format!("stored tally {stored_tally:?} != computed tally {computed_tally:?}"),
            ));
        }

        rows.push(GradeLedgerRow {
            row_id,
            family,
            note_id,
            note,
            dynamic,
            split,
            variant_status,
            variant_id,
            graded_utc,
            rendered_utc,
            commit,
            description_hash,
            card_hashes,
            binary_id,
            grader_version,
            reference_id,
            measures,
            tally: computed_tally,
        });
    }

    // Fail closed if any note declared in held-out-notes.json lacks a kept ledger row
    // (prevents silently dropping a poorly scoring held-out or tuned note).
    for (fam, fspec) in &splits.families {
        for note_id in fspec.tuned.iter().chain(fspec.held_out.iter()) {
            if !seen_kept.contains(&(fam.clone(), note_id.clone())) {
                return Err(err(
                    0,
                    format!(
                        "declared note `{fam}/{note_id}` in held-out split manifest has no kept ledger row"
                    ),
                ));
            }
        }
    }

    Ok(rows)
}

/// Summarize every family's badge, tuned vs held-out split scores, and variant
/// trial counts directly from validated committed ledger rows.
#[must_use]
pub fn summarize_families(rows: &[GradeLedgerRow]) -> BTreeMap<String, FamilyGradeSummary> {
    let mut by_family: BTreeMap<String, Vec<&GradeLedgerRow>> = BTreeMap::new();
    for row in rows {
        by_family.entry(row.family.clone()).or_default().push(row);
    }

    let mut out = BTreeMap::new();
    for (family, frows) in by_family {
        let mut kept = Vec::new();
        let mut variants_superseded = 0usize;
        let mut variants_dropped = 0usize;
        let mut grader_versions = BTreeSet::new();
        for r in frows {
            grader_versions.insert(r.grader_version.clone());
            match r.variant_status {
                VariantStatus::Kept => kept.push(r),
                VariantStatus::Superseded => variants_superseded += 1,
                VariantStatus::Dropped => variants_dropped += 1,
            }
        }
        let aggregate = |subset: &[&GradeLedgerRow]| -> SplitSummary {
            let mut inside = 0;
            let mut outside = 0;
            let mut strict_inside = 0;
            let mut strict_outside = 0;
            for r in subset {
                inside += r.tally.loose.inside;
                outside += r.tally.loose.outside;
                strict_inside += r.tally.strict.inside;
                strict_outside += r.tally.strict.outside;
            }
            SplitSummary {
                notes: subset.len(),
                inside,
                outside,
                strict_inside,
                strict_outside,
                badge: FamilyBadge::from_counts(
                    subset.len(),
                    inside,
                    outside,
                    strict_inside,
                    strict_outside,
                ),
            }
        };
        let tuned_rows: Vec<&GradeLedgerRow> = kept
            .iter()
            .copied()
            .filter(|r| r.split == NoteSplit::Tuned)
            .collect();
        let held_rows: Vec<&GradeLedgerRow> = kept
            .iter()
            .copied()
            .filter(|r| r.split == NoteSplit::HeldOut)
            .collect();
        let all = aggregate(&kept);
        let tuned = aggregate(&tuned_rows);
        let held_out = aggregate(&held_rows);
        out.insert(
            family.clone(),
            FamilyGradeSummary {
                family,
                badge: all.badge,
                all,
                tuned,
                held_out,
                variants_kept: kept.len(),
                variants_superseded,
                variants_dropped,
                grader_versions,
            },
        );
    }
    out
}

fn max_finite(values: &[f64]) -> Option<f64> {
    let mut best: Option<f64> = None;
    for &v in values {
        if v.is_finite() {
            best = Some(match best {
                Some(b) if b >= v => b,
                _ => v,
            });
        }
    }
    best
}

fn opt_f64_eq(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => (x - y).abs() <= 1e-12 * x.abs().max(y.abs()).max(1.0),
        _ => false,
    }
}

fn parse_tally(
    obj: &BTreeMap<String, JsonVal>,
    line: usize,
) -> Result<RowTally, GradeLedgerError> {
    let t = obj
        .get("tally")
        .and_then(JsonVal::as_object)
        .ok_or_else(|| err(line, "missing object `tally`"))?;
    let parse_bucket = |key: &str| -> Result<RulerBucket, GradeLedgerError> {
        let b = t
            .get(key)
            .and_then(JsonVal::as_object)
            .ok_or_else(|| err(line, format!("missing object `tally.{key}`")))?;
        Ok(RulerBucket {
            inside: req_usize(b, "inside", line)?,
            outside: req_usize(b, "outside", line)?,
            no_ruler: req_usize(b, "no_ruler", line)?,
        })
    };
    Ok(RowTally {
        measures: req_usize(t, "measures", line)?,
        loose: parse_bucket("loose")?,
        strict: parse_bucket("strict")?,
    })
}

fn req_str<'a>(
    obj: &'a BTreeMap<String, JsonVal>,
    key: &str,
    line: usize,
) -> Result<&'a str, GradeLedgerError> {
    obj.get(key)
        .and_then(JsonVal::as_str)
        .ok_or_else(|| err(line, format!("missing string `{key}`")))
}

fn req_nonempty_str(
    obj: &BTreeMap<String, JsonVal>,
    key: &str,
    line: usize,
) -> Result<String, GradeLedgerError> {
    let s = req_str(obj, key, line)?;
    if s.trim().is_empty() {
        return Err(err(line, format!("field `{key}` must be non-empty")));
    }
    Ok(s.to_owned())
}

fn opt_str(
    obj: &BTreeMap<String, JsonVal>,
    key: &str,
    line: usize,
) -> Result<Option<String>, GradeLedgerError> {
    match obj.get(key) {
        None | Some(JsonVal::Null) => Ok(None),
        Some(JsonVal::Str(s)) => Ok(Some(s.clone())),
        Some(_) => Err(err(line, format!("field `{key}` must be string or null"))),
    }
}

fn opt_f64(
    obj: &BTreeMap<String, JsonVal>,
    key: &str,
    line: usize,
) -> Result<Option<f64>, GradeLedgerError> {
    match obj.get(key) {
        None | Some(JsonVal::Null) => Ok(None),
        Some(JsonVal::Num(n)) if n.is_finite() => Ok(Some(*n)),
        Some(_) => Err(err(
            line,
            format!("field `{key}` must be finite number or null"),
        )),
    }
}

fn opt_bool(
    obj: &BTreeMap<String, JsonVal>,
    key: &str,
    line: usize,
) -> Result<Option<bool>, GradeLedgerError> {
    match obj.get(key) {
        None | Some(JsonVal::Null) => Ok(None),
        Some(JsonVal::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(err(line, format!("field `{key}` must be bool or null"))),
    }
}

fn req_usize(
    obj: &BTreeMap<String, JsonVal>,
    key: &str,
    line: usize,
) -> Result<usize, GradeLedgerError> {
    const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0; // 2^53
    let n = obj
        .get(key)
        .and_then(JsonVal::as_f64)
        .ok_or_else(|| err(line, format!("missing integer `{key}`")))?;
    if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > MAX_EXACT_F64_INT {
        return Err(err(
            line,
            format!("field `{key}` must be a representable nonnegative integer"),
        ));
    }
    Ok(n as usize)
}

fn req_nonneg_f64_vec(
    obj: &BTreeMap<String, JsonVal>,
    key: &str,
    line: usize,
) -> Result<Vec<f64>, GradeLedgerError> {
    let arr = obj
        .get(key)
        .and_then(JsonVal::as_array)
        .ok_or_else(|| err(line, format!("missing array `{key}`")))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let n = v
            .as_f64()
            .filter(|x| x.is_finite() && *x >= 0.0)
            .ok_or_else(|| err(line, format!("non-finite or negative entry in `{key}`")))?;
        out.push(n);
    }
    Ok(out)
}

fn req_string_set(
    obj: &BTreeMap<String, JsonVal>,
    key: &str,
    line: usize,
) -> Result<BTreeSet<String>, GradeLedgerError> {
    let arr = obj
        .get(key)
        .and_then(JsonVal::as_array)
        .ok_or_else(|| err(line, format!("missing array `{key}`")))?;
    let mut out = BTreeSet::new();
    for v in arr {
        let s = v
            .as_str()
            .ok_or_else(|| err(line, format!("non-string entry in `{key}`")))?;
        out.insert(s.to_owned());
    }
    Ok(out)
}

// ------------------------------------------------------------------ minimal std JSON parser

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_object(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }
}

const MAX_JSON_DEPTH: usize = 64;

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

fn parse_json(src: &str) -> Result<JsonVal, String> {
    let mut p = Parser {
        bytes: src.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_val()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing bytes at offset {}", p.pos));
    }
    Ok(val)
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonVal::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_num(),
            other => Err(format!("unexpected byte {other:?} at offset {}", self.pos)),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at offset {}", self.pos))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "unterminated escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&code) {
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err("unpaired UTF-16 high surrogate".into());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("invalid UTF-16 low surrogate".into());
                            }
                            let combined =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            char::from_u32(combined).ok_or("invalid unicode scalar")?
                        } else {
                            char::from_u32(code as u32).ok_or("invalid unicode scalar")?
                        };
                        out.push(ch);
                    }
                    other => return Err(format!("invalid escape byte 0x{other:02x}")),
                }
            } else {
                // Copy UTF-8 scalar directly from source slice; RFC 8259 forbids unescaped < 0x20.
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && self.bytes[self.pos] != b'"'
                    && self.bytes[self.pos] != b'\\'
                {
                    if self.bytes[self.pos] < 0x20 {
                        return Err(format!(
                            "unescaped control byte 0x{:02x} in JSON string at offset {}",
                            self.bytes[self.pos], self.pos
                        ));
                    }
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| format!("invalid UTF-8: {e}"))?;
                out.push_str(s);
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\uXXXX escape".into());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid hex escape")?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex escape `{s}`"))
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number UTF-8")?;
        let n: f64 = s
            .parse()
            .map_err(|e| format!("invalid number `{s}` at offset {start}: {e}"))?;
        Ok(JsonVal::Num(n))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(format!("JSON nesting exceeds cap {MAX_JSON_DEPTH}"));
        }
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonVal::Arr(items));
                }
                other => return Err(format!("expected ',' or ']' at offset {}, got {other:?}", self.pos)),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(format!("JSON nesting exceeds cap {MAX_JSON_DEPTH}"));
        }
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_val()?;
            if map.insert(key.clone(), val).is_some() {
                return Err(format!("duplicate JSON object key `{key}`"));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonVal::Obj(map));
                }
                other => return Err(format!("expected ',' or '}}' at offset {}, got {other:?}", self.pos)),
            }
        }
    }
}
