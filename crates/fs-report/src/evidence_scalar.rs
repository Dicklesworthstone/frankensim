//! Compact evidence-bearing scalar rendering and naked-scalar audit primitives
//! (bead `frankensim-extreal-program-f85xj.8.7`).
//!
//! Ensures requirement-relevant user-facing scalars always travel with their
//! epistemic [`Color`], dominant uncertainty budget term (or explicit
//! `NO-DATA` unmeasured list), compliance verdict, and budget reference —
//! never rendering as an unqualified naked scalar or disguising unmeasured
//! terms as `±0`.

#![forbid(unsafe_code)]

use core::fmt::Write as _;

use fs_evidence::Color;

/// Decision outcome paired with a rendered scalar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarVerdict {
    /// Requirement evaluated as passing within its declared margin and budget.
    Pass,
    /// Requirement evaluated as failing.
    Fail,
    /// Requirement cannot be decided (e.g. unmeasured terms or overlapping interval).
    Indeterminate,
    /// No requirement constrains this scalar (explicitly non-decision quantity).
    Unassessed,
    /// Producer refused to publish an authority claim.
    Refused,
}

impl ScalarVerdict {
    /// Stable uppercase verdict label for compact inline summaries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Indeterminate => "INDETERMINATE",
            Self::Unassessed => "UNASSESSED",
            Self::Refused => "REFUSED",
        }
    }

    /// Strictly parse a producer-recorded outcome string into [`ScalarVerdict`].
    ///
    /// Recognizes both standard (`pass`/`fail`) and cooling-solver
    /// (`satisfied`/`violated`) spellings, plus blank strings, explicit
    /// `unassessed` and the decision card's `not-assessed`. Any other stored
    /// outcome returns `Err(trimmed)` so callers can refuse or surface the
    /// unrecognized word rather than misreporting it as `UNASSESSED`.
    pub fn try_from_outcome(outcome: &str) -> Result<Self, String> {
        let trimmed = outcome.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "pass" | "compliant" | "satisfied" => Ok(Self::Pass),
            "fail" | "non-compliant" | "non_compliant" | "violated" => Ok(Self::Fail),
            "indeterminate" | "unknown" | "inconclusive" => Ok(Self::Indeterminate),
            "refused" | "refusal" => Ok(Self::Refused),
            "unassessed" | "not-assessed" | "not_assessed" | "not assessed" | "" => {
                Ok(Self::Unassessed)
            }
            _ => Err(trimmed.to_string()),
        }
    }

    /// Map a producer-recorded lowercase outcome string into [`ScalarVerdict`].
    ///
    /// Unrecognized non-empty stored outcomes fail closed to [`Self::Refused`]
    /// rather than falling back to [`Self::Unassessed`].
    #[must_use]
    pub fn from_outcome(outcome: &str) -> Self {
        Self::try_from_outcome(outcome).unwrap_or(Self::Refused)
    }
}

/// Dominant uncertainty term shown beside a nominal scalar value.
#[derive(Debug, Clone, PartialEq)]
pub enum DominantBudgetTerm {
    /// All budget terms were measured; `kind` is the largest contributor and
    /// `total_half_width` is the conservative composed half-width.
    Measured {
        /// Dominant uncertainty source label (e.g. `"discretization"`).
        kind: String,
        /// Non-negative finite conservative half-width in the scalar's unit.
        half_width: f64,
    },
    /// One or more required budget terms are unmeasured (`NO-DATA`); never
    /// collapsed to a fake zero.
    Unmeasured {
        /// Ordered names of unmeasured (`no-data`) terms.
        missing_terms: Vec<String>,
        /// Optional sum of measured half-widths alongside the unmeasured gap.
        known_half_width: Option<f64>,
    },
    /// Exact zero error — admitted ONLY when paired with [`Color::Verified`].
    ExactZero,
}

/// Typed refusal returned when attempting to construct an invalid or naked
/// [`EvidenceScalar`].
#[derive(Debug, Clone, PartialEq)]
pub enum NakedScalarError {
    /// Required text field (`name`, `unit`, `budget_ref`, or term label) was blank.
    BlankField {
        /// Name of the blank field.
        field: &'static str,
    },
    /// Nominal value or half-width was NaN, infinite, or negative (for half-width).
    InvalidNumeric {
        /// Name of the invalid numeric field.
        field: &'static str,
    },
    /// `DominantBudgetTerm::Unmeasured` carried an empty `missing_terms` list.
    EmptyUnmeasuredTerms,
    /// `DominantBudgetTerm::ExactZero` is forbidden under non-`Verified` authority.
    UnverifiedExactZero,
}

impl core::fmt::Display for NakedScalarError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BlankField { field } => {
                write!(f, "evidence scalar requires non-blank field `{field}`")
            }
            Self::InvalidNumeric { field } => {
                write!(f, "evidence scalar has invalid numeric field `{field}`")
            }
            Self::EmptyUnmeasuredTerms => {
                write!(f, "unmeasured budget term requires at least one named gap")
            }
            Self::UnverifiedExactZero => write!(
                f,
                "ExactZero budget is admissible only with Color::Verified authority"
            ),
        }
    }
}

impl std::error::Error for NakedScalarError {}

/// Violation produced by a surface no-naked-scalar audit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NakedScalarViolation {
    /// Surface and field path (e.g. `"engineering_report.qois[0]"` or `"lab_notebook.blocks[2]"`).
    pub surface: String,
    /// Stable reason code (`"naked-lab-metric"`, `"blank-unit"`, `"non-finite-nominal"`, ...).
    pub code: &'static str,
    /// Human-readable diagnosis.
    pub detail: String,
}

impl core::fmt::Display for NakedScalarViolation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} [{}]: {}", self.surface, self.code, self.detail)
    }
}

/// A user-facing scalar value that cannot be constructed without its physical
/// unit, epistemic [`Color`], dominant budget term (or explicit `NO-DATA`),
/// [`ScalarVerdict`], and provenance/budget reference.
#[derive(Debug, Clone, PartialEq)]
pub struct EvidenceScalar {
    name: String,
    nominal: f64,
    unit: String,
    color: Color,
    dominant_term: DominantBudgetTerm,
    largest_known: Option<String>,
    verdict: ScalarVerdict,
    budget_ref: String,
}

impl EvidenceScalar {
    /// Construct a validated [`EvidenceScalar`], failing closed on blank
    /// identities/units, non-finite numerics, or unverified `ExactZero` claims.
    pub fn try_new(
        name: impl Into<String>,
        nominal: f64,
        unit: impl Into<String>,
        color: Color,
        dominant_term: DominantBudgetTerm,
        verdict: ScalarVerdict,
        budget_ref: impl Into<String>,
    ) -> Result<Self, NakedScalarError> {
        let name = name.into();
        let unit = unit.into();
        let budget_ref = budget_ref.into();
        if name.trim().is_empty() {
            return Err(NakedScalarError::BlankField { field: "name" });
        }
        if !nominal.is_finite() {
            return Err(NakedScalarError::InvalidNumeric { field: "nominal" });
        }
        if unit.trim().is_empty() {
            return Err(NakedScalarError::BlankField { field: "unit" });
        }
        if budget_ref.trim().is_empty() {
            return Err(NakedScalarError::BlankField {
                field: "budget_ref",
            });
        }
        match &dominant_term {
            DominantBudgetTerm::Measured { kind, half_width } => {
                if kind.trim().is_empty() {
                    return Err(NakedScalarError::BlankField {
                        field: "dominant_term.kind",
                    });
                }
                if !half_width.is_finite() || *half_width < 0.0 {
                    return Err(NakedScalarError::InvalidNumeric {
                        field: "dominant_term.half_width",
                    });
                }
            }
            DominantBudgetTerm::Unmeasured {
                missing_terms,
                known_half_width,
            } => {
                if missing_terms.is_empty() || missing_terms.iter().any(|t| t.trim().is_empty()) {
                    return Err(NakedScalarError::EmptyUnmeasuredTerms);
                }
                if let Some(hw) = known_half_width
                    && (!hw.is_finite() || *hw < 0.0)
                {
                    return Err(NakedScalarError::InvalidNumeric {
                        field: "dominant_term.known_half_width",
                    });
                }
            }
            DominantBudgetTerm::ExactZero => {
                if !matches!(color, Color::Verified { .. }) {
                    return Err(NakedScalarError::UnverifiedExactZero);
                }
            }
        }
        Ok(Self {
            name,
            nominal,
            unit,
            color,
            dominant_term,
            largest_known: None,
            verdict,
            budget_ref,
        })
    }

    pub(crate) fn with_largest_known(mut self, kinds: Option<String>) -> Self {
        self.largest_known = kinds;
        self
    }

    /// Quantity identifier.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Finite nominal scalar value.
    #[must_use]
    pub const fn nominal(&self) -> f64 {
        self.nominal
    }

    /// Explicit physical unit.
    #[must_use]
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Epistemic evidence color.
    #[must_use]
    pub const fn color(&self) -> &Color {
        &self.color
    }

    /// Dominant uncertainty budget term or explicit unmeasured gap.
    #[must_use]
    pub const fn dominant_term(&self) -> &DominantBudgetTerm {
        &self.dominant_term
    }

    /// Decision verdict attached to this scalar.
    #[must_use]
    pub const fn verdict(&self) -> ScalarVerdict {
        self.verdict
    }

    /// Provenance or budget link identifier.
    #[must_use]
    pub fn budget_ref(&self) -> &str {
        &self.budget_ref
    }

    /// Epistemic color label (`"Verified"`, `"Validated"`, or `"Estimated"`).
    #[must_use]
    pub const fn color_label(&self) -> &'static str {
        match self.color {
            Color::Verified { .. } => "Verified",
            Color::Validated { .. } => "Validated",
            Color::Estimated { .. } => "Estimated",
        }
    }

    /// Compact, human-legible inline rendering carrying value, uncertainty/NO-DATA,
    /// unit, evidence color, verdict, and budget link on a single line.
    #[must_use]
    pub fn render_compact_inline(&self) -> String {
        let mut out = String::new();
        let val = format_scalar(self.nominal);
        match &self.dominant_term {
            DominantBudgetTerm::Measured { kind, half_width } => {
                let _ = write!(
                    out,
                    "{} ± {} {} ({}) [{}] verdict={} budget={}",
                    val,
                    format_scalar(*half_width),
                    self.unit,
                    kind,
                    self.color_label(),
                    self.verdict.as_str(),
                    self.budget_ref
                );
            }
            DominantBudgetTerm::Unmeasured {
                missing_terms,
                known_half_width,
            } => {
                let gaps = missing_terms.join(", ");
                match known_half_width {
                    Some(hw) => {
                        let largest = self.largest_known.as_ref().map_or_else(
                            String::new,
                            |kinds| format!(", largest known {kinds}"),
                        );
                        let _ = write!(
                            out,
                            "{} {} (±{} known{largest} + NO-DATA: {}) [{}] verdict={} budget={}",
                            val,
                            self.unit,
                            format_scalar(*hw),
                            gaps,
                            self.color_label(),
                            self.verdict.as_str(),
                            self.budget_ref
                        );
                    }
                    _ => {
                        let _ = write!(
                            out,
                            "{} {} (NO-DATA: {}) [{}] verdict={} budget={}",
                            val,
                            self.unit,
                            gaps,
                            self.color_label(),
                            self.verdict.as_str(),
                            self.budget_ref
                        );
                    }
                }
            }
            DominantBudgetTerm::ExactZero => {
                let _ = write!(
                    out,
                    "{} ± 0 {} (verified) [{}] verdict={} budget={}",
                    val,
                    self.unit,
                    self.color_label(),
                    self.verdict.as_str(),
                    self.budget_ref
                );
            }
        }
        out
    }

    /// Deterministic JSON representation with full string escaping.
    #[must_use]
    pub fn render_json(&self) -> String {
        let mut out = String::new();
        let _ = write!(
            out,
            "{{\"name\":\"{}\",\"nominal\":{},\"unit\":\"{}\",\"color\":\"{}\",\"verdict\":\"{}\",\"budget_ref\":\"{}\",\"dominant_term\":",
            escape_json_str(&self.name),
            format_json_scalar(self.nominal),
            escape_json_str(&self.unit),
            self.color_label(),
            self.verdict.as_str(),
            escape_json_str(&self.budget_ref),
        );
        match &self.dominant_term {
            DominantBudgetTerm::Measured { kind, half_width } => {
                let _ = write!(
                    out,
                    "{{\"state\":\"measured\",\"kind\":\"{}\",\"half_width\":{}}}",
                    escape_json_str(kind),
                    format_json_scalar(*half_width)
                );
            }
            DominantBudgetTerm::Unmeasured {
                missing_terms,
                known_half_width,
            } => {
                let joined = missing_terms
                    .iter()
                    .map(|t| format!("\"{}\"", escape_json_str(t)))
                    .collect::<Vec<_>>()
                    .join(",");
                let known = known_half_width
                    .map_or_else(|| "null".to_string(), format_json_scalar);
                let _ = write!(
                    out,
                    "{{\"state\":\"no-data\",\"missing_terms\":[{}],\"known_half_width\":{}}}",
                    joined, known
                );
            }
            DominantBudgetTerm::ExactZero => {
                out.push_str("{\"state\":\"verified-exact\",\"half_width\":0}");
            }
        }
        let _ = write!(
            out,
            ",\"compact\":\"{}\"}}",
            escape_json_str(&self.render_compact_inline())
        );
        out
    }
}

fn format_scalar(v: f64) -> String {
    if v != 0.0 && v.abs() < 1.0e-3 {
        format!("{v:.3e}")
    } else {
        format!("{v:.4}")
    }
}

fn format_json_scalar(v: f64) -> String {
    if v != 0.0 && v.abs() < 1.0e-3 {
        format!("{v:e}")
    } else {
        format!("{v:.6}")
    }
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}
