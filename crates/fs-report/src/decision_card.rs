//! Artifact G12: 4-Level Galaxy-Brain Progressive-Disclosure [`DecisionCard`]
//! (beads `frankensim-rc-1109-root-3gc12.28.34`, `.28.40`, and `.29.1`).
//!
//! Renders any FrankenSim decision assessment across four progressive
//! disclosure levels (`--explain-level 0..3`):
//! - **Level 0 (Executive Verdict):** engine-decided verdict, margin + SI unit
//!   (only when computed by the engine), authority color, unmeasured terms (when
//!   indeterminate) or completion progress (when incomplete), and recommended
//!   action (`<= 512` bytes).
//! - **Level 1 (Diagnostic Attribution):** Level 0 + ranked dominant
//!   uncertainty contributors, unmeasured terms, and explicit non-waivable
//!   `no_claim` boundary.
//! - **Level 2 (Math & Provenance Witness):** Level 1 + FrankenSuite Artifact
//!   Graph IDs (`claim_id -> evidence_id -> policy_id -> trace_id`),
//!   `ProvenanceSemiring` why-provenance sets, `fs-bisect::ldfi` minimal
//!   failure cut-sets, Krawczyk contraction ratio, Mondrian stratum coverage &
//!   Ville e-value, DRO/CVaR upper bound, and SOS barrier margin.
//! - **Level 3 (Offline Cryptographic Replay):** Level 2 + exact offline
//!   `fs-checker` / `frankensim package` replay command, format-9 `fs-package`
//!   BLAKE3 Merkle root, `fs-bisect::hdd` minimal reproducer command, and
//!   linked `apps/<app>/demo.yaml` identifier.
//!
//! **Engine-outcome authority invariant (`.29.1`):** Cards, JSON, and HTML ONLY
//! display the [`DecisionOutcome`] computed by the engine; a display layer NEVER
//! infers `SATISFIED` from a positive `nominal_margin` when the engine concluded
//! `Indeterminate`, `NotAssessed`, or `RunIncomplete`. Witness violations
//! (`false_acceptance_count > 0`, unmeasured terms,
//! non-contracting Krawczyk ratio `>= 1.0`, or insufficient authority when
//! certification is required) may only demote or fail-close — never upgrade —
//! the engine's verdict. `sos_barrier_margin` is shown but decides nothing: no
//! barrier rule cites a sourced limit yet. Unpopulated optional witness fields render explicit
//! `NO-DATA` slots — never silent zeros or blank strings.

#![forbid(unsafe_code)]

use core::fmt::Write as _;

use fs_evidence::ColorRank;

/// Maximum byte budget for a Level-0 executive one-line markdown summary.
pub const MAX_LEVEL0_BYTES: usize = 512;

/// Maximum byte budget for a full Level-3 markdown card render.
pub const MAX_LEVEL3_BYTES: usize = 16_384;

/// Progressive-disclosure detail level (`--explain-level 0..3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExplainLevel {
    /// Level 0: compact executive verdict, margin, authority, and next action.
    Level0Executive = 0,
    /// Level 1: Level 0 + dominant uncertainty attribution and no-claim boundary.
    Level1Diagnostic = 1,
    /// Level 2: Level 1 + Artifact Graph IDs, why-provenance, LDFI, Krawczyk, DRO/SOS.
    Level2MathWitness = 2,
    /// Level 3: Level 2 + offline cryptographic replay command, Merkle root, HDD & demo.yaml.
    Level3CryptographicReplay = 3,
}

impl ExplainLevel {
    /// Parse `--explain-level` string (`"0"`, `"1"`, `"2"`, `"3"`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "0" => Some(Self::Level0Executive),
            "1" => Some(Self::Level1Diagnostic),
            "2" => Some(Self::Level2MathWitness),
            "3" => Some(Self::Level3CryptographicReplay),
            _ => None,
        }
    }

    /// Numeric level `0..=3`.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Canonical engine-level decision outcome (bead `frankensim-rc-1109-root-3gc12.29.1`).
///
/// Written by the solver/engine layer and required on every [`DecisionCardWitness`].
/// Display layers (`DecisionCard`, JSON, HTML) project this outcome and NEVER
/// fabricate a pass/fail verdict from the sign of a nominal margin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecisionOutcome {
    /// Every evaluated requirement is satisfied within its full uncertainty budget.
    Satisfied,
    /// At least one requirement or hard safety gate is violated.
    Violated,
    /// At least one requirement cannot be decided (unmeasured uncertainty terms,
    /// insufficient authority, or no engine decision available).
    Indeterminate,
    /// The run completed without evaluating a compliance requirement.
    NotAssessed,
    /// The run stopped before completing (budget limit, cancellation, or partial stages).
    RunIncomplete,
}

impl DecisionOutcome {
    /// Stable lowercase engine spelling written to receipts and JSON.
    #[must_use]
    pub const fn as_engine_str(self) -> &'static str {
        match self {
            Self::Satisfied => "satisfied",
            Self::Violated => "violated",
            Self::Indeterminate => "indeterminate",
            Self::NotAssessed => "not-assessed",
            Self::RunIncomplete => "run-incomplete",
        }
    }

    /// Stable uppercase display label matching [`ProjectedVerdict::as_str`].
    #[must_use]
    pub const fn as_card_str(self) -> &'static str {
        match self {
            Self::Satisfied => "SATISFIED",
            Self::Violated => "VIOLATED",
            Self::Indeterminate => "INDETERMINATE",
            Self::NotAssessed => "NOT ASSESSED",
            Self::RunIncomplete => "RUN INCOMPLETE",
        }
    }

    /// Parse a stored engine outcome string into [`DecisionOutcome`].
    #[must_use]
    pub fn parse_engine_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "satisfied" | "pass" => Some(Self::Satisfied),
            "violated" | "fail" => Some(Self::Violated),
            "indeterminate" => Some(Self::Indeterminate),
            "not-assessed" | "not_assessed" | "not assessed" => Some(Self::NotAssessed),
            "run-incomplete" | "run_incomplete" | "run incomplete" | "budget-exceeded"
            | "budget_exceeded" | "paused" | "cancelled" | "canceled" | "incomplete" => {
                Some(Self::RunIncomplete)
            }
            _ => None,
        }
    }

    /// Conservatively compose multiple requirement outcomes from one run.
    ///
    /// Precedence (strictest first): `RunIncomplete > Violated > Indeterminate > Satisfied > NotAssessed`.
    #[must_use]
    pub fn compose(outcomes: impl IntoIterator<Item = Self>) -> Self {
        let mut saw_satisfied = false;
        let mut saw_indeterminate = false;
        let mut saw_violated = false;
        for outcome in outcomes {
            match outcome {
                Self::RunIncomplete => return Self::RunIncomplete,
                Self::Violated => saw_violated = true,
                Self::Indeterminate => saw_indeterminate = true,
                Self::Satisfied => saw_satisfied = true,
                Self::NotAssessed => {}
            }
        }
        if saw_violated {
            Self::Violated
        } else if saw_indeterminate {
            Self::Indeterminate
        } else if saw_satisfied {
            Self::Satisfied
        } else {
            Self::NotAssessed
        }
    }
}

/// Projected Level-0 executive verdict displayed from the engine's
/// [`DecisionOutcome`] and Level-2/3 witness checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectedVerdict {
    /// Engine concluded every declared requirement is satisfied and all active witnesses hold.
    Satisfied,
    /// Engine concluded a requirement is violated, or a hard safety/adversarial witness tripped.
    Violated,
    /// Engine concluded indeterminate, unmeasured uncertainty terms remain, or certification gates failed.
    Indeterminate,
    /// Run completed with no compliance requirement assessed.
    NotAssessed,
    /// Run stopped before completing (budget exhaustion, cancellation, or partial stages).
    RunIncomplete,
    /// Witness inputs contain invalid/non-finite data (fail-closed).
    Refused,
}

impl ProjectedVerdict {
    /// Stable uppercase verdict label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Satisfied => "SATISFIED",
            Self::Violated => "VIOLATED",
            Self::Indeterminate => "INDETERMINATE",
            Self::NotAssessed => "NOT ASSESSED",
            Self::RunIncomplete => "RUN INCOMPLETE",
            Self::Refused => "REFUSED",
        }
    }
}

/// Underlying Level-2 / Level-3 witness state backing a [`DecisionCard`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionCardWitness {
    /// Short card headline title.
    pub title: String,
    /// Subject assembly, run ID, or study identifier.
    pub subject: String,
    /// Engine-decided outcome (REQUIRED; display layers never invent compliance without it).
    pub engine_outcome: DecisionOutcome,
    /// Budget terms with no measured magnitude (`no-data`), named on Level 0 when indeterminate.
    pub unmeasured_terms: Vec<String>,
    /// Optional concise engine explanation (e.g. why indeterminate or how many iterations completed).
    pub outcome_detail: Option<String>,
    /// Whether `SATISFIED` demands `ColorRank::Verified` (if `true`, `Estimated` demotes to `INDETERMINATE`).
    pub requires_certified: bool,
    /// Engine-computed compliance margin (`None` -> `NO-DATA`; never scraped or synthesized).
    pub nominal_margin: Option<f64>,
    /// Explicit SI unit for `nominal_margin` (e.g. `"K"`, `"W"`, `"m/s"`).
    pub margin_unit: String,
    /// Composed weakest authority color (`Verified`, `Validated`, or `Estimated`).
    pub authority_color: ColorRank,
    /// FrankenSuite Artifact Graph `claim_id`.
    pub claim_id: Option<String>,
    /// FrankenSuite Artifact Graph `evidence_id`.
    pub evidence_id: Option<String>,
    /// FrankenSuite Artifact Graph `policy_id`.
    pub policy_id: Option<String>,
    /// FrankenSuite Artifact Graph `trace_id`.
    pub trace_id: Option<String>,
    /// Dominant uncertainty contributors `(term_name, share_fraction)`.
    pub dominant_uncertainties: Vec<(String, f64)>,
    /// Recommended next engineering action (if any).
    pub recommended_action: Option<String>,
    /// Non-waivable no-claim boundary text.
    pub no_claim: String,
    /// `ProvenanceSemiring` minimal why-provenance contributor sets.
    pub why_provenance_sets: Vec<Vec<String>>,
    /// `fs-bisect::ldfi` minimal failure cut-sets (if computed).
    pub ldfi_cutsets: Vec<Vec<String>>,
    /// `fs-ivl` Krawczyk contraction ratio (`< 1.0` certifies unique root enclosure).
    pub krawczyk_contraction_ratio: Option<f64>,
    /// Empirical Mondrian stratum coverage fraction (`0..=1`).
    pub mondrian_coverage: Option<f64>,
    /// Anytime-valid Ville e-process value (`>= 1/alpha` alarms drift).
    pub ville_e_value: Option<f64>,
    /// Observed false-acceptance count on retained adversarial challenges.
    pub false_acceptance_count: Option<u64>,
    /// Posterior-centered Wasserstein DRO CVaR upper bound (if computed).
    pub dro_cvar_upper_bound: Option<f64>,
    /// Offline-compiled Putinar SOS barrier margin `h(x)`; shown, never read as a verdict.
    pub sos_barrier_margin: Option<f64>,
    /// Format-9 `fs-package` BLAKE3 Merkle root (hex).
    pub package_merkle_root: Option<String>,
    /// Exact offline `fs-checker` / `frankensim package` replay command.
    pub offline_checker_cmd: Option<String>,
    /// Minimal `fs-bisect::hdd` counterexample reproducer command (if applicable).
    pub hdd_reproducer_cmd: Option<String>,
    /// Linked `apps/<app>/demo.yaml` identifier (if applicable).
    pub demo_id: Option<String>,
}

/// Progressive-disclosure Galaxy-Brain decision card whose Level-0 headline is
/// strictly projected from its Level-2 / Level-3 witness state.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionCard {
    /// Underlying machine-verifiable witness state.
    pub witness: DecisionCardWitness,
}

fn color_label(rank: ColorRank) -> &'static str {
    match rank {
        ColorRank::Verified => "Verified",
        ColorRank::Validated => "Validated",
        ColorRank::Estimated => "Estimated",
    }
}

fn opt_str(v: Option<&str>) -> &str {
    v.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("NO-DATA")
}

fn opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format_f64_clean(x),
        Some(_) => "INVALID(non-finite)".into(),
        None => "NO-DATA".into(),
    }
}

fn format_f64_clean(x: f64) -> String {
    if !x.is_finite() {
        return "INVALID(non-finite)".into();
    }
    if x.abs() >= 1.0e-3 && x.abs() < 1.0e5 || x == 0.0 {
        format!("{x:.4}")
    } else {
        format!("{x:.4e}")
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl DecisionCard {
    /// Construct a [`DecisionCard`] from its underlying witness state.
    #[must_use]
    pub const fn new(witness: DecisionCardWitness) -> Self {
        Self { witness }
    }

    /// Deterministically project the Level-0 executive verdict from the engine's
    /// [`DecisionOutcome`] and the underlying Level-2 / Level-3 witness state.
    ///
    /// Display layers NEVER upgrade an `Indeterminate`, `NotAssessed`,
    /// `RunIncomplete`, or `Violated` engine outcome to `Satisfied` based on
    /// the sign of `nominal_margin`.
    #[must_use]
    pub fn project_verdict(&self) -> ProjectedVerdict {
        let w = &self.witness;

        // 1. Fail-closed on any non-finite numeric witness.
        for maybe in [
            w.nominal_margin,
            w.krawczyk_contraction_ratio,
            w.mondrian_coverage,
            w.ville_e_value,
            w.dro_cvar_upper_bound,
            w.sos_barrier_margin,
        ] {
            if let Some(x) = maybe
                && !x.is_finite()
            {
                return ProjectedVerdict::Refused;
            }
        }

        // 2. Incomplete runs always report RUN INCOMPLETE — never NON-COMPLIANT or SATISFIED.
        if w.engine_outcome == DecisionOutcome::RunIncomplete {
            return ProjectedVerdict::RunIncomplete;
        }

        // 3. Engine violation or hard safety / adversarial failure forces VIOLATED.
        if w.engine_outcome == DecisionOutcome::Violated
            || w.false_acceptance_count.is_some_and(|c| c > 0)
        {
            return ProjectedVerdict::Violated;
        }

        // 4. Engine not-assessed / indeterminate cannot be upgraded by a positive nominal margin.
        match w.engine_outcome {
            DecisionOutcome::NotAssessed => return ProjectedVerdict::NotAssessed,
            DecisionOutcome::Indeterminate => return ProjectedVerdict::Indeterminate,
            DecisionOutcome::Satisfied => {}
            DecisionOutcome::Violated | DecisionOutcome::RunIncomplete => unreachable!(),
        }

        // 5. Even when the engine reports Satisfied, demote if any unmeasured term or
        //    certification/contraction gate contradicts a satisfied conclusion.
        if !w.unmeasured_terms.is_empty() {
            return ProjectedVerdict::Indeterminate;
        }
        if w.krawczyk_contraction_ratio.is_some_and(|r| r >= 1.0) {
            return ProjectedVerdict::Indeterminate;
        }
        if w.requires_certified && w.authority_color != ColorRank::Verified {
            return ProjectedVerdict::Indeterminate;
        }

        ProjectedVerdict::Satisfied
    }

    /// Render the card as deterministic Markdown at progressive disclosure
    /// `level` (`0..=3`), strictly honoring size caps and `NO-DATA` honesty.
    #[must_use]
    pub fn render_markdown(&self, level: ExplainLevel) -> String {
        let w = &self.witness;
        let verdict = self.project_verdict();
        let margin_str = match w.nominal_margin {
            Some(m) => format!("{} {}", format_f64_clean(m), w.margin_unit),
            None => "NO-DATA".into(),
        };
        let action_str = opt_str(w.recommended_action.as_deref());

        let mut out = String::new();
        let _ = write!(
            out,
            "**[L0 {}]** `{}` | margin={} | authority={}",
            verdict.as_str(),
            w.subject,
            margin_str,
            color_label(w.authority_color),
        );
        if verdict == ProjectedVerdict::Indeterminate {
            if !w.unmeasured_terms.is_empty() {
                let _ = write!(out, " | unmeasured=[{}]", w.unmeasured_terms.join(","));
            } else if let Some(detail) = w
                .outcome_detail
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let _ = write!(out, " | why={detail}");
            }
        } else if verdict == ProjectedVerdict::RunIncomplete
            && let Some(detail) = w
                .outcome_detail
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            let _ = write!(out, " | progress={detail}");
        }
        let _ = writeln!(out, " | next={action_str}");
        if level == ExplainLevel::Level0Executive {
            if out.len() > MAX_LEVEL0_BYTES {
                out.truncate(MAX_LEVEL0_BYTES.saturating_sub(4));
                out.push_str("...\n");
            }
            return out;
        }

        // Level 1: Diagnostic attribution + no-claim boundary.
        let _ = writeln!(out, "\n### L1 Diagnostic Attribution ({})", w.title);
        let _ = writeln!(out, "- Engine outcome: {}", w.engine_outcome.as_engine_str());
        if !w.unmeasured_terms.is_empty() {
            let _ = writeln!(
                out,
                "- Unmeasured uncertainty terms: {}",
                w.unmeasured_terms.join(", ")
            );
        }
        if let Some(detail) = w
            .outcome_detail
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let _ = writeln!(out, "- Outcome detail: {detail}");
        }
        if w.dominant_uncertainties.is_empty() {
            let _ = writeln!(out, "- Dominant uncertainties: NO-DATA");
        } else {
            let mut ranked = w.dominant_uncertainties.clone();
            ranked.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(core::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            for (term, share) in ranked.iter().take(5) {
                let _ = writeln!(out, "- Uncertainty `{term}`: {:.2}%", share * 100.0);
            }
        }
        let _ = writeln!(out, "- No-claim boundary: {}", opt_str(Some(&w.no_claim)));
        if level == ExplainLevel::Level1Diagnostic {
            return out;
        }

        // Level 2: Mathematical & provenance witness (every missing field -> explicit NO-DATA).
        let _ = writeln!(out, "\n### L2 Mathematical & Provenance Witness");
        let _ = writeln!(
            out,
            "- Artifact Graph: claim_id={} -> evidence_id={} -> policy_id={} -> trace_id={}",
            opt_str(w.claim_id.as_deref()),
            opt_str(w.evidence_id.as_deref()),
            opt_str(w.policy_id.as_deref()),
            opt_str(w.trace_id.as_deref()),
        );
        if w.why_provenance_sets.is_empty() {
            let _ = writeln!(out, "- Why-provenance sets: NO-DATA");
        } else {
            let _ = writeln!(out, "- Why-provenance sets: {:?}", w.why_provenance_sets);
        }
        if w.ldfi_cutsets.is_empty() {
            let _ = writeln!(out, "- LDFI minimal failure cut-sets: NO-DATA");
        } else {
            let _ = writeln!(out, "- LDFI minimal failure cut-sets: {:?}", w.ldfi_cutsets);
        }
        let _ = writeln!(
            out,
            "- Krawczyk contraction ratio: {}",
            w.krawczyk_contraction_ratio
                .map_or_else(|| "NO-DATA".into(), format_f64_clean)
        );
        let _ = writeln!(
            out,
            "- Mondrian stratum coverage: {}",
            w.mondrian_coverage
                .map_or_else(|| "NO-DATA".into(), format_f64_clean)
        );
        let _ = writeln!(
            out,
            "- Ville e-value: {}",
            w.ville_e_value
                .map_or_else(|| "NO-DATA".into(), format_f64_clean)
        );
        let _ = writeln!(
            out,
            "- False-acceptance count: {}",
            w.false_acceptance_count
                .map_or_else(|| "NO-DATA".into(), |c| c.to_string())
        );
        let _ = writeln!(
            out,
            "- DRO/CVaR upper bound: {}",
            w.dro_cvar_upper_bound
                .map_or_else(|| "NO-DATA".into(), format_f64_clean)
        );
        let _ = writeln!(
            out,
            "- SOS barrier margin: {}",
            w.sos_barrier_margin
                .map_or_else(|| "NO-DATA".into(), format_f64_clean)
        );
        if level == ExplainLevel::Level2MathWitness {
            return out;
        }

        // Level 3: Offline cryptographic replay & linked demo registry.
        let _ = writeln!(out, "\n### L3 Offline Cryptographic Replay");
        let _ = writeln!(
            out,
            "- Format-9 package Merkle root: {}",
            opt_str(w.package_merkle_root.as_deref())
        );
        let _ = writeln!(
            out,
            "- Offline fs-checker verify cmd: `{}`",
            opt_str(w.offline_checker_cmd.as_deref())
        );
        let _ = writeln!(
            out,
            "- HDD minimal reproducer cmd: `{}`",
            opt_str(w.hdd_reproducer_cmd.as_deref())
        );
        let _ = writeln!(
            out,
            "- Linked demo manifest: {}",
            w.demo_id
                .as_deref()
                .map(|id| format!("apps/{id}/demo.yaml"))
                .unwrap_or_else(|| "NO-DATA".into())
        );

        if out.len() > MAX_LEVEL3_BYTES {
            out.truncate(MAX_LEVEL3_BYTES.saturating_sub(4));
            out.push_str("...\n");
        }
        out
    }

    /// Render a deterministic machine-readable JSON payload at `level`.
    #[must_use]
    pub fn render_json(&self, level: ExplainLevel) -> String {
        let w = &self.witness;
        let verdict = self.project_verdict();
        let mut out = format!(
            "{{\"schema\":\"frankensim.report.decision-card.v1\",\"explain_level\":{},\"engine_outcome\":{},\"verdict\":{},\"subject\":{},\"authority\":{},\"margin\":{},\"margin_unit\":{},\"unmeasured_terms\":",
            level.as_u8(),
            escape_json(w.engine_outcome.as_engine_str()),
            escape_json(verdict.as_str()),
            escape_json(&w.subject),
            escape_json(color_label(w.authority_color)),
            w.nominal_margin
                .filter(|x| x.is_finite())
                .map_or_else(|| "\"NO-DATA\"".into(), |x| format!("{x:.17e}")),
            escape_json(&w.margin_unit),
        );
        write_string_array(&mut out, &w.unmeasured_terms);
        let _ = write!(
            out,
            ",\"outcome_detail\":{}",
            escape_json(opt_str(w.outcome_detail.as_deref())),
        );
        if level >= ExplainLevel::Level1Diagnostic {
            let _ = write!(
                out,
                ",\"recommended_action\":{},\"no_claim\":{}",
                escape_json(opt_str(w.recommended_action.as_deref())),
                escape_json(&w.no_claim),
            );
        }
        if level >= ExplainLevel::Level2MathWitness {
            let _ = write!(
                out,
                ",\"claim_id\":{},\"evidence_id\":{},\"policy_id\":{},\"trace_id\":{},\"krawczyk_ratio\":{},\"mondrian_coverage\":{},\"ville_e_value\":{},\"false_acceptance_count\":{},\"dro_cvar_upper_bound\":{},\"sos_barrier_margin\":{},\"why_provenance_sets\":",
                escape_json(opt_str(w.claim_id.as_deref())),
                escape_json(opt_str(w.evidence_id.as_deref())),
                escape_json(opt_str(w.policy_id.as_deref())),
                escape_json(opt_str(w.trace_id.as_deref())),
                escape_json(&opt_f64(w.krawczyk_contraction_ratio)),
                escape_json(&opt_f64(w.mondrian_coverage)),
                escape_json(&opt_f64(w.ville_e_value)),
                w.false_acceptance_count
                    .map_or_else(|| "\"NO-DATA\"".into(), |c| c.to_string()),
                escape_json(&opt_f64(w.dro_cvar_upper_bound)),
                escape_json(&opt_f64(w.sos_barrier_margin)),
            );
            write_nested_string_arrays(&mut out, &w.why_provenance_sets);
            out.push_str(",\"ldfi_cutsets\":");
            write_nested_string_arrays(&mut out, &w.ldfi_cutsets);
        }
        if level >= ExplainLevel::Level3CryptographicReplay {
            let _ = write!(
                out,
                ",\"package_merkle_root\":{},\"offline_checker_cmd\":{},\"demo_id\":{}",
                escape_json(opt_str(w.package_merkle_root.as_deref())),
                escape_json(opt_str(w.offline_checker_cmd.as_deref())),
                escape_json(opt_str(w.demo_id.as_deref())),
            );
        }
        out.push('}');
        out
    }
}

fn write_string_array(out: &mut String, items: &[String]) {
    out.push('[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&escape_json(item));
    }
    out.push(']');
}

fn write_nested_string_arrays(out: &mut String, sets: &[Vec<String>]) {
    out.push('[');
    for (i, set) in sets.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_string_array(out, set);
    }
    out.push(']');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn certified_witness() -> DecisionCardWitness {
        DecisionCardWitness {
            title: "Heated 316L Bar Compliance".into(),
            subject: "steel316_heated_bar.fsim".into(),
            engine_outcome: DecisionOutcome::Satisfied,
            unmeasured_terms: Vec::new(),
            outcome_detail: None,
            requires_certified: true,
            nominal_margin: Some(18.5),
            margin_unit: "K".into(),
            authority_color: ColorRank::Verified,
            claim_id: Some("claim:steel316:0001".into()),
            evidence_id: Some("evidence:deadbeef01234567".into()),
            policy_id: Some("policy:fs-cli-m5-v1:Verified".into()),
            trace_id: Some("trace:run-0001".into()),
            dominant_uncertainties: vec![
                ("material.k_316l".into(), 0.72),
                ("bc.htc_conv".into(), 0.28),
            ],
            recommended_action: Some("accept".into()),
            no_claim: "1D steady conduction over declared temperature range only".into(),
            why_provenance_sets: vec![vec!["card:steel316".into(), "bc:robin".into()]],
            ldfi_cutsets: vec![vec!["card:steel316".into(), "bc:robin".into()]],
            krawczyk_contraction_ratio: Some(0.14),
            mondrian_coverage: Some(0.96),
            ville_e_value: Some(1.12),
            false_acceptance_count: Some(0),
            dro_cvar_upper_bound: Some(342.1),
            sos_barrier_margin: Some(0.45),
            package_merkle_root: Some("aabbccddeeff00112233445566778899".into()),
            offline_checker_cmd: Some("frankensim --json package run-0001 ledger.db".into()),
            hdd_reproducer_cmd: None,
            demo_id: Some("observatory".into()),
        }
    }

    #[test]
    fn every_engine_outcome_projects_verbatim_including_positive_margin_indeterminate() {
        // 1. Satisfied -> SATISFIED.
        let mut w_sat = certified_witness();
        w_sat.requires_certified = false;
        w_sat.authority_color = ColorRank::Estimated;
        let card_sat = DecisionCard::new(w_sat);
        assert_eq!(card_sat.project_verdict(), ProjectedVerdict::Satisfied);
        assert!(
            card_sat
                .render_markdown(ExplainLevel::Level0Executive)
                .contains("[L0 SATISFIED]")
        );
        assert!(
            card_sat
                .render_json(ExplainLevel::Level0Executive)
                .contains("\"engine_outcome\":\"satisfied\",\"verdict\":\"SATISFIED\"")
        );

        // 2. Violated -> VIOLATED.
        let mut w_vio = certified_witness();
        w_vio.engine_outcome = DecisionOutcome::Violated;
        w_vio.nominal_margin = Some(-4.2);
        let card_vio = DecisionCard::new(w_vio);
        assert_eq!(card_vio.project_verdict(), ProjectedVerdict::Violated);
        assert!(
            card_vio
                .render_markdown(ExplainLevel::Level0Executive)
                .contains("[L0 VIOLATED]")
        );

        // 3. Indeterminate WITH POSITIVE MARGIN -> MUST STAY INDETERMINATE AND NAME UNMEASURED TERMS ON L0!
        let mut w_ind = certified_witness();
        w_ind.requires_certified = false;
        w_ind.engine_outcome = DecisionOutcome::Indeterminate;
        w_ind.nominal_margin = Some(4.6643);
        w_ind.unmeasured_terms = vec![
            "geometry".into(),
            "parameters".into(),
            "boundary-conditions".into(),
            "model-form".into(),
            "measurement".into(),
        ];
        let card_ind = DecisionCard::new(w_ind);
        assert_eq!(card_ind.project_verdict(), ProjectedVerdict::Indeterminate);
        let l0_ind = card_ind.render_markdown(ExplainLevel::Level0Executive);
        assert!(l0_ind.contains("[L0 INDETERMINATE]"), "{l0_ind}");
        assert!(l0_ind.contains("margin=4.6643 K"), "{l0_ind}");
        assert!(
            l0_ind.contains("unmeasured=[geometry,parameters,boundary-conditions,model-form,measurement]"),
            "L0 must name unmeasured terms: {l0_ind}"
        );
        assert!(l0_ind.len() <= MAX_LEVEL0_BYTES);
        let j0_ind = card_ind.render_json(ExplainLevel::Level0Executive);
        assert!(
            j0_ind.contains("\"engine_outcome\":\"indeterminate\",\"verdict\":\"INDETERMINATE\""),
            "{j0_ind}"
        );

        // 4. NotAssessed -> NOT ASSESSED (even with positive or absent margin).
        let mut w_na = certified_witness();
        w_na.engine_outcome = DecisionOutcome::NotAssessed;
        w_na.nominal_margin = None;
        let card_na = DecisionCard::new(w_na);
        assert_eq!(card_na.project_verdict(), ProjectedVerdict::NotAssessed);
        assert!(
            card_na
                .render_markdown(ExplainLevel::Level0Executive)
                .contains("[L0 NOT ASSESSED]")
        );

        // 5. RunIncomplete -> RUN INCOMPLETE with progress and resume hint (never VIOLATED / -1.0!).
        let mut w_inc = certified_witness();
        w_inc.engine_outcome = DecisionOutcome::RunIncomplete;
        w_inc.nominal_margin = None;
        w_inc.outcome_detail = Some("completed 1/8 iterations".into());
        w_inc.recommended_action = Some("frankensim study --resume study-abc ledger.db".into());
        let card_inc = DecisionCard::new(w_inc);
        assert_eq!(card_inc.project_verdict(), ProjectedVerdict::RunIncomplete);
        let l0_inc = card_inc.render_markdown(ExplainLevel::Level0Executive);
        assert!(l0_inc.contains("[L0 RUN INCOMPLETE]"), "{l0_inc}");
        assert!(l0_inc.contains("margin=NO-DATA"), "{l0_inc}");
        assert!(l0_inc.contains("progress=completed 1/8 iterations"), "{l0_inc}");
        assert!(l0_inc.contains("study --resume"), "{l0_inc}");
        assert!(l0_inc.len() <= MAX_LEVEL0_BYTES);
    }

    #[test]
    fn l0_verdict_is_strictly_projected_from_l2_witness_mutations() {
        let base = DecisionCard::new(certified_witness());
        assert_eq!(base.project_verdict(), ProjectedVerdict::Satisfied);
        let l0 = base.render_markdown(ExplainLevel::Level0Executive);
        assert!(l0.contains("[L0 SATISFIED]"));
        assert!(l0.len() <= MAX_LEVEL0_BYTES);

        // Mutation 1: Demote authority Certified -> Estimated MUST flip L0 SATISFIED -> INDETERMINATE!
        let mut w_est = certified_witness();
        w_est.authority_color = ColorRank::Estimated;
        assert_eq!(
            DecisionCard::new(w_est).project_verdict(),
            ProjectedVerdict::Indeterminate
        );

        // Mutation 2: Increment false_acceptance_count 0 -> 1 MUST flip L0 -> VIOLATED!
        let mut w_fa = certified_witness();
        w_fa.false_acceptance_count = Some(1);
        assert_eq!(
            DecisionCard::new(w_fa).project_verdict(),
            ProjectedVerdict::Violated
        );

        // Mutation 3: Krawczyk contraction >= 1.0 MUST flip L0 -> INDETERMINATE!
        let mut w_kraw = certified_witness();
        w_kraw.krawczyk_contraction_ratio = Some(1.05);
        assert_eq!(
            DecisionCard::new(w_kraw).project_verdict(),
            ProjectedVerdict::Indeterminate
        );

        // Mutation 4: an SOS barrier margin decides nothing until its rule cites a limit.
        let mut w_sos = certified_witness();
        let without = DecisionCard::new(w_sos.clone()).project_verdict();
        w_sos.sos_barrier_margin = Some(-0.02);
        assert_eq!(DecisionCard::new(w_sos).project_verdict(), without);

        // Mutation 5: NaN witness MUST fail closed as REFUSED!
        let mut w_nan = certified_witness();
        w_nan.nominal_margin = Some(f64::NAN);
        assert_eq!(
            DecisionCard::new(w_nan).project_verdict(),
            ProjectedVerdict::Refused
        );

        // Mutation 6: Non-empty unmeasured_terms contradicts Satisfied -> demotes to INDETERMINATE!
        let mut w_unm = certified_witness();
        w_unm.unmeasured_terms = vec!["model-form".into()];
        assert_eq!(
            DecisionCard::new(w_unm).project_verdict(),
            ProjectedVerdict::Indeterminate
        );
    }

    #[test]
    fn unpopulated_l2_fields_render_explicit_no_data_never_silent_zero() {
        let empty = DecisionCardWitness {
            title: "Unpopulated Study".into(),
            subject: "study.fsim".into(),
            engine_outcome: DecisionOutcome::Indeterminate,
            unmeasured_terms: Vec::new(),
            outcome_detail: Some("no engine outcome recorded".into()),
            requires_certified: false,
            nominal_margin: None,
            margin_unit: "K".into(),
            authority_color: ColorRank::Estimated,
            claim_id: None,
            evidence_id: None,
            policy_id: None,
            trace_id: None,
            dominant_uncertainties: Vec::new(),
            recommended_action: None,
            no_claim: "Estimated only".into(),
            why_provenance_sets: Vec::new(),
            ldfi_cutsets: Vec::new(),
            krawczyk_contraction_ratio: None,
            mondrian_coverage: None,
            ville_e_value: None,
            false_acceptance_count: None,
            dro_cvar_upper_bound: None,
            sos_barrier_margin: None,
            package_merkle_root: None,
            offline_checker_cmd: None,
            hdd_reproducer_cmd: None,
            demo_id: None,
        };
        let card = DecisionCard::new(empty);
        assert_eq!(card.project_verdict(), ProjectedVerdict::Indeterminate);
        let l0 = card.render_markdown(ExplainLevel::Level0Executive);
        assert!(l0.contains("why=no engine outcome recorded"), "{l0}");
        let md3 = card.render_markdown(ExplainLevel::Level3CryptographicReplay);
        assert!(md3.contains("Dominant uncertainties: NO-DATA"));
        assert!(md3.contains("Krawczyk contraction ratio: NO-DATA"));
        assert!(md3.contains("Mondrian stratum coverage: NO-DATA"));
        assert!(md3.contains("Ville e-value: NO-DATA"));
        assert!(md3.contains("False-acceptance count: NO-DATA"));
        assert!(md3.contains("DRO/CVaR upper bound: NO-DATA"));
        assert!(md3.contains("SOS barrier margin: NO-DATA"));
        assert!(md3.contains("Format-9 package Merkle root: NO-DATA"));
        assert!(md3.len() <= MAX_LEVEL3_BYTES);

        let json3 = card.render_json(ExplainLevel::Level3CryptographicReplay);
        assert!(json3.contains("\"verdict\":\"INDETERMINATE\""));
        assert!(json3.contains("\"margin\":\"NO-DATA\""));
        assert!(json3.contains("\"recommended_action\":\"NO-DATA\""));
        assert!(json3.contains("\"mondrian_coverage\":\"NO-DATA\""));
        assert!(json3.contains("\"ville_e_value\":\"NO-DATA\""));
        assert!(json3.contains("\"dro_cvar_upper_bound\":\"NO-DATA\""));
        assert!(json3.contains("\"why_provenance_sets\":[]"));
        assert!(json3.contains("\"ldfi_cutsets\":[]"));
    }

    #[test]
    fn l3_render_includes_artifact_graph_merkle_root_and_demo_yaml_link() {
        let card = DecisionCard::new(certified_witness());
        let md = card.render_markdown(ExplainLevel::Level3CryptographicReplay);
        assert!(md.contains("claim_id=claim:steel316:0001"));
        assert!(md.contains("evidence_id=evidence:deadbeef01234567"));
        assert!(md.contains("policy_id=policy:fs-cli-m5-v1:Verified"));
        assert!(md.contains("trace_id=trace:run-0001"));
        assert!(md.contains("aabbccddeeff00112233445566778899"));
        assert!(md.contains("frankensim --json package run-0001 ledger.db"));
        assert!(md.contains("apps/observatory/demo.yaml"));
        let json3 = card.render_json(ExplainLevel::Level3CryptographicReplay);
        assert!(json3.contains("\"recommended_action\":\"accept\""));
        assert!(json3.contains("\"mondrian_coverage\":\"0.9600\""));
        assert!(json3.contains("\"ville_e_value\":\"1.1200\""));
        assert!(json3.contains("\"dro_cvar_upper_bound\":\"342.1000\""));
        assert!(json3.contains("\"ldfi_cutsets\":[[\"card:steel316\",\"bc:robin\"]]"));
        assert!(json3.contains("\"why_provenance_sets\":[[\"card:steel316\",\"bc:robin\"]]"));
        assert_eq!(ExplainLevel::parse("3"), Some(ExplainLevel::Level3CryptographicReplay));
        assert_eq!(ExplainLevel::parse("9"), None);
    }

    #[test]
    fn decision_outcome_compose_and_parse_cover_all_variants() {
        assert_eq!(DecisionOutcome::compose([]), DecisionOutcome::NotAssessed);
        assert_eq!(
            DecisionOutcome::compose([DecisionOutcome::Satisfied, DecisionOutcome::Satisfied]),
            DecisionOutcome::Satisfied
        );
        assert_eq!(
            DecisionOutcome::compose([DecisionOutcome::Satisfied, DecisionOutcome::Indeterminate]),
            DecisionOutcome::Indeterminate
        );
        assert_eq!(
            DecisionOutcome::compose([
                DecisionOutcome::Satisfied,
                DecisionOutcome::Indeterminate,
                DecisionOutcome::Violated,
            ]),
            DecisionOutcome::Violated
        );
        assert_eq!(
            DecisionOutcome::compose([
                DecisionOutcome::Violated,
                DecisionOutcome::RunIncomplete,
            ]),
            DecisionOutcome::RunIncomplete
        );
        for outcome in [
            DecisionOutcome::Satisfied,
            DecisionOutcome::Violated,
            DecisionOutcome::Indeterminate,
            DecisionOutcome::NotAssessed,
            DecisionOutcome::RunIncomplete,
        ] {
            assert_eq!(
                DecisionOutcome::parse_engine_str(outcome.as_engine_str()),
                Some(outcome)
            );
        }
    }
}
