//! Artifact G12: 4-Level Galaxy-Brain Progressive-Disclosure [`DecisionCard`]
//! (beads `frankensim-rc-1109-root-3gc12.28.34` and `.28.40`).
//!
//! Renders any FrankenSim decision assessment across four progressive
//! disclosure levels (`--explain-level 0..3`):
//! - **Level 0 (Executive Verdict):** projected verdict, margin + SI unit,
//!   authority color, and recommended action (`<= 512` bytes).
//! - **Level 1 (Diagnostic Attribution):** Level 0 + ranked dominant
//!   uncertainty contributors and explicit non-waivable `no_claim` boundary.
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
//! **Projection-consistency invariant:** The Level-0 verdict is NEVER an
//! independent mutable string; it is deterministically projected from the
//! underlying Level-2/Level-3 witness fields (`project_verdict()`). Mutating
//! any witness (e.g. demoting `Verified -> Estimated` when certification is
//! required, incrementing `false_acceptance_count`, violating Krawczyk
//! contraction `>= 1.0`, or crossing `sos_barrier_margin < 0.0`) immediately
//! flips the projected Level-0 verdict. Unpopulated optional witness fields
//! render explicit `NO-DATA` slots — never silent zeros or blank strings.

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

/// Projected Level-0 executive verdict computed deterministically from Level-2/3
/// witness fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectedVerdict {
    /// Margin is non-negative and all active certification/safety witnesses hold.
    Compliant,
    /// Physical margin or SOS safety barrier is violated (`< 0`), or false-acceptance tripped.
    NonCompliant,
    /// Margin cannot be certified (insufficient authority, Krawczyk contraction >= 1, or missing margin).
    Indeterminate,
    /// Witness inputs contain invalid/non-finite data (fail-closed).
    Refused,
}

impl ProjectedVerdict {
    /// Stable uppercase verdict label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compliant => "COMPLIANT",
            Self::NonCompliant => "NON-COMPLIANT",
            Self::Indeterminate => "INDETERMINATE",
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
    /// Whether `COMPLIANT` demands `ColorRank::Verified` (if `true`, `Estimated` demotes to `INDETERMINATE`).
    pub requires_certified: bool,
    /// Nominal compliance margin (`>= 0` means inside requirement; `None` -> `NO-DATA`).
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
    /// Offline-compiled Putinar SOS barrier margin `h(x)` (`< 0` means unsafe).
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

    /// Deterministically project the Level-0 executive verdict from the
    /// underlying Level-2 / Level-3 witness state.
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

        // 2. Hard safety / adversarial violations force NON-COMPLIANT.
        if w.false_acceptance_count.is_some_and(|c| c > 0) {
            return ProjectedVerdict::NonCompliant;
        }
        if w.sos_barrier_margin.is_some_and(|m| m < 0.0) {
            return ProjectedVerdict::NonCompliant;
        }
        if w.nominal_margin.is_some_and(|m| m < 0.0) {
            return ProjectedVerdict::NonCompliant;
        }

        // 3. Uncertified / uncontracted / missing-margin states force INDETERMINATE.
        if w.nominal_margin.is_none() {
            return ProjectedVerdict::Indeterminate;
        }
        if w.krawczyk_contraction_ratio.is_some_and(|r| r >= 1.0) {
            return ProjectedVerdict::Indeterminate;
        }
        if w.requires_certified && w.authority_color != ColorRank::Verified {
            return ProjectedVerdict::Indeterminate;
        }

        ProjectedVerdict::Compliant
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
        let _ = writeln!(
            out,
            "**[L0 {}]** `{}` | margin={} | authority={} | next={}",
            verdict.as_str(),
            w.subject,
            margin_str,
            color_label(w.authority_color),
            action_str,
        );
        if level == ExplainLevel::Level0Executive {
            if out.len() > MAX_LEVEL0_BYTES {
                out.truncate(MAX_LEVEL0_BYTES.saturating_sub(4));
                out.push_str("...\n");
            }
            return out;
        }

        // Level 1: Diagnostic attribution + no-claim boundary.
        let _ = writeln!(out, "\n### L1 Diagnostic Attribution ({})", w.title);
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
            "{{\"schema\":\"frankensim.report.decision-card.v1\",\"explain_level\":{},\"verdict\":{},\"subject\":{},\"authority\":{},\"margin\":{},\"margin_unit\":{}",
            level.as_u8(),
            escape_json(verdict.as_str()),
            escape_json(&w.subject),
            escape_json(color_label(w.authority_color)),
            w.nominal_margin
                .filter(|x| x.is_finite())
                .map_or_else(|| "\"NO-DATA\"".into(), |x| format!("{x:.17e}")),
            escape_json(&w.margin_unit),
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

fn write_nested_string_arrays(out: &mut String, sets: &[Vec<String>]) {
    out.push('[');
    for (i, set) in sets.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('[');
        for (j, item) in set.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&escape_json(item));
        }
        out.push(']');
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
    fn l0_verdict_is_strictly_projected_from_l2_witness_mutations() {
        let base = DecisionCard::new(certified_witness());
        assert_eq!(base.project_verdict(), ProjectedVerdict::Compliant);
        let l0 = base.render_markdown(ExplainLevel::Level0Executive);
        assert!(l0.contains("[L0 COMPLIANT]"));
        assert!(l0.len() <= MAX_LEVEL0_BYTES);

        // Mutation 1: Demote authority Certified -> Estimated MUST flip L0 COMPLIANT -> INDETERMINATE!
        let mut w_est = certified_witness();
        w_est.authority_color = ColorRank::Estimated;
        assert_eq!(
            DecisionCard::new(w_est).project_verdict(),
            ProjectedVerdict::Indeterminate
        );

        // Mutation 2: Increment false_acceptance_count 0 -> 1 MUST flip L0 -> NON-COMPLIANT!
        let mut w_fa = certified_witness();
        w_fa.false_acceptance_count = Some(1);
        assert_eq!(
            DecisionCard::new(w_fa).project_verdict(),
            ProjectedVerdict::NonCompliant
        );

        // Mutation 3: Krawczyk contraction >= 1.0 MUST flip L0 -> INDETERMINATE!
        let mut w_kraw = certified_witness();
        w_kraw.krawczyk_contraction_ratio = Some(1.05);
        assert_eq!(
            DecisionCard::new(w_kraw).project_verdict(),
            ProjectedVerdict::Indeterminate
        );

        // Mutation 4: SOS barrier margin < 0.0 MUST flip L0 -> NON-COMPLIANT!
        let mut w_sos = certified_witness();
        w_sos.sos_barrier_margin = Some(-0.02);
        assert_eq!(
            DecisionCard::new(w_sos).project_verdict(),
            ProjectedVerdict::NonCompliant
        );

        // Mutation 5: NaN witness MUST fail closed as REFUSED!
        let mut w_nan = certified_witness();
        w_nan.nominal_margin = Some(f64::NAN);
        assert_eq!(
            DecisionCard::new(w_nan).project_verdict(),
            ProjectedVerdict::Refused
        );
    }

    #[test]
    fn unpopulated_l2_fields_render_explicit_no_data_never_silent_zero() {
        let empty = DecisionCardWitness {
            title: "Unpopulated Study".into(),
            subject: "study.fsim".into(),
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
}
