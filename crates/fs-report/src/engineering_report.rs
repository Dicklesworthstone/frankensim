//! Deterministic self-contained HTML engineering report and JSON twin.
//!
//! Bead: `frankensim-extreal-program-f85xj.6.9`
//!
//! Generates a reproducible, single-file HTML report with embedded CSS (zero external assets)
//! and a semantically identical JSON twin for automated inspection. Sections include:
//! 1. Executive Summary & Provenance (Five Explicits, machine fingerprint, constellation lock)
//! 2. DecisionAssessment Block (requirement, margin, P(compliance), flip conditions, next actions)
//! 3. QoI Table with evidence colors (Verified, Validated, Estimated, Waived) and error budgets
//! 4. Discretization Convergence Ladder (rungs, observed order, Richardson extrapolation, GCI)
//! 5. Parameter/BC Uncertainty Section (distributions, bounds, Philox sampling error)
//! 6. Material & Geometry Import Provenance
//! 7. Auto-Generated Known-Gaps and No-Claims Section
//! 8. Replay Instructions

use fs_blake3::{ContentHash, hash_domain};
use crate::evidence_scalar::{
    DominantBudgetTerm, EvidenceScalar, NakedScalarError, NakedScalarViolation, ScalarVerdict,
};
use fs_evidence::Color;
use fs_ladder::ConvergenceResult;
use fs_uq::{UqResult, UqStatus};
use std::fmt::Write as _;

/// Item in the QoI and Error Budget table.
#[derive(Debug, Clone, PartialEq)]
pub struct QoiReportItem {
    /// Identifier / symbol name for the Quantity of Interest.
    pub name: String,
    /// Human-readable explanation of the physical quantity.
    pub description: String,
    /// Nominal computed or estimated value.
    pub nominal_value: f64,
    /// Physical unit (e.g. "K", "W", "Pa").
    pub unit: String,
    /// Epistemic evidence color classification.
    pub color: Color,
    /// Discretization uncertainty bound.
    pub discretization_error: f64,
    /// Parameter and boundary condition uncertainty spread.
    pub parameter_uncertainty: f64,
    /// Surrogate model representation error.
    pub surrogate_error: f64,
    /// Total composed error budget term.
    pub total_uncertainty_budget: f64,
    /// Lineage source URI / root.
    pub source_root: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Reading {
    index: usize,
    time_s: f64,
    value: f64,
}

/// A scalar probe on its recorded clock. Only the summary and a bounded
/// drawing are kept here. The probe artifact retains every sample.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedReadings {
    name: String,
    kind: String,
    unit: String,
    count: usize,
    first: Reading,
    minimum: Reading,
    maximum: Reading,
    last: Reading,
    points: String,
}

impl TimedReadings {
    /// Use the first occurrence of each extreme. The clock must increase
    /// strictly, and each finite reading must have its own finite time.
    #[must_use]
    pub fn from_samples(
        name: &str,
        kind: &str,
        unit: &str,
        times_s: &[f64],
        values: &[f64],
    ) -> Option<Self> {
        if values.is_empty()
            || values.len() != times_s.len()
            || !times_s.iter().chain(values).all(|v| v.is_finite())
            || times_s.windows(2).any(|w| w[1] <= w[0])
        {
            return None;
        }
        let reading = |index: usize| Reading {
            index,
            time_s: times_s[index],
            value: values[index],
        };
        let extrema = |start: usize, end: usize| {
            let (mut low, mut high) = (start, start);
            for i in start + 1..end {
                if values[i] < values[low] {
                    low = i;
                }
                if values[i] > values[high] {
                    high = i;
                }
            }
            (low, high)
        };
        let count = values.len();
        let (lo, hi) = extrema(0, count);
        let mut points = String::new();
        if lo != hi {
            let fraction = |x: f64, a: f64, b: f64| {
                if (b - a).is_finite() {
                    (x - a) / (b - a)
                } else {
                    (x * 0.5 - a * 0.5) / (b * 0.5 - a * 0.5)
                }
            };
            let x = |t| 512.0 * fraction(t, times_s[0], times_s[count - 1]);
            let column = |t| x(t).floor().min(511.0);
            // Keep the entry, both extremes and the exit in time order.
            // Even a single-sample excursion between pixels stays visible.
            let mut start = 0;
            for group in times_s.chunk_by(|a, b| column(*a) == column(*b)) {
                let end = start + group.len();
                let (low, high) = extrema(start, end);
                let mut indices = [start, low, high, end - 1];
                indices.sort_unstable();
                for (j, &i) in indices.iter().enumerate() {
                    if j == 0 || i != indices[j - 1] {
                        let y = 128.0 * fraction(values[i], values[lo], values[hi]);
                        let _ = write!(points, "{:.3},{:.3} ", x(times_s[i]), 128.0 - y);
                    }
                }
                start = end;
            }
        }
        Some(Self {
            name: name.to_owned(),
            kind: kind.to_owned(),
            unit: unit.to_owned(),
            count,
            first: reading(0),
            minimum: reading(lo),
            maximum: reading(hi),
            last: reading(count - 1),
            points,
        })
    }

    fn write_json(&self, out: &mut String) {
        let _ = write!(
            out,
            "    {{\"name\": \"{}\", \"kind\": \"{}\", \"unit\": \"{}\", \"count\": {}",
            escape_json(&self.name),
            escape_json(&self.kind),
            escape_json(&self.unit),
            self.count
        );
        for (key, r) in [
            ("first", self.first),
            ("minimum", self.minimum),
            ("maximum", self.maximum),
            ("last", self.last),
        ] {
            let _ = write!(
                out,
                ", \"{key}\": {{\"index\": {}, \"time_s\": {}, \"value\": {}}}",
                r.index,
                json_num(r.time_s),
                json_num(r.value)
            );
        }
        out.push('}');
    }

    fn write_html(&self, out: &mut String) {
        let name = escape_html(&self.name);
        let unit = escape_html(&self.unit);
        let _ = write!(
            out,
            "<figure class=\"history\"><figcaption><strong>{name}</strong> ({unit}) · {} samples</figcaption>\n<dl>",
            self.count
        );
        let distinguish = self.minimum.value != self.maximum.value
            && html_num(self.minimum.value) == html_num(self.maximum.value);
        for (label, r) in [
            ("Start", self.first),
            ("Lowest", self.minimum),
            ("Highest", self.maximum),
            ("End", self.last),
        ] {
            let _ = write!(
                out,
                "<div><dt>{label}</dt><dd>{} {unit}<br><small>at {} s</small></dd></div>",
                if distinguish {
                    r.value.to_string()
                } else {
                    html_num(r.value)
                },
                r.time_s
            );
        }
        out.push_str("</dl>\n");
        if !self.points.is_empty() {
            let _ = writeln!(
                out,
                "<div class=\"scale\">{} {unit}</div><svg role=\"img\" aria-label=\"{name} ({unit}) over time in seconds\" viewBox=\"-2 -2 516 132\" width=\"100%\">\
                 <path d=\"M0 0H512M0 64H512M0 128H512\" fill=\"none\" stroke=\"#d0d7de\"/>\
                 <polyline fill=\"none\" stroke=\"#0969da\" stroke-width=\"1.5\" stroke-linejoin=\"round\" points=\"{}\"/></svg>\
                 <div class=\"scale\">{} {unit}</div><div class=\"clock\"><span>{} s</span><span>{} s</span></div>",
                self.maximum.value,
                self.points,
                self.minimum.value,
                self.first.time_s,
                self.last.time_s
            );
        }
        out.push_str("</figure>\n");
    }
}

/// Material and interface provenance entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterialReportItem {
    /// Named physical region in the model.
    pub region_name: String,
    /// Content-addressed material card ID.
    pub material_card_id: String,
    /// Thermal conductivity with units.
    pub thermal_conductivity: String,
    /// Specific heat capacity with units.
    pub specific_heat: String,
    /// Mass density with units.
    pub density: String,
    /// Every other number read from the card, each with its name and unit. The page has a column
    /// for them only when a row has some.
    pub other_values: Vec<String>,
    /// Where the card's numbers come from, and the identity of the pack that carried it.
    pub source_pack: String,
}

/// What a thermal joint between two parts costs, copied from the solver's receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct JointReportItem {
    /// Name of the joint in the project.
    pub name: String,
    /// Mean temperature of its side `a` less that of its side `b`, in kelvin.
    pub mean_step_k: f64,
    /// Heat that crosses it from side `a` to side `b`, in watts.
    pub heat_w: f64,
    /// Area of the joint in square metres.
    pub area_m2: f64,
    /// The values are those at the end of a run in time, not of a steady state.
    pub at_the_end: bool,
}

/// Known gap or no-claim boundary item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoClaimItem {
    /// Affected component or physical model.
    pub component: String,
    /// Maturity or validity status.
    pub status: String,
    /// Explicit statement of what is and is not claimed.
    pub statement: String,
}

/// One sourced requirement evaluated against a QoI.
///
/// Every number is copied from the retained requirement evaluation; a
/// renderer never derives a verdict of its own.
#[derive(Debug, Clone, PartialEq)]
pub struct RequirementReportItem {
    /// Requirement identity as the producer recorded it.
    pub id: String,
    /// QoI the requirement constrains.
    pub qoi: String,
    /// Region the requirement is bound to.
    pub region: String,
    /// Effective limit after the sourced safety factor.
    pub effective_limit: f64,
    /// Required margin declared by the requirement.
    pub required_margin: f64,
    /// Nominal achieved margin (limit minus nominal value).
    pub nominal_margin: f64,
    /// Unit shared by the three values above.
    pub unit: String,
    /// Producer-recorded outcome (`indeterminate`, `pass`, `fail`, ...).
    pub outcome: String,
    /// Budget terms with no measured magnitude (`no-data`), in budget order.
    pub unmeasured_terms: Vec<String>,
    /// For an indeterminate outcome: what the measured half-widths (a
    /// conservative linear sum) leave of the distance to the limit. `None`
    /// when nothing is unmeasured. Cooling runs store nominal margin minus
    /// required margin minus the half-widths, which is negative for a value
    /// beyond its limit; assembly runs store the size of the distance minus
    /// the half-widths, at least zero. [`unmeasured_to_overturn`] reads both.
    pub decision_headroom: Option<f64>,
}

/// How large the unmeasured terms must be, combined, to turn the nominal
/// answer over. `left` is nominal margin minus required margin: at or above
/// zero the nominal answer is that the requirement holds, below zero that it
/// is broken. `None` when the measured terms alone reach across the limit.
#[must_use]
pub fn unmeasured_to_overturn(left: f64, decision_headroom: f64) -> Option<f64> {
    let room = if left < 0.0 && decision_headroom < 0.0 {
        // Signed: `left - known`. The distance to the limit is `-left`.
        decision_headroom - 2.0 * left
    } else {
        decision_headroom
    };
    (room > 0.0).then_some(room)
}

/// One term of the engineering uncertainty budget.
///
/// `value` is `None` when the producer recorded the term as NO-DATA; the
/// renderer prints exactly that and never substitutes a zero.
#[derive(Debug, Clone, PartialEq)]
pub struct BudgetTermItem {
    /// QoI the term belongs to.
    pub qoi: String,
    /// Term kind (discretization, model-form, ...).
    pub kind: String,
    /// Producer-recorded state (`no-data`, `measured`, ...).
    pub state: String,
    /// Magnitude when measured.
    pub value: Option<f64>,
    /// Producer-recorded reason for the state.
    pub reason: String,
    /// Owner that must supply the term.
    pub owner: String,
}

struct BudgetSummary {
    missing: Vec<String>,
    known: Option<f64>,
    largest: Option<String>,
}

/// One retained stage receipt the report was projected from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageReceiptItem {
    /// Stage name.
    pub stage: String,
    /// Stage ordinal.
    pub ordinal: u32,
    /// Content hash (hex) of the retained receipt artifact. Ledger operation
    /// ids are deliberately absent: they are ledger coordinates, not content,
    /// and the report must be a pure function of the retained receipts.
    pub receipt_hash: String,
    /// Key/value summary copied from the receipt (never computed here).
    pub summary: Vec<(String, String)>,
}

/// One lineage pointer (label plus content hash, hex).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineageItem {
    /// What the hash identifies.
    pub label: String,
    /// Content hash, hex.
    pub hash: String,
}

/// Run metadata and Five Explicits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReportProvenance {
    /// Semantic code version.
    pub code_version: String,
    /// Exact constellation lock hash.
    pub constellation_lock: String,
    /// Target execution architecture fingerprint.
    pub machine_fingerprint: String,
    /// System of physical units.
    pub units_system: String,
    /// Deterministic pseudo-random number generator seed.
    pub rng_seed: u64,
    /// Wall-clock execution budget in seconds.
    pub wall_budget_s: u64,
    /// Peak memory allocation budget in bytes.
    pub mem_budget_bytes: u64,
}

/// One uncertainty-attribution row derived from `fs_evidence::uncertainty::UncertaintyAttribution`.
#[derive(Debug, Clone, PartialEq)]
pub struct BudgetAttributionItem {
    /// Stable human-readable attribution group label.
    pub group: String,
    /// `"known"` when a finite conservative half-width is admitted, `"unknown"` otherwise.
    pub state: String,
    /// Conservative half-width in the QoI's unit when known.
    pub half_width: Option<f64>,
    /// Fraction of the total known budget in `[0, 1]` when known and nonzero.
    pub share_of_known: Option<f64>,
    /// Reason recorded for unknown sources (empty for known sources).
    pub reason: String,
}

/// One VOI-recommended evidence action for a verdict-flipping unknown.
#[derive(Debug, Clone, PartialEq)]
pub struct NextActionItem {
    /// Engineering uncertainty kind keeping the verdict indeterminate.
    pub unknown: String,
    /// Minimum adverse magnitude attributed to this unknown by flip analysis.
    pub required_magnitude: f64,
    /// Unit shared with the QoI and requirement.
    pub unit: String,
    /// Evidence action label or priced action identifier.
    pub suggested_action: String,
    /// Named evidence gap retained by the uncertainty budget.
    pub reason: String,
}

/// One receipted default surfaced in the report's "Defaults Applied" section
/// (bead `frankensim-extreal-program-f85xj.17.7`).
///
/// An empty `defaults_applied` vector is the goal state for strict
/// validation-grade runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefaultAppliedItem {
    /// Dotted path of the defaulted field.
    pub field: String,
    /// Canonical applied value.
    pub value: String,
    /// Documented rationale explaining why the default was admissible.
    pub rationale: String,
}

/// Comprehensive engineering report data structure.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineeringReport {
    /// Unique run identifier.
    pub run_id: String,
    /// Declared simulation project name.
    pub project_name: String,
    /// Requirement sentences from the producer, presented before the tables.
    /// The JSON twin contains their underlying quantities and verdicts.
    pub answers: Vec<String>,
    /// Producers that ran the full model can explicitly rule out a surrogate.
    /// Other reports retain the distinction between missing data and zero error.
    pub uses_surrogate: Option<bool>,
    /// Provenance metadata and Five Explicits.
    pub provenance: ReportProvenance,
    /// Evaluated Quantities of Interest and error budgets.
    pub qois: Vec<QoiReportItem>,
    /// Thermocouples and scalar field probes recorded over time.
    pub over_time: Vec<TimedReadings>,
    /// Discretization ladder convergence analysis.
    pub convergence: Option<ConvergenceResult>,
    /// Parameter/BC uncertainty quantification results.
    pub uncertainty: Option<UqResult>,
    /// Material cards and physical region properties.
    pub materials: Vec<MaterialReportItem>,
    /// Temperature steps across the thermal joints. A report without joints does not mention them.
    pub joints: Vec<JointReportItem>,
    /// Explicit known gaps and no-claim boundaries.
    pub no_claims: Vec<NoClaimItem>,
    /// Deterministic command to replay this exact run.
    pub replay_command: String,
    /// Sourced requirement evaluations copied from the producer.
    pub requirements: Vec<RequirementReportItem>,
    /// Engineering uncertainty budget terms copied from the producer.
    pub budget_terms: Vec<BudgetTermItem>,
    /// Ranked uncertainty-attribution rows from `fs-evidence`.
    pub budget_attribution: Vec<BudgetAttributionItem>,
    /// VOI-recommended next evidence actions from `fs-voi`.
    pub next_actions: Vec<NextActionItem>,
    /// Receipted defaults applied during project decode (empty for strict runs).
    pub defaults_applied: Vec<DefaultAppliedItem>,
    /// Retained stage receipts this report was projected from.
    pub stages: Vec<StageReceiptItem>,
    /// Lineage pointers (project, solution, receipts) by content hash.
    pub lineage: Vec<LineageItem>,
}

/// Below this magnitude a fixed-decimal rendering would print a nonzero bound
/// or residual as zero (a 1e-7 K solver bound read `0.000000`, a false claim
/// of exactness), so small nonzero values switch to exponent form.
const FIXED_DECIMAL_FLOOR: f64 = 1e-3;

/// Render a possibly-unavailable magnitude for HTML: finite values print with
/// four decimals (four significant digits below 1e-3, never a false zero),
/// anything else prints the literal `NO-DATA`.
fn html_num(value: f64) -> String {
    if !value.is_finite() {
        "NO-DATA".to_string()
    } else if value != 0.0 && value.abs() < FIXED_DECIMAL_FLOOR {
        format!("{value:.3e}")
    } else {
        format!("{value:.4}")
    }
}

/// Format an uncertainty half-width for HTML without producing `±NO-DATA`.
fn html_plus_minus(value: f64) -> String {
    if !value.is_finite() {
        "NO-DATA".to_string()
    } else {
        format!("±{}", html_num(value))
    }
}

/// Keep the six-place spelling where it round-trips. A consumer must be
/// able to reconstruct the budget and compare a margin to its reserve even
/// when the last significant digit lies beyond the displayed precision.
fn json_num(value: f64) -> String {
    if !value.is_finite() {
        "null".to_string()
    } else if value != 0.0 && value.abs() < FIXED_DECIMAL_FLOOR {
        format!("{value:e}")
    } else {
        let fixed = format!("{value:.6}");
        if fixed.parse::<f64>() == Ok(value) {
            fixed
        } else {
            value.to_string()
        }
    }
}

impl EngineeringReport {
    /// Create a new report for a given run and project.
    #[must_use]
    pub fn new(run_id: impl Into<String>, project_name: impl Into<String>) -> Self {
        Self {
            run_id: run_id.into(),
            project_name: project_name.into(),
            answers: Vec::new(),
            uses_surrogate: None,
            provenance: ReportProvenance {
                code_version: env!("CARGO_PKG_VERSION").to_string(),
                constellation_lock: "frankensim-constellation-lock-v1".to_string(),
                machine_fingerprint: "isa=apple-m-series-or-x86;threads=auto".to_string(),
                units_system: "SI (m, kg, s, K, W, Pa)".to_string(),
                rng_seed: 0x0517,
                wall_budget_s: 60,
                mem_budget_bytes: 1024 * 1024 * 1024,
            },
            qois: Vec::new(),
            over_time: Vec::new(),
            convergence: None,
            uncertainty: None,
            materials: Vec::new(),
            joints: Vec::new(),
            no_claims: Vec::new(),
            replay_command: String::new(),
            requirements: Vec::new(),
            budget_terms: Vec::new(),
            budget_attribution: Vec::new(),
            next_actions: Vec::new(),
            defaults_applied: Vec::new(),
            stages: Vec::new(),
            lineage: Vec::new(),
        }
    }

    /// Add a QoI result.
    #[must_use]
    pub fn with_qoi(mut self, item: QoiReportItem) -> Self {
        self.qois.push(item);
        self
    }

    /// Replace the default provenance with the run's recorded Five Explicits.
    #[must_use]
    pub fn with_provenance(mut self, provenance: ReportProvenance) -> Self {
        self.provenance = provenance;
        self
    }

    /// Add a sourced requirement evaluation.
    #[must_use]
    pub fn with_requirement(mut self, item: RequirementReportItem) -> Self {
        self.requirements.push(item);
        self
    }

    /// Add one uncertainty budget term.
    #[must_use]
    pub fn with_budget_term(mut self, item: BudgetTermItem) -> Self {
        self.budget_terms.push(item);
        self
    }

    /// Add one uncertainty attribution entry.
    #[must_use]
    pub fn with_budget_attribution(mut self, item: BudgetAttributionItem) -> Self {
        self.budget_attribution.push(item);
        self
    }

    /// Add one VOI-recommended next evidence action.
    #[must_use]
    pub fn with_next_action(mut self, item: NextActionItem) -> Self {
        self.next_actions.push(item);
        self
    }

    /// Add one receipted default applied during project decode.
    #[must_use]
    pub fn with_default_applied(mut self, item: DefaultAppliedItem) -> Self {
        self.defaults_applied.push(item);
        self
    }

    /// Add a retained stage receipt row.
    #[must_use]
    pub fn with_stage(mut self, item: StageReceiptItem) -> Self {
        self.stages.push(item);
        self
    }

    /// Add a lineage pointer.
    #[must_use]
    pub fn with_lineage(mut self, item: LineageItem) -> Self {
        self.lineage.push(item);
        self
    }

    /// Add a material provenance row.
    #[must_use]
    pub fn with_material(mut self, item: MaterialReportItem) -> Self {
        self.materials.push(item);
        self
    }

    /// Add the temperature step of a thermal joint.
    #[must_use]
    pub fn with_joint(mut self, item: JointReportItem) -> Self {
        self.joints.push(item);
        self
    }

    /// Add a no-claim boundary.
    #[must_use]
    pub fn with_no_claim(mut self, item: NoClaimItem) -> Self {
        self.no_claims.push(item);
        self
    }

    /// Set the replay command.
    #[must_use]
    pub fn with_replay_command(mut self, command: impl Into<String>) -> Self {
        self.replay_command = command.into();
        self
    }

    /// Attach convergence analysis.
    #[must_use]
    pub fn with_convergence(mut self, conv: ConvergenceResult) -> Self {
        self.convergence = Some(conv);
        self
    }

    /// Attach uncertainty quantification analysis.
    #[must_use]
    pub fn with_uncertainty(mut self, uq: UqResult) -> Self {
        self.uncertainty = Some(uq);
        self
    }

    /// Render deterministic, self-contained HTML report with embedded styling.
    #[must_use]
    pub fn render_html(&self) -> String {
        let mut html = String::with_capacity(32 * 1024);
        html.push_str("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n");
        html.push_str("  <meta charset=\"UTF-8\">\n");
        if !self.answers.is_empty() || !self.over_time.is_empty() || !self.materials.is_empty() {
            html.push_str(
                "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n",
            );
        }
        let _ = write!(
            html,
            "  <title>FrankenSim Engineering Report — {}</title>\n",
            escape_html(&self.project_name)
        );
        html.push_str("  <style>\n");
        html.push_str(
            "    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; line-height: 1.5; color: #1f2328; background: #f6f8fa; margin: 0; padding: 24px; }\n\
             .container { max-width: 1080px; margin: 0 auto; background: #ffffff; border: 1px solid #d0d7de; border-radius: 6px; padding: 32px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }\n\
             h1, h2, h3 { color: #24292f; margin-top: 24px; margin-bottom: 12px; border-bottom: 1px solid #d0d7de; padding-bottom: 6px; }\n\
             table { width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 14px; }\n\
             th, td { border: 1px solid #d0d7de; padding: 8px 12px; text-align: left; }\n\
             td small code { overflow-wrap: anywhere; }\n\
             th { background-color: #f6f8fa; font-weight: 600; }\n\
             .badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 600; }\n\
             .badge-verified { background: #dafbe1; color: #1a7f37; border: 1px solid #2da44e; }\n\
             .badge-validated { background: #ddf4ff; color: #0969da; border: 1px solid #54aeff; }\n\
             .badge-estimated { background: #fff8c5; color: #9a6700; border: 1px solid #d4a72c; }\n\
             .badge-waived { background: #fbefff; color: #8250df; border: 1px solid #c297ff; }\n\
             .alert-box { background: #fff8c5; border: 1px solid #d4a72c; border-radius: 6px; padding: 16px; margin: 16px 0; }\n\
             .code-block { background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 6px; padding: 12px; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 13px; overflow-x: auto; }\n"
        );
        if !self.answers.is_empty() || !self.over_time.is_empty() || !self.materials.is_empty() {
            html.push_str(
                ".container { overflow-wrap: anywhere; }\n\
                 @media screen { table { display: block; max-width: 100%; overflow-x: auto; } }\n\
                 @media screen { td { min-width: 6em; } }\n\
                 .answer { padding: 12px 16px; background: #eef7ff; border-left: 4px solid #0969da; }\n\
                 .history { margin: 20px 0; padding: 12px; border: 1px solid #d0d7de; border-radius: 6px; break-inside: avoid; }\n\
                 .history dl { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 114px), 1fr)); gap: 12px; }\n\
                 .history dd { margin: 0; font-variant-numeric: tabular-nums; }\n\
                 .history dt, .history small, .scale, .clock { font-size: 13px; color: #57606a; }\n\
                 .clock { display: flex; justify-content: space-between; gap: 12px; }\n\
                 @media (max-width: 650px) { body { padding: 0; } .container { border: 0; padding: 14px; } h1 { font-size: 24px; } h2 { font-size: 20px; } }\n",
            );
        }
        html.push_str("  </style>\n</head>\n<body>\n<div class=\"container\">\n");

        // 1. Header & Executive Summary
        let _ = write!(
            html,
            "<h1>FrankenSim Engineering Report</h1>\n\
             <p><strong>Project:</strong> {} | <strong>Run ID:</strong> <code>{}</code></p>\n",
            escape_html(&self.project_name),
            escape_html(&self.run_id)
        );

        if !self.answers.is_empty() {
            html.push_str("<h2>1. Answer</h2>\n");
            for line in &self.answers {
                let _ = writeln!(html, "<p class=\"answer\">{}</p>", escape_html(line));
            }
        }
        // Only reports with an Answer use consecutive section numbers.
        // Keep the original headings of other producers' sealed pages.
        let mut next = 3;
        let mut heading = |out: &mut String, old: &str, name: &str| {
            if self.answers.is_empty() {
                let _ = writeln!(out, "<h2>{old}. {name}</h2>");
            } else {
                let _ = writeln!(out, "<h2>{next}. {name}</h2>");
                next += 1;
            }
        };

        // 2. Quantities of Interest & Error Budget (results first for the reader)
        html.push_str("<h2>2. Quantities of Interest &amp; Error Budget</h2>\n");
        html.push_str("<table>\n<tr><th>QoI Name</th><th>Nominal Value</th><th>Unit</th><th>Evidence Color</th><th>Verdict</th><th>Discretization</th><th>Uncertainty</th><th>Surrogate</th><th>Total Budget</th></tr>\n");
        for q in &self.qois {
            let color_badge = match &q.color {
                Color::Verified { .. } => "<span class=\"badge badge-verified\">Verified</span>",
                Color::Validated { .. } => "<span class=\"badge badge-validated\">Validated</span>",
                Color::Estimated { .. } => "<span class=\"badge badge-estimated\">Estimated</span>",
            };
            let verdict = self.qoi_verdict(&q.name);
            let unrecognized = self.unrecognized_qoi_outcomes(&q.name);
            let verdict_cell = if unrecognized.is_empty() {
                format!("<code>{}</code>", verdict.as_str())
            } else {
                format!(
                    "<code>{}</code><br><small>unrecognized outcome: <code>{}</code></small>",
                    verdict.as_str(),
                    escape_html(&unrecognized.join(", "))
                )
            };
            let budget = self.qoi_budget(q);
            let mut total_cell = if budget.missing.is_empty() {
                html_plus_minus(q.total_uncertainty_budget)
            } else {
                let gaps = format!("NO-DATA ({} unmeasured)", budget.missing.len());
                match budget.known {
                    Some(width) => format!("{} known + {gaps}", html_plus_minus(width)),
                    None => gaps,
                }
            };
            if let Some(largest) = budget.largest {
                let _ = write!(total_cell, "<br>Largest known {}", escape_html(&largest));
            }
            let _ = write!(
                html,
                "<tr><td><strong>{}</strong><br><small>{}</small></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td><strong>{}</strong></td></tr>\n",
                escape_html(&q.name),
                escape_html(&q.description),
                html_num(q.nominal_value),
                escape_html(&q.unit),
                color_badge,
                verdict_cell,
                html_plus_minus(q.discretization_error),
                html_plus_minus(q.parameter_uncertainty),
                if self.uses_surrogate == Some(false) && !q.surrogate_error.is_finite() {
                    "Not applicable".to_owned()
                } else {
                    html_plus_minus(q.surrogate_error)
                },
                total_cell
            );
        }
        html.push_str("</table>\n");

        if !self.over_time.is_empty() {
            html.push_str("<h3>Over time</h3>\n");
            for series in &self.over_time {
                series.write_html(&mut html);
            }
        }

        // 2a. Requirements
        if !self.requirements.is_empty() {
            html.push_str("<h3>2a. Requirement Evaluations</h3>\n");
            html.push_str("<table>\n<tr><th>QoI</th><th>Region</th><th>Effective Limit</th><th>Required Margin</th><th>Nominal Margin</th><th>Unit</th><th>Outcome</th><th>Requirement Identity</th></tr>\n");
            for r in &self.requirements {
                let _ = write!(
                    html,
                    "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td><code>{}</code></td><td><small><code>{}</code></small></td></tr>\n",
                    escape_html(&r.qoi),
                    escape_html(&r.region),
                    html_num(r.effective_limit),
                    html_num(r.required_margin),
                    html_num(r.nominal_margin),
                    escape_html(&r.unit),
                    escape_html(&r.outcome),
                    escape_html(&r.id)
                );
            }
            html.push_str("</table>\n");
            for r in &self.requirements {
                let Some(headroom) = r.decision_headroom else {
                    continue;
                };
                let left = r.nominal_margin - r.required_margin;
                let (turns, stays) = if left < 0.0 {
                    ("pass", "fails")
                } else {
                    ("fail", "passes")
                };
                let what = escape_html(&r.qoi);
                let missing = escape_html(&r.unmeasured_terms.join(", "));
                let _ = match unmeasured_to_overturn(left, headroom) {
                    Some(room) => write!(
                        html,
                        "<p><strong>What would decide {what}:</strong> the unmeasured terms ({missing}) would have to exceed {} {} combined to make this requirement {turns}; below that it {stays}. Nothing in this run measured them.</p>\n",
                        html_num(room),
                        escape_html(&r.unit)
                    ),
                    None => write!(
                        html,
                        "<p><strong>What would decide {what}:</strong> the measured terms alone reach across the limit, so they have to become smaller. The unmeasured terms ({missing}) come on top.</p>\n"
                    ),
                };
            }
        }

        // 2b. Engineering uncertainty budget terms
        if !self.budget_terms.is_empty() {
            html.push_str("<h3>2b. Engineering Uncertainty Budget Terms</h3>\n");
            html.push_str("<p><em>A term marked <code>no-data</code> has no measured magnitude; the report prints the producer's state and reason and invents nothing.</em></p>\n");
            html.push_str("<table>\n<tr><th>QoI</th><th>Term</th><th>State</th><th>Magnitude</th><th>Reason</th><th>Owner</th></tr>\n");
            for t in &self.budget_terms {
                let magnitude = t.value.map_or_else(|| "NO-DATA".to_string(), html_num);
                let _ = write!(
                    html,
                    "<tr><td>{}</td><td>{}</td><td><code>{}</code></td><td>{}</td><td>{}</td><td>{}</td></tr>\n",
                    escape_html(&t.qoi),
                    escape_html(&t.kind),
                    escape_html(&t.state),
                    magnitude,
                    escape_html(&t.reason),
                    escape_html(&t.owner)
                );
            }
            html.push_str("</table>\n");
        }

        // 2c. Uncertainty Attribution & Recommended Next Actions (VOI)
        if !self.budget_attribution.is_empty() || !self.next_actions.is_empty() {
            html.push_str(
                "<h3>2c. Uncertainty Attribution &amp; Recommended Next Actions (VOI)</h3>\n",
            );
            if !self.budget_attribution.is_empty() {
                html.push_str("<table>\n<tr><th>Source Group</th><th>State</th><th>Conservative Half-Width</th><th>Share of Known</th><th>Notes</th></tr>\n");
                for a in &self.budget_attribution {
                    let hw = a.half_width.map_or_else(|| "NO-DATA".to_string(), html_num);
                    let share = a.share_of_known.map_or_else(
                        || "—".to_string(),
                        |s| format!("{:.1}%", s * 100.0),
                    );
                    let _ = write!(
                        html,
                        "<tr><td>{}</td><td><code>{}</code></td><td>{}</td><td>{}</td><td>{}</td></tr>\n",
                        escape_html(&a.group),
                        escape_html(&a.state),
                        hw,
                        share,
                        escape_html(&a.reason)
                    );
                }
                html.push_str("</table>\n");
            }
            if !self.next_actions.is_empty() {
                html.push_str("<table>\n<tr><th>Flipping Unknown</th><th>Flip Threshold</th><th>Unit</th><th>Suggested Action</th><th>Gap Reason</th></tr>\n");
                for act in &self.next_actions {
                    let _ = write!(
                        html,
                        "<tr><td><code>{}</code></td><td>{}</td><td>{}</td><td><code>{}</code></td><td>{}</td></tr>\n",
                        escape_html(&act.unknown),
                        html_num(act.required_magnitude),
                        escape_html(&act.unit),
                        escape_html(&act.suggested_action),
                        escape_html(&act.reason)
                    );
                }
                html.push_str("</table>\n");
            }
        }

        // 2d. Defaults Applied (No-Silent-Defaults Receipt)
        html.push_str("<h3>2d. Defaults Applied (No-Silent-Defaults Receipt)</h3>\n");
        if self.defaults_applied.is_empty() {
            html.push_str(if self.answers.is_empty() {
                "<p class=\"muted\">None — zero defaults applied (strict validation-grade declaration).</p>\n"
            } else {
                "<p class=\"muted\">No defaults applied (strict validation-grade declaration).</p>\n"
            });
        } else {
            html.push_str("<table>\n<tr><th>Field</th><th>Applied Value</th><th>Rationale</th></tr>\n");
            for d in &self.defaults_applied {
                let _ = write!(
                    html,
                    "<tr><td><code>{}</code></td><td><code>{}</code></td><td>{}</td></tr>\n",
                    escape_html(&d.field),
                    escape_html(&d.value),
                    escape_html(&d.rationale)
                );
            }
            html.push_str("</table>\n");
        }

        // 3. Discretization Convergence Section
        if let Some(conv) = &self.convergence {
            heading(&mut html, "3", "Discretization Convergence Ladder");
            let _ = write!(
                html,
                "<p><strong>Target QoI:</strong> {} | <strong>Status:</strong> <code>{}</code> | <strong>Theoretical Order:</strong> {:.2} | <strong>Observed Order:</strong> {}</p>\n",
                escape_html(&conv.qoi_name),
                conv.status.label(),
                conv.theoretical_order,
                conv.observed_order
                    .map_or("N/A".to_string(), |v| format!("{v:.3}"))
            );
            html.push_str("<table>\n<tr><th>Rung</th><th>Mesh ID</th><th>h (spacing)</th><th>DOF</th><th>QoI Value</th><th>Solver Status</th></tr>\n");
            for r in &conv.admitted_rungs {
                let _ = write!(
                    html,
                    "<tr><td>{}</td><td><code>{}</code></td><td>{:.4} {}</td><td>{}</td><td>{:.4} {}</td><td>{}</td></tr>\n",
                    r.ordinal,
                    escape_html(&r.mesh_id),
                    r.h,
                    escape_html(&r.h_unit),
                    r.dof,
                    r.qoi_value,
                    escape_html(&r.qoi_unit),
                    escape_html(&r.solver_status)
                );
            }
            html.push_str("</table>\n");
            if let Some(extrap) = conv.richardson_extrapolated_qoi {
                let _ = write!(
                    html,
                    "<p><strong>Richardson Extrapolated Continuum Value:</strong> {:.4} | <strong>Grid Convergence Index (GCI):</strong> {}</p>\n",
                    extrap,
                    conv.discretization_error_gci
                        .map_or("N/A".to_string(), |g| format!("{:.3}%", g * 100.0))
                );
            }
        }

        // 4. Parameter / BC Uncertainty Section
        if let Some(uq) = &self.uncertainty {
            heading(
                &mut html,
                "4",
                "Parameter &amp; Boundary Condition Uncertainty",
            );
            let color = match &uq.evidence_color {
                Color::Verified { .. } => "Verified",
                Color::Validated { .. } => "Validated",
                Color::Estimated { .. } => "Estimated",
            };
            let _ = write!(
                html,
                "<p><strong>Propagation Method:</strong> {:?} | <strong>Status:</strong> {} | <strong>Samples Evaluated:</strong> {} | <strong>Evidence:</strong> {color}</p>\n",
                uq.method_used,
                uq.status.label(),
                uq.samples_evaluated
            );
            if let Some(reason) = &uq.rejection_reason {
                let _ = writeln!(
                    html,
                    "<p><strong>Reason:</strong> {}</p>",
                    escape_html(reason)
                );
            }
            if uq.status == UqStatus::Complete {
                html.push_str("<p>Empirical sample statistics; no confidence interval or physical-validation claim.</p>\n");
                let _ = write!(
                    html,
                    "<p><strong>Estimated standard error of the sample mean:</strong> {}</p>\n",
                    html_num(uq.sampling_error)
                );
                if let (Some(m), Some(s)) = (uq.mean, uq.std_dev) {
                    let _ = write!(
                        html,
                        "<p><strong>Sample statistics:</strong> Mean = {}, StdDev = {}, Observed range = [{}, {}]</p>\n",
                        html_num(m),
                        html_num(s),
                        html_num(uq.interval_bounds[0]),
                        html_num(uq.interval_bounds[1])
                    );
                }
                if let Some(p_comp) = uq.probability_of_compliance {
                    let _ = write!(
                        html,
                        "<p><strong>Empirical compliance frequency:</strong> <strong>{:.2}%</strong></p>\n",
                        p_comp * 100.0
                    );
                }
            }
        }

        // 5. Materials & Geometry Import
        if !self.materials.is_empty() {
            heading(&mut html, "5", "Material &amp; Interface Provenance");
            let others = self.materials.iter().any(|m| !m.other_values.is_empty());
            let head = if others { "<th>Other values</th>" } else { "" };
            let _ = write!(
                html,
                "<table>\n<tr><th>Region</th><th>Material Card</th><th>Conductivity k</th><th>Specific Heat Cp</th><th>Density ρ</th>{head}<th>Source and pack</th></tr>\n"
            );
            for m in &self.materials {
                let cell = if others {
                    format!("<td>{}</td>", escape_html(&m.other_values.join("; ")))
                } else {
                    String::new()
                };
                let _ = write!(
                    html,
                    "<tr><td><strong>{}</strong></td><td><small><code>{}</code></small></td><td>{}</td><td>{}</td><td>{}</td>{cell}<td><small><code>{}</code></small></td></tr>\n",
                    escape_html(&m.region_name),
                    escape_html(&m.material_card_id),
                    escape_html(&m.thermal_conductivity),
                    escape_html(&m.specific_heat),
                    escape_html(&m.density),
                    escape_html(&m.source_pack)
                );
            }
            html.push_str("</table>\n");
        }

        if !self.joints.is_empty() {
            html.push_str("<h3>What the joints cost</h3>\n<table>\n<tr><th>Joint</th><th>Mean temperature step</th><th>Heat through it</th><th>Area</th></tr>\n");
            for joint in &self.joints {
                let when = if joint.at_the_end {
                    ", at the end of the run"
                } else {
                    ""
                };
                let _ = write!(
                    html,
                    "<tr><td><strong>{}</strong></td><td>{:.4} K{when}</td><td>{:.4} W</td><td>{:.4} cm²</td></tr>\n",
                    escape_html(&joint.name),
                    joint.mean_step_k.abs(),
                    joint.heat_w.abs(),
                    joint.area_m2 * 1e4
                );
            }
            html.push_str("</table>\n");
        }

        // 5b. Retained stage receipts
        if !self.stages.is_empty() {
            heading(&mut html, "5b", "Retained Stage Receipts");
            html.push_str("<p><em>Every value in this report is projected from one of these ledger artifacts; the hashes are the audit trail.</em></p>\n");
            html.push_str("<table>\n<tr><th>Ordinal</th><th>Stage</th><th>Receipt Hash</th><th>Summary (copied from the receipt)</th></tr>\n");
            for s in &self.stages {
                let mut summary = String::new();
                for (index, (key, value)) in s.summary.iter().enumerate() {
                    if index > 0 {
                        summary.push_str("<br>");
                    }
                    let _ = write!(
                        summary,
                        "<code>{}</code> = {}",
                        escape_html(key),
                        escape_html(value)
                    );
                }
                let _ = write!(
                    html,
                    "<tr><td>{}</td><td><strong>{}</strong></td><td><small><code>{}</code></small></td><td><small>{}</small></td></tr>\n",
                    s.ordinal,
                    escape_html(&s.stage),
                    escape_html(&s.receipt_hash),
                    summary
                );
            }
            html.push_str("</table>\n");
        }

        // 5c. Lineage
        if !self.lineage.is_empty() {
            heading(&mut html, "5c", "Lineage");
            html.push_str("<table>\n<tr><th>Artifact</th><th>Content Hash</th></tr>\n");
            for l in &self.lineage {
                let _ = write!(
                    html,
                    "<tr><td>{}</td><td><small><code>{}</code></small></td></tr>\n",
                    escape_html(&l.label),
                    escape_html(&l.hash)
                );
            }
            html.push_str("</table>\n");
        }

        // 6. Known Gaps & No-Claims Section
        heading(&mut html, "6", "Known Gaps &amp; No-Claims Boundaries");
        html.push_str("<div class=\"alert-box\">\n");
        html.push_str("<p><em>FrankenSim makes explicit no-claim boundaries where physical validation or continuum authority is absent:</em></p>\n<ul>\n");
        for nc in &self.no_claims {
            let _ = write!(
                html,
                "<li><strong>{}</strong> [<code>{}</code>]: {}</li>\n",
                escape_html(&nc.component),
                escape_html(&nc.status),
                escape_html(&nc.statement)
            );
        }
        html.push_str("</ul>\n</div>\n");

        // 7. Replay Instructions
        if !self.replay_command.is_empty() {
            heading(&mut html, "7", "Replay &amp; Verification");
            let _ = write!(
                html,
                "<p>Replay this exact simulation run deterministically using the command below:</p>\n\
                 <div class=\"code-block\">{}</div>\n",
                escape_html(&self.replay_command)
            );
        }

        // 8. Provenance & The Five Explicits (placed after results for reader clarity)
        heading(&mut html, "8", "Provenance &amp; The Five Explicits");
        html.push_str("<table>\n");
        html.push_str("<tr><th>Dimension</th><th>Explicit Declaration</th></tr>\n");
        let _ = write!(
            html,
            "<tr><td>Code Version</td><td><code>{}</code></td></tr>\n",
            escape_html(&self.provenance.code_version)
        );
        let _ = write!(
            html,
            "<tr><td>Constellation Lock</td><td><code>{}</code></td></tr>\n",
            escape_html(&self.provenance.constellation_lock)
        );
        let _ = write!(
            html,
            "<tr><td>Machine Fingerprint</td><td><code>{}</code></td></tr>\n",
            escape_html(&self.provenance.machine_fingerprint)
        );
        let _ = write!(
            html,
            "<tr><td>Units System</td><td>{}</td></tr>\n",
            escape_html(&self.provenance.units_system)
        );
        let _ = write!(
            html,
            "<tr><td>Deterministic Seed</td><td><code>0x{:04x}</code></td></tr>\n",
            self.provenance.rng_seed
        );
        let _ = write!(
            html,
            "<tr><td>Budgets</td><td>Wall: {}s | Memory: {} MB</td></tr>\n",
            self.provenance.wall_budget_s,
            self.provenance.mem_budget_bytes / (1024 * 1024)
        );
        html.push_str("</table>\n");

        html.push_str("</div>\n</body>\n</html>\n");
        html
    }

    /// Render semantically identical JSON twin.
    #[must_use]
    pub fn render_json(&self) -> String {
        let mut json = String::with_capacity(16 * 1024);
        json.push_str("{\n");
        let _ = write!(
            json,
            "  \"schema\": \"frankensim.report.engineering.v1\",\n"
        );
        let _ = write!(json, "  \"run_id\": \"{}\",\n", escape_json(&self.run_id));
        let _ = write!(
            json,
            "  \"project_name\": \"{}\",\n",
            escape_json(&self.project_name)
        );

        // Provenance
        json.push_str("  \"provenance\": {\n");
        let _ = write!(
            json,
            "    \"code_version\": \"{}\",\n",
            escape_json(&self.provenance.code_version)
        );
        let _ = write!(
            json,
            "    \"constellation_lock\": \"{}\",\n",
            escape_json(&self.provenance.constellation_lock)
        );
        let _ = write!(
            json,
            "    \"machine_fingerprint\": \"{}\",\n",
            escape_json(&self.provenance.machine_fingerprint)
        );
        let _ = write!(
            json,
            "    \"units_system\": \"{}\",\n",
            escape_json(&self.provenance.units_system)
        );
        let _ = write!(json, "    \"rng_seed\": {},\n", self.provenance.rng_seed);
        let _ = write!(
            json,
            "    \"wall_budget_s\": {},\n",
            self.provenance.wall_budget_s
        );
        let _ = write!(
            json,
            "    \"mem_budget_bytes\": {}\n",
            self.provenance.mem_budget_bytes
        );
        json.push_str("  },\n");

        // QoIs
        if let Some(used) = self.uses_surrogate {
            let _ = writeln!(json, "  \"uses_surrogate\": {used},");
        }
        json.push_str("  \"qois\": [\n");
        for (i, q) in self.qois.iter().enumerate() {
            if i > 0 {
                json.push_str(",\n");
            }
            let color_str = match &q.color {
                Color::Verified { .. } => "Verified",
                Color::Validated { .. } => "Validated",
                Color::Estimated { .. } => "Estimated",
            };
            let verdict = self.qoi_verdict(&q.name);
            let scalar = self.qoi_to_evidence_scalar(q);
            let compact = scalar.as_ref().map_or_else(
                |_| "INVALID-SCALAR".to_string(),
                EvidenceScalar::render_compact_inline,
            );
            let known = match scalar.as_ref().map(EvidenceScalar::dominant_term) {
                Ok(DominantBudgetTerm::Unmeasured { known_half_width, .. }) => *known_half_width,
                Ok(DominantBudgetTerm::Measured { half_width, .. }) => Some(*half_width),
                Ok(DominantBudgetTerm::ExactZero) => Some(0.0),
                Err(_) => None,
            };
            let _ = write!(
                json,
                "    {{\"name\": \"{}\", \"value\": {}, \"unit\": \"{}\", \"color\": \"{}\", \"verdict\": \"{}\", \"discretization_error\": {}, \"parameter_uncertainty\": {}, \"surrogate_error\": {}, \"total_budget\": {}, \"known_half_width\": {}, \"source_root\": \"{}\", \"compact_summary\": \"{}\"}}",
                escape_json(&q.name),
                json_num(q.nominal_value),
                escape_json(&q.unit),
                color_str,
                verdict.as_str(),
                json_num(q.discretization_error),
                json_num(q.parameter_uncertainty),
                json_num(q.surrogate_error),
                json_num(q.total_uncertainty_budget),
                known.map_or_else(|| "null".to_string(), |v| v.to_string()),
                escape_json(&q.source_root),
                escape_json(&compact)
            );
        }
        json.push_str("\n  ],\n");

        if !self.over_time.is_empty() {
            json.push_str("  \"over_time\": [\n");
            for (i, series) in self.over_time.iter().enumerate() {
                if i > 0 {
                    json.push_str(",\n");
                }
                series.write_json(&mut json);
            }
            json.push_str("\n  ],\n");
        }

        // Requirements
        json.push_str("  \"requirements\": [\n");
        for (i, r) in self.requirements.iter().enumerate() {
            if i > 0 {
                json.push_str(",\n");
            }
            let _ = write!(
                json,
                "    {{\"id\": \"{}\", \"qoi\": \"{}\", \"region\": \"{}\", \"effective_limit\": {}, \"required_margin\": {}, \"nominal_margin\": {}, \"unit\": \"{}\", \"outcome\": \"{}\", \"unmeasured_terms\": [{}], \"decision_headroom\": {}}}",
                escape_json(&r.id),
                escape_json(&r.qoi),
                escape_json(&r.region),
                json_num(r.effective_limit),
                json_num(r.required_margin),
                json_num(r.nominal_margin),
                escape_json(&r.unit),
                escape_json(&r.outcome),
                r.unmeasured_terms
                    .iter()
                    .map(|term| format!("\"{}\"", escape_json(term)))
                    .collect::<Vec<_>>()
                    .join(", "),
                r.decision_headroom.map_or_else(|| "null".to_string(), json_num)
            );
        }
        json.push_str("\n  ],\n");

        // Budget terms
        json.push_str("  \"budget_terms\": [\n");
        for (i, t) in self.budget_terms.iter().enumerate() {
            if i > 0 {
                json.push_str(",\n");
            }
            let value = t.value.map_or_else(|| "null".to_string(), json_num);
            let _ = write!(
                json,
                "    {{\"qoi\": \"{}\", \"kind\": \"{}\", \"state\": \"{}\", \"value\": {}, \"reason\": \"{}\", \"owner\": \"{}\"}}",
                escape_json(&t.qoi),
                escape_json(&t.kind),
                escape_json(&t.state),
                value,
                escape_json(&t.reason),
                escape_json(&t.owner)
            );
        }
        json.push_str("\n  ],\n");

        // Uncertainty attribution (omitted when empty for schema backward compatibility)
        if !self.budget_attribution.is_empty() {
            json.push_str("  \"budget_attribution\": [\n");
            for (i, a) in self.budget_attribution.iter().enumerate() {
                if i > 0 {
                    json.push_str(",\n");
                }
                let hw = a.half_width.map_or_else(|| "null".to_string(), json_num);
                let share = a.share_of_known.map_or_else(|| "null".to_string(), json_num);
                let _ = write!(
                    json,
                    "    {{\"group\": \"{}\", \"state\": \"{}\", \"half_width\": {}, \"share_of_known\": {}, \"reason\": \"{}\"}}",
                    escape_json(&a.group),
                    escape_json(&a.state),
                    hw,
                    share,
                    escape_json(&a.reason)
                );
            }
            json.push_str("\n  ],\n");
        }

        // VOI-recommended next actions (omitted when empty for schema backward compatibility)
        if !self.next_actions.is_empty() {
            json.push_str("  \"next_actions\": [\n");
            for (i, act) in self.next_actions.iter().enumerate() {
                if i > 0 {
                    json.push_str(",\n");
                }
                let _ = write!(
                    json,
                    "    {{\"unknown\": \"{}\", \"required_magnitude\": {}, \"unit\": \"{}\", \"suggested_action\": \"{}\", \"reason\": \"{}\"}}",
                    escape_json(&act.unknown),
                    json_num(act.required_magnitude),
                    escape_json(&act.unit),
                    escape_json(&act.suggested_action),
                    escape_json(&act.reason)
                );
            }
            json.push_str("\n  ],\n");
        }

        // Receipted defaults applied during decode (always present; empty = strict validation-grade)
        json.push_str("  \"defaults_applied\": [");
        if !self.defaults_applied.is_empty() {
            json.push('\n');
            for (i, d) in self.defaults_applied.iter().enumerate() {
                if i > 0 {
                    json.push_str(",\n");
                }
                let _ = write!(
                    json,
                    "    {{\"field\": \"{}\", \"value\": \"{}\", \"rationale\": \"{}\"}}",
                    escape_json(&d.field),
                    escape_json(&d.value),
                    escape_json(&d.rationale)
                );
            }
            json.push_str("\n  ");
        }
        json.push_str("],\n");

        // Stage receipts
        json.push_str("  \"stages\": [\n");
        for (i, s) in self.stages.iter().enumerate() {
            if i > 0 {
                json.push_str(",\n");
            }
            let _ = write!(
                json,
                "    {{\"ordinal\": {}, \"stage\": \"{}\", \"receipt_hash\": \"{}\", \"summary\": {{",
                s.ordinal,
                escape_json(&s.stage),
                escape_json(&s.receipt_hash)
            );
            for (index, (key, value)) in s.summary.iter().enumerate() {
                if index > 0 {
                    json.push_str(", ");
                }
                let _ = write!(json, "\"{}\": \"{}\"", escape_json(key), escape_json(value));
            }
            json.push_str("}}");
        }
        json.push_str("\n  ],\n");

        // Lineage
        json.push_str("  \"lineage\": [\n");
        for (i, l) in self.lineage.iter().enumerate() {
            if i > 0 {
                json.push_str(",\n");
            }
            let _ = write!(
                json,
                "    {{\"label\": \"{}\", \"hash\": \"{}\"}}",
                escape_json(&l.label),
                escape_json(&l.hash)
            );
        }
        json.push_str("\n  ],\n");

        // Materials
        json.push_str("  \"materials\": [\n");
        for (i, m) in self.materials.iter().enumerate() {
            if i > 0 {
                json.push_str(",\n");
            }
            let _ = write!(
                json,
                "    {{\"region\": \"{}\", \"card\": \"{}\", \"thermal_conductivity\": \"{}\", \"specific_heat\": \"{}\", \"density\": \"{}\", \"pack\": \"{}\"",
                escape_json(&m.region_name),
                escape_json(&m.material_card_id),
                escape_json(&m.thermal_conductivity),
                escape_json(&m.specific_heat),
                escape_json(&m.density),
                escape_json(&m.source_pack)
            );
            if !m.other_values.is_empty() {
                let values = m.other_values.iter();
                let quoted = values.map(|v| format!("\"{}\"", escape_json(v)));
                let list = quoted.collect::<Vec<_>>().join(", ");
                let _ = write!(json, ", \"other_values\": [{list}]");
            }
            json.push('}');
        }
        json.push_str("\n  ],\n");

        // Joints
        if !self.joints.is_empty() {
            json.push_str("  \"joints\": [\n");
            for (i, joint) in self.joints.iter().enumerate() {
                if i > 0 {
                    json.push_str(",\n");
                }
                let _ = write!(
                    json,
                    "    {{\"name\": \"{}\", \"mean_step_k\": {:?}, \"heat_a_to_b_w\": {:?}, \"area_m2\": {:?}, \"at_the_end\": {}}}",
                    escape_json(&joint.name),
                    joint.mean_step_k,
                    joint.heat_w,
                    joint.area_m2,
                    joint.at_the_end
                );
            }
            json.push_str("\n  ],\n");
        }

        // Convergence
        if let Some(conv) = &self.convergence {
            json.push_str("  \"convergence\": {\n");
            let _ = write!(
                json,
                "    \"qoi_name\": \"{}\",\n",
                escape_json(&conv.qoi_name)
            );
            let _ = write!(json, "    \"status\": \"{}\",\n", conv.status.label());
            let _ = write!(
                json,
                "    \"theoretical_order\": {},\n",
                json_num(conv.theoretical_order)
            );
            // Optional magnitudes print as JSON numbers or null, never as
            // Rust debug text (the section was unexercised until the uniform
            // h-ladder fed it; `Some(..)`/`None` broke the twin's parse).
            let optional = |value: Option<f64>| value.map_or_else(|| "null".to_string(), json_num);
            let _ = write!(
                json,
                "    \"observed_order\": {},\n",
                optional(conv.observed_order)
            );
            let _ = write!(
                json,
                "    \"fit_residual\": {},\n",
                optional(conv.fit_residual)
            );
            let _ = write!(
                json,
                "    \"richardson_extrapolated\": {},\n",
                optional(conv.richardson_extrapolated_qoi)
            );
            let _ = write!(
                json,
                "    \"gci\": {},\n",
                optional(conv.discretization_error_gci)
            );
            let _ = write!(
                json,
                "    \"rejection_reason\": {},\n",
                conv.rejection_reason
                    .as_deref()
                    .map_or_else(|| "null".to_string(), |r| format!("\"{}\"", escape_json(r)))
            );
            json.push_str("    \"rungs\": [\n");
            for (index, r) in conv.admitted_rungs.iter().enumerate() {
                let _ = write!(
                    json,
                    "      {{\"ordinal\": {}, \"mesh_id\": \"{}\", \"h\": {}, \"h_unit\": \"{}\", \"dof\": {}, \"solver_status\": \"{}\", \"solver_residual\": {}, \"qoi_value\": {}, \"qoi_unit\": \"{}\"}}{}\n",
                    r.ordinal,
                    escape_json(&r.mesh_id),
                    json_num(r.h),
                    escape_json(&r.h_unit),
                    r.dof,
                    escape_json(&r.solver_status),
                    json_num(r.solver_residual),
                    json_num(r.qoi_value),
                    escape_json(&r.qoi_unit),
                    if index + 1 < conv.admitted_rungs.len() {
                        ","
                    } else {
                        ""
                    }
                );
            }
            json.push_str("    ]\n");
            json.push_str("  },\n");
        }

        // Uncertainty
        if let Some(uq) = &self.uncertainty {
            json.push_str("  \"uncertainty\": {\n");
            let _ = write!(
                json,
                "    \"qoi_name\": \"{}\",\n",
                escape_json(&uq.qoi_name)
            );
            let _ = write!(json, "    \"method\": \"{:?}\",\n", uq.method_used);
            let _ = write!(json, "    \"samples\": {},\n", uq.samples_evaluated);
            let _ = write!(json, "    \"status\": \"{}\",\n", uq.status.label());
            let color = match &uq.evidence_color {
                Color::Verified { .. } => "Verified",
                Color::Validated { .. } => "Validated",
                Color::Estimated { .. } => "Estimated",
            };
            let _ = write!(json, "    \"evidence_color\": \"{color}\",\n");
            let _ = write!(
                json,
                "    \"result_root\": \"{}\",\n",
                uq.content_hash().to_hex()
            );
            let _ = write!(
                json,
                "    \"rejection_reason\": {},\n",
                uq.rejection_reason
                    .as_deref()
                    .map_or_else(|| "null".to_string(), |r| format!("\"{}\"", escape_json(r)))
            );
            // Unavailable/refused magnitudes are null; retain full f64 precision
            // for these empirical values instead of Rust Option debug text.
            let optional = |value: Option<f64>| {
                value
                    .filter(|x| uq.status == UqStatus::Complete && x.is_finite())
                    .map_or_else(|| "null".to_string(), |x| x.to_string())
            };
            let _ = write!(json, "    \"mean\": {},\n", optional(uq.mean));
            let _ = write!(json, "    \"std_dev\": {},\n", optional(uq.std_dev));
            let _ = write!(
                json,
                "    \"sampling_standard_error\": {},\n",
                optional(Some(uq.sampling_error))
            );
            let _ = write!(
                json,
                "    \"observed_range\": {},\n",
                if uq.status == UqStatus::Complete {
                    format!(
                        "[{}, {}]",
                        optional(Some(uq.interval_bounds[0])),
                        optional(Some(uq.interval_bounds[1]))
                    )
                } else {
                    "null".to_string()
                }
            );
            let _ = write!(
                json,
                "    \"p_compliance\": {},\n",
                optional(uq.probability_of_compliance)
            );
            json.push_str("    \"probability_semantics\": \"empirical-frequency; no confidence or model-error bound\"\n");
            json.push_str("  },\n");
        }

        // No-claims
        json.push_str("  \"no_claims\": [\n");
        for (i, nc) in self.no_claims.iter().enumerate() {
            if i > 0 {
                json.push_str(",\n");
            }
            let _ = write!(
                json,
                "    {{\"component\": \"{}\", \"status\": \"{}\", \"statement\": \"{}\"}}",
                escape_json(&nc.component),
                escape_json(&nc.status),
                escape_json(&nc.statement)
            );
        }
        json.push_str("\n  ],\n");
        let _ = write!(
            json,
            "  \"replay_command\": \"{}\"\n}}\n",
            escape_json(&self.replay_command)
        );

        json
    }

    /// Compute deterministic BLAKE3 content hash.
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        let html = self.render_html();
        hash_domain("org.frankensim.report.engineering.v1", html.as_bytes())
    }

    fn unrecognized_qoi_outcomes(&self, qoi_name: &str) -> Vec<String> {
        let mut unknown = Vec::new();
        for r in self.requirements.iter().filter(|r| r.qoi == qoi_name) {
            if let Err(raw) = ScalarVerdict::try_from_outcome(&r.outcome)
                && !unknown.contains(&raw)
            {
                unknown.push(raw);
            }
        }
        unknown
    }

    fn qoi_verdict(&self, qoi_name: &str) -> ScalarVerdict {
        let mut verdicts = self
            .requirements
            .iter()
            .filter(|r| r.qoi == qoi_name)
            .map(|r| ScalarVerdict::from_outcome(&r.outcome));
        let Some(first) = verdicts.next() else {
            return ScalarVerdict::Unassessed;
        };
        // Worst-case composition across requirements targeting the same QoI:
        // Refused > Fail > Indeterminate > Pass > Unassessed.
        verdicts.fold(first, |acc, next| match (acc, next) {
            (ScalarVerdict::Refused, _) | (_, ScalarVerdict::Refused) => ScalarVerdict::Refused,
            (ScalarVerdict::Fail, _) | (_, ScalarVerdict::Fail) => ScalarVerdict::Fail,
            (ScalarVerdict::Indeterminate, _) | (_, ScalarVerdict::Indeterminate) => {
                ScalarVerdict::Indeterminate
            }
            (ScalarVerdict::Pass, _) | (_, ScalarVerdict::Pass) => ScalarVerdict::Pass,
            (ScalarVerdict::Unassessed, ScalarVerdict::Unassessed) => ScalarVerdict::Unassessed,
        })
    }

    fn qoi_budget(&self, q: &QoiReportItem) -> BudgetSummary {
        // Several requirements can carry the same source rows. Count each
        // source once, in producer order. Conflicting copies are unresolved.
        let mut rows: Vec<(&str, Option<f64>)> = Vec::new();
        for t in self.budget_terms.iter().filter(|t| t.qoi == q.name) {
            let value = t
                .value
                .filter(|v| t.state != "no-data" && v.is_finite() && *v >= 0.0);
            if let Some((_, prior)) = rows.iter_mut().find(|(name, _)| *name == t.kind) {
                if *prior != value {
                    *prior = None;
                }
            } else {
                rows.push((&t.kind, value));
            }
        }
        let mut missing: Vec<_> = rows
            .iter()
            .filter(|(_, value)| value.is_none())
            .map(|(name, _)| (*name).to_string())
            .collect();
        for r in self.requirements.iter().filter(|r| r.qoi == q.name) {
            for term in &r.unmeasured_terms {
                if !missing.contains(term) {
                    missing.push(term.clone());
                }
            }
        }
        let known = if missing.is_empty() {
            q.total_uncertainty_budget
                .is_finite()
                .then_some(q.total_uncertainty_budget)
        } else {
            rows.retain(|(name, _)| !missing.iter().any(|gap| gap == *name));
            fs_evidence::uncertainty::sum_known_half_widths(rows.iter().filter_map(|r| r.1))
        };
        // Older complete reports may have only the three summary columns.
        // They can label a supplied total, never establish a partial sum.
        if rows.is_empty() && missing.is_empty() {
            rows.extend([
                ("discretization", Some(q.discretization_error)),
                ("parameters", Some(q.parameter_uncertainty)),
                ("surrogate", Some(q.surrogate_error)),
            ]);
        }
        let max = rows
            .iter()
            .filter_map(|r| r.1)
            .filter(|v| v.is_finite())
            .fold(0.0, f64::max);
        let largest = (known.is_some() && max > 0.0).then(|| {
            rows.iter()
                .filter_map(|(kind, v)| (*v == Some(max)).then_some(*kind))
                .collect::<Vec<_>>()
                .join(", ")
        });
        BudgetSummary {
            missing,
            known,
            largest,
        }
    }

    fn qoi_to_evidence_scalar(
        &self,
        q: &QoiReportItem,
    ) -> Result<EvidenceScalar, NakedScalarError> {
        let verdict = self.qoi_verdict(&q.name);
        let budget = self.qoi_budget(q);
        let dominant = if !budget.missing.is_empty() {
            DominantBudgetTerm::Unmeasured {
                missing_terms: budget.missing,
                known_half_width: budget.known,
            }
        } else if q.total_uncertainty_budget.is_finite() && q.total_uncertainty_budget > 0.0 {
            DominantBudgetTerm::Measured {
                kind: budget.largest.clone().unwrap_or_else(|| "total".into()),
                half_width: q.total_uncertainty_budget,
            }
        } else if let Color::Verified { lo, hi } = q.color
            && lo.is_finite()
            && hi.is_finite()
            && hi >= lo
        {
            let half = 0.5 * (hi - lo);
            if half == 0.0 {
                DominantBudgetTerm::ExactZero
            } else {
                DominantBudgetTerm::Measured {
                    kind: "verified-enclosure".to_string(),
                    half_width: half,
                }
            }
        } else {
            DominantBudgetTerm::Unmeasured {
                missing_terms: vec!["unquantified-budget".to_string()],
                known_half_width: None,
            }
        };
        EvidenceScalar::try_new(
            q.name.clone(),
            q.nominal_value,
            q.unit.clone(),
            q.color.clone(),
            dominant,
            verdict,
            q.source_root.clone(),
        )
        .map(|scalar| scalar.with_largest_known(budget.largest))
    }

    /// Project every QoI row into a validated compact [`EvidenceScalar`].
    pub fn evidence_scalars(&self) -> Result<Vec<EvidenceScalar>, NakedScalarError> {
        self.qois
            .iter()
            .map(|q| self.qoi_to_evidence_scalar(q))
            .collect()
    }

    /// Fail-closed audit proving that no QoI in this engineering report leaks
    /// as a naked scalar lacking unit, provenance, uncertainty/NO-DATA status,
    /// or non-finite values (bead `frankensim-extreal-program-f85xj.8.7`).
    ///
    /// # Errors
    /// Returns every naked-scalar violation found across QoI items.
    pub fn audit_no_naked_scalars(&self) -> Result<(), Vec<NakedScalarViolation>> {
        let mut violations = Vec::new();
        for (idx, q) in self.qois.iter().enumerate() {
            let surface = format!("engineering_report.qois[{idx}] ({})", q.name);
            if !q.nominal_value.is_finite() {
                violations.push(NakedScalarViolation {
                    surface: surface.clone(),
                    code: "non-finite-nominal",
                    detail: "QoI nominal value must be finite".into(),
                });
            }
            if q.unit.trim().is_empty() {
                violations.push(NakedScalarViolation {
                    surface: surface.clone(),
                    code: "blank-unit",
                    detail: "QoI must declare a physical unit".into(),
                });
            }
            if q.source_root.trim().is_empty() {
                violations.push(NakedScalarViolation {
                    surface: surface.clone(),
                    code: "blank-source-root",
                    detail: "QoI must carry a non-blank provenance/budget source_root".into(),
                });
            }
            // Reject a zero total budget claimed on an Estimated QoI without unmeasured NO-DATA terms.
            if matches!(q.color, Color::Estimated { .. })
                && q.total_uncertainty_budget.is_finite()
                && q.total_uncertainty_budget == 0.0
                && self.qoi_budget(q).missing.is_empty()
            {
                violations.push(NakedScalarViolation {
                    surface: surface.clone(),
                    code: "estimated-zero-budget",
                    detail: "Estimated QoI claims zero total budget without Verified proof or NO-DATA terms".into(),
                });
            }
            if let Err(err) = self.qoi_to_evidence_scalar(q) {
                violations.push(NakedScalarViolation {
                    surface,
                    code: "invalid-evidence-scalar",
                    detail: err.to_string(),
                });
            }
        }
        for (idx, r) in self.requirements.iter().enumerate() {
            if let Err(raw) = ScalarVerdict::try_from_outcome(&r.outcome) {
                violations.push(NakedScalarViolation {
                    surface: format!("engineering_report.requirements[{idx}] ({})", r.id),
                    code: "unrecognized-requirement-outcome",
                    detail: format!(
                        "stored requirement outcome `{raw}` is unrecognized and cannot be treated as UNASSESSED"
                    ),
                });
            }
        }
        if violations.is_empty() {
            Ok(())
        } else {
            Err(violations)
        }
    }
}

fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn escape_json(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod magnitude_tests {
    use super::{html_num, json_num};

    #[test]
    fn small_nonzero_magnitudes_never_render_as_zero() {
        // The heatsink's coupled solver bound (measured 2026-09-26).
        let bound = 1.119_881_623_138_997_8e-7;
        let json = json_num(bound);
        assert_ne!(json, "0.000000");
        assert_eq!(json.parse::<f64>().unwrap().to_bits(), bound.to_bits(), "{json}");
        assert_eq!(html_num(bound), "1.120e-7");
        assert_eq!(json_num(-2.5e-9), "-2.5e-9");
        // Typical magnitudes and exact zero keep their fixed-decimal bytes.
        assert_eq!(json_num(0.0), "0.000000");
        assert_eq!(json_num(20.0), "20.000000");
        assert_eq!(json_num(0.0012), "0.001200");
        for boundary in [0.001_f64, 3.281_284_802_6, 20.015_229, 353.15] {
            for x in [boundary.next_down(), boundary, boundary.next_up()] {
                assert_eq!(json_num(x).parse::<f64>().unwrap().to_bits(), x.to_bits());
            }
        }
        assert_eq!(html_num(301.995_778), "301.9958");
        assert_eq!(json_num(f64::NAN), "null");
        assert_eq!(html_num(f64::INFINITY), "NO-DATA");
    }
}
