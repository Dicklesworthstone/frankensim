//! `compare`: project retained receipts without replaying physics
//! (bead frankensim-rc-root-q61wp.47).
//!
//! Runs need at least one common QoI name, not identical output/requirement
//! sets. Rows are joined by their declared keys; duplicate keys are malformed
//! receipts, never an invitation to select an arbitrary row. Missing values and
//! unavailable arithmetic are JSON null, not zero. A converted delta names its
//! coherent SI unit; the original nominal values and units remain untouched.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use fs_airflow::qoi::ThermalQoiKind;
use fs_airflow::registered_qoi::QoiSemanticId;
use fs_blake3::ContentHash;
use fs_ledger::Ledger;

use crate::assembly_run::budget::EvaluatedQoiBudget;
use crate::assembly_run::{AssemblyExplanation, explain_assembly_run};
use crate::cli_output::amount;
use crate::json_read::JsonValue;
use crate::recompute_fork::{ForkRelation, lookup_fork_lineage};
use crate::report::{LoadedExport, load_export_from, open_export_ledger, refuse};
use crate::run_answer::{error_of, gap, symbol};
use crate::solve::SolveRunId;
use crate::{CommandOutput, OutputMode, RESULT_SCHEMA, escape_text, exit, push_json_string};

const COMMAND: &str = "compare";
const NO_CLAIM: &str = "the comparison projects retained stage receipts of two completed runs and adds no physical, numerical, or validation authority; a changed value is a change between two Estimated candidates, not a verified effect";
const BINDING_KEYS: [&str; 3] = ["run", "project_hash", "import_op"];

struct QoiValue {
    unit: String,
    nominal: String,
    value: f64,
    color: String,
    identity: String,
}

struct QoiDiff {
    name: String,
    left: Option<QoiValue>,
    right: Option<QoiValue>,
    delta: Option<f64>,
    rel_delta: Option<f64>,
    delta_unit: Option<String>,
    reason: Option<&'static str>,
}

impl QoiDiff {
    fn classification(&self) -> &'static str {
        match (&self.left, &self.right) {
            (None, _) => "added",
            (_, None) => "removed",
            (Some(_), Some(_)) if self.reason.is_some() => "incomparable",
            (Some(left), Some(right)) => {
                if left.value == right.value && left.unit == right.unit && left.color == right.color
                {
                    "same"
                } else {
                    "changed"
                }
            }
        }
    }
    fn changed(&self) -> bool {
        self.classification() != "same"
    }
    fn identity_same(&self) -> bool {
        matches!((&self.left, &self.right), (Some(l), Some(r)) if l.identity == r.identity)
    }
}

struct RequirementValue {
    outcome: String,
    nominal_margin: String,
    effective_limit: String,
    unit: String,
}

struct RequirementDiff {
    id: String,
    left: Option<RequirementValue>,
    right: Option<RequirementValue>,
}

impl RequirementDiff {
    fn verdict_changed(&self) -> bool {
        matches!((&self.left, &self.right), (Some(l), Some(r)) if l.outcome != r.outcome)
    }
    fn classification(&self) -> &'static str {
        match (&self.left, &self.right) {
            (None, _) => "added",
            (_, None) => "removed",
            (Some(l), Some(r))
                if l.outcome == r.outcome
                    && l.nominal_margin == r.nominal_margin
                    && l.effective_limit == r.effective_limit =>
            {
                "same"
            }
            _ => "changed",
        }
    }
    fn changed(&self) -> bool {
        self.classification() != "same"
    }
}

#[derive(PartialEq)]
struct TermValue {
    state: String,
    half_width: Option<String>,
}

struct TermDiff {
    kind: String,
    left: Option<TermValue>,
    right: Option<TermValue>,
}

impl TermDiff {
    fn changed(&self) -> bool {
        self.left != self.right
    }
    fn classification(&self) -> &'static str {
        match (&self.left, &self.right) {
            (None, _) => "added",
            (_, None) => "removed",
            _ if self.changed() => "changed",
            _ => "same",
        }
    }
}

struct PackDiff {
    kind: String,
    card_left: Option<String>,
    card_right: Option<String>,
    identity_left: Option<String>,
    identity_right: Option<String>,
}

impl PackDiff {
    fn changed(&self) -> bool {
        self.card_left != self.card_right || self.identity_left != self.identity_right
    }
}

struct StageDiff {
    stage: &'static str,
    left: String,
    right: String,
    differing_keys: Vec<String>,
}

impl StageDiff {
    fn status(&self) -> &'static str {
        if self.differing_keys.is_empty() {
            "unchanged (same receipt)"
        } else if self
            .differing_keys
            .iter()
            .all(|key| BINDING_KEYS.contains(&key.as_str()))
        {
            "unchanged (same inputs; differs only by binding keys)"
        } else {
            "changed"
        }
    }
    fn changed(&self) -> bool {
        self.status() == "changed"
    }
}

const MAX_NEXT_ACTIONS: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
struct EvidenceRegimeSide {
    colors: Vec<String>,
    measured_budget_terms: usize,
    total_budget_terms: usize,
    unmeasured_budget_terms: Vec<String>,
    verification: &'static str,
}

struct EvidenceRegimeDiff {
    left: EvidenceRegimeSide,
    right: EvidenceRegimeSide,
    incomparable: bool,
}

impl EvidenceRegimeDiff {
    fn classification(&self) -> &'static str {
        if self.incomparable {
            "incomparable"
        } else if self.left == self.right {
            "same"
        } else {
            "changed"
        }
    }
    fn changed(&self) -> bool {
        self.classification() != "same"
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct SolverPathSide {
    conduction_schema: Option<String>,
    flow_schema: Option<String>,
    solver_stop_reason: Option<String>,
    mesh_elements: Option<String>,
    mesh_vertices: Option<String>,
    transient_schema: Option<String>,
    radiation_model: Option<String>,
    adaptive_status: Option<String>,
    conduction_authority: Option<String>,
    flow_authority: Option<String>,
}

struct SolverPathDiff {
    left: SolverPathSide,
    right: SolverPathSide,
    differing_fields: Vec<&'static str>,
}

impl SolverPathDiff {
    fn from_sides(left: SolverPathSide, right: SolverPathSide) -> Self {
        let mut differing_fields = Vec::new();
        for (name, same) in [
            ("conduction_schema", left.conduction_schema == right.conduction_schema),
            ("flow_schema", left.flow_schema == right.flow_schema),
            ("solver_stop_reason", left.solver_stop_reason == right.solver_stop_reason),
            ("mesh_elements", left.mesh_elements == right.mesh_elements),
            ("mesh_vertices", left.mesh_vertices == right.mesh_vertices),
            ("transient_schema", left.transient_schema == right.transient_schema),
            ("radiation_model", left.radiation_model == right.radiation_model),
            ("adaptive_status", left.adaptive_status == right.adaptive_status),
            ("conduction_authority", left.conduction_authority == right.conduction_authority),
            ("flow_authority", left.flow_authority == right.flow_authority),
        ] {
            if !same {
                differing_fields.push(name);
            }
        }
        Self {
            left,
            right,
            differing_fields,
        }
    }
    fn classification(&self) -> &'static str {
        if self.differing_fields.is_empty() {
            "same"
        } else {
            "changed"
        }
    }
    fn changed(&self) -> bool {
        !self.differing_fields.is_empty()
    }
}

#[derive(Debug, Clone, Default)]
struct WarningsDiff {
    left_count: usize,
    right_count: usize,
    unchanged_count: usize,
    added: Vec<(String, String)>,
    removed: Vec<(String, String)>,
}

impl WarningsDiff {
    fn from_sets(
        left: &BTreeSet<(String, String)>,
        right: &BTreeSet<(String, String)>,
    ) -> Self {
        let unchanged_count = left.intersection(right).count();
        let added = right.difference(left).cloned().collect();
        let removed = left.difference(right).cloned().collect();
        Self {
            left_count: left.len(),
            right_count: right.len(),
            unchanged_count,
            added,
            removed,
        }
    }
    fn changed(&self) -> bool {
        !self.added.is_empty() || !self.removed.is_empty()
    }
    fn classification(&self) -> &'static str {
        if self.changed() { "changed" } else { "same" }
    }
}

struct NextAction {
    rank: usize,
    category: &'static str,
    action: String,
    reason: String,
}

struct Comparison {
    left_run: String,
    right_run: String,
    project_hash_left: String,
    project_hash_right: String,
    verification: &'static str,
    qoi: Vec<QoiDiff>,
    requirements: Vec<RequirementDiff>,
    terms: Vec<TermDiff>,
    pack_set_root_left: String,
    pack_set_root_right: String,
    packs: Vec<PackDiff>,
    stages: Vec<StageDiff>,
    evidence_regime: EvidenceRegimeDiff,
    solver_path: SolverPathDiff,
    warnings: WarningsDiff,
    next_actions: Vec<NextAction>,
    fork_relation: Option<ForkRelation>,
}

impl Comparison {
    fn same_project(&self) -> bool {
        self.project_hash_left == self.project_hash_right
    }
    fn changed(&self) -> bool {
        !self.same_project()
            || self.qoi.iter().any(QoiDiff::changed)
            || self.requirements.iter().any(RequirementDiff::changed)
            || self.terms.iter().any(TermDiff::changed)
            || self.packs.iter().any(PackDiff::changed)
            || self.pack_set_root_left != self.pack_set_root_right
            || self.stages.iter().any(StageDiff::changed)
            || self.evidence_regime.changed()
            || self.solver_path.changed()
            || self.warnings.changed()
    }
    fn summary(&self) -> String {
        if !self.changed() {
            return "identical runs: no differences in any retained receipt".to_string();
        }
        let mut parts = Vec::new();
        if let Some(fork) = &self.fork_relation
            && !fork.changed_inputs.is_empty()
        {
            let inputs = fork
                .changed_inputs
                .iter()
                .map(|c| format!("{} {} -> {}", c.name, c.old_value, c.new_value))
                .collect::<Vec<_>>()
                .join(", ");
            parts.push(format!("changed inputs: {inputs}"));
        }
        parts.push(format!(
            "{} of {} stages changed",
            self.stages.iter().filter(|stage| stage.changed()).count(),
            self.stages.len()
        ));
        if !self.same_project() {
            parts.push(format!(
                "project hash {} -> {}",
                self.project_hash_left, self.project_hash_right
            ));
        }
        for qoi in self.qoi.iter().filter(|qoi| qoi.changed()) {
            parts.push(format!(
                "{} {} -> {} {} ({})",
                qoi.name,
                qoi.left.as_ref().map_or("absent", |v| v.nominal.as_str()),
                qoi.right.as_ref().map_or("absent", |v| v.nominal.as_str()),
                qoi.right.as_ref().map_or("", |v| v.unit.as_str()),
                qoi.classification()
            ));
        }
        for requirement in self.requirements.iter().filter(|r| r.changed()) {
            match (&requirement.left, &requirement.right) {
                (Some(l), Some(r)) if !requirement.verdict_changed() => parts.push(format!(
                    "verdict {} stays {} (margin {} -> {})",
                    requirement.id, r.outcome, l.nominal_margin, r.nominal_margin
                )),
                (Some(l), Some(r)) => parts.push(format!(
                    "verdict {} {} -> {}",
                    requirement.id, l.outcome, r.outcome
                )),
                _ => parts.push(format!(
                    "requirement {} {}",
                    requirement.id,
                    requirement.classification()
                )),
            }
        }
        for term in self.terms.iter().filter(|term| term.changed()) {
            parts.push(format!(
                "budget term {} {} -> {}",
                term.kind,
                term.left.as_ref().map_or("absent", |v| v.state.as_str()),
                term.right.as_ref().map_or("absent", |v| v.state.as_str())
            ));
        }
        for pack in self.packs.iter().filter(|pack| pack.changed()) {
            parts.push(format!(
                "{} card {} -> {}",
                pack.kind,
                pack.card_left.as_deref().unwrap_or("absent"),
                pack.card_right.as_deref().unwrap_or("absent")
            ));
        }
        parts.join("; ")
    }
}

fn shape_refusal(mode: OutputMode, subject: &str, why: impl Into<String>) -> CommandOutput {
    refuse(
        mode,
        COMMAND,
        exit::REFUSED,
        "cli-compare-receipt-shape",
        subject,
        why,
        "regenerate the run; compare reads retained receipts and never repairs one",
    )
}

fn stage_receipt(
    ledger: &Ledger,
    loaded: &LoadedExport,
    stage: &str,
) -> Result<(String, JsonValue), String> {
    let mut hashes = loaded
        .export
        .stages
        .iter()
        .filter(|(name, _, _)| *name == stage)
        .map(|(_, _, hash)| hash.as_str());
    let hash = hashes
        .next()
        .ok_or_else(|| format!("run {} has no `{stage}` stage receipt", loaded.export.run))?;
    if hashes.next().is_some() {
        return Err(format!(
            "run {} has multiple `{stage}` stage receipts",
            loaded.export.run
        ));
    }
    let content = ContentHash::from_hex(hash)
        .ok_or_else(|| format!("`{stage}` receipt hash `{hash}` is not a content hash"))?;
    let bytes = ledger
        .get_artifact(&content)
        .map_err(|error| format!("reading the `{stage}` receipt failed: {error}"))?
        .ok_or_else(|| format!("the `{stage}` receipt {hash} is not retained in this ledger"))?;
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("the `{stage}` receipt bytes are not UTF-8"))?;
    let value = JsonValue::parse(&text)
        .map_err(|error| format!("the `{stage}` receipt does not parse: {error}"))?;
    Ok((hash.to_string(), value))
}

fn required_str(value: &JsonValue, key: &str, context: &str) -> Result<String, String> {
    value
        .str_field(key)
        .map(str::to_string)
        .ok_or_else(|| format!("{context} is missing string field `{key}`"))
}

fn required_number(value: &JsonValue, key: &str, context: &str) -> Result<String, String> {
    let raw = value
        .get(key)
        .and_then(JsonValue::number_raw)
        .ok_or_else(|| format!("{context} is missing numeric field `{key}`"))?;
    match raw.parse::<f64>() {
        Ok(number) if number.is_finite() => Ok(raw.to_string()),
        _ => Err(format!(
            "{context} numeric field `{key}` is not a finite f64"
        )),
    }
}

fn required_array<'a>(
    value: &'a JsonValue,
    key: &str,
    context: &str,
) -> Result<&'a [JsonValue], String> {
    value
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("{context} is missing array field `{key}`"))
}

/// Index each side independently so a duplicate cannot disappear in a union.
fn indexed<'a>(
    rows: &'a [JsonValue],
    key: &str,
    context: &str,
) -> Result<BTreeMap<String, &'a JsonValue>, String> {
    let mut index = BTreeMap::new();
    for row in rows {
        let name = required_str(row, key, context)?;
        if index.insert(name.clone(), row).is_some() {
            return Err(format!("{context} contains duplicate `{key}` `{name}`"));
        }
    }
    Ok(index)
}

fn union_keys<L, R>(left: &BTreeMap<String, L>, right: &BTreeMap<String, R>) -> BTreeSet<String> {
    left.keys().chain(right.keys()).cloned().collect()
}

fn qoi_value(row: &JsonValue) -> Result<QoiValue, String> {
    let nominal = required_number(row, "value", "QoI row")?;
    Ok(QoiValue {
        unit: required_str(row, "unit", "QoI row")?,
        value: nominal.parse::<f64>().map_err(|error| error.to_string())?,
        nominal,
        color: required_str(row, "color", "QoI row")?,
        identity: required_str(row, "identity", "QoI row")?,
    })
}

/// Differing unit spellings are converted by the canonical quantity parser,
/// not a second unit table. The common QoI name is the semantic join key;
/// dimensional equality alone never matches different named observables.
fn set_delta(row: &mut QoiDiff) {
    let (Some(left), Some(right)) = (&row.left, &row.right) else {
        return;
    };
    let affine = left.unit.trim() == "degC" || right.unit.trim() == "degC";
    let (l, r, unit) = if left.unit == right.unit {
        (
            left.value,
            right.value,
            if affine {
                "K".to_string()
            } else {
                left.unit.clone()
            },
        )
    } else {
        let l = fs_qty::parse::parse_qty(&format!("{} {}", left.nominal, left.unit));
        let r = fs_qty::parse::parse_qty(&format!("{} {}", right.nominal, right.unit));
        match (l, r) {
            (Ok(l), Ok(r)) if l.dims == r.dims => (l.value, r.value, l.dims.unit_string()),
            (Ok(_), Ok(_)) => {
                row.reason = Some("incompatible-dimensions");
                return;
            }
            _ => {
                row.reason = Some("unit-conversion-unavailable");
                return;
            }
        }
    };
    row.delta_unit = Some(unit);
    let delta = r - l;
    if !delta.is_finite() {
        row.reason = Some("delta-overflow");
        return;
    }
    row.delta = Some(delta);
    // Zero baselines and affine origins do not define a relative change.
    if l != 0.0 && !affine {
        let relative = delta / l.abs();
        if relative.is_finite() {
            row.rel_delta = Some(relative);
        }
    }
}

fn diff_qoi(left: &JsonValue, right: &JsonValue) -> Result<Vec<QoiDiff>, String> {
    let left = indexed(
        required_array(left, "qoi", "left QoI receipt")?,
        "name",
        "left QoI row",
    )?;
    let right = indexed(
        required_array(right, "qoi", "right QoI receipt")?,
        "name",
        "right QoI row",
    )?;
    union_keys(&left, &right)
        .into_iter()
        .map(|name| {
            let mut row = QoiDiff {
                left: left.get(&name).map(|v| qoi_value(v)).transpose()?,
                right: right.get(&name).map(|v| qoi_value(v)).transpose()?,
                name,
                delta: None,
                rel_delta: None,
                delta_unit: None,
                reason: None,
            };
            set_delta(&mut row);
            Ok(row)
        })
        .collect()
}

fn requirement_value(row: &JsonValue) -> Result<RequirementValue, String> {
    Ok(RequirementValue {
        outcome: required_str(row, "outcome", "requirement row")?,
        nominal_margin: required_number(row, "nominal_margin_kelvin", "requirement row")?,
        effective_limit: required_number(row, "effective_limit_kelvin", "requirement row")?,
        unit: "kelvin".to_owned(),
    })
}

fn diff_requirements(left: &JsonValue, right: &JsonValue) -> Result<Vec<RequirementDiff>, String> {
    let left = indexed(
        required_array(left, "requirements", "left QoI receipt")?,
        "id",
        "left requirement row",
    )?;
    let right = indexed(
        required_array(right, "requirements", "right QoI receipt")?,
        "id",
        "right requirement row",
    )?;
    union_keys(&left, &right)
        .into_iter()
        .map(|id| {
            Ok(RequirementDiff {
                left: left.get(&id).map(|v| requirement_value(v)).transpose()?,
                right: right.get(&id).map(|v| requirement_value(v)).transpose()?,
                id,
            })
        })
        .collect()
}

fn budget_terms<'a>(receipt: &'a JsonValue, side: &str) -> Result<&'a [JsonValue], String> {
    let budgets = required_array(receipt, "budget", &format!("{side} QoI receipt"))?;
    let budget = budgets
        .first()
        .ok_or_else(|| format!("{side} QoI receipt carries no budget"))?;
    required_array(budget, "terms", &format!("{side} budget"))
}

fn term_value(row: &JsonValue) -> Result<TermValue, String> {
    let half_width = match row.get("upper_kelvin").and_then(JsonValue::number_raw) {
        Some(_) => Some(required_number(row, "upper_kelvin", "budget term")?),
        None => None,
    };
    Ok(TermValue {
        state: required_str(row, "state", "budget term")?,
        half_width,
    })
}

fn diff_terms(left: &JsonValue, right: &JsonValue) -> Result<Vec<TermDiff>, String> {
    let left = indexed(budget_terms(left, "left")?, "kind", "left budget term")?;
    let right = indexed(budget_terms(right, "right")?, "kind", "right budget term")?;
    union_keys(&left, &right)
        .into_iter()
        .map(|kind| {
            Ok(TermDiff {
                left: left.get(&kind).map(|v| term_value(v)).transpose()?,
                right: right.get(&kind).map(|v| term_value(v)).transpose()?,
                kind,
            })
        })
        .collect()
}

fn diff_packs(left: &JsonValue, right: &JsonValue) -> Result<Vec<PackDiff>, String> {
    let packs_left = required_array(left, "packs", "left material receipt")?;
    let packs_right = required_array(right, "packs", "right material receipt")?;
    let mut kinds = Vec::new();
    for pack in packs_left.iter().chain(packs_right) {
        let kind = required_str(pack, "kind", "card pack row")?;
        if !kinds.contains(&kind) {
            kinds.push(kind);
        }
    }
    let find =
        |packs: &[JsonValue], kind: &str| -> Result<(Option<String>, Option<String>), String> {
            let Some(pack) = packs
                .iter()
                .find(|pack| pack.str_field("kind") == Some(kind))
            else {
                return Ok((None, None));
            };
            Ok((
                Some(required_str(pack, "card", "card pack row")?),
                Some(required_str(pack, "identity", "card pack row")?),
            ))
        };
    let mut rows = Vec::with_capacity(kinds.len());
    for kind in kinds {
        let (card_left, identity_left) = find(packs_left, &kind)?;
        let (card_right, identity_right) = find(packs_right, &kind)?;
        rows.push(PackDiff {
            kind,
            card_left,
            card_right,
            identity_left,
            identity_right,
        });
    }
    Ok(rows)
}

fn differing_keys(left: &JsonValue, right: &JsonValue) -> Vec<String> {
    if left == right {
        return Vec::new();
    }
    let (Some(left), Some(right)) = (left.as_object(), right.as_object()) else {
        return vec!["<receipt>".to_string()];
    };
    let mut keys = Vec::new();
    for (key, value) in left {
        match right.iter().find(|(other, _)| other == key) {
            Some((_, other)) if other == value => {}
            _ => keys.push(key.clone()),
        }
    }
    for (key, _) in right {
        if !left.iter().any(|(other, _)| other == key) {
            keys.push(key.clone());
        }
    }
    keys
}

enum BuildError {
    Incomparable(String),
    Shape(String),
}
impl From<String> for BuildError {
    fn from(why: String) -> Self {
        Self::Shape(why)
    }
}

fn comparability(left: &JsonValue, right: &JsonValue) -> Result<(), BuildError> {
    let left = indexed(
        required_array(left, "qoi", "left QoI receipt")?,
        "name",
        "left QoI row",
    )?;
    let right = indexed(
        required_array(right, "qoi", "right QoI receipt")?,
        "name",
        "right QoI row",
    )?;
    if !left.keys().any(|name| right.contains_key(name)) {
        return Err(BuildError::Incomparable(format!(
            "the runs measure different QoIs with no common name ({} vs {})",
            left.keys().cloned().collect::<Vec<_>>().join(","),
            right.keys().cloned().collect::<Vec<_>>().join(",")
        )));
    }
    Ok(())
}

fn scalar_opt(receipt: &JsonValue, path: &[&str]) -> Option<String> {
    match receipt.path(path)? {
        JsonValue::Str(s) => Some(s.clone()),
        JsonValue::Number { raw, .. } => Some(raw.clone()),
        JsonValue::Bool(b) => Some(b.to_string()),
        JsonValue::Null | JsonValue::Array(_) | JsonValue::Object(_) => None,
    }
}

fn solver_path_side(
    conduction: Option<&JsonValue>,
    flow: Option<&JsonValue>,
) -> SolverPathSide {
    SolverPathSide {
        conduction_schema: conduction.and_then(|v| scalar_opt(v, &["schema"])),
        flow_schema: flow.and_then(|v| scalar_opt(v, &["schema"])),
        solver_stop_reason: conduction
            .and_then(|v| scalar_opt(v, &["solver", "stop_reason"]).or_else(|| scalar_opt(v, &["stop_reason"]))),
        mesh_elements: conduction
            .and_then(|v| scalar_opt(v, &["mesh", "elements"]).or_else(|| scalar_opt(v, &["elements"]))),
        mesh_vertices: conduction
            .and_then(|v| scalar_opt(v, &["mesh", "vertices"]).or_else(|| scalar_opt(v, &["vertices"]))),
        transient_schema: conduction.and_then(|v| scalar_opt(v, &["transient", "schema"])),
        radiation_model: conduction.and_then(|v| scalar_opt(v, &["radiation", "model"])),
        adaptive_status: conduction.and_then(|v| scalar_opt(v, &["adaptive", "status"])),
        conduction_authority: conduction.and_then(|v| scalar_opt(v, &["authority"])),
        flow_authority: flow.and_then(|v| scalar_opt(v, &["authority"])),
    }
}

fn collect_stage_warnings(
    stage: &str,
    receipt: &JsonValue,
    out: &mut BTreeSet<(String, String)>,
) {
    if let Some(text) = receipt.str_field("no_claim")
        && !text.trim().is_empty()
    {
        out.insert((stage.to_string(), text.to_string()));
    }
    for (sub_label, path) in [
        ("radiation", &["radiation", "no_claim"][..]),
        ("transient", &["transient", "no_claim"][..]),
        ("adaptive", &["adaptive", "no_claim"][..]),
    ] {
        if let Some(text) = receipt.path(path).and_then(JsonValue::as_str)
            && !text.trim().is_empty()
        {
            out.insert((format!("{stage}.{sub_label}"), text.to_string()));
        }
    }
}

fn evidence_regime_side(
    qoi: &[QoiDiff],
    terms: &[TermDiff],
    is_left: bool,
    verification: &'static str,
) -> EvidenceRegimeSide {
    let mut colors = BTreeSet::new();
    for row in qoi {
        let side = if is_left { &row.left } else { &row.right };
        if let Some(val) = side {
            colors.insert(val.color.clone());
        }
    }
    let mut total_budget_terms = 0usize;
    let mut measured_budget_terms = 0usize;
    let mut unmeasured_budget_terms = BTreeSet::new();
    for row in terms {
        let side = if is_left { &row.left } else { &row.right };
        if let Some(val) = side {
            total_budget_terms += 1;
            if val.state.eq_ignore_ascii_case("no-data") {
                unmeasured_budget_terms.insert(row.kind.clone());
            } else {
                measured_budget_terms += 1;
            }
        }
    }
    EvidenceRegimeSide {
        colors: colors.into_iter().collect(),
        measured_budget_terms,
        total_budget_terms,
        unmeasured_budget_terms: unmeasured_budget_terms.into_iter().collect(),
        verification,
    }
}

fn compute_next_actions(
    same_project: bool,
    qoi: &[QoiDiff],
    requirements: &[RequirementDiff],
    evidence_regime: &EvidenceRegimeDiff,
    solver_path: &SolverPathDiff,
    warnings: &WarningsDiff,
    materials_changed: bool,
) -> Vec<NextAction> {
    let mut actions = Vec::new();
    let mut push = |category: &'static str, action: String, reason: String| {
        if actions.len() < MAX_NEXT_ACTIONS {
            let rank = actions.len() + 1;
            actions.push(NextAction {
                rank,
                category,
                action,
                reason,
            });
        }
    };

    let incomparable: Vec<String> = qoi
        .iter()
        .filter(|row| row.classification() == "incomparable")
        .map(|row| format!("{} ({})", row.name, row.reason.unwrap_or("incomparable")))
        .collect();
    if !incomparable.is_empty() {
        push(
            "incomparable-qoi",
            format!(
                "Reconcile unit/dimension definitions for incomparable QoI rows: {}",
                incomparable.join(", ")
            ),
            "Incompatible dimensions or unavailable unit conversions prevent numeric diffing."
                .to_string(),
        );
    }

    let any_indeterminate = requirements.iter().any(|r| {
        r.left.as_ref().is_some_and(|v| v.outcome == "indeterminate")
            || r.right.as_ref().is_some_and(|v| v.outcome == "indeterminate")
    });
    let unmeasured: BTreeSet<&str> = evidence_regime
        .left
        .unmeasured_budget_terms
        .iter()
        .chain(evidence_regime.right.unmeasured_budget_terms.iter())
        .map(String::as_str)
        .collect();
    if any_indeterminate && !unmeasured.is_empty() {
        let names = unmeasured.into_iter().collect::<Vec<_>>().join(", ");
        push(
            "missing-budget-terms",
            format!("Quantify unmeasured uncertainty terms before treating verdicts as decisive: {names}"),
            "At least one requirement remains indeterminate while budget terms are NO-DATA; semantic comparison does not select a winner."
                .to_string(),
        );
    }

    for req in requirements.iter().filter(|r| r.verdict_changed()) {
        if let (Some(l), Some(r)) = (&req.left, &req.right) {
            push(
                "verdict-changed",
                format!(
                    "Review requirement verdict transition ({} -> {}) alongside evidence colors and margins",
                    l.outcome, r.outcome
                ),
                format!("Requirement `{}` changed compliance verdict between the two runs.", req.id),
            );
        }
    }

    if solver_path.changed() {
        push(
            "solver-path-changed",
            format!(
                "Verify solver/discretization parity across differing fields: {}",
                solver_path.differing_fields.join(", ")
            ),
            "Conduction or flow-network solver paths differ between the compared runs."
                .to_string(),
        );
    }

    if warnings.changed() {
        push(
            "warnings-changed",
            format!(
                "Inspect {} added and {} removed stage no-claim/caveat statements",
                warnings.added.len(),
                warnings.removed.len()
            ),
            "Retained stage caveat or no-claim coverage changed between the two runs.".to_string(),
        );
    }

    let any_verdict_flipped = requirements.iter().any(RequirementDiff::verdict_changed);
    if (materials_changed || !same_project) && !any_verdict_flipped {
        let scope = match (materials_changed, !same_project) {
            (true, true) => "project canonical identity and bound material cards",
            (true, false) => "bound material cards",
            (false, true) => "project canonical identity",
            (false, false) => unreachable!(),
        };
        push(
            "inputs-changed",
            format!("Review {scope} changes; do not rank candidates without decisive declared requirements"),
            "Inputs changed while requirement compliance verdicts did not flip.".to_string(),
        );
    }

    actions
}

fn build(
    ledger: &Ledger,
    left: &LoadedExport,
    right: &LoadedExport,
) -> Result<Comparison, BuildError> {
    let (_, qoi_left) = stage_receipt(ledger, left, "qoi")?;
    let (_, qoi_right) = stage_receipt(ledger, right, "qoi")?;
    comparability(&qoi_left, &qoi_right)?;
    let (_, material_left) = stage_receipt(ledger, left, "material-resolve")?;
    let (_, material_right) = stage_receipt(ledger, right, "material-resolve")?;
    let mut stages = Vec::with_capacity(left.export.stages.len());
    let mut conduction_left: Option<JsonValue> = None;
    let mut conduction_right: Option<JsonValue> = None;
    let mut flow_left: Option<JsonValue> = None;
    let mut flow_right: Option<JsonValue> = None;
    let mut warnings_left = BTreeSet::new();
    let mut warnings_right = BTreeSet::new();
    for (stage, _, hash_left) in &left.export.stages {
        let (_, receipt_left) = stage_receipt(ledger, left, stage)?;
        let (hash_right, receipt_right) = stage_receipt(ledger, right, stage)?;
        collect_stage_warnings(stage, &receipt_left, &mut warnings_left);
        collect_stage_warnings(stage, &receipt_right, &mut warnings_right);
        stages.push(StageDiff {
            stage,
            left: hash_left.clone(),
            right: hash_right,
            differing_keys: differing_keys(&receipt_left, &receipt_right),
        });
        if *stage == "conduction" {
            conduction_left = Some(receipt_left);
            conduction_right = Some(receipt_right);
        } else if *stage == "flow-network" {
            flow_left = Some(receipt_left);
            flow_right = Some(receipt_right);
        }
    }
    if right.export.stages.len() != left.export.stages.len() {
        return Err(BuildError::Shape(format!(
            "the runs completed different stage counts ({} vs {})",
            left.export.stages.len(),
            right.export.stages.len()
        )));
    }
    let qoi = diff_qoi(&qoi_left, &qoi_right)?;
    let requirements = diff_requirements(&qoi_left, &qoi_right)?;
    let terms = diff_terms(&qoi_left, &qoi_right)?;
    let pack_set_root_left =
        required_str(&material_left, "pack_set_root", "left material receipt")?;
    let pack_set_root_right =
        required_str(&material_right, "pack_set_root", "right material receipt")?;
    let packs = diff_packs(&material_left, &material_right)?;
    let same_project = left.export.project_hash == right.export.project_hash;
    let materials_changed =
        pack_set_root_left != pack_set_root_right || packs.iter().any(PackDiff::changed);
    let evidence_regime = EvidenceRegimeDiff {
        left: evidence_regime_side(&qoi, &terms, true, left.export.verification),
        right: evidence_regime_side(&qoi, &terms, false, right.export.verification),
        incomparable: qoi.iter().any(|row| row.classification() == "incomparable"),
    };
    let solver_path = SolverPathDiff::from_sides(
        solver_path_side(conduction_left.as_ref(), flow_left.as_ref()),
        solver_path_side(conduction_right.as_ref(), flow_right.as_ref()),
    );
    let warnings = WarningsDiff::from_sets(&warnings_left, &warnings_right);
    let next_actions = compute_next_actions(
        same_project,
        &qoi,
        &requirements,
        &evidence_regime,
        &solver_path,
        &warnings,
        materials_changed,
    );
    Ok(Comparison {
        left_run: left.export.run.clone(),
        right_run: right.export.run.clone(),
        project_hash_left: left.export.project_hash.clone(),
        project_hash_right: right.export.project_hash.clone(),
        verification: left.export.verification,
        qoi,
        requirements,
        terms,
        pack_set_root_left,
        pack_set_root_right,
        packs,
        stages,
        evidence_regime,
        solver_path,
        warnings,
        next_actions,
        fork_relation: lookup_fork_lineage(ledger, &left.export.run, &right.export.run),
    })
}

fn push_opt(out: &mut String, value: Option<&str>) {
    match value {
        Some(v) => push_json_string(out, v),
        None => out.push_str("null"),
    }
}
fn number(value: Option<f64>) -> String {
    value.map_or_else(|| "null".to_string(), |value| value.to_string())
}

fn render_json(comparison: &Comparison, subject: &str) -> String {
    let mut out = String::from("{\"schema\":");
    push_json_string(&mut out, RESULT_SCHEMA);
    out.push_str(",\"command\":\"compare\",\"status\":\"ok\",\"subject\":");
    push_json_string(&mut out, subject);
    for (key, value) in [
        ("left_run", &comparison.left_run),
        ("right_run", &comparison.right_run),
        ("project_hash_left", &comparison.project_hash_left),
        ("project_hash_right", &comparison.project_hash_right),
    ] {
        let _ = write!(out, ",\"{key}\":");
        push_json_string(&mut out, value);
    }
    let _ = write!(
        out,
        ",\"same_project\":{},\"changed\":{},\"summary\":",
        comparison.same_project(),
        comparison.changed()
    );
    push_json_string(&mut out, &comparison.summary());
    if let Some(fork) = &comparison.fork_relation {
        out.push_str(",\"fork\":{\"parent_run\":");
        push_json_string(&mut out, &fork.parent_run);
        out.push_str(",\"fork_run\":");
        push_json_string(&mut out, &fork.fork_run);
        out.push_str(",\"branch_name\":");
        push_json_string(&mut out, &fork.branch_name);
        let _ = write!(out, ",\"left_is_parent\":{}}},\"changed_inputs\":[", fork.left_is_parent);
        for (i, ch) in fork.changed_inputs.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            push_json_string(&mut out, &ch.name);
            out.push_str(",\"left\":");
            push_json_string(&mut out, &ch.old_value);
            out.push_str(",\"right\":");
            push_json_string(&mut out, &ch.new_value);
            out.push('}');
        }
        out.push(']');
    }
    let _ = write!(
        out,
        ",\"qoi_count\":{},\"qoi_diffs\":[",
        comparison.qoi.len()
    );
    for (index, row) in comparison.qoi.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        push_json_string(&mut out, &row.name);
        let l = row.left.as_ref();
        let r = row.right.as_ref();
        out.push_str(",\"unit_left\":");
        push_opt(&mut out, l.map(|v| v.unit.as_str()));
        out.push_str(",\"unit_right\":");
        push_opt(&mut out, r.map(|v| v.unit.as_str()));
        let _ = write!(
            out,
            ",\"nominal_left\":{},\"nominal_right\":{},\"delta\":{},\"rel_delta\":{},\"color_left\":",
            l.map_or("null", |v| v.nominal.as_str()),
            r.map_or("null", |v| v.nominal.as_str()),
            number(row.delta),
            number(row.rel_delta)
        );
        push_opt(&mut out, l.map(|v| v.color.as_str()));
        out.push_str(",\"color_right\":");
        push_opt(&mut out, r.map(|v| v.color.as_str()));
        out.push_str(",\"color_evolution\":");
        let evolution = match (l, r) {
            (Some(l), Some(r)) if l.color == r.color => "same".to_string(),
            (Some(l), Some(r)) => format!("{}->{}", l.color, r.color),
            _ => row.classification().to_string(),
        };
        push_json_string(&mut out, &evolution);
        let _ = write!(
            out,
            ",\"identity_same\":{},\"classification\":\"{}\",\"delta_unit\":",
            row.identity_same(),
            row.classification()
        );
        push_opt(&mut out, row.delta_unit.as_deref());
        out.push_str(",\"comparison_reason\":");
        push_opt(&mut out, row.reason);
        out.push('}');
    }
    out.push_str("],\"requirements\":[");
    for (index, row) in comparison.requirements.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_json_string(&mut out, &row.id);
        let l = row.left.as_ref();
        let r = row.right.as_ref();
        out.push_str(",\"outcome_left\":");
        push_opt(&mut out, l.map(|v| v.outcome.as_str()));
        out.push_str(",\"outcome_right\":");
        push_opt(&mut out, r.map(|v| v.outcome.as_str()));
        out.push_str(",\"unit\":");
        push_opt(&mut out, l.or(r).map(|v| v.unit.as_str()));
        let _ = write!(
            out,
            ",\"verdict_changed\":{},\"nominal_margin_left\":{},\"nominal_margin_right\":{},\"effective_limit_left\":{},\"effective_limit_right\":{},\"classification\":\"{}\",\"changed\":{}}}",
            row.verdict_changed(),
            l.map_or("null", |v| v.nominal_margin.as_str()),
            r.map_or("null", |v| v.nominal_margin.as_str()),
            l.map_or("null", |v| v.effective_limit.as_str()),
            r.map_or("null", |v| v.effective_limit.as_str()),
            row.classification(),
            row.changed()
        );
    }
    out.push_str("],\"budget_terms\":[");
    for (index, row) in comparison.terms.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"kind\":");
        push_json_string(&mut out, &row.kind);
        out.push_str(",\"state_left\":");
        push_opt(&mut out, row.left.as_ref().map(|v| v.state.as_str()));
        out.push_str(",\"state_right\":");
        push_opt(&mut out, row.right.as_ref().map(|v| v.state.as_str()));
        out.push_str(",\"unit\":");
        push_opt(&mut out, term_unit(row, &comparison.qoi));
        let _ = write!(
            out,
            ",\"half_width_left\":{},\"half_width_right\":{},\"changed\":{},\"classification\":\"{}\"}}",
            row.left
                .as_ref()
                .and_then(|v| v.half_width.as_deref())
                .unwrap_or("null"),
            row.right
                .as_ref()
                .and_then(|v| v.half_width.as_deref())
                .unwrap_or("null"),
            row.changed(),
            row.classification()
        );
    }
    out.push_str("],\"materials\":{\"pack_set_root_left\":");
    push_json_string(&mut out, &comparison.pack_set_root_left);
    out.push_str(",\"pack_set_root_right\":");
    push_json_string(&mut out, &comparison.pack_set_root_right);
    let _ = write!(
        out,
        ",\"changed\":{},\"packs\":[",
        comparison.pack_set_root_left != comparison.pack_set_root_right
            || comparison.packs.iter().any(PackDiff::changed)
    );
    for (index, row) in comparison.packs.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"kind\":");
        push_json_string(&mut out, &row.kind);
        for (key, value) in [
            ("card_left", &row.card_left),
            ("card_right", &row.card_right),
            ("identity_left", &row.identity_left),
            ("identity_right", &row.identity_right),
        ] {
            let _ = write!(out, ",\"{key}\":");
            push_opt(&mut out, value.as_deref());
        }
        let _ = write!(out, ",\"changed\":{}}}", row.changed());
    }
    out.push_str("]},\"stages\":[");
    for (index, row) in comparison.stages.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"stage\":");
        push_json_string(&mut out, row.stage);
        out.push_str(",\"left\":");
        push_json_string(&mut out, &row.left);
        out.push_str(",\"right\":");
        push_json_string(&mut out, &row.right);
        out.push_str(",\"status\":");
        push_json_string(&mut out, row.status());
        out.push_str(",\"differing_keys\":[");
        for (i, key) in row.differing_keys.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_string(&mut out, key);
        }
        out.push_str("]}");
    }
    out.push_str("],\"evidence_regime\":{");
    let push_str_array = |out: &mut String, items: &[String]| {
        out.push('[');
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_string(out, item);
        }
        out.push(']');
    };
    let push_regime_side = |out: &mut String, side: &EvidenceRegimeSide| {
        out.push_str("{\"colors\":");
        push_str_array(out, &side.colors);
        let _ = write!(
            out,
            ",\"measured_budget_terms\":{},\"total_budget_terms\":{},\"unmeasured_budget_terms\":",
            side.measured_budget_terms, side.total_budget_terms
        );
        push_str_array(out, &side.unmeasured_budget_terms);
        out.push_str(",\"verification\":");
        push_json_string(out, side.verification);
        out.push('}');
    };
    out.push_str("\"left\":");
    push_regime_side(&mut out, &comparison.evidence_regime.left);
    out.push_str(",\"right\":");
    push_regime_side(&mut out, &comparison.evidence_regime.right);
    let _ = write!(
        out,
        ",\"classification\":\"{}\",\"changed\":{}}},\"solver_path\":{{",
        comparison.evidence_regime.classification(),
        comparison.evidence_regime.changed()
    );
    let push_solver_side = |out: &mut String, side: &SolverPathSide| {
        out.push('{');
        let fields = [
            ("conduction_schema", side.conduction_schema.as_deref()),
            ("flow_schema", side.flow_schema.as_deref()),
            ("solver_stop_reason", side.solver_stop_reason.as_deref()),
            ("mesh_elements", side.mesh_elements.as_deref()),
            ("mesh_vertices", side.mesh_vertices.as_deref()),
            ("transient_schema", side.transient_schema.as_deref()),
            ("radiation_model", side.radiation_model.as_deref()),
            ("adaptive_status", side.adaptive_status.as_deref()),
            ("conduction_authority", side.conduction_authority.as_deref()),
            ("flow_authority", side.flow_authority.as_deref()),
        ];
        for (i, (key, val)) in fields.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"{key}\":");
            push_opt(out, *val);
        }
        out.push('}');
    };
    out.push_str("\"left\":");
    push_solver_side(&mut out, &comparison.solver_path.left);
    out.push_str(",\"right\":");
    push_solver_side(&mut out, &comparison.solver_path.right);
    out.push_str(",\"differing_fields\":[");
    for (i, field) in comparison.solver_path.differing_fields.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_string(&mut out, field);
    }
    let _ = write!(
        out,
        "],\"classification\":\"{}\",\"changed\":{}}},\"warnings_and_no_claims\":{{\"left_count\":{},\"right_count\":{},\"unchanged_count\":{},\"classification\":\"{}\",\"changed\":{},\"added\":[",
        comparison.solver_path.classification(),
        comparison.solver_path.changed(),
        comparison.warnings.left_count,
        comparison.warnings.right_count,
        comparison.warnings.unchanged_count,
        comparison.warnings.classification(),
        comparison.warnings.changed()
    );
    let push_warning_pairs = |out: &mut String, pairs: &[(String, String)]| {
        for (i, (stage, statement)) in pairs.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"stage\":");
            push_json_string(out, stage);
            out.push_str(",\"statement\":");
            push_json_string(out, statement);
            out.push('}');
        }
    };
    push_warning_pairs(&mut out, &comparison.warnings.added);
    out.push_str("],\"removed\":[");
    push_warning_pairs(&mut out, &comparison.warnings.removed);
    out.push_str("]},\"next_actions\":[");
    for (i, action) in comparison.next_actions.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"rank\":{},\"category\":", action.rank);
        push_json_string(&mut out, action.category);
        out.push_str(",\"action\":");
        push_json_string(&mut out, &action.action);
        out.push_str(",\"reason\":");
        push_json_string(&mut out, &action.reason);
        out.push('}');
    }
    out.push_str("],\"authority\":\"projection-of-retained-receipts\",\"verification\":");
    push_json_string(&mut out, comparison.verification);
    out.push_str(",\"no_claim\":");
    push_json_string(&mut out, NO_CLAIM);
    out.push_str("}\n");
    out
}

/// The errors of both runs for one compared value: their sum as far as somebody measured them, and what nobody did.
/// `None` if no error budget belongs to the value.
fn errors_of(row: &QoiDiff, qoi: &[QoiDiff], terms: &[TermDiff]) -> Option<(f64, Vec<String>)> {
    // An assembly names the value in front of the term. A cooling run has one budget, for its one temperature.
    let kelvin = |q: &&QoiDiff| q.left.as_ref().is_some_and(|v| v.unit == "kelvin");
    let only = kelvin(&row) && qoi.iter().filter(kelvin).count() == 1;
    let mine = terms
        .iter()
        .filter_map(|term| match term.kind.rsplit_once(':') {
            Some((of, kind)) => (of == row.name).then_some((kind, term)),
            None => only.then_some((term.kind.as_str(), term)),
        });
    let mut sum = 0.0;
    let mut unmeasured = Vec::new();
    let mut any = false;
    for (kind, term) in mine {
        any = true;
        for side in [&term.left, &term.right] {
            match side {
                Some(value) if value.state != "no-data" => {
                    sum += value
                        .half_width
                        .as_deref()
                        .and_then(|width| width.parse::<f64>().ok())
                        .unwrap_or(0.0);
                }
                _ => unmeasured.push(error_of(kind).to_owned()),
            }
        }
    }
    unmeasured.dedup();
    any.then_some((sum, unmeasured))
}

/// The unit of an error: that of the value it belongs to.
fn term_unit<'a>(term: &TermDiff, qoi: &'a [QoiDiff]) -> Option<&'a str> {
    let Some((of, _)) = term.kind.rsplit_once(':') else {
        return Some("kelvin");
    };
    let row = qoi.iter().find(|row| row.name == of)?;
    let value = row.left.as_ref().or(row.right.as_ref())?;
    Some(&value.unit)
}

/// What a requirement is called: its name, or for a cooling project the quantity and the region.
fn limit_name(id: &str) -> String {
    JsonValue::parse(id)
        .ok()
        .and_then(|key| {
            let (qoi, region) = (key.str_field("qoi")?, key.str_field("region")?);
            Some(format!("the limit on {qoi} of {region}"))
        })
        .unwrap_or_else(|| id.to_owned())
}

/// What changed, for the reader: each value that differs, whether the change is larger than the errors that both runs
/// know of, and what became of each requirement.
fn in_words(qoi: &[QoiDiff], requirements: &[RequirementDiff], terms: &[TermDiff]) -> String {
    let mut out = String::from("result\n");
    let mut same = 0_usize;
    for row in qoi {
        let name = match row.name.rsplit_once('.') {
            Some((probe, "peak")) => format!("largest size of {probe}"),
            Some((probe, "final")) if qoi.iter().any(|q| q.name == format!("{probe}.peak")) => {
                format!("{probe} at the end")
            }
            Some((probe, "final")) => probe.to_owned(),
            _ => row.name.clone(),
        };
        // How hot something is stands in °C, as `run` says it. A difference stays in K.
        let how_hot = QoiSemanticId::parse(&row.name)
            .is_some_and(|qoi| qoi.qoi_kind() == ThermalQoiKind::AbsoluteTemperature);
        let say = |side: &QoiValue| match symbol(&side.unit) {
            "K" if how_hot => format!("{:.2} °C", side.value - 273.15),
            unit => amount(side.value, unit),
        };
        let line = match (&row.left, &row.right) {
            (Some(_), Some(_)) if row.classification() == "same" => {
                same += 1;
                continue;
            }
            (Some(l), Some(r)) => {
                let mut line = format!("{} in the first run, {} in the second", say(l), say(r));
                if let (Some(delta), Some(unit)) = (row.delta, row.delta_unit.as_deref()) {
                    let more = if delta < 0.0 { "less" } else { "more" };
                    let _ = write!(line, ": {} {more}", gap(delta.abs(), unit));
                    match errors_of(row, qoi, terms) {
                        Some((sum, unknown)) if unknown.is_empty() => {
                            let than = if delta.abs() > sum {
                                "that is more than"
                            } else {
                                "that is not more than"
                            };
                            let sum = gap(sum, unit);
                            let _ = write!(line, "; {than} the known errors of both runs, {sum}");
                        }
                        Some((_, unknown)) => {
                            let unknown = unknown.join(", ");
                            let _ = write!(line, "; nobody measured the error of {unknown}");
                        }
                        None => {}
                    }
                }
                line
            }
            (Some(l), None) => format!("{} in the first run, and the second has none", say(l)),
            (None, Some(r)) => format!("{} in the second run, and the first has none", say(r)),
            (None, None) => continue,
        };
        let _ = writeln!(out, "  {}: {line}", escape_text(&name));
    }
    if same > 0 {
        let what = if same == 1 { "value is" } else { "values are" };
        let _ = writeln!(out, "  {same} {what} the same in both runs");
    }
    for row in requirements {
        let kept = |side: &Option<RequirementValue>| match side.as_ref().map(|v| v.outcome.as_str())
        {
            Some("pass" | "satisfied") => "kept",
            Some("fail" | "violated") => "broken",
            Some(_) => "not decided",
            None => "not asked",
        };
        let (l, r) = (kept(&row.left), kept(&row.right));
        let both = if l == r {
            format!("{l} in both runs")
        } else {
            format!("{l} in the first run, {r} in the second")
        };
        let _ = writeln!(out, "  {}: {both}", escape_text(&limit_name(&row.id)));
    }
    out
}

fn render_text(c: &Comparison, subject: &str) -> String {
    let mut out = format!(
        "status=ok\ncommand=compare\nsubject={}\nleft_run={}\nright_run={}\nproject_hash_left={}\nproject_hash_right={}\nsame_project={}\nchanged={}\n",
        escape_text(subject),
        c.left_run,
        c.right_run,
        c.project_hash_left,
        c.project_hash_right,
        c.same_project(),
        c.changed(),
    );
    if let Some(fork) = &c.fork_relation {
        let _ = writeln!(
            out,
            "fork_parent={}\nfork_run={}\nfork_branch={}",
            fork.parent_run,
            fork.fork_run,
            escape_text(&fork.branch_name),
        );
        for (i, ch) in fork.changed_inputs.iter().enumerate() {
            let _ = writeln!(
                out,
                "changed_input.{i}={} {} -> {}",
                escape_text(&ch.name),
                escape_text(&ch.old_value),
                escape_text(&ch.new_value),
            );
        }
    }
    let _ = writeln!(
        out,
        "summary={}\nqoi_count={}",
        escape_text(&c.summary()),
        c.qoi.len()
    );
    for (i, row) in c.qoi.iter().enumerate() {
        let l = row.left.as_ref();
        let r = row.right.as_ref();
        let _ = writeln!(
            out,
            "qoi.{i}={} {} {} -> {} {} delta={} delta_unit={} color={}->{} classification={} reason={}",
            escape_text(&row.name),
            l.map_or("null", |v| v.nominal.as_str()),
            escape_text(l.map_or("absent", |v| v.unit.as_str())),
            r.map_or("null", |v| v.nominal.as_str()),
            escape_text(r.map_or("absent", |v| v.unit.as_str())),
            number(row.delta),
            escape_text(row.delta_unit.as_deref().unwrap_or("unavailable")),
            escape_text(l.map_or("absent", |v| v.color.as_str())),
            escape_text(r.map_or("absent", |v| v.color.as_str())),
            row.classification(),
            row.reason.unwrap_or("none")
        );
    }
    for (i, row) in c.requirements.iter().enumerate() {
        let l = row.left.as_ref();
        let r = row.right.as_ref();
        let _ = writeln!(
            out,
            "requirement.{i}={} outcome={}->{} nominal_margin={}->{} unit={} classification={}",
            escape_text(&row.id),
            escape_text(l.map_or("absent", |v| v.outcome.as_str())),
            escape_text(r.map_or("absent", |v| v.outcome.as_str())),
            l.map_or("null", |v| v.nominal_margin.as_str()),
            r.map_or("null", |v| v.nominal_margin.as_str()),
            escape_text(l.or(r).map_or("unavailable", |v| v.unit.as_str())),
            row.classification()
        );
    }
    for (i, row) in c.terms.iter().enumerate() {
        let _ = writeln!(
            out,
            "budget_term.{i}={} state={}->{} half_width={}->{} unit={} classification={}",
            escape_text(&row.kind),
            escape_text(row.left.as_ref().map_or("absent", |v| v.state.as_str())),
            escape_text(row.right.as_ref().map_or("absent", |v| v.state.as_str())),
            row.left
                .as_ref()
                .and_then(|v| v.half_width.as_deref())
                .unwrap_or("null"),
            row.right
                .as_ref()
                .and_then(|v| v.half_width.as_deref())
                .unwrap_or("null"),
            escape_text(term_unit(row, &c.qoi).unwrap_or("unavailable")),
            row.classification()
        );
    }
    let _ = writeln!(
        out,
        "materials.pack_set_root={}->{}",
        c.pack_set_root_left, c.pack_set_root_right
    );
    for (i, row) in c.packs.iter().enumerate() {
        let _ = writeln!(
            out,
            "materials.pack.{i}={} card={}->{} changed={}",
            escape_text(&row.kind),
            escape_text(row.card_left.as_deref().unwrap_or("absent")),
            escape_text(row.card_right.as_deref().unwrap_or("absent")),
            row.changed()
        );
    }
    for row in &c.stages {
        let _ = writeln!(
            out,
            "stage.{}={} {} -> {}",
            row.stage,
            row.status(),
            row.left,
            row.right
        );
    }
    let _ = writeln!(
        out,
        "evidence_regime={} measured_terms={}/{}->{}/{} changed={}",
        c.evidence_regime.classification(),
        c.evidence_regime.left.measured_budget_terms,
        c.evidence_regime.left.total_budget_terms,
        c.evidence_regime.right.measured_budget_terms,
        c.evidence_regime.right.total_budget_terms,
        c.evidence_regime.changed()
    );
    let _ = writeln!(
        out,
        "solver_path={} differing_fields={} changed={}",
        c.solver_path.classification(),
        if c.solver_path.differing_fields.is_empty() {
            "none".to_string()
        } else {
            c.solver_path.differing_fields.join(",")
        },
        c.solver_path.changed()
    );
    let _ = writeln!(
        out,
        "warnings_and_no_claims={} left={} right={} added={} removed={} changed={}",
        c.warnings.classification(),
        c.warnings.left_count,
        c.warnings.right_count,
        c.warnings.added.len(),
        c.warnings.removed.len(),
        c.warnings.changed()
    );
    for action in &c.next_actions {
        let _ = writeln!(
            out,
            "next_action.{}={} action={} reason={}",
            action.rank,
            action.category,
            escape_text(&action.action),
            escape_text(&action.reason)
        );
    }
    let _ = writeln!(
        out,
        "authority=projection-of-retained-receipts\nverification={}\nno_claim={}",
        c.verification,
        escape_text(NO_CLAIM)
    );
    out.push_str(&in_words(&c.qoi, &c.requirements, &c.terms));
    out
}

/// Execute the `compare` verb. Both exports are verified before diffing.
#[must_use]
pub fn compare_path(
    left_run: &str,
    right_run: &str,
    ledger_path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    if left_run.starts_with("system-") || right_run.starts_with("system-") {
        return crate::system_ledger::compare(left_run, right_run, ledger_path, mode);
    }
    if left_run.starts_with("study-") || right_run.starts_with("study-") {
        let subject = format!("{left_run}..{right_run}");
        let (ledger, _) = match open_export_ledger(COMMAND, &subject, ledger_path, mode) {
            Ok(pair) => pair,
            Err(out) => return out,
        };
        let (first, second) = match [left_run, right_run].map(|id| crate::study::kept(&ledger, id))
        {
            [Ok(left), Ok(right)] => (left, right),
            [Err(why), _] | [_, Err(why)] => {
                return refuse(
                    mode,
                    COMMAND,
                    exit::REFUSED,
                    "cli-compare-study-load",
                    &subject,
                    why,
                    "pass two study run IDs retained in the same ledger",
                );
            }
        };
        if first.driver != second.driver || first.kind != second.kind {
            return refuse(
                mode,
                COMMAND,
                exit::REFUSED,
                "cli-compare-kind-mismatch",
                &subject,
                "the studies ask different kinds of questions",
                "compare two runs of the same kind of study",
            );
        }
        if first.driver == "assembly-study-v1" && first.kind.as_deref() == Some("design") {
            // Keep the design-specific test of comparability, winning choice and work saved.
            drop(ledger);
            return crate::study::assembly::compare_study_runs(
                left_run,
                right_run,
                ledger_path,
                mode,
            );
        }
        return crate::kept_run::compare([left_run, right_run], &[first.run, second.run], mode);
    }
    let subject = format!("{left_run}..{right_run}");
    // A kitchen, a cooling network and other single commands keep one result, and are compared by it.
    match [left_run, right_run].map(crate::workflow_ledger::is_workflow_run_id) {
        [true, true] => {
            return crate::workflow_ledger::compare(left_run, right_run, ledger_path, mode);
        }
        [false, false] => {}
        _ => {
            return refuse(
                mode,
                COMMAND,
                exit::REFUSED,
                "cli-compare-kind-mismatch",
                &subject,
                "the two runs come from different commands, and their results hold different figures",
                "compare two runs of the same command",
            );
        }
    }
    let (ledger, dir) = match open_export_ledger(COMMAND, &subject, ledger_path, mode) {
        Ok(v) => v,
        Err(output) => return output,
    };

    // Native `(assembly ...)` runs retain their own 6-stage lineage rather than
    // legacy 7-stage `fsim-project` solve receipts. Detect them first so users
    // can compare any two completed assembly runs through the exact same
    // canonical `compare` schema without replaying physics.
    let left_asm = SolveRunId::parse_hex(left_run)
        .and_then(|id| explain_assembly_run(&ledger, id).ok());
    let right_asm = SolveRunId::parse_hex(right_run)
        .and_then(|id| explain_assembly_run(&ledger, id).ok());
    match (left_asm, right_asm) {
        (Some(l), Some(r)) => {
            let mut comparison = match build_from_assembly_explanations(&l, &r) {
                Ok(v) => v,
                Err(BuildError::Shape(why)) => return shape_refusal(mode, &subject, why),
                Err(BuildError::Incomparable(why)) => {
                    return refuse(
                        mode,
                        COMMAND,
                        exit::REFUSED,
                        "cli-compare-project-mismatch",
                        &subject,
                        format!(
                            "the assembly runs share no common probe QoI to diff: {why}; left={} right={}",
                            l.run, r.run
                        ),
                        "compare two assembly runs sharing at least one named probe",
                    );
                }
            };
            comparison.fork_relation = lookup_fork_lineage(&ledger, &l.run, &r.run);
            let stdout = match mode {
                OutputMode::Json => render_json(&comparison, &subject),
                OutputMode::Text => render_text(&comparison, &subject),
            };
            return CommandOutput {
                exit_code: exit::SUCCESS,
                stdout,
                stderr: String::new(),
            };
        }
        (Some(_), None) | (None, Some(_)) => {
            return refuse(
                mode,
                COMMAND,
                exit::REFUSED,
                "cli-compare-project-mismatch",
                &subject,
                "cannot compare an `(assembly ...)` run against a non-assembly run",
                "compare two completed assembly runs or two completed cooling-project runs",
            );
        }
        (None, None) => {}
    }

    let left = match load_export_from(COMMAND, left_run, &ledger, dir.clone(), mode) {
        Ok(v) => v,
        Err(output) => return output,
    };
    let right = match load_export_from(COMMAND, right_run, &ledger, dir, mode) {
        Ok(v) => v,
        Err(output) => return output,
    };
    let comparison = match build(&ledger, &left, &right) {
        Ok(v) => v,
        Err(BuildError::Shape(why)) => return shape_refusal(mode, &subject, why),
        Err(BuildError::Incomparable(why)) => {
            return refuse(
                mode,
                COMMAND,
                exit::REFUSED,
                "cli-compare-project-mismatch",
                &subject,
                format!(
                    "the runs belong to different projects with no common QoI to diff: {why}; {} solved project {} and {} solved project {}",
                    left.export.run,
                    left.export.project_hash,
                    right.export.run,
                    right.export.project_hash
                ),
                "compare runs sharing at least one named QoI; output additions, removals, and changed requirements are supported",
            );
        }
    };
    let stdout = match mode {
        OutputMode::Json => render_json(&comparison, &subject),
        OutputMode::Text => render_text(&comparison, &subject),
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

const ASSEMBLY_STAGE_ORDER: [&str; 6] = ["admit", "lower", "plan", "run", "probe", "report"];

fn extract_assembly_probe_qois(
    exp: &AssemblyExplanation,
    side: &str,
) -> Result<BTreeMap<String, QoiValue>, String> {
    let raw = exp
        .probe_series_json
        .as_deref()
        .ok_or_else(|| format!("{side} assembly run `{}` has no retained probe series", exp.run))?;
    let doc = JsonValue::parse(raw)
        .map_err(|e| format!("{side} assembly probe series JSON invalid: {e}"))?;
    let probes = required_array(&doc, "probes", &format!("{side} assembly probe series"))?;
    let mut out = BTreeMap::new();
    let probe_receipt_id = exp
        .stages
        .iter()
        .find(|(name, _, _)| name == "probe")
        .map_or_else(|| exp.run.clone(), |(_, _, h)| h.clone());

    for row in probes {
        let name = required_str(row, "name", &format!("{side} assembly probe"))?;
        let unit = required_str(row, "unit", &format!("{side} assembly probe"))?;
        let count = row
            .get("count")
            .and_then(JsonValue::as_f64)
            .map_or(1usize, |v| v.max(0.0) as usize);
        let final_raw = required_number(row, "final", &format!("{side} assembly probe `{name}`"))?;
        let final_val = final_raw
            .parse::<f64>()
            .map_err(|e| format!("{side} probe `{name}` final value: {e}"))?;
        let final_key = format!("{name}.final");
        if out
            .insert(
                final_key.clone(),
                QoiValue {
                    unit: unit.clone(),
                    nominal: final_raw,
                    value: final_val,
                    color: "estimated".to_string(),
                    identity: probe_receipt_id.clone(),
                },
            )
            .is_some()
        {
            return Err(format!("{side} assembly probe series contains duplicate `{final_key}`"));
        }
        if count > 1 {
            let peak_raw =
                required_number(row, "peak", &format!("{side} assembly probe `{name}`"))?;
            let peak_val = peak_raw
                .parse::<f64>()
                .map_err(|e| format!("{side} probe `{name}` peak value: {e}"))?;
            let peak_key = format!("{name}.peak");
            if out
                .insert(
                    peak_key.clone(),
                    QoiValue {
                        unit,
                        nominal: peak_raw,
                        value: peak_val,
                        color: "estimated".to_string(),
                        identity: probe_receipt_id.clone(),
                    },
                )
                .is_some()
            {
                return Err(format!(
                    "{side} assembly probe series contains duplicate `{peak_key}`"
                ));
            }
        }
    }
    Ok(out)
}

fn extract_assembly_budget(
    exp: &AssemblyExplanation,
    side: &str,
) -> Result<(BTreeMap<String, RequirementValue>, BTreeMap<String, TermValue>), String> {
    let mut reqs = BTreeMap::new();
    let mut terms = BTreeMap::new();
    let Some(raw) = exp.qoi_budget_json.as_deref() else {
        return Ok((reqs, terms));
    };
    let qb = EvaluatedQoiBudget::from_json(raw)
        .map_err(|e| format!("{side} assembly qoi budget JSON invalid: {e}"))?;
    for r in qb.requirements {
        let val = RequirementValue {
            outcome: r.outcome,
            nominal_margin: format!("{:.17e}", r.nominal_margin),
            effective_limit: format!("{:.17e}", r.effective_limit),
            unit: r.unit.clone(),
        };
        if reqs.insert(r.id.clone(), val).is_some() {
            return Err(format!("{side} assembly budget contains duplicate requirement `{}`", r.id));
        }
    }
    for t in qb.terms {
        let key = format!("{}:{}", t.qoi, t.kind);
        let hw = if t.state == "no-data" {
            None
        } else {
            t.value.filter(|v| v.is_finite()).map(|v| format!("{v:.17e}"))
        };
        if terms
            .insert(
                key.clone(),
                TermValue {
                    state: t.state,
                    half_width: hw,
                },
            )
            .is_some()
        {
            return Err(format!("{side} assembly budget contains duplicate term `{key}`"));
        }
    }
    Ok((reqs, terms))
}

fn build_from_assembly_explanations(
    left: &AssemblyExplanation,
    right: &AssemblyExplanation,
) -> Result<Comparison, BuildError> {
    if left.stages_completed < 5 || right.stages_completed < 5 {
        return Err(BuildError::Shape(format!(
            "assembly runs must complete at least through `probe` (left={}, right={})",
            left.stages_completed, right.stages_completed
        )));
    }
    let left_qois = extract_assembly_probe_qois(left, "left").map_err(BuildError::Shape)?;
    let right_qois = extract_assembly_probe_qois(right, "right").map_err(BuildError::Shape)?;
    let common_count = left_qois
        .keys()
        .filter(|k| right_qois.contains_key(*k))
        .count();
    if common_count == 0 {
        return Err(BuildError::Incomparable(
            "left and right assemblies share zero common probe QoIs".to_string(),
        ));
    }

    let mut qoi = Vec::new();
    for name in union_keys(&left_qois, &right_qois) {
        let mut row = QoiDiff {
            left: left_qois.get(&name).map(|v| QoiValue {
                unit: v.unit.clone(),
                nominal: v.nominal.clone(),
                value: v.value,
                color: v.color.clone(),
                identity: v.identity.clone(),
            }),
            right: right_qois.get(&name).map(|v| QoiValue {
                unit: v.unit.clone(),
                nominal: v.nominal.clone(),
                value: v.value,
                color: v.color.clone(),
                identity: v.identity.clone(),
            }),
            name,
            delta: None,
            rel_delta: None,
            delta_unit: None,
            reason: None,
        };
        set_delta(&mut row);
        qoi.push(row);
    }

    let (left_reqs, left_terms) =
        extract_assembly_budget(left, "left").map_err(BuildError::Shape)?;
    let (right_reqs, right_terms) =
        extract_assembly_budget(right, "right").map_err(BuildError::Shape)?;

    let mut requirements = Vec::new();
    for id in union_keys(&left_reqs, &right_reqs) {
        requirements.push(RequirementDiff {
            left: left_reqs.get(&id).map(|v| RequirementValue {
                outcome: v.outcome.clone(),
                nominal_margin: v.nominal_margin.clone(),
                effective_limit: v.effective_limit.clone(),
                unit: v.unit.clone(),
            }),
            right: right_reqs.get(&id).map(|v| RequirementValue {
                outcome: v.outcome.clone(),
                nominal_margin: v.nominal_margin.clone(),
                effective_limit: v.effective_limit.clone(),
                unit: v.unit.clone(),
            }),
            id,
        });
    }

    let mut terms = Vec::new();
    for kind in union_keys(&left_terms, &right_terms) {
        terms.push(TermDiff {
            left: left_terms.get(&kind).map(|v| TermValue {
                state: v.state.clone(),
                half_width: v.half_width.clone(),
            }),
            right: right_terms.get(&kind).map(|v| TermValue {
                state: v.state.clone(),
                half_width: v.half_width.clone(),
            }),
            kind,
        });
    }

    let mut stages = Vec::new();
    for &stage in &ASSEMBLY_STAGE_ORDER {
        let l_hash = left
            .stages
            .iter()
            .find(|(n, _, _)| n == stage)
            .map_or_else(String::new, |(_, _, h)| h.clone());
        let r_hash = right
            .stages
            .iter()
            .find(|(n, _, _)| n == stage)
            .map_or_else(String::new, |(_, _, h)| h.clone());
        if l_hash.is_empty() && r_hash.is_empty() {
            continue;
        }
        let differing_keys = if l_hash == r_hash {
            Vec::new()
        } else {
            vec!["receipt".to_string()]
        };
        stages.push(StageDiff {
            stage,
            left: l_hash,
            right: r_hash,
            differing_keys,
        });
    }

    let project_hash_left = left
        .lowering_receipt_hash
        .clone()
        .or_else(|| left.plan_hash.clone())
        .unwrap_or_else(|| left.run.clone());
    let project_hash_right = right
        .lowering_receipt_hash
        .clone()
        .or_else(|| right.plan_hash.clone())
        .unwrap_or_else(|| right.run.clone());
    let same_project = project_hash_left == project_hash_right;
    let verification = "retained-assembly-receipts";
    let evidence_regime = EvidenceRegimeDiff {
        left: evidence_regime_side(&qoi, &terms, true, verification),
        right: evidence_regime_side(&qoi, &terms, false, verification),
        incomparable: qoi.iter().any(|row| row.classification() == "incomparable"),
    };
    let solver_side = |exp: &AssemblyExplanation| SolverPathSide {
        conduction_schema: Some(format!("assembly:{}", exp.analysis)),
        solver_stop_reason: exp.plan_hash.clone(),
        conduction_authority: Some("Estimate".to_string()),
        ..SolverPathSide::default()
    };
    let solver_path = SolverPathDiff::from_sides(solver_side(left), solver_side(right));
    let warnings = WarningsDiff::default();
    let lowering_changed = left.lowering_receipt_hash != right.lowering_receipt_hash;
    let next_actions = compute_next_actions(
        same_project,
        &qoi,
        &requirements,
        &evidence_regime,
        &solver_path,
        &warnings,
        lowering_changed,
    );

    Ok(Comparison {
        left_run: left.run.clone(),
        right_run: right.run.clone(),
        project_hash_left,
        project_hash_right,
        verification,
        qoi,
        requirements,
        terms,
        pack_set_root_left: left.lowering_receipt_hash.clone().unwrap_or_default(),
        pack_set_root_right: right.lowering_receipt_hash.clone().unwrap_or_default(),
        packs: Vec::new(),
        stages,
        evidence_regime,
        solver_path,
        warnings,
        next_actions,
        fork_relation: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn receipt(rows: &str) -> JsonValue {
        JsonValue::parse(&format!("{{\"qoi\":[{rows}],\"requirements\":[]}}")).unwrap()
    }
    fn qoi(name: &str, value: &str, unit: &str) -> String {
        format!(
            "{{\"name\":\"{name}\",\"value\":{value},\"unit\":\"{unit}\",\"color\":\"estimated\",\"identity\":\"i\"}}"
        )
    }
    fn comparison(qoi: Vec<QoiDiff>) -> Comparison {
        let evidence_regime = EvidenceRegimeDiff {
            left: evidence_regime_side(&qoi, &[], true, "sealed-evidence"),
            right: evidence_regime_side(&qoi, &[], false, "sealed-evidence"),
            incomparable: qoi.iter().any(|row| row.classification() == "incomparable"),
        };
        let solver_path =
            SolverPathDiff::from_sides(SolverPathSide::default(), SolverPathSide::default());
        let warnings = WarningsDiff::default();
        let next_actions = compute_next_actions(
            true,
            &qoi,
            &[],
            &evidence_regime,
            &solver_path,
            &warnings,
            false,
        );
        Comparison {
            left_run: "a".into(),
            right_run: "b".into(),
            project_hash_left: "p".into(),
            project_hash_right: "p".into(),
            verification: "sealed-evidence",
            qoi,
            requirements: vec![],
            terms: vec![],
            pack_set_root_left: "m".into(),
            pack_set_root_right: "m".into(),
            packs: vec![],
            stages: vec![],
            evidence_regime,
            solver_path,
            warnings,
            next_actions,
            fork_relation: None,
        }
    }

    #[test]
    fn g0_output_union_retains_additions_removals_and_shared_values() {
        let l = receipt(&format!(
            "{},{}",
            qoi("common", "300", "K"),
            qoi("removed", "1", "W")
        ));
        let r = receipt(&format!(
            "{},{}",
            qoi("added", "2", "W"),
            qoi("common", "301", "K")
        ));
        assert!(comparability(&l, &r).is_ok());
        let rows = diff_qoi(&l, &r).unwrap();
        assert_eq!(
            rows.iter()
                .map(|r| (r.name.as_str(), r.classification()))
                .collect::<Vec<_>>(),
            vec![
                ("added", "added"),
                ("common", "changed"),
                ("removed", "removed")
            ]
        );
        assert_eq!(rows[1].delta, Some(1.0));
        assert_eq!(rows[0].delta, None);
        let out = render_json(&comparison(rows), "test");
        assert!(JsonValue::parse(&out).is_ok(), "{out}");
        assert!(out.contains("\"nominal_left\":null"));
        assert!(out.contains("\"nominal_right\":null"));
    }

    #[test]
    fn g0_disjoint_projects_and_duplicate_keys_are_not_silently_joined() {
        let l = receipt(&qoi("temperature", "300", "K"));
        let r = receipt(&qoi("pressure", "300", "Pa"));
        assert!(matches!(
            comparability(&l, &r),
            Err(BuildError::Incomparable(_))
        ));
        let duplicate = receipt(&format!(
            "{},{}",
            qoi("temperature", "300", "K"),
            qoi("temperature", "301", "K")
        ));
        assert!(matches!(
            comparability(&l, &duplicate),
            Err(BuildError::Shape(_))
        ));
        assert!(diff_qoi(&duplicate, &l).is_err());
    }

    #[test]
    fn g3_unit_rescaling_and_affine_temperature_differences() {
        for (l, lu, r, ru, delta, du) in [
            ("1", "kPa", "1500", "Pa", 500.0, "kg·m^-1·s^-2"),
            ("20", "degC", "303.15", "K", 10.0, "K"),
            ("20", "degC", "30", "degC", 10.0, "K"),
        ] {
            let rows = diff_qoi(&receipt(&qoi("q", l, lu)), &receipt(&qoi("q", r, ru))).unwrap();
            assert!((rows[0].delta.unwrap() - delta).abs() < 1e-10);
            assert_eq!(rows[0].delta_unit.as_deref(), Some(du));
            if lu == "degC" {
                assert_eq!(rows[0].rel_delta, None);
            }
        }
    }

    #[test]
    fn g0_unavailable_deltas_remain_null_without_losing_other_rows() {
        for (l, lu, r, ru, why) in [
            ("1", "K", "2", "Pa", "incompatible-dimensions"),
            ("1", "unknown", "2", "Pa", "unit-conversion-unavailable"),
            ("-1e308", "K", "1e308", "K", "delta-overflow"),
        ] {
            let left = receipt(&format!("{},{}", qoi("bad", l, lu), qoi("good", "3", "W")));
            let right = receipt(&format!("{},{}", qoi("bad", r, ru), qoi("good", "4", "W")));
            let rows = diff_qoi(&left, &right).unwrap();
            assert_eq!(rows[0].classification(), "incomparable");
            assert_eq!(rows[0].reason, Some(why));
            assert_eq!(rows[0].delta, None);
            assert_eq!(rows[1].delta, Some(1.0));
            let out = render_json(&comparison(rows), "test");
            assert!(JsonValue::parse(&out).is_ok(), "{out}");
            assert!(out.contains("\"delta\":null,\"rel_delta\":null"));
        }
    }

    #[test]
    fn g0_zero_baseline_and_relative_overflow_are_not_reported_as_zero() {
        for (l, r) in [("0", "1"), ("1e-300", "1e300")] {
            let rows = diff_qoi(&receipt(&qoi("q", l, "W")), &receipt(&qoi("q", r, "W"))).unwrap();
            assert!(rows[0].delta.unwrap() > 0.0);
            assert_eq!(rows[0].rel_delta, None);
        }
    }

    #[test]
    fn g0_numeric_spelling_is_not_a_physical_change() {
        let rows = diff_qoi(
            &receipt(&qoi("q", "1", "W")),
            &receipt(&qoi("q", "1.0", "W")),
        )
        .unwrap();
        assert_eq!(rows[0].classification(), "same");
        assert_eq!(rows[0].delta, Some(0.0));
        assert_eq!(rows[0].rel_delta, Some(0.0));
        // A non-finite spelling never reaches the diff: the receipt reader refuses it.
        assert!(
            JsonValue::parse(&format!(
                "{{\"qoi\":[{}],\"requirements\":[]}}",
                qoi("q", "1e999", "W")
            ))
            .is_err()
        );
    }

    #[test]
    fn g0_changed_requirement_set_is_a_union_not_a_project_refusal() {
        let parse = |id: &str| {
            JsonValue::parse(&format!("{{\"qoi\":[{}],\"requirements\":[{{\"id\":\"{id}\",\"outcome\":\"indeterminate\",\"nominal_margin_kelvin\":2,\"effective_limit_kelvin\":310}}]}}", qoi("q", "308", "K"))).unwrap()
        };
        let l = parse("old");
        let r = parse("new");
        assert!(comparability(&l, &r).is_ok());
        let rows = diff_requirements(&l, &r).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].classification(), "added");
        assert_eq!(rows[1].classification(), "removed");
        assert!(rows.iter().all(|r| r.changed() && !r.verdict_changed()));
    }

    #[test]
    fn g0_budget_terms_retain_additions_and_removals() {
        let parse = |kind: &str| {
            JsonValue::parse(&format!(
                "{{\"budget\":[{{\"terms\":[{{\"kind\":\"{kind}\",\"state\":\"no-data\"}}]}}]}}"
            ))
            .unwrap()
        };
        let rows = diff_terms(&parse("old"), &parse("new")).unwrap();
        assert_eq!(rows[0].classification(), "added");
        assert_eq!(rows[1].classification(), "removed");
    }

    #[test]
    fn g3_swapping_operands_reverses_compatible_deltas() {
        let l = receipt(&qoi("q", "1", "kPa"));
        let r = receipt(&qoi("q", "1500", "Pa"));
        let forward = diff_qoi(&l, &r).unwrap();
        let reverse = diff_qoi(&r, &l).unwrap();
        assert_eq!(forward[0].delta, reverse[0].delta.map(|v| -v));
        assert_eq!(forward[0].delta_unit, reverse[0].delta_unit);
    }

    #[test]
    fn differing_keys_names_exactly_the_keys_whose_values_differ() {
        let left = JsonValue::parse("{\"schema\":\"s\",\"run\":\"a\",\"verified\":[1,2]}").unwrap();
        let right =
            JsonValue::parse("{\"schema\":\"s\",\"run\":\"b\",\"verified\":[1,2]}").unwrap();
        assert!(differing_keys(&left, &left).is_empty());
        assert_eq!(differing_keys(&left, &right), vec!["run".to_string()]);
        let extra = JsonValue::parse("{\"schema\":\"s\",\"run\":\"a\",\"verified\":[1,3],\"x\":1}")
            .unwrap();
        assert_eq!(
            differing_keys(&left, &extra),
            vec!["verified".to_string(), "x".to_string()]
        );
    }

    #[test]
    fn stage_status_treats_only_binding_keys_as_unchanged_inputs() {
        let mut stage = StageDiff {
            stage: "qoi",
            left: "a".into(),
            right: "b".into(),
            differing_keys: vec![],
        };
        assert_eq!(stage.status(), "unchanged (same receipt)");
        stage.differing_keys = BINDING_KEYS.iter().map(|s| (*s).to_string()).collect();
        assert!(!stage.changed());
        stage.differing_keys.push("value".into());
        assert!(stage.changed());
    }

    #[test]
    fn semantic_evidence_regime_solver_path_warnings_and_ranked_next_actions() {
        let qoi = diff_qoi(
            &receipt(&qoi("bad", "1", "K")),
            &receipt(&qoi("bad", "2", "Pa")),
        )
        .unwrap();
        let terms = vec![TermDiff {
            kind: "model-form".into(),
            left: Some(TermValue {
                state: "no-data".into(),
                half_width: None,
            }),
            right: Some(TermValue {
                state: "interval".into(),
                half_width: Some("0.5".into()),
            }),
        }];
        let reqs = vec![RequirementDiff {
            id: "r1".into(),
            left: Some(RequirementValue {
                outcome: "indeterminate".into(),
                nominal_margin: "5.0".into(),
                effective_limit: "350.0".into(),
                unit: "K".into(),
            }),
            right: Some(RequirementValue {
                outcome: "pass".into(),
                nominal_margin: "4.5".into(),
                effective_limit: "350.0".into(),
                unit: "K".into(),
            }),
        }];
        let evidence_regime = EvidenceRegimeDiff {
            left: evidence_regime_side(&qoi, &terms, true, "sealed-evidence"),
            right: evidence_regime_side(&qoi, &terms, false, "sealed-evidence"),
            incomparable: true,
        };
        assert_eq!(evidence_regime.classification(), "incomparable");
        assert_eq!(evidence_regime.left.measured_budget_terms, 0);
        assert_eq!(evidence_regime.right.measured_budget_terms, 1);

        let left_cond = JsonValue::parse(
            "{\"schema\":\"cond-v1\",\"solver\":{\"stop_reason\":\"converged\"},\"mesh\":{\"elements\":100,\"vertices\":60},\"authority\":\"estimated\",\"no_claim\":\"left caveat\"}",
        )
        .unwrap();
        let right_cond = JsonValue::parse(
            "{\"schema\":\"cond-v1\",\"solver\":{\"stop_reason\":\"converged\"},\"mesh\":{\"elements\":400,\"vertices\":210},\"radiation\":{\"model\":\"gray\",\"no_claim\":\"rad caveat\"},\"authority\":\"estimated\",\"no_claim\":\"left caveat\"}",
        )
        .unwrap();
        let solver_path = SolverPathDiff::from_sides(
            solver_path_side(Some(&left_cond), None),
            solver_path_side(Some(&right_cond), None),
        );
        assert!(solver_path.changed());
        assert_eq!(
            solver_path.differing_fields,
            vec!["mesh_elements", "mesh_vertices", "radiation_model"]
        );

        let mut wl = BTreeSet::new();
        let mut wr = BTreeSet::new();
        collect_stage_warnings("conduction", &left_cond, &mut wl);
        collect_stage_warnings("conduction", &right_cond, &mut wr);
        let warnings = WarningsDiff::from_sets(&wl, &wr);
        assert_eq!(warnings.unchanged_count, 1);
        assert_eq!(
            warnings.added,
            vec![("conduction.radiation".to_string(), "rad caveat".to_string())]
        );
        assert!(warnings.removed.is_empty());

        let actions = compute_next_actions(
            false,
            &qoi,
            &reqs,
            &evidence_regime,
            &solver_path,
            &warnings,
            true,
        );
        let categories: Vec<&str> = actions.iter().map(|a| a.category).collect();
        assert_eq!(
            categories,
            vec![
                "incomparable-qoi",
                "missing-budget-terms",
                "verdict-changed",
                "solver-path-changed",
                "warnings-changed",
            ]
        );
        assert_eq!(actions[0].rank, 1);
        assert_eq!(actions[4].rank, 5);

        let comp = Comparison {
            left_run: "a".into(),
            right_run: "b".into(),
            project_hash_left: "p1".into(),
            project_hash_right: "p2".into(),
            verification: "sealed-evidence",
            qoi,
            requirements: reqs,
            terms,
            pack_set_root_left: "m1".into(),
            pack_set_root_right: "m2".into(),
            packs: vec![],
            stages: vec![],
            evidence_regime,
            solver_path,
            warnings,
            next_actions: actions,
            fork_relation: None,
        };
        let json = render_json(&comp, "a..b");
        assert!(JsonValue::parse(&json).is_ok(), "{json}");
        assert!(json.contains("\"evidence_regime\":{"));
        assert!(json.contains("\"solver_path\":{"));
        assert!(json.contains("\"warnings_and_no_claims\":{"));
        assert!(json.contains("\"next_actions\":["));

        let text = render_text(&comp, "a..b");
        assert!(text.contains("evidence_regime=incomparable"));
        assert!(text.contains("solver_path=changed"));
        assert!(text.contains("next_action.1=incomparable-qoi"));
    }

    /// The heatsink of the short form at 3 W and at 12 W, as `examples` leave it, and an assembly's probe.
    #[test]
    fn a_comparison_ends_with_what_changed_and_whether_the_errors_hide_it() {
        let side = |value: f64, unit: &str| {
            Some(QoiValue {
                unit: unit.into(),
                nominal: format!("{value:?}"),
                value,
                color: "estimated".into(),
                identity: String::new(),
            })
        };
        let row = |name: &str, left: f64, right: f64, unit: &str| {
            let mut row = QoiDiff {
                name: name.into(),
                left: side(left, unit),
                right: side(right, unit),
                delta: None,
                rel_delta: None,
                delta_unit: None,
                reason: None,
            };
            set_delta(&mut row);
            row
        };
        let term = |kind: &str, left: Option<&str>, right: Option<&str>| {
            let of = |width: Option<&str>| {
                Some(TermValue {
                    state: if width.is_some() {
                        "interval"
                    } else {
                        "no-data"
                    }
                    .into(),
                    half_width: width.map(str::to_owned),
                })
            };
            TermDiff {
                kind: kind.into(),
                left: of(left),
                right: of(right),
            }
        };
        let limit = |id: &str, left: &str, right: &str| {
            let of = |outcome: &str| {
                Some(RequirementValue {
                    outcome: outcome.into(),
                    nominal_margin: "1.0".into(),
                    effective_limit: "2.0".into(),
                    unit: "W".into(),
                })
            };
            RequirementDiff {
                id: id.into(),
                left: of(left),
                right: of(right),
            }
        };
        let heatsink = [
            row("fan-power", 0.6, 0.6, "watt"),
            row("temperature-max", 309.044107, 356.72643, "kelvin"),
        ];
        let key = r#"{"qoi":"temperature-max","region":"body"}"#;
        assert_eq!(
            in_words(
                &heatsink,
                &[limit(key, "satisfied", "indeterminate")],
                &[
                    term("geometry", Some("0.018"), Some("0.072")),
                    term("model-form", Some("2.648"), Some("10.591")),
                ],
            ),
            "result
  temperature-max: 35.89 °C in the first run, 83.58 °C in the second: 47.68 K more; that is more than the known errors of both runs, 13.33 K
  1 value is the same in both runs
  the limit on temperature-max of body: kept in the first run, not decided in the second
"
        );
        // How much warmer one place is than another is no temperature of a place.
        let spread = [row("surface-temperature-spread", 1.25, 1.75, "kelvin")];
        assert_eq!(
            in_words(&spread, &[], &[]),
            "result\n  surface-temperature-spread: 1.25 K in the first run, 1.75 K in the second: 0.5 K more\n"
        );
        let slab = [row("heat.final", 8.05, 7.95, "W")];
        let rounding = [term("heat.final:roundoff", Some("0.1"), Some("0.1"))];
        assert_eq!(term_unit(&rounding[0], &slab), Some("W"));
        assert_eq!(
            term_unit(&term("geometry", None, None), &heatsink),
            Some("kelvin")
        );
        let said = in_words(&slab, &[limit("heat_limit", "pass", "pass")], &rounding);
        assert!(
            said.contains("heat: 8.05 W in the first run, 7.95 W in the second: 0.1 W less; that is not more than"),
            "{said}"
        );
        assert!(
            said.ends_with("  heat_limit: kept in both runs\n"),
            "{said}"
        );
        let open = [term("heat.final:geometry", Some("0.1"), None)];
        let said = in_words(&slab, &[], &open);
        assert!(
            said.ends_with("0.1 W less; nobody measured the error of the sizes of the parts\n"),
            "{said}"
        );
    }
}
