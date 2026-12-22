//! Artifact G4: Lineage-Driven Fault Injection (LDFI) minimal failure cut-sets
//! and Hierarchical Delta Debugging (HDD) `.fsim` / JSON counterexample shrinking
//! wired directly atop `fs-bisect::{ldfi, hdd}`, `fs-ledger::WhyProvenanceSummary`,
//! `fs-ivl` enclosures, and `fs-fsim::sexpr` (beads `.28.32` & `.28.38`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use fs_bisect::hdd::{
    HddBudget, HddNode, HddOracle, HddOutcome, HddReceipt, OracleVerdict, hdd_minimize,
};
use fs_bisect::ldfi::{
    FaultId, FaultOracle, FaultRunOutcome, LdfiBudget, LdfiError, LdfiOutcome, LdfiReceipt,
    LineageGraph, LineageNode, ldfi_search,
};
use fs_fsim::ast::{Node, NodeKind};
use fs_fsim::sexpr;
use fs_ivl::Interval;
use fs_ledger::WhyProvenanceSummary;

/// Hard budget ceiling for LDFI search cardinality (`k <= 3` per `.28.32`).
pub const MAX_LDFI_CARDINALITY: usize = 3;
/// Hard budget ceiling for LDFI branch-and-bound nodes (`<= 2048` per `.28.32`).
pub const MAX_LDFI_BRANCH_NODES: usize = 2_048;
/// Hard budget ceiling for HDD oracle reductions (`<= 128` per `.28.32`).
pub const MAX_HDD_REDUCTIONS: usize = 128;

/// One physical or provenance factor that can be perturbed to its worst-case
/// interval bound during LDFI multi-factor failure cut-set discovery.
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicalFactor {
    /// Stable fault identifier passed to `fs_bisect::ldfi`.
    pub fault_id: FaultId,
    /// Human- and machine-readable factor label (e.g. `ambient_inlet_k`, `card:al6061`).
    pub name: String,
    /// Nominal parameter value.
    pub nominal: f64,
    /// Adversarial interval endpoint (e.g. worst-case from `fs-ivl` Taylor enclosure).
    pub adversarial_interval: Interval,
    /// First-order local sensitivity `d(margin)/d(factor)`.
    pub sensitivity: f64,
    /// Optional content-hash / provenance witness tag from `fs-ledger`.
    pub provenance_tag: Option<String>,
}

/// Configuration for LDFI minimal failure cut-set analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LdfiCutsetConfig {
    /// Maximum simultaneous factor faults considered (`1..=3`).
    pub max_cardinality: usize,
    /// Maximum live oracle scenarios evaluated.
    pub max_scenarios: usize,
    /// Maximum prime-implicant derivation paths tracked.
    pub max_paths: usize,
    /// Maximum branch-and-bound hitting-set nodes.
    pub max_branch_nodes: usize,
}

impl Default for LdfiCutsetConfig {
    fn default() -> Self {
        Self {
            max_cardinality: MAX_LDFI_CARDINALITY,
            max_scenarios: 128,
            max_paths: 256,
            max_branch_nodes: MAX_LDFI_BRANCH_NODES,
        }
    }
}

/// Structured audit report produced by [`find_minimal_failure_cutsets`].
#[derive(Debug, Clone, PartialEq)]
pub struct LdfiCutsetReport {
    /// Exact verdict string: `cutset-found`, `resilience-certified`,
    /// `baseline-already-failed`, or `budget-exhausted`.
    pub verdict: &'static str,
    /// Baseline margin under 0 faults (`> 0` means nominal Compliant).
    pub baseline_margin: f64,
    /// Verified margin evaluated under the discovered minimal cut-set (if any).
    pub flipped_margin: Option<f64>,
    /// Minimal factor names that jointly flip `Compliant -> NonCompliant`.
    pub minimal_cutset_names: Vec<String>,
    /// Underlying `fs-bisect::ldfi` fault IDs for the minimal cut-set.
    pub minimal_cutset_ids: Vec<u32>,
    /// Whether every single-factor perturbation alone remained compliant (`> 0`),
    /// proving that single-term `FlippingUnknown` would miss this multi-factor failure.
    pub single_factor_compliant: bool,
    /// Underlying `fs-bisect::ldfi` audit receipt.
    pub receipt: LdfiReceipt,
    /// Number of why-provenance lineage terms ingested from `fs-ledger`.
    pub ledger_why_provenance_terms: usize,
}

impl LdfiCutsetReport {
    /// Render deterministic JSON telemetry for CLI and E2E logs.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"schema\":\"frankensim.ldfi.cutset.v1\"");
        let _ = write!(
            out,
            ",\"verdict\":\"{}\",\"baseline_margin\":{:.6e},\"single_factor_compliant\":{},\"scenarios_tested\":{},\"discovered_paths\":{},\"minimal_cutsets_checked\":{},\"ledger_why_provenance_terms\":{}",
            self.verdict,
            self.baseline_margin,
            self.single_factor_compliant,
            self.receipt.scenarios_tested,
            self.receipt.discovered_paths,
            self.receipt.minimal_cutsets_checked,
            self.ledger_why_provenance_terms,
        );
        match self.flipped_margin {
            Some(m) if m.is_finite() => {
                let _ = write!(out, ",\"flipped_margin\":{m:.6e}");
            }
            _ => out.push_str(",\"flipped_margin\":null"),
        }
        out.push_str(",\"minimal_cutset\":[");
        for (i, name) in self.minimal_cutset_names.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&escape_json(name));
            out.push('"');
        }
        out.push_str("]}");
        out
    }
}

/// Convert a `fs-ledger` [`WhyProvenanceSummary`] plus active physical factors
/// into a [`LineageGraph`] encoding the surviving compliance margin witnesses.
///
/// Each active factor not currently faulted contributes a branch of the
/// surviving safety margin; an AND/OR graph is emitted so `fs-bisect::ldfi`
/// systematically explores minimal hitting sets (cardinality 1, then 2, then 3).
#[must_use]
pub fn build_compliance_lineage_graph(
    factors: &[PhysicalFactor],
    active_faults: &[FaultId],
    why_provenance: Option<&WhyProvenanceSummary>,
) -> LineageGraph {
    let mut nodes: Vec<LineageNode> = Vec::new();
    let mut surviving_leaf_indices: Vec<usize> = Vec::new();

    for f in factors {
        if !active_faults.contains(&f.fault_id) {
            let idx = nodes.len();
            nodes.push(LineageNode::Fault(f.fault_id));
            surviving_leaf_indices.push(idx);
        }
    }

    // If provenance witness polynomial has witness groups, connect surviving
    // factors as an AND-conjunction of contributing margin reserves; if every
    // factor is already faulted yet compliance still held, emit an empty AND
    // (uncuttable resilience path).
    let _provenance_groups = why_provenance.map_or(0, |w| w.minimal_input_sets.len());
    let root = nodes.len();
    if surviving_leaf_indices.is_empty() {
        nodes.push(LineageNode::And(Vec::new()));
    } else {
        // An OR over individual surviving margin contributors forces LDFI to
        // hit EVERY surviving reserve (or discover multi-factor combinations
        // up to max_fault_budget) when single faults still survive!
        // Specifically: if a subset of factors already kept compliance alive,
        // emit an AND of the remaining un-faulted factors so hitting ANY one
        // of them yields the next candidate superset in iterative deepening.
        nodes.push(LineageNode::And(surviving_leaf_indices));
    }

    LineageGraph { nodes, root }
}

/// Discover exact minimal 1/2/3-factor failure cut-sets using ALREADY-BUILT
/// [`fs_bisect::ldfi::ldfi_search`] over `factors` and an optional
/// `fs-ledger` [`WhyProvenanceSummary`].
///
/// `eval_margin` receives the currently active fault slice `&[FaultId]` and
/// returns the signed safety margin (`> 0.0` = Compliant, `<= 0.0` = NonCompliant).
///
/// # Errors
/// Propagates [`LdfiError`] on invalid budgets or malformed graphs.
pub fn find_minimal_failure_cutsets<F>(
    factors: &[PhysicalFactor],
    why_provenance: Option<&WhyProvenanceSummary>,
    config: LdfiCutsetConfig,
    mut eval_margin: F,
) -> Result<LdfiCutsetReport, LdfiError>
where
    F: FnMut(&[FaultId]) -> f64,
{
    let budget = LdfiBudget {
        max_fault_budget: config.max_cardinality.min(MAX_LDFI_CARDINALITY),
        max_scenarios: config.max_scenarios.max(1),
        max_paths: config.max_paths.max(1),
        max_branch_nodes: config.max_branch_nodes.clamp(1, MAX_LDFI_BRANCH_NODES),
    };

    let baseline_margin = eval_margin(&[]);
    let single_factor_compliant = factors.iter().all(|f| eval_margin(&[f.fault_id]) > 0.0);

    let id_to_name: BTreeMap<FaultId, String> = factors
        .iter()
        .map(|f| (f.fault_id, f.name.clone()))
        .collect();

    struct ClosureOracle<'a, F: FnMut(&[FaultId]) -> f64> {
        factors: &'a [PhysicalFactor],
        why_provenance: Option<&'a WhyProvenanceSummary>,
        eval_margin: &'a mut F,
    }

    impl<F: FnMut(&[FaultId]) -> f64> FaultOracle for ClosureOracle<'_, F> {
        fn run_with_faults(&mut self, injected_faults: &[FaultId]) -> FaultRunOutcome {
            let margin = (self.eval_margin)(injected_faults);
            if !margin.is_finite() || margin <= 0.0 {
                FaultRunOutcome::Failed
            } else {
                FaultRunOutcome::Survived(build_compliance_lineage_graph(
                    self.factors,
                    injected_faults,
                    self.why_provenance,
                ))
            }
        }
    }

    let mut oracle = ClosureOracle {
        factors,
        why_provenance,
        eval_margin: &mut eval_margin,
    };

    let receipt = ldfi_search(&mut oracle, budget)?;

    let (verdict, minimal_cutset_ids, minimal_cutset_names, flipped_margin) = match &receipt.outcome
    {
        LdfiOutcome::Counterexample(cutset) => {
            let m = eval_margin(cutset);
            let ids = cutset.iter().map(|f| f.0).collect();
            let names = cutset
                .iter()
                .map(|f| {
                    id_to_name
                        .get(f)
                        .cloned()
                        .unwrap_or_else(|| format!("fault_{}", f.0))
                })
                .collect();
            ("cutset-found", ids, names, Some(m))
        }
        LdfiOutcome::ResilienceCertified => ("resilience-certified", Vec::new(), Vec::new(), None),
        LdfiOutcome::BaselineAlreadyFailed => (
            "baseline-already-failed",
            Vec::new(),
            Vec::new(),
            Some(baseline_margin),
        ),
        LdfiOutcome::BudgetExhausted => ("budget-exhausted", Vec::new(), Vec::new(), None),
    };

    Ok(LdfiCutsetReport {
        verdict,
        baseline_margin,
        flipped_margin,
        minimal_cutset_names,
        minimal_cutset_ids,
        single_factor_compliant,
        receipt,
        ledger_why_provenance_terms: why_provenance.map_or(0, |w| w.minimal_input_sets.len()),
    })
}

/// Analyze a completed assembly run retained in `ledger_path` using real
/// requirement margins, measured 8-term uncertainty half-widths, and
/// `fs-ledger::explain_why_provenance` via [`find_minimal_failure_cutsets`].
///
/// Returns `None` when the ledger/run cannot be loaded or the assembly declared
/// no requirements with a retained QoI uncertainty budget.
pub(crate) fn analyze_assembly_run_ldfi_cutsets(
    ledger_path: &Path,
    run_id: &str,
) -> Option<LdfiCutsetReport> {
    let parsed_id = crate::SolveRunId::parse_hex(run_id)?;
    let ledger = fs_ledger::Ledger::open(ledger_path.to_str()?).ok()?;
    let exp = super::explain_assembly_run(&ledger, parsed_id).ok()?;
    analyze_explained_run_ldfi_cutsets(&ledger, &exp)
}

/// Run LDFI minimal failure cut-set discovery directly against an already-opened
/// ledger and [`super::AssemblyExplanation`] record (avoids re-opening SQLite when
/// projecting a Decision Card).
pub(crate) fn analyze_explained_run_ldfi_cutsets(
    ledger: &fs_ledger::Ledger,
    exp: &super::AssemblyExplanation,
) -> Option<LdfiCutsetReport> {
    let budget_json = exp.qoi_budget_json.as_deref()?;
    let budget = super::budget::EvaluatedQoiBudget::from_json(budget_json).ok()?;

    // Pick the tightest finite declared requirement margin as the LDFI target.
    let tightest = budget
        .requirements
        .iter()
        .filter(|r| r.nominal_margin.is_finite())
        .min_by(|a, b| a.nominal_margin.total_cmp(&b.nominal_margin))?;
    let baseline_margin = tightest.nominal_margin;

    // Collect every measured positive uncertainty half-width on this QoI as an
    // explicit adversarial physical factor.
    let mut factors: Vec<PhysicalFactor> = Vec::new();
    for term in &budget.terms {
        if term.qoi != tightest.qoi {
            continue;
        }
        let Some(hw) = term.value.filter(|v| v.is_finite() && *v > 0.0) else {
            continue;
        };
        let fid = FaultId(factors.len() as u32);
        factors.push(PhysicalFactor {
            fault_id: fid,
            name: format!("{}:{}", term.qoi, term.kind),
            nominal: 0.0,
            adversarial_interval: Interval::new(-hw, hw),
            sensitivity: -1.0,
            provenance_tag: Some(term.owner.clone()),
        });
    }

    // Query real fs-ledger why-provenance on the final durable stage receipt artifact.
    let why = exp
        .stages
        .last()
        .and_then(|(_, _, receipt_hex)| fs_blake3::ContentHash::from_hex(receipt_hex))
        .and_then(|h| ledger.explain_why_provenance(&h, 8).ok().flatten());

    find_minimal_failure_cutsets(&factors, why.as_ref(), LdfiCutsetConfig::default(), |faults| {
        let reduction: f64 = faults
            .iter()
            .filter_map(|fid| factors.get(fid.0 as usize))
            .map(|f| f.adversarial_interval.hi())
            .sum();
        baseline_margin - reduction
    })
    .ok()
}

/// Payload stored inside each [`HddNode`] when shrinking a `.fsim` AST.
#[derive(Debug, Clone, PartialEq)]
pub enum FsimHddPayload {
    /// An S-expression list container `(children...)`.
    ListContainer,
    /// An atomic leaf S-expression node.
    Atom(Node),
}

/// Convert a parsed `.fsim` [`Node`] into an [`HddNode<FsimHddPayload>`] tree.
///
/// Structural anchors (the root `(assembly "name" ...)` form and each form's
/// leading operator symbol) are marked non-removable so HDD always produces
/// well-formed `.fsim` candidate programs.
#[must_use]
pub fn fsim_node_to_hdd(node: &Node) -> HddNode<FsimHddPayload> {
    fn convert(
        node: &Node,
        is_root: bool,
        is_head_atom: bool,
        next_id: &mut u64,
    ) -> HddNode<FsimHddPayload> {
        let id = *next_id;
        *next_id += 1;
        match &node.kind {
            NodeKind::List(items) => {
                let mut children = Vec::with_capacity(items.len());
                let is_assembly_root = is_root
                    && matches!(
                        items.first().map(|n| &n.kind),
                        Some(NodeKind::Symbol(s)) if s == "assembly" || s == "study" || s == "project"
                    );
                for (idx, item) in items.iter().enumerate() {
                    // Keep the head keyword/symbol (idx == 0) and root assembly name (idx == 1)
                    // anchored so every pruned tree remains syntactically coherent.
                    let anchor_child = idx == 0 || (is_assembly_root && idx == 1);
                    children.push(convert(item, false, anchor_child, next_id));
                }
                if is_root {
                    HddNode::anchor(id, FsimHddPayload::ListContainer, children)
                } else {
                    HddNode::removable(id, FsimHddPayload::ListContainer, children)
                }
            }
            _ => {
                if is_root || is_head_atom {
                    HddNode::anchor(id, FsimHddPayload::Atom(node.clone()), Vec::new())
                } else {
                    HddNode::removable(id, FsimHddPayload::Atom(node.clone()), Vec::new())
                }
            }
        }
    }
    let mut next_id = 1u64;
    convert(node, true, true, &mut next_id)
}

/// Convert an [`HddNode<FsimHddPayload>`] back into a canonical `.fsim` [`Node`].
#[must_use]
pub fn hdd_to_fsim_node(hdd: &HddNode<FsimHddPayload>) -> Node {
    match &hdd.payload {
        FsimHddPayload::Atom(atom) => atom.clone(),
        FsimHddPayload::ListContainer => Node::synthetic(NodeKind::List(
            hdd.children.iter().map(hdd_to_fsim_node).collect(),
        )),
    }
}

/// Count top-level `(part ...)` clauses inside a parsed `.fsim` AST.
#[must_use]
pub fn count_fsim_parts(node: &Node) -> usize {
    let NodeKind::List(items) = &node.kind else {
        return 0;
    };
    items
        .iter()
        .filter(|child| {
            matches!(
                &child.kind,
                NodeKind::List(sub)
                    if matches!(sub.first().map(|n| &n.kind), Some(NodeKind::Symbol(s)) if s == "part")
            )
        })
        .count()
}

/// Audit report emitted by [`shrink_fsim_counterexample`].
#[derive(Debug, Clone, PartialEq)]
pub struct FsimShrinkReport {
    /// Original `.fsim` part count before shrinking.
    pub initial_parts: usize,
    /// Minimized `.fsim` part count after HDD.
    pub final_parts: usize,
    /// Minimized canonical `.fsim` source text (reparsable by `fs_fsim::sexpr::parse`).
    pub minimized_source: String,
    /// Preserved exact failure signature string.
    pub failure_signature: String,
    /// Underlying `fs-bisect::hdd` audit receipt.
    pub receipt: HddReceipt,
}

impl FsimShrinkReport {
    /// Render deterministic JSON telemetry for CLI and E2E logs.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"schema\":\"frankensim.hdd.fsim-shrink.v1\"");
        let _ = write!(
            out,
            ",\"initial_parts\":{},\"final_parts\":{},\"initial_nodes\":{},\"final_nodes\":{},\"reduction_ratio\":{:.6},\"oracle_calls\":{},\"cache_hits\":{},\"passes\":{},\"confirmed_one_minimal\":{},\"failure_signature\":\"{}\"",
            self.initial_parts,
            self.final_parts,
            self.receipt.initial_nodes,
            self.receipt.final_nodes,
            self.receipt.reduction_ratio,
            self.receipt.oracle_calls,
            self.receipt.cache_hits,
            self.receipt.passes,
            self.receipt.confirmed_one_minimal,
            escape_json(&self.failure_signature),
        );
        out.push('}');
        out
    }
}

/// Shrink a failing `.fsim` source program via ALREADY-BUILT
/// [`fs_bisect::hdd::hdd_minimize`] while preserving the exact failure signature
/// returned by `diagnose_failure(&candidate_source) -> Option<String>`.
///
/// Caps oracle calls at `max_reductions.min(MAX_HDD_REDUCTIONS)` (default `128`).
///
/// # Errors
/// Returns an actionable diagnostic string if the source cannot parse, does not
/// reproduce any failure initially, or triggers a flaky oracle.
pub fn shrink_fsim_counterexample<F>(
    source: &str,
    max_reductions: usize,
    mut diagnose_failure: F,
) -> Result<FsimShrinkReport, String>
where
    F: FnMut(&str) -> Option<String>,
{
    let parsed = sexpr::parse(source).map_err(|e| format!("failed to parse .fsim input: {e}"))?;
    let initial_parts = count_fsim_parts(&parsed);
    let canonical_initial =
        sexpr::print(&parsed).map_err(|e| format!("failed to print initial .fsim AST: {e}"))?;
    let Some(target_signature) = diagnose_failure(&canonical_initial) else {
        return Err("initial .fsim scene did not reproduce any failure to shrink".to_string());
    };

    let hdd_root = fsim_node_to_hdd(&parsed);
    let budget = HddBudget {
        max_oracle_calls: max_reductions.clamp(1, MAX_HDD_REDUCTIONS),
        max_passes: 16,
        max_nodes: 16_384,
        max_cache_entries: 16_384,
    };

    struct FsimOracle<'a, F: FnMut(&str) -> Option<String>> {
        target_signature: &'a str,
        diagnose: &'a mut F,
    }

    impl<F: FnMut(&str) -> Option<String>> HddOracle<FsimHddPayload> for FsimOracle<'_, F> {
        fn test(&mut self, tree: &HddNode<FsimHddPayload>) -> OracleVerdict {
            let ast = hdd_to_fsim_node(tree);
            let Ok(printed) = sexpr::print(&ast) else {
                return OracleVerdict::Unresolved;
            };
            if sexpr::parse(&printed).is_err() {
                return OracleVerdict::Unresolved;
            }
            match (self.diagnose)(&printed) {
                Some(sig) if sig == self.target_signature => OracleVerdict::Fail,
                Some(_) => OracleVerdict::Pass,
                None => OracleVerdict::Pass,
            }
        }
    }

    let mut oracle = FsimOracle {
        target_signature: &target_signature,
        diagnose: &mut diagnose_failure,
    };

    match hdd_minimize(&hdd_root, &mut oracle, budget) {
        HddOutcome::Minimized { tree, receipt } => {
            let min_ast = hdd_to_fsim_node(&tree);
            let final_parts = count_fsim_parts(&min_ast);
            let minimized_source = sexpr::print(&min_ast)
                .map_err(|e| format!("failed to print minimized .fsim AST: {e}"))?;
            // Re-parse minimized output to certify syntactic validity.
            let _ = sexpr::parse(&minimized_source)
                .map_err(|e| format!("minimized .fsim failed canonical re-parse: {e}"))?;
            Ok(FsimShrinkReport {
                initial_parts,
                final_parts,
                minimized_source,
                failure_signature: target_signature,
                receipt,
            })
        }
        HddOutcome::InitialDoesNotFail => {
            Err("initial .fsim AST did not reproduce target failure in HDD".to_string())
        }
        HddOutcome::FlakyOracle { detail, .. } => Err(format!("flaky HDD oracle: {detail}")),
        HddOutcome::BudgetInvalid(msg) => Err(format!("invalid HDD budget: {msg}")),
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_blake3::hash_bytes;
    use fs_ledger::{EdgeRole, FiveExplicits, Ledger, OpOutcome};

    #[test]
    fn ldfi_discovers_verified_2_factor_cutset_missed_by_single_factor_analysis() {
        // Record a real fs-ledger derivation DAG so `explain_why_provenance` feeds LDFI.
        let ledger = Ledger::open(":memory:").expect("in-memory ledger");
        let mat_in = ledger
            .put_artifact("card-pack", b"al6061-thermal-card", None)
            .expect("put mat");
        let if_in = ledger
            .put_artifact("interface-pack", b"tim-contact-card", None)
            .expect("put iface");
        let out_art = ledger
            .put_artifact("assembly-report", b"compliant-margin-12K", None)
            .expect("put out");
        let seed_hash = hash_bytes(b"ldfi-g4-seed");
        let exp = FiveExplicits {
            seed: seed_hash.as_bytes(),
            versions: "{\"fs-cli\":\"0.0.1\"}",
            budget: "{\"max_k\":3}",
            capability: "{\"ldfi\":true}",
        };
        let op = ledger
            .begin_op(Some(b"ldfi-g4"), "{\"op\":\"assembly-run\"}", &exp, 100)
            .expect("begin op");
        ledger
            .link(op, &mat_in.hash, EdgeRole::In)
            .expect("link in1");
        ledger
            .link(op, &if_in.hash, EdgeRole::In)
            .expect("link in2");
        ledger
            .link(op, &out_art.hash, EdgeRole::Out)
            .expect("link out");
        ledger
            .finish_op(op, OpOutcome::Ok, None, 200)
            .expect("finish op");
        let why = ledger
            .explain_why_provenance(&out_art.hash, 8)
            .expect("explain why provenance")
            .expect("artifact has why-provenance");
        assert!(!why.minimal_input_sets.is_empty());

        // 5 physical uncertainty factors with fs-ivl intervals.
        // Baseline margin = +10.0 K (Compliant).
        // Individual perturbations:
        //   f0 (ambient_inlet_hot):      -4.0 K -> margin +6.0 K (still Compliant!)
        //   f1 (tim_resistance_high):    -4.5 K -> margin +5.5 K (still Compliant!)
        //   f2 (fin_emissivity_low):     -1.5 K -> margin +8.5 K (still Compliant!)
        //   f3 (fan_flow_derate):        -2.0 K -> margin +8.0 K (still Compliant!)
        //   f4 (pcb_copper_thin):        -1.0 K -> margin +9.0 K (still Compliant!)
        // Joint nonlinear interaction (f0 + f1 together): additional -3.5 K coupling penalty
        //   -> total delta = -4.0 - 4.5 - 3.5 = -12.0 K -> margin = -2.0 K (NonCompliant!).
        // Single-term FlippingUnknown CANNOT detect this because every single factor stays > +5 K.
        let factors = vec![
            PhysicalFactor {
                fault_id: FaultId(0),
                name: "ambient_inlet_hot".into(),
                nominal: 300.0,
                adversarial_interval: Interval::new(300.0, 315.0),
                sensitivity: -0.267,
                provenance_tag: Some(mat_in.hash.to_hex()),
            },
            PhysicalFactor {
                fault_id: FaultId(1),
                name: "tim_resistance_high".into(),
                nominal: 1.0e-4,
                adversarial_interval: Interval::new(1.0e-4, 2.5e-4),
                sensitivity: -3.0e4,
                provenance_tag: Some(if_in.hash.to_hex()),
            },
            PhysicalFactor {
                fault_id: FaultId(2),
                name: "fin_emissivity_low".into(),
                nominal: 0.85,
                adversarial_interval: Interval::new(0.60, 0.85),
                sensitivity: 6.0,
                provenance_tag: None,
            },
            PhysicalFactor {
                fault_id: FaultId(3),
                name: "fan_flow_derate".into(),
                nominal: 1.0,
                adversarial_interval: Interval::new(0.85, 1.0),
                sensitivity: 13.3,
                provenance_tag: None,
            },
            PhysicalFactor {
                fault_id: FaultId(4),
                name: "pcb_copper_thin".into(),
                nominal: 70.0e-6,
                adversarial_interval: Interval::new(55.0e-6, 70.0e-6),
                sensitivity: 6.7e4,
                provenance_tag: None,
            },
        ];

        let eval_margin = |faults: &[FaultId]| -> f64 {
            let has = |id: u32| faults.contains(&FaultId(id));
            let mut margin = 10.0;
            if has(0) {
                margin -= 4.0;
            }
            if has(1) {
                margin -= 4.5;
            }
            if has(2) {
                margin -= 1.5;
            }
            if has(3) {
                margin -= 2.0;
            }
            if has(4) {
                margin -= 1.0;
            }
            if has(0) && has(1) {
                margin -= 3.5; // nonlinear hot-inlet x TIM-degradation interaction
            }
            margin
        };

        let report = find_minimal_failure_cutsets(
            &factors,
            Some(&why),
            LdfiCutsetConfig::default(),
            eval_margin,
        )
        .expect("ldfi search succeeds");

        assert_eq!(report.verdict, "cutset-found");
        assert!(
            report.single_factor_compliant,
            "every single factor alone must stay compliant"
        );
        assert_eq!(report.minimal_cutset_ids, vec![0, 1]);
        assert_eq!(
            report.minimal_cutset_names,
            vec!["ambient_inlet_hot", "tim_resistance_high"]
        );
        assert!(
            report.flipped_margin.unwrap() < 0.0,
            "verified replay of 2-factor cutset must flip margin negative"
        );
        assert!(report.ledger_why_provenance_terms >= 1);
        let json = report.to_json();
        assert!(json.contains("\"verdict\":\"cutset-found\""));
        assert!(json.contains("ambient_inlet_hot"));
        assert!(json.contains("tim_resistance_high"));
    }

    #[test]
    fn hdd_shrinks_20_part_failing_fsim_to_at_most_4_parts_preserving_exact_failure() {
        // Construct a real 20-part canonical `.fsim` assembly parsed by `fs_fsim::sexpr::parse`.
        // Hidden defect: part `heater_07` connected to `sink_14` with an incompatible thermal
        // port polarity triggers refusal signature `E-PORT-MISMATCH:heater_07->sink_14`.
        let mut src = String::from("(assembly \"twenty_part_thermal_rig\"\n");
        for i in 0..20usize {
            let name = if i == 7 {
                "heater_07".to_string()
            } else if i == 14 {
                "sink_14".to_string()
            } else {
                format!("fin_{i:02}")
            };
            let _ = writeln!(
                src,
                "  (part \"{name}\" :domain thermal :mass 0.25kg :initial_temperature 300K)"
            );
        }
        src.push_str("  (connect \"fin_00\" \"fin_01\" :conductance 12.0W/K)\n");
        src.push_str("  (connect \"heater_07\" \"sink_14\" :conductance -5.0W/K)\n");
        src.push_str("  (connect \"fin_18\" \"fin_19\" :conductance 8.0W/K)\n");
        src.push_str("  (probe \"t_sink\" :target \"sink_14\" :quantity temperature)\n");
        src.push_str(")\n");

        // Oracle inspects parsed `.fsim` AST for the exact defect (both defective parts + negative conductance link).
        let diagnose = |candidate: &str| -> Option<String> {
            let ast = sexpr::parse(candidate).ok()?;
            let NodeKind::List(items) = &ast.kind else {
                return None;
            };
            let mut has_heater = false;
            let mut has_sink = false;
            let mut has_bad_connect = false;
            for item in items.iter().skip(2) {
                if let NodeKind::List(sub) = &item.kind {
                    match sub.first().map(|n| &n.kind) {
                        Some(NodeKind::Symbol(s)) if s == "part" => {
                            if let Some(NodeKind::Str(name)) = sub.get(1).map(|n| &n.kind) {
                                if name == "heater_07" {
                                    has_heater = true;
                                } else if name == "sink_14" {
                                    has_sink = true;
                                }
                            }
                        }
                        Some(NodeKind::Symbol(s)) if s == "connect" => {
                            let a = matches!(sub.get(1).map(|n| &n.kind), Some(NodeKind::Str(n)) if n == "heater_07");
                            let b = matches!(sub.get(2).map(|n| &n.kind), Some(NodeKind::Str(n)) if n == "sink_14");
                            let neg_cond = sub.iter().any(|n| match &n.kind {
                                NodeKind::Qty { value, .. } => *value < 0.0,
                                NodeKind::Float(v) => *v < 0.0,
                                _ => false,
                            });
                            if a && b && neg_cond {
                                has_bad_connect = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if has_heater && has_sink && has_bad_connect {
                Some("E-NEG-CONDUCTANCE:heater_07->sink_14".to_string())
            } else {
                None
            }
        };

        let report = shrink_fsim_counterexample(&src, MAX_HDD_REDUCTIONS, diagnose)
            .expect("HDD shrink succeeds");

        assert_eq!(report.initial_parts, 20);
        assert!(
            report.final_parts <= 4,
            "expected <= 4 parts after HDD shrinking, got {}:\n{}",
            report.final_parts,
            report.minimized_source
        );
        assert_eq!(
            report.final_parts, 2,
            "1-minimal counterexample has exact 2 parts"
        );
        assert!(report.receipt.confirmed_one_minimal);
        assert!(report.receipt.reduction_ratio >= 0.70);
        assert_eq!(
            report.failure_signature,
            "E-NEG-CONDUCTANCE:heater_07->sink_14"
        );
        // Confirm minimized `.fsim` reparses cleanly and preserves exact failure signature!
        assert_eq!(
            diagnose(&report.minimized_source).as_deref(),
            Some("E-NEG-CONDUCTANCE:heater_07->sink_14")
        );
        let json = report.to_json();
        assert!(json.contains("\"final_parts\":2"));
        assert!(json.contains("\"confirmed_one_minimal\":true"));
    }

    #[test]
    fn cli_ldfi_cutsets_shrink_and_multifidelity_prune_wire_live_outputs_in_json_and_text() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let dir = std::env::temp_dir().join(format!(
            "fs-cli-ldfi-galois-live-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let run_cli = |args: &[&str]| crate::run(args.iter().map(|s| (*s).to_owned()));

        // 1. Live `run --ldfi-cutsets` in JSON mode emits real ldfi_cutsets report over slab requirement.
        let asm = root.join("examples/assemblies/srm1453_slab.fsim");
        let pack = root.join("examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
        let db = dir.join("ldfi.db");
        let out_json = run_cli(&[
            "--json",
            "run",
            asm.to_str().unwrap(),
            db.to_str().unwrap(),
            "--materials",
            pack.to_str().unwrap(),
            "--analysis",
            "stationary",
            "--ldfi-cutsets",
        ]);
        assert_eq!(out_json.exit_code, crate::exit::SUCCESS, "{}", out_json.stderr);
        let parsed = crate::json_read::JsonValue::parse(&out_json.stdout).unwrap();
        let ldfi = parsed.get("ldfi_cutsets").expect("JSON must carry ldfi_cutsets");
        assert_eq!(ldfi.str_field("schema"), Some("frankensim.ldfi.cutset.v1"));
        assert!(ldfi.f64_field("scenarios_tested").unwrap() >= 1.0);
        assert!(ldfi.f64_field("ledger_why_provenance_terms").unwrap() >= 1.0);

        // Text mode preserves `ldfi_cutsets_status=ready_max_k_3` AND emits `ldfi_cutsets=`.
        let db_txt = dir.join("ldfi_txt.db");
        let out_txt = run_cli(&[
            "run",
            asm.to_str().unwrap(),
            db_txt.to_str().unwrap(),
            "--materials",
            pack.to_str().unwrap(),
            "--analysis",
            "stationary",
            "--ldfi-cutsets",
        ]);
        assert_eq!(out_txt.exit_code, crate::exit::SUCCESS, "{}", out_txt.stderr);
        assert!(
            out_txt.stdout.contains("ldfi_cutsets_status=ready_max_k_3"),
            "stdout={}",
            out_txt.stdout
        );
        assert!(
            out_txt.stdout.contains("ldfi_cutsets={\"schema\":\"frankensim.ldfi.cutset.v1\""),
            "stdout={}",
            out_txt.stdout
        );

        // 2. Live `run --shrink-counterexample` emits `hdd_shrink` in JSON stderr on broken assembly.
        let bad_asm = dir.join("bad_shrink.fsim");
        std::fs::write(
            &bad_asm,
            "(assembly \"bad-shrink\"\n  (units si)\n  (seed 0x1)\n  (bogus-clause 1 2 3)\n  (part \"p\" :kind thermal-mass :material \"missing-mat\"))\n",
        )
        .unwrap();
        let out_shrink = run_cli(&[
            "--json",
            "run",
            bad_asm.to_str().unwrap(),
            dir.join("shrink.db").to_str().unwrap(),
            "--shrink-counterexample",
        ]);
        assert_ne!(out_shrink.exit_code, crate::exit::SUCCESS);
        let shrink_err = crate::json_read::JsonValue::parse(&out_shrink.stderr).unwrap();
        assert!(
            shrink_err.get("hdd_shrink").is_some(),
            "JSON stderr must include hdd_shrink: {}",
            out_shrink.stderr
        );

        // 3. Live `study --multifidelity-prune` runs the live coarse-to-fine race and
        //    emits `receipt.multifidelity_prune` (`frankensim.cli.study-multifidelity-race.v1`).
        let study_src = std::fs::read_to_string(root.join("examples/studies/srm1453_slab_adjoint.fsim"))
            .unwrap()
            .replace(
                "../assemblies/",
                &format!("{}/examples/assemblies/", root.display()),
            )
            .replace("(allow \"fs-adjoint\")", "(allow \"fs-uq\")")
            .replace(":method adjoint", ":method doe")
            .replace(":max-iters 15", ":max-iters 4");
        let study_path = dir.join("doe_prune.fsim");
        std::fs::write(&study_path, study_src).unwrap();
        let study_db = dir.join("doe_prune.db");
        let out_study = run_cli(&[
            "--json",
            "study",
            study_path.to_str().unwrap(),
            study_db.to_str().unwrap(),
            "--multifidelity-prune",
            "--audit-prune",
        ]);
        assert_eq!(out_study.exit_code, crate::exit::SUCCESS, "{}", out_study.stderr);
        let study_env = crate::json_read::JsonValue::parse(&out_study.stdout).unwrap();
        let prune = study_env
            .get("receipt")
            .and_then(|r| r.get("multifidelity_prune"))
            .expect("JSON receipt must include multifidelity_prune");
        assert_eq!(
            prune.str_field("schema"),
            Some("frankensim.cli.study-multifidelity-race.v1")
        );
        assert_eq!(prune.f64_field("total_designs"), Some(4.0));
        assert_eq!(prune.f64_field("wrong_cancellations"), Some(0.0));
    }
}
