//! §13.13 Lineage-Driven Fault Injection (LDFI, Alvaro et al. 2015) for
//! `fs-bisect` (bead `frankensim-alien-w2-root-wbmsu.12`).
//!
//! Given a derivation provenance DAG (`LineageGraph`) with AND-nodes
//! (conjunctions: all dependencies needed) and OR-nodes (redundancy/fallbacks:
//! any one suffices) over named faultable leaves (`FaultId`), LDFI:
//!
//! 1. Extracts minimal derivation paths (prime implicants) supporting the root
//!    outcome (bounded by `LdfiBudget::max_paths`);
//! 2. Computes bounded **minimal hitting sets** `S` (`|S| <= max_fault_budget`)
//!    cutting every currently known derivation path (exact branch-and-bound up
//!    to `max_fault_budget <= 4`, deterministic greedy hitting set beyond);
//! 3. Queries the live [`FaultOracle`] with faults `S`:
//!    - If the system fails -> returns minimal `LdfiOutcome::Counterexample(S)`;
//!    - If the system survives via a previously unseen fallback path -> appends
//!      that newly observed derivation lineage to the formula and iterates!
//! 4. When no hitting set within `max_fault_budget` exists across all discovered
//!    derivation paths, returns `LdfiOutcome::ResilienceCertified`!
//!
//! Pure Rust, zero external dependencies, deterministic.

use std::collections::BTreeSet;

/// Stable identifier for an injectable fault (component, cache, solver lane,
/// communication channel, or data dependency).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FaultId(pub u32);

/// Node inside a provenance derivation DAG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LineageNode {
    /// Leaf dependency that can be faulted.
    Fault(FaultId),
    /// Conjunction: outcome requires ALL listed child nodes to succeed.
    And(Vec<usize>),
    /// Disjunction (redundancy / fallback): outcome succeeds if ANY child succeeds.
    Or(Vec<usize>),
}

/// Derivation provenance DAG rooted at `root`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineageGraph {
    /// Node pool (DAG indices).
    pub nodes: Vec<LineageNode>,
    /// Root outcome node index.
    pub root: usize,
}

impl LineageGraph {
    /// Validate acyclicity and index bounds, then enumerate minimal derivation
    /// paths (each path is a sorted set of `FaultId`s that suffices to produce
    /// the root outcome), capped at `max_paths`.
    pub fn extract_derivation_paths(
        &self,
        max_paths: usize,
    ) -> Result<Vec<Vec<FaultId>>, LdfiError> {
        if self.nodes.is_empty() || self.root >= self.nodes.len() {
            return Err(LdfiError::InvalidGraph("empty graph or out-of-range root"));
        }
        let mut visiting = vec![false; self.nodes.len()];
        let paths = self.eval_node(self.root, &mut visiting, max_paths)?;
        Ok(minimize_sets(paths))
    }

    fn eval_node(
        &self,
        idx: usize,
        visiting: &mut [bool],
        max_paths: usize,
    ) -> Result<Vec<Vec<FaultId>>, LdfiError> {
        if idx >= self.nodes.len() {
            return Err(LdfiError::InvalidGraph("child node index out of range"));
        }
        if visiting[idx] {
            return Err(LdfiError::InvalidGraph("cycle detected in LineageGraph"));
        }
        visiting[idx] = true;
        let result = match &self.nodes[idx] {
            LineageNode::Fault(fid) => Ok(vec![vec![*fid]]),
            LineageNode::Or(children) => {
                if children.is_empty() {
                    Ok(Vec::new())
                } else {
                    let mut combined = Vec::new();
                    for &c in children {
                        let sub = self.eval_node(c, visiting, max_paths)?;
                        combined.extend(sub);
                        combined = minimize_sets(combined);
                        if combined.len() > max_paths {
                            return Err(LdfiError::PathBudgetExceeded);
                        }
                    }
                    Ok(combined)
                }
            }
            LineageNode::And(children) => {
                if children.is_empty() {
                    Ok(vec![Vec::new()])
                } else {
                    let mut acc: Vec<Vec<FaultId>> = vec![Vec::new()];
                    for &c in children {
                        let sub = self.eval_node(c, visiting, max_paths)?;
                        if sub.is_empty() {
                            acc.clear();
                            break;
                        }
                        let mut next = Vec::new();
                        for a in &acc {
                            for b in &sub {
                                let mut merged = a.clone();
                                merged.extend_from_slice(b);
                                merged.sort_unstable();
                                merged.dedup();
                                next.push(merged);
                                if next.len() > max_paths.saturating_mul(4) {
                                    next = minimize_sets(next);
                                    if next.len() > max_paths {
                                        return Err(LdfiError::PathBudgetExceeded);
                                    }
                                }
                            }
                        }
                        acc = minimize_sets(next);
                        if acc.len() > max_paths {
                            return Err(LdfiError::PathBudgetExceeded);
                        }
                    }
                    Ok(acc)
                }
            }
        };
        visiting[idx] = false;
        result
    }
}

/// Remove non-minimal supersets so only prime implicant derivation paths remain.
fn minimize_sets(mut sets: Vec<Vec<FaultId>>) -> Vec<Vec<FaultId>> {
    for s in &mut sets {
        s.sort_unstable();
        s.dedup();
    }
    sets.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    sets.dedup();
    let mut minimal: Vec<Vec<FaultId>> = Vec::with_capacity(sets.len());
    for cand in sets {
        let is_superset = minimal
            .iter()
            .any(|m| m.iter().all(|x| cand.binary_search(x).is_ok()));
        if !is_superset {
            minimal.push(cand);
        }
    }
    minimal
}

/// Outcome of executing the target system with an injected fault set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FaultRunOutcome {
    /// System still succeeded, returning the derivation lineage witnessed during
    /// this surviving execution (e.g., revealing a previously hidden fallback path!).
    Survived(LineageGraph),
    /// Target invariant failed under the injected faults!
    Failed,
}

/// Live system-under-test oracle queried by [`ldfi_search`].
pub trait FaultOracle {
    /// Run the system with all faults in `injected_faults` active.
    fn run_with_faults(&mut self, injected_faults: &[FaultId]) -> FaultRunOutcome;
}

impl<F: FnMut(&[FaultId]) -> FaultRunOutcome> FaultOracle for F {
    fn run_with_faults(&mut self, injected_faults: &[FaultId]) -> FaultRunOutcome {
        self(injected_faults)
    }
}

/// Explicit search and resource bounds for LDFI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LdfiBudget {
    /// Maximum simultaneous faults allowed in any candidate fault scenario (`k`).
    pub max_fault_budget: usize,
    /// Hard ceiling on live fault-injection scenarios tested.
    pub max_scenarios: usize,
    /// Hard ceiling on accumulated prime-implicant derivation paths.
    pub max_paths: usize,
    /// Branch-and-bound node cap inside the minimal hitting-set solver.
    pub max_branch_nodes: usize,
}

impl Default for LdfiBudget {
    fn default() -> Self {
        Self {
            max_fault_budget: 3,
            max_scenarios: 256,
            max_paths: 512,
            max_branch_nodes: 32_768,
        }
    }
}

/// Structured refusal for invalid graphs or path explosion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LdfiError {
    /// Malformed or cyclic [`LineageGraph`].
    InvalidGraph(&'static str),
    /// Prime-implicant path count exceeded `LdfiBudget::max_paths`.
    PathBudgetExceeded,
    /// Invalid budget (e.g. `max_scenarios == 0`).
    InvalidBudget(&'static str),
}

/// Final verdict of [`ldfi_search`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LdfiOutcome {
    /// Found a minimal fault set (`|faults| <= max_fault_budget`) that breaks the system.
    Counterexample(Vec<FaultId>),
    /// Exhaustively proved that NO fault combination of size `<= max_fault_budget`
    /// can cut all witnessed derivation paths (or the baseline already had an
    /// un-faultable empty path).
    ResilienceCertified,
    /// Baseline run with 0 faults already failed!
    BaselineAlreadyFailed,
    /// Search hit `max_scenarios`, `max_paths`, or `max_branch_nodes` without
    /// certifying resilience or finding a counterexample.
    BudgetExhausted,
}

/// Audit receipt returned by [`ldfi_search`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LdfiReceipt {
    /// Final LDFI outcome.
    pub outcome: LdfiOutcome,
    /// Configured fault-count budget `k`.
    pub fault_budget: usize,
    /// Total live scenarios executed (including the 0-fault baseline).
    pub scenarios_tested: usize,
    /// Total minimal derivation paths accumulated across surviving runs.
    pub discovered_paths: usize,
    /// Number of candidate hitting sets tested.
    pub minimal_cutsets_checked: usize,
}

/// Find a hitting set of `paths` of size `<= max_k` not already in `already_tested`,
/// preferring smallest cardinality (`1, 2, ..., max_k`) via iterative-deepening
/// exact branch-and-bound (with greedy fallback if `max_k > 4`).
fn find_next_hitting_set(
    paths: &[Vec<FaultId>],
    already_tested: &BTreeSet<Vec<FaultId>>,
    max_k: usize,
    max_branch_nodes: usize,
) -> Result<Option<Vec<FaultId>>, ()> {
    // An empty derivation path cannot be hit by any fault!
    if paths.iter().any(|p| p.is_empty()) {
        return Ok(None);
    }
    if paths.is_empty() {
        return Ok(None);
    }

    if max_k > 4 {
        // Deterministic greedy hitting set for large k budgets.
        let mut chosen = Vec::new();
        let mut uncovered: Vec<usize> = (0..paths.len()).collect();
        while !uncovered.is_empty() && chosen.len() < max_k {
            let mut counts: std::collections::BTreeMap<FaultId, usize> =
                std::collections::BTreeMap::new();
            for &pi in &uncovered {
                for &fid in &paths[pi] {
                    *counts.entry(fid).or_insert(0) += 1;
                }
            }
            let Some((&best_f, _)) = counts
                .iter()
                .max_by(|(fa, ca), (fb, cb)| ca.cmp(cb).then_with(|| fb.cmp(fa)))
            else {
                break;
            };
            chosen.push(best_f);
            uncovered.retain(|&pi| paths[pi].binary_search(&best_f).is_err());
        }
        if uncovered.is_empty() {
            chosen.sort_unstable();
            chosen.dedup();
            if !already_tested.contains(&chosen) {
                return Ok(Some(chosen));
            }
        }
        return Err(());
    }

    let mut nodes_visited = 0usize;
    let mut current = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        paths: &[Vec<FaultId>],
        already_tested: &BTreeSet<Vec<FaultId>>,
        limit_k: usize,
        current: &mut Vec<FaultId>,
        nodes_visited: &mut usize,
        max_branch_nodes: usize,
    ) -> Result<Option<Vec<FaultId>>, ()> {
        *nodes_visited += 1;
        if *nodes_visited > max_branch_nodes {
            return Err(());
        }
        // Pick the smallest uncovered path (minimum-remaining-values heuristic!).
        let mut target_path: Option<&Vec<FaultId>> = None;
        for p in paths {
            let hit = current.iter().any(|f| p.binary_search(f).is_ok());
            if !hit && target_path.is_none_or(|best| p.len() < best.len()) {
                target_path = Some(p);
            }
        }
        let Some(p) = target_path else {
            let mut sol = current.clone();
            sol.sort_unstable();
            sol.dedup();
            if !already_tested.contains(&sol) {
                return Ok(Some(sol));
            }
            return Ok(None);
        };
        if current.len() >= limit_k {
            return Ok(None);
        }
        for &fid in p {
            if current.contains(&fid) {
                continue;
            }
            current.push(fid);
            let res = dfs(
                paths,
                already_tested,
                limit_k,
                current,
                nodes_visited,
                max_branch_nodes,
            )?;
            if res.is_some() {
                return Ok(res);
            }
            current.pop();
        }
        Ok(None)
    }

    for limit_k in 1..=max_k {
        current.clear();
        if let Some(sol) = dfs(
            paths,
            already_tested,
            limit_k,
            &mut current,
            &mut nodes_visited,
            max_branch_nodes,
        )? {
            return Ok(Some(sol));
        }
    }
    Ok(None)
}

/// Run Lineage-Driven Fault Injection (LDFI) against `oracle` under `budget`.
pub fn ldfi_search<O: FaultOracle>(
    oracle: &mut O,
    budget: LdfiBudget,
) -> Result<LdfiReceipt, LdfiError> {
    if budget.max_scenarios == 0 || budget.max_paths == 0 || budget.max_branch_nodes == 0 {
        return Err(LdfiError::InvalidBudget("LDFI budget caps must be positive"));
    }

    let mut scenarios_tested = 1usize;
    let baseline = oracle.run_with_faults(&[]);
    let initial_graph = match baseline {
        FaultRunOutcome::Failed => {
            return Ok(LdfiReceipt {
                outcome: LdfiOutcome::BaselineAlreadyFailed,
                fault_budget: budget.max_fault_budget,
                scenarios_tested,
                discovered_paths: 0,
                minimal_cutsets_checked: 0,
            });
        }
        FaultRunOutcome::Survived(g) => g,
    };

    let mut all_paths = initial_graph.extract_derivation_paths(budget.max_paths)?;
    if all_paths.is_empty() {
        return Err(LdfiError::InvalidGraph(
            "surviving baseline lineage has zero derivation paths",
        ));
    }
    let mut tested_cutsets: BTreeSet<Vec<FaultId>> = BTreeSet::new();
    let mut minimal_cutsets_checked = 0usize;

    loop {
        if budget.max_fault_budget == 0 {
            return Ok(LdfiReceipt {
                outcome: LdfiOutcome::ResilienceCertified,
                fault_budget: 0,
                scenarios_tested,
                discovered_paths: all_paths.len(),
                minimal_cutsets_checked,
            });
        }

        let next_cutset = match find_next_hitting_set(
            &all_paths,
            &tested_cutsets,
            budget.max_fault_budget,
            budget.max_branch_nodes,
        ) {
            Ok(Some(c)) => c,
            Ok(None) => {
                return Ok(LdfiReceipt {
                    outcome: LdfiOutcome::ResilienceCertified,
                    fault_budget: budget.max_fault_budget,
                    scenarios_tested,
                    discovered_paths: all_paths.len(),
                    minimal_cutsets_checked,
                });
            }
            Err(()) => {
                return Ok(LdfiReceipt {
                    outcome: LdfiOutcome::BudgetExhausted,
                    fault_budget: budget.max_fault_budget,
                    scenarios_tested,
                    discovered_paths: all_paths.len(),
                    minimal_cutsets_checked,
                });
            }
        };

        if scenarios_tested >= budget.max_scenarios {
            return Ok(LdfiReceipt {
                outcome: LdfiOutcome::BudgetExhausted,
                fault_budget: budget.max_fault_budget,
                scenarios_tested,
                discovered_paths: all_paths.len(),
                minimal_cutsets_checked,
            });
        }

        tested_cutsets.insert(next_cutset.clone());
        minimal_cutsets_checked += 1;
        scenarios_tested += 1;

        match oracle.run_with_faults(&next_cutset) {
            FaultRunOutcome::Failed => {
                return Ok(LdfiReceipt {
                    outcome: LdfiOutcome::Counterexample(next_cutset),
                    fault_budget: budget.max_fault_budget,
                    scenarios_tested,
                    discovered_paths: all_paths.len(),
                    minimal_cutsets_checked,
                });
            }
            FaultRunOutcome::Survived(new_graph) => {
                let new_paths = match new_graph.extract_derivation_paths(budget.max_paths) {
                    Ok(p) => p,
                    Err(LdfiError::PathBudgetExceeded) => {
                        return Ok(LdfiReceipt {
                            outcome: LdfiOutcome::BudgetExhausted,
                            fault_budget: budget.max_fault_budget,
                            scenarios_tested,
                            discovered_paths: all_paths.len(),
                            minimal_cutsets_checked,
                        });
                    }
                    Err(e) => return Err(e),
                };
                if new_paths.is_empty() {
                    return Err(LdfiError::InvalidGraph(
                        "surviving fallback lineage has zero derivation paths",
                    ));
                }
                all_paths.extend(new_paths);
                all_paths = minimize_sets(all_paths);
                if all_paths.len() > budget.max_paths {
                    return Ok(LdfiReceipt {
                        outcome: LdfiOutcome::BudgetExhausted,
                        fault_budget: budget.max_fault_budget,
                        scenarios_tested,
                        discovered_paths: all_paths.len(),
                        minimal_cutsets_checked,
                    });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn single_path_graph(faults: &[u32]) -> LineageGraph {
        let mut nodes: Vec<LineageNode> = faults
            .iter()
            .map(|&f| LineageNode::Fault(FaultId(f)))
            .collect();
        let children: Vec<usize> = (0..nodes.len()).collect();
        let root = nodes.len();
        nodes.push(LineageNode::And(children));
        LineageGraph { nodes, root }
    }

    #[test]
    fn ldfi_discovers_hidden_fallback_and_finds_minimal_2_fault_cutset() {
        // System has 20 components; primary lane uses (1 AND 2 AND 3);
        // hidden fallback lane (only revealed when primary is faulted) uses (4 AND 5).
        // Exhaustive 2-fault pairs = C(20, 2) = 190; LDFI finds a 2-fault cutset in <= 4 runs!
        let mut oracle = |faults: &[FaultId]| {
            let down = |id: u32| faults.contains(&FaultId(id));
            if !down(1) && !down(2) && !down(3) {
                FaultRunOutcome::Survived(single_path_graph(&[1, 2, 3]))
            } else if !down(4) && !down(5) {
                FaultRunOutcome::Survived(single_path_graph(&[4, 5]))
            } else {
                FaultRunOutcome::Failed
            }
        };

        let receipt = ldfi_search(&mut oracle, LdfiBudget::default()).expect("ldfi");
        eprintln!(
            "LDFI_FALLBACK_E2E outcome={:?} scenarios={} paths={} cutsets={}",
            receipt.outcome,
            receipt.scenarios_tested,
            receipt.discovered_paths,
            receipt.minimal_cutsets_checked,
        );
        match receipt.outcome {
            LdfiOutcome::Counterexample(ce) => {
                assert_eq!(ce.len(), 2);
                assert!(receipt.scenarios_tested <= 6);
                assert_eq!(receipt.discovered_paths, 2);
            }
            other => panic!("expected 2-fault Counterexample, got {other:?}"),
        }
    }

    #[test]
    fn ldfi_certifies_3_way_independent_resilience_under_budget_2() {
        // 3 completely independent redundant replicas: {10}, {20}, {30}.
        // Under fault_budget = 2, NO 2-fault combination can kill all 3!
        let mut oracle = |faults: &[FaultId]| {
            let down = |id: u32| faults.contains(&FaultId(id));
            if !down(10) {
                FaultRunOutcome::Survived(single_path_graph(&[10]))
            } else if !down(20) {
                FaultRunOutcome::Survived(single_path_graph(&[20]))
            } else if !down(30) {
                FaultRunOutcome::Survived(single_path_graph(&[30]))
            } else {
                FaultRunOutcome::Failed
            }
        };

        let budget = LdfiBudget {
            max_fault_budget: 2,
            ..LdfiBudget::default()
        };
        let receipt = ldfi_search(&mut oracle, budget).expect("ldfi");
        assert_eq!(receipt.outcome, LdfiOutcome::ResilienceCertified);
        assert_eq!(receipt.discovered_paths, 3);
        assert!(receipt.scenarios_tested <= 5);
    }

    #[test]
    fn ldfi_catches_hidden_shared_spof_across_redundant_pipelines() {
        // Two nominally "redundant" pipelines (solver_a: [1, 2, 99] and solver_b: [3, 4, 99])
        // secretly share dependency 99 (e.g., shared cache/metadata broker)!
        let mut oracle = |faults: &[FaultId]| {
            let down = |id: u32| faults.contains(&FaultId(id));
            if !down(1) && !down(2) && !down(99) {
                FaultRunOutcome::Survived(single_path_graph(&[1, 2, 99]))
            } else if !down(3) && !down(4) && !down(99) {
                FaultRunOutcome::Survived(single_path_graph(&[3, 4, 99]))
            } else {
                FaultRunOutcome::Failed
            }
        };

        let budget = LdfiBudget {
            max_fault_budget: 1,
            ..LdfiBudget::default()
        };
        let receipt = ldfi_search(&mut oracle, budget).expect("ldfi");
        assert_eq!(
            receipt.outcome,
            LdfiOutcome::Counterexample(vec![FaultId(99)])
        );
    }
}
