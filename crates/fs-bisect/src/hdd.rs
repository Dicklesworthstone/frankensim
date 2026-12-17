//! §6.15 Hierarchical Delta Debugging (HDD, Misherghi & Su 2006) for `fs-bisect`
//! (bead `frankensim-alien-w2-root-wbmsu.12`).
//!
//! Minimizes any failing hierarchical structure (such as `.fsim` assembly ASTs,
//! `AdmittedMachineGraph` component trees, or scene graphs) level-by-level via
//! memoized `ddmin` repeated to a fixed point (`HDD*`), certifying 1-minimality
//! (removing any single removable node makes the failure disappear) while
//! honestly detecting flaky/non-deterministic oracles and honoring explicit
//! oracle-call and cache budgets.
//!
//! Pure Rust, zero external dependencies, deterministic.

use std::collections::BTreeMap;

/// Stable node identifier inside an [`HddNode`] tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u64);

/// Generic hierarchical tree node admitted by Hierarchical Delta Debugging.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HddNode<T> {
    /// Unique identifier for structural fingerprinting & memoization.
    pub id: NodeId,
    /// Caller-owned payload (component descriptor, AST tag, etc.).
    pub payload: T,
    /// Ordered child subtrees.
    pub children: Vec<HddNode<T>>,
    /// Whether HDD is permitted to prune this node (non-removable structural
    /// anchors such as the root assembly frame stay intact).
    pub removable: bool,
}

impl<T> HddNode<T> {
    /// Construct a removable node.
    #[must_use]
    pub fn removable(id: u64, payload: T, children: Vec<HddNode<T>>) -> Self {
        Self {
            id: NodeId(id),
            payload,
            children,
            removable: true,
        }
    }

    /// Construct a structural anchor node that HDD must keep.
    #[must_use]
    pub fn anchor(id: u64, payload: T, children: Vec<HddNode<T>>) -> Self {
        Self {
            id: NodeId(id),
            payload,
            children,
            removable: false,
        }
    }

    /// Total nodes in this subtree (including `self`).
    #[must_use]
    pub fn node_count(&self) -> usize {
        1 + self.children.iter().map(Self::node_count).sum::<usize>()
    }

    /// Deterministic FNV-1a structural fingerprint of retained `NodeId`s (for
    /// subset memoization across `ddmin` queries).
    #[must_use]
    pub fn structure_hash(&self) -> u64 {
        fn feed(acc: &mut u64, val: u64) {
            for b in val.to_le_bytes() {
                *acc ^= u64::from(b);
                *acc = acc.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        fn walk<T>(node: &HddNode<T>, acc: &mut u64) {
            feed(acc, node.id.0);
            feed(acc, node.children.len() as u64);
            for child in &node.children {
                walk(child, acc);
            }
            feed(acc, 0xFFFF_FFFF_FFFF_FFFF);
        }
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        walk(self, &mut h);
        h
    }
}

/// Oracle outcome for a candidate pruned tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OracleVerdict {
    /// The bug/failure no longer reproduces (candidate passes).
    Pass,
    /// The target bug/failure still reproduces.
    Fail,
    /// The candidate is syntactically/structurally invalid and cannot decide.
    Unresolved,
}

/// Caller-supplied deterministic predicate evaluated on pruned candidate trees.
pub trait HddOracle<T> {
    /// Evaluate whether `tree` still exhibits the target failure.
    fn test(&mut self, tree: &HddNode<T>) -> OracleVerdict;
}

impl<T, F: FnMut(&HddNode<T>) -> OracleVerdict> HddOracle<T> for F {
    fn test(&mut self, tree: &HddNode<T>) -> OracleVerdict {
        self(tree)
    }
}

/// Explicit resource caps for Hierarchical Delta Debugging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HddBudget {
    /// Hard ceiling on live oracle invocations (cache hits do not consume budget).
    pub max_oracle_calls: usize,
    /// Maximum fixed-point `HDD*` passes (`>= 1`).
    pub max_passes: usize,
    /// Maximum admitted input tree size.
    pub max_nodes: usize,
    /// Maximum memoized candidate verdicts retained.
    pub max_cache_entries: usize,
}

impl Default for HddBudget {
    fn default() -> Self {
        Self {
            max_oracle_calls: 2_048,
            max_passes: 16,
            max_nodes: 16_384,
            max_cache_entries: 16_384,
        }
    }
}

/// Audit receipt emitted by [`hdd_minimize`].
#[derive(Debug, Clone, PartialEq)]
pub struct HddReceipt {
    /// Node count of the original failing tree.
    pub initial_nodes: usize,
    /// Node count of the minimized failing tree.
    pub final_nodes: usize,
    /// Fraction of nodes eliminated (`1.0 - final / initial`).
    pub reduction_ratio: f64,
    /// Live oracle invocations executed.
    pub oracle_calls: usize,
    /// Memoized verdict cache hits that avoided redundant oracle evaluations.
    pub cache_hits: usize,
    /// Number of top-down `HDD*` passes executed.
    pub passes: usize,
    /// True iff a full pass reached fixed point AND final tree re-confirmed `Fail`.
    pub confirmed_one_minimal: bool,
}

/// Outcome of Hierarchical Delta Debugging.
#[derive(Debug, Clone, PartialEq)]
pub enum HddOutcome<T> {
    /// Minimized failing tree paired with its audit receipt.
    Minimized {
        /// Reduced tree (guaranteed 1-minimal when `receipt.confirmed_one_minimal`).
        tree: HddNode<T>,
        /// Execution and minimality audit receipt.
        receipt: HddReceipt,
    },
    /// Initial tree did not reproduce `Fail`.
    InitialDoesNotFail,
    /// Oracle returned inconsistent verdicts for the same tree (non-deterministic).
    FlakyOracle {
        /// Diagnostic message describing the observed flip.
        detail: &'static str,
        /// Best candidate observed prior to detecting flakiness.
        last_failing: HddNode<T>,
        /// Partial accounting receipt.
        receipt: HddReceipt,
    },
    /// Input tree exceeded `HddBudget::max_nodes` or invalid budget.
    BudgetInvalid(&'static str),
}

struct CachedOracle<'a, T, O: HddOracle<T>> {
    oracle: &'a mut O,
    budget: HddBudget,
    calls: usize,
    cache_hits: usize,
    cache: BTreeMap<u64, OracleVerdict>,
    budget_exhausted: bool,
    _marker: core::marker::PhantomData<fn(&HddNode<T>)>,
}

impl<'a, T, O: HddOracle<T>> CachedOracle<'a, T, O> {
    fn query(&mut self, tree: &HddNode<T>) -> Option<OracleVerdict> {
        let key = tree.structure_hash();
        if let Some(&v) = self.cache.get(&key) {
            self.cache_hits += 1;
            return Some(v);
        }
        if self.calls >= self.budget.max_oracle_calls {
            self.budget_exhausted = true;
            return None;
        }
        self.calls += 1;
        let v = self.oracle.test(tree);
        if self.cache.len() < self.budget.max_cache_entries {
            self.cache.insert(key, v);
        }
        Some(v)
    }
}

/// Collect `NodeId`s of all removable nodes sitting at exact tree `target_depth`.
fn collect_removable_at_depth<T>(
    node: &HddNode<T>,
    depth: usize,
    target_depth: usize,
    out: &mut Vec<NodeId>,
) {
    if depth == target_depth {
        if node.removable {
            out.push(node.id);
        }
        return;
    }
    for child in &node.children {
        collect_removable_at_depth(child, depth + 1, target_depth, out);
    }
}

/// Clone `node` keeping only nodes NOT in `dropped_ids` (sorted slice of `NodeId`).
fn prune_tree<T: Clone>(node: &HddNode<T>, dropped_ids: &[NodeId]) -> HddNode<T> {
    let mut children = Vec::with_capacity(node.children.len());
    for child in &node.children {
        if dropped_ids.binary_search(&child.id).is_ok() {
            continue;
        }
        children.push(prune_tree(child, dropped_ids));
    }
    HddNode {
        id: node.id,
        payload: node.payload.clone(),
        children,
        removable: node.removable,
    }
}

/// Classic Zeller `ddmin` minimizing the set of removable `level_ids` at one
/// tree depth while keeping the tree failing.
fn ddmin_level<T: Clone, O: HddOracle<T>>(
    base_tree: &HddNode<T>,
    level_ids: Vec<NodeId>,
    runner: &mut CachedOracle<'_, T, O>,
) -> HddNode<T> {
    if level_ids.is_empty() || runner.budget_exhausted {
        return base_tree.clone();
    }

    // Fast-path: check if dropping EVERY removable node at this level still fails!
    let mut all_dropped = level_ids.clone();
    all_dropped.sort_unstable();
    let empty_level = prune_tree(base_tree, &all_dropped);
    if runner.query(&empty_level) == Some(OracleVerdict::Fail) {
        return empty_level;
    }
    if runner.budget_exhausted {
        return base_tree.clone();
    }

    let mut active = level_ids;
    let mut best_tree = base_tree.clone();
    let mut granularity = 2usize;

    while active.len() >= 2 && !runner.budget_exhausted {
        let n = active.len();
        let gran = granularity.min(n);
        let chunk_base = n / gran;
        let rem = n % gran;

        let mut chunks: Vec<(usize, usize)> = Vec::with_capacity(gran);
        let mut cursor = 0usize;
        for i in 0..gran {
            let len = chunk_base + usize::from(i < rem);
            chunks.push((cursor, cursor + len));
            cursor += len;
        }

        let mut reduced = false;

        // 1. At granularity 2, keeping one half is equivalent to dropping the
        //    other half (fastest binary bisection). For granularity > 2,
        //    single-chunk subsets are strict subsets of halves that already
        //    passed, so skip directly to complement drops (Step 2) to avoid
        //    O(n) wasted probes on multi-cause bugs while still guaranteeing
        //    1-minimality down to granularity == n.
        if gran == 2 {
            for &(lo, hi) in &chunks {
                if runner.budget_exhausted {
                    break;
                }
                let mut drop_ids: Vec<NodeId> = Vec::with_capacity(n - (hi - lo));
                drop_ids.extend_from_slice(&active[..lo]);
                drop_ids.extend_from_slice(&active[hi..]);
                drop_ids.sort_unstable();
                let candidate = prune_tree(&best_tree, &drop_ids);
                if runner.query(&candidate) == Some(OracleVerdict::Fail) {
                    active = active[lo..hi].to_vec();
                    best_tree = candidate;
                    granularity = 2;
                    reduced = true;
                    break;
                }
            }
            if reduced || runner.budget_exhausted {
                continue;
            }
        }

        // 2. Sweep all chunks at this granularity, dropping every chunk whose
        //    complement still fails without re-testing earlier chunks that
        //    already proved necessary at this granularity.
        if gran > 2 {
            let mut kept_mask = vec![true; n];
            let mut dropped_chunks = 0usize;
            for &(lo, hi) in &chunks {
                if runner.budget_exhausted {
                    break;
                }
                let mut drop_ids = active[lo..hi].to_vec();
                drop_ids.sort_unstable();
                let candidate = prune_tree(&best_tree, &drop_ids);
                if runner.query(&candidate) == Some(OracleVerdict::Fail) {
                    for flag in &mut kept_mask[lo..hi] {
                        *flag = false;
                    }
                    best_tree = candidate;
                    dropped_chunks += 1;
                    reduced = true;
                }
            }
            if reduced {
                let next_active: Vec<NodeId> = active
                    .iter()
                    .zip(&kept_mask)
                    .filter_map(|(&id, &keep)| keep.then_some(id))
                    .collect();
                active = next_active;
                let remaining = gran.saturating_sub(dropped_chunks).max(1);
                granularity = (remaining * 2).min(active.len().max(2));
                continue;
            }
            if runner.budget_exhausted {
                continue;
            }
        }

        if gran >= n {
            break;
        }
        granularity = (gran * 2).min(n);
    }

    // Final single-element check when active narrowed to 1 node.
    if active.len() == 1 && !runner.budget_exhausted {
        let candidate = prune_tree(&best_tree, &active);
        if runner.query(&candidate) == Some(OracleVerdict::Fail) {
            best_tree = candidate;
        }
    }

    best_tree
}

fn max_tree_depth<T>(node: &HddNode<T>) -> usize {
    if node.children.is_empty() {
        0
    } else {
        1 + node.children.iter().map(max_tree_depth).max().unwrap_or(0)
    }
}

/// Minimize a failing hierarchical tree to a 1-minimal reproducing witness via
/// fixed-point Hierarchical Delta Debugging (`HDD*`).
pub fn hdd_minimize<T: Clone, O: HddOracle<T>>(
    root: &HddNode<T>,
    oracle: &mut O,
    budget: HddBudget,
) -> HddOutcome<T> {
    if budget.max_oracle_calls == 0 || budget.max_passes == 0 || budget.max_nodes == 0 {
        return HddOutcome::BudgetInvalid("HDD budget caps must be positive");
    }
    let initial_nodes = root.node_count();
    if initial_nodes > budget.max_nodes {
        return HddOutcome::BudgetInvalid("input tree exceeds HddBudget::max_nodes");
    }

    let mut runner = CachedOracle {
        oracle,
        budget,
        calls: 0,
        cache_hits: 0,
        cache: BTreeMap::new(),
        budget_exhausted: false,
        _marker: core::marker::PhantomData,
    };

    // Verify initial tree reproduces Fail.
    match runner.query(root) {
        Some(OracleVerdict::Fail) => {}
        _ => return HddOutcome::InitialDoesNotFail,
    }

    let mut current = root.clone();
    let mut passes = 0usize;
    let mut reached_fixed_point = false;

    for pass in 1..=budget.max_passes {
        passes = pass;
        let nodes_before = current.node_count();
        let max_depth = max_tree_depth(&current);

        // Start at depth 1 (root itself is the outer container).
        for depth in 1..=max_depth {
            if runner.budget_exhausted {
                break;
            }
            let mut ids = Vec::new();
            collect_removable_at_depth(&current, 0, depth, &mut ids);
            if ids.is_empty() {
                continue;
            }
            current = ddmin_level(&current, ids, &mut runner);
        }

        if runner.budget_exhausted {
            break;
        }
        if current.node_count() == nodes_before {
            reached_fixed_point = true;
            break;
        }
    }

    let final_nodes = current.node_count();
    let reduction_ratio = if initial_nodes > 0 {
        1.0 - (final_nodes as f64) / (initial_nodes as f64)
    } else {
        0.0
    };

    // Uncached re-confirmation of final minimized tree to catch flaky oracles!
    // Never claim `confirmed_one_minimal` if the budget ran out before we could
    // execute the uncached re-check.
    let mut reconfirmed = false;
    if runner.calls < budget.max_oracle_calls {
        runner.calls += 1;
        let recheck = runner.oracle.test(&current);
        if recheck != OracleVerdict::Fail {
            let receipt = HddReceipt {
                initial_nodes,
                final_nodes,
                reduction_ratio,
                oracle_calls: runner.calls,
                cache_hits: runner.cache_hits,
                passes,
                confirmed_one_minimal: false,
            };
            return HddOutcome::FlakyOracle {
                detail: "final minimized tree failed to reproduce Fail on uncached re-check",
                last_failing: current,
                receipt,
            };
        }
        reconfirmed = true;
    }

    let receipt = HddReceipt {
        initial_nodes,
        final_nodes,
        reduction_ratio,
        oracle_calls: runner.calls,
        cache_hits: runner.cache_hits,
        passes,
        confirmed_one_minimal: reconfirmed && reached_fixed_point && !runner.budget_exhausted,
    };

    HddOutcome::Minimized {
        tree: current,
        receipt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contains_payload(tree: &HddNode<String>, target: &str) -> bool {
        tree.payload == target || tree.children.iter().any(|c| contains_payload(c, target))
    }

    #[test]
    fn hdd_minimizes_200_node_assembly_to_exact_3_node_1_minimal_witness() {
        // Build a 200-node coupled-physics assembly tree with 10 subsystems x ~20 nodes each.
        // Hidden algebraic-loop defect requires 3 specific nodes:
        // "pump_a" (in subsys 2) + "valve_b" (in subsys 7) + "feedback_loop" (child of subsys 7).
        let mut next_id = 1u64;
        let mut subsystems = Vec::new();
        for s in 0..10 {
            let sid = next_id;
            next_id += 1;
            let mut leaves = Vec::new();
            for k in 0..19 {
                let lid = next_id;
                next_id += 1;
                let label = if s == 2 && k == 11 {
                    "pump_a".to_string()
                } else if s == 7 && k == 4 {
                    "valve_b".to_string()
                } else if s == 7 && k == 15 {
                    "feedback_loop".to_string()
                } else {
                    format!("part_{s}_{k}")
                };
                leaves.push(HddNode::removable(lid, label, Vec::new()));
            }
            subsystems.push(HddNode::removable(sid, format!("subsys_{s}"), leaves));
        }
        let root = HddNode::anchor(0, "assembly_root".to_string(), subsystems);
        assert_eq!(root.node_count(), 201);

        let mut oracle = |tree: &HddNode<String>| {
            if contains_payload(tree, "pump_a")
                && contains_payload(tree, "valve_b")
                && contains_payload(tree, "feedback_loop")
            {
                OracleVerdict::Fail
            } else {
                OracleVerdict::Pass
            }
        };

        let outcome = hdd_minimize(&root, &mut oracle, HddBudget::default());
        match outcome {
            HddOutcome::Minimized { tree, receipt } => {
                eprintln!(
                    "HDD_E2E initial_nodes={} final_nodes={} reduction={:.1}% oracle_calls={} cache_hits={} passes={} one_minimal={}",
                    receipt.initial_nodes,
                    receipt.final_nodes,
                    receipt.reduction_ratio * 100.0,
                    receipt.oracle_calls,
                    receipt.cache_hits,
                    receipt.passes,
                    receipt.confirmed_one_minimal,
                );
                // Exact minimal tree: assembly_root -> (subsys_2 -> pump_a) + (subsys_7 -> valve_b, feedback_loop) = 6 nodes!
                assert_eq!(tree.node_count(), 6);
                assert!(receipt.confirmed_one_minimal);
                assert!(receipt.oracle_calls < 60, "calls={}", receipt.oracle_calls);
                assert!(contains_payload(&tree, "pump_a"));
                assert!(contains_payload(&tree, "valve_b"));
                assert!(contains_payload(&tree, "feedback_loop"));
            }
            other => panic!("expected Minimized, got {other:?}"),
        }
    }

    #[test]
    fn hdd_flaky_oracle_and_budget_cap_honesty() {
        let tree = HddNode::anchor(
            0,
            "root",
            vec![
                HddNode::removable(1, "a", vec![]),
                HddNode::removable(2, "b", vec![]),
                HddNode::removable(3, "c", vec![]),
                HddNode::removable(4, "d", vec![]),
            ],
        );

        // Tight budget (2 calls) must return confirmed_one_minimal == false
        // both when budget runs out before re-confirmation AND mid-search.
        let mut need_a_and_d = |t: &HddNode<&str>| {
            let has = |k: &str| t.children.iter().any(|c| c.payload == k);
            if has("a") && has("d") {
                OracleVerdict::Fail
            } else {
                OracleVerdict::Pass
            }
        };
        let tight = HddBudget {
            max_oracle_calls: 2,
            ..HddBudget::default()
        };
        match hdd_minimize(&tree, &mut need_a_and_d, tight) {
            HddOutcome::Minimized { receipt, .. } => {
                assert!(!receipt.confirmed_one_minimal);
            }
            other => panic!("expected partial Minimized, got {other:?}"),
        }

        // Flaky oracle: fails initially and during pruning, then flips to Pass on final recheck.
        let mut counter = 0usize;
        let mut flaky = |_: &HddNode<&str>| {
            counter += 1;
            if counter <= 2 {
                OracleVerdict::Fail
            } else {
                OracleVerdict::Pass
            }
        };
        let res = hdd_minimize(&tree, &mut flaky, HddBudget::default());
        assert!(matches!(res, HddOutcome::FlakyOracle { .. }));
    }
}
