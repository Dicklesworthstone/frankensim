//! The ideal-constraint graph: ideal connections, closed switches and ideal
//! sources as edges over nodes.
//!
//! An ideal constraint fixes a voltage difference and leaves its own
//! current free. KCL fixes the current of an edge exactly when the edge is
//! a **bridge** of this graph: the edge then separates the graph, and the
//! current it carries is the total that the far side injects into ordinary
//! elements. An edge on a cycle carries a share of a circulating current
//! that no constraint fixes, so its current is indeterminate:
//! - [`IndeterminateReason::BoltedLoop`] when it holds a bolted fault
//!   branch (a fault study's own ideal connections);
//! - else [`IndeterminateReason::ParallelIdealSources`] when it holds a
//!   source (two sources on one node group, or a source across the
//!   reference group);
//! - else [`IndeterminateReason::IdealLoop`] (only ties).
//!
//! The classification depends only on the graph, never on a solve, so the
//! node-merging and constraint-stamping paths report the same edges as
//! determined.

use fs_math::c64::C64;

use crate::IndeterminateReason;

/// What an ideal constraint is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EdgeKind {
    /// An ideal connection or closed switch.
    Tie,
    /// An ideal source (a prescribed difference).
    Source,
    /// A bolted fault branch.
    Fault,
}

/// One ideal constraint between two distinct nodes. Its current is the
/// current INTO the edge at `a`, which leaves it at `b`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Edge {
    pub(crate) a: usize,
    pub(crate) b: usize,
    pub(crate) kind: EdgeKind,
}

/// A depth-first spanning forest of the constraint graph, with its bridges.
pub(crate) struct Forest {
    /// Nodes in discovery order, roots first within each tree.
    order: Vec<usize>,
    /// The tree edge that discovered each node, `None` at roots and at
    /// nodes no edge touches.
    parent_edge: Vec<Option<usize>>,
    /// Per edge: `None` for a bridge, else why its current is not fixed.
    indeterminate: Vec<Option<IndeterminateReason>>,
}

impl Forest {
    /// Build the forest over `nodes` nodes. The tree holding `reference`
    /// is rooted there; every other tree at its smallest node index.
    pub(crate) fn new(nodes: usize, edges: &[Edge], reference: usize) -> Self {
        let mut adjacency: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nodes];
        for (e, edge) in edges.iter().enumerate() {
            adjacency[edge.a].push((e, edge.b));
            adjacency[edge.b].push((e, edge.a));
        }
        let mut discovered = vec![usize::MAX; nodes];
        let mut low = vec![0_usize; nodes];
        let mut parent_edge = vec![None; nodes];
        let mut order = Vec::new();
        let mut bridge = vec![false; edges.len()];
        let mut clock = 0_usize;
        let roots = core::iter::once(reference).chain(0..nodes);
        for root in roots {
            if discovered[root] != usize::MAX || adjacency[root].is_empty() {
                continue;
            }
            discovered[root] = clock;
            low[root] = clock;
            clock += 1;
            order.push(root);
            // Iterative Tarjan low-link: (node, next adjacency slot).
            let mut stack = vec![(root, 0_usize)];
            while let Some(top) = stack.last_mut() {
                let (u, slot) = *top;
                if let Some(&(e, w)) = adjacency[u].get(slot) {
                    top.1 += 1;
                    // Skip only the discovering edge itself, so a parallel
                    // edge to the parent still counts as a back edge.
                    if parent_edge[u] == Some(e) {
                        continue;
                    }
                    if discovered[w] == usize::MAX {
                        discovered[w] = clock;
                        low[w] = clock;
                        clock += 1;
                        parent_edge[w] = Some(e);
                        order.push(w);
                        stack.push((w, 0));
                    } else {
                        low[u] = low[u].min(discovered[w]);
                    }
                } else {
                    stack.pop();
                    if let Some(e) = parent_edge[u] {
                        let p = edges[e].a + edges[e].b - u;
                        low[p] = low[p].min(low[u]);
                        if low[u] > discovered[p] {
                            bridge[e] = true;
                        }
                    }
                }
            }
        }
        let indeterminate = loop_reasons(nodes, edges, &bridge);
        Self {
            order,
            parent_edge,
            indeterminate,
        }
    }

    /// Per edge: `None` when KCL fixes its current, else the reason.
    pub(crate) fn indeterminate(&self) -> &[Option<IndeterminateReason>] {
        &self.indeterminate
    }

    /// The current INTO each edge at its `a` terminal, given each node's
    /// net current INTO ordinary elements. A tree edge carries the total of
    /// its subtree; the root of each tree absorbs the remainder (at the
    /// reference, the current that grounded shunts return). Only the values
    /// of bridges are physical; the others are one admissible split.
    pub(crate) fn tree_currents(&self, edges: &[Edge], injection: &[C64]) -> Vec<C64> {
        let mut subtree = injection.to_vec();
        let mut current = vec![C64::ZERO; edges.len()];
        for &v in self.order.iter().rev() {
            let Some(e) = self.parent_edge[v] else {
                continue;
            };
            let parent = edges[e].a + edges[e].b - v;
            // The subtree draws `subtree[v]` from the parent through `e`.
            current[e] = if edges[e].a == parent {
                subtree[v]
            } else {
                -subtree[v]
            };
            subtree[parent] = subtree[parent] + subtree[v];
        }
        current
    }
}

/// Union-find with the smaller index as root.
fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Each non-bridge edge's reason, from the 2-edge-connected component it
/// lies in: the component of the graph without its bridges.
fn loop_reasons(nodes: usize, edges: &[Edge], bridge: &[bool]) -> Vec<Option<IndeterminateReason>> {
    let mut parent: Vec<usize> = (0..nodes).collect();
    for (edge, _) in edges.iter().zip(bridge).filter(|(_, b)| !**b) {
        let (ra, rb) = (find(&mut parent, edge.a), find(&mut parent, edge.b));
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
        }
    }
    let mut holds_source = vec![false; nodes];
    let mut holds_fault = vec![false; nodes];
    for (edge, _) in edges.iter().zip(bridge).filter(|(_, b)| !**b) {
        let root = find(&mut parent, edge.a);
        match edge.kind {
            EdgeKind::Source => holds_source[root] = true,
            EdgeKind::Fault => holds_fault[root] = true,
            EdgeKind::Tie => {}
        }
    }
    edges
        .iter()
        .zip(bridge)
        .map(|(edge, &is_bridge)| {
            let root = find(&mut parent, edge.a);
            if is_bridge {
                None
            } else if holds_fault[root] {
                Some(IndeterminateReason::BoltedLoop)
            } else if holds_source[root] {
                Some(IndeterminateReason::ParallelIdealSources)
            } else {
                Some(IndeterminateReason::IdealLoop)
            }
        })
        .collect()
}

/// A spanning forest of the constraint graph in edge order: the edges whose
/// constraint rows are independent. Every bridge is among them.
pub(crate) fn independent_edges(nodes: usize, edges: &[Edge]) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..nodes).collect();
    let mut kept = Vec::new();
    for (e, edge) in edges.iter().enumerate() {
        let (ra, rb) = (find(&mut parent, edge.a), find(&mut parent, edge.b));
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
            kept.push(e);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tie(a: usize, b: usize) -> Edge {
        Edge {
            a,
            b,
            kind: EdgeKind::Tie,
        }
    }

    fn reasons(nodes: usize, edges: &[Edge]) -> Vec<Option<IndeterminateReason>> {
        Forest::new(nodes, edges, 0).indeterminate().to_vec()
    }

    #[test]
    fn a_path_is_all_bridges_and_carries_its_subtree_totals() {
        // 0 - 1 - 2 - 3, injections 1, 2, 3 at nodes 1..3, root 0.
        let edges = [tie(0, 1), tie(1, 2), tie(3, 2)];
        let forest = Forest::new(4, &edges, 0);
        assert!(forest.indeterminate().iter().all(Option::is_none));
        let injection = [
            C64::ZERO,
            C64::from_re(1.0),
            C64::from_re(2.0),
            C64::from_re(3.0),
        ];
        let current = forest.tree_currents(&edges, &injection);
        // Into edge (0,1) at 0: everything beyond it, 6. Into (1,2) at 1: 5.
        // Edge (3,2) is entered at 3 from the far side: -3.
        assert_eq!(
            current,
            vec![C64::from_re(6.0), C64::from_re(5.0), C64::from_re(-3.0)]
        );
    }

    #[test]
    fn parallel_ties_and_a_triangle_are_loops_but_their_link_is_a_bridge() {
        // Two parallel ties 0-1, the bridge 1-2, and the triangle 2-3-4.
        let edges = [
            tie(0, 1),
            tie(1, 0),
            tie(1, 2),
            tie(2, 3),
            tie(3, 4),
            tie(4, 2),
        ];
        let loop_ = Some(IndeterminateReason::IdealLoop);
        assert_eq!(
            reasons(5, &edges),
            vec![loop_, loop_, None, loop_, loop_, loop_]
        );
    }

    #[test]
    fn a_loop_through_a_source_is_parallel_sources_and_others_stay_ties() {
        // Sources 1-0 and 2-0, the tie 1-2 closes them; the tie loop 3-4
        // twice hangs off node 2 through the bridge 2-3.
        let source = |a, b| Edge {
            a,
            b,
            kind: EdgeKind::Source,
        };
        let edges = [
            source(1, 0),
            source(2, 0),
            tie(1, 2),
            tie(2, 3),
            tie(3, 4),
            tie(4, 3),
        ];
        let parallel = Some(IndeterminateReason::ParallelIdealSources);
        let loop_ = Some(IndeterminateReason::IdealLoop);
        assert_eq!(
            reasons(5, &edges),
            vec![parallel, parallel, parallel, None, loop_, loop_]
        );
    }

    #[test]
    fn a_loop_holding_a_fault_branch_is_a_bolted_loop_even_through_a_source() {
        // Source 1-0 and the fault 1-0 make one loop; the faults 2-3 and
        // 3-4 hang off node 1 by the tie 1-2 and close on the tie 4-2.
        let edge = |a, b, kind| Edge { a, b, kind };
        let edges = [
            edge(1, 0, EdgeKind::Source),
            edge(1, 0, EdgeKind::Fault),
            tie(1, 2),
            edge(2, 3, EdgeKind::Fault),
            edge(3, 4, EdgeKind::Fault),
            tie(4, 2),
        ];
        let bolted = Some(IndeterminateReason::BoltedLoop);
        assert_eq!(
            reasons(5, &edges),
            vec![bolted, bolted, None, bolted, bolted, bolted]
        );
    }

    #[test]
    fn the_spanning_forest_keeps_every_bridge_and_drops_chords() {
        let edges = [tie(0, 1), tie(1, 0), tie(1, 2), tie(2, 3), tie(3, 1)];
        assert_eq!(independent_edges(4, &edges), vec![0, 2, 3]);
    }
}
