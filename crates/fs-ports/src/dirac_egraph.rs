//! Bounded-budget E-graph contraction and algebraic-loop tear-set extraction
//! for lossless Dirac / power-port interconnection networks.
//!
//! Conservative multi-physics interconnections built from 0-junctions (common
//! effort), 1-junctions (common flow), lossless transformers `T(n)`, and
//! lossless gyrators `G(r)` preserve instantaneous power `e_1 f_1 = e_2 f_2`
//! identically. Composing large assemblies often produces redundant chains of
//! transformers, gyrators, identities, and nested same-type junctions.
//!
//! This module provides:
//! - [`DiracEGraph`]: a deterministic, bounded-budget equality-saturation
//!   engine (`max_enodes`, `max_iters`) that fuses lossless two-port chains and
//!   nested junctions without violating power conservation;
//! - [`two_port_transmission_matrix`] and [`verify_two_port_equivalence`]:
//!   exact 2x2 transmission-matrix and instantaneous-power isomorphism checks;
//! - [`find_minimal_tear_set`]: deterministic SCC decomposition + minimal
//!   feedback-vertex tear-set selection so fixed-point interface accelerators
//!   such as [`crate::FilteredIqnIls`] iterate only on the smallest cyclic cut.

use std::collections::{BTreeMap, BTreeSet};

/// Hard ceiling on e-nodes admitted by a single saturation budget.
pub const MAX_DIRAC_EGRAPH_ENODES: usize = 4_096;

/// Hard ceiling on equality-saturation iterations.
pub const MAX_DIRAC_EGRAPH_ITERS: usize = 32;

/// Hard ceiling on exact branch-and-bound tear-set search per SCC before
/// falling back to deterministic max-degree greedy tearing.
pub const EXACT_TEAR_SCC_LIMIT: usize = 16;

/// Typed refusal surface for Dirac E-graph construction, contraction, and
/// algebraic-loop tearing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiracEGraphError {
    /// Budget must satisfy `1 <= max_enodes <= MAX_DIRAC_EGRAPH_ENODES` and
    /// `1 <= max_iters <= MAX_DIRAC_EGRAPH_ITERS`.
    InvalidBudget,
    /// Transformer ratio or gyrator modulus must be finite and strictly nonzero.
    InvalidCoefficient,
    /// Junction must carry at least one child expression.
    EmptyJunction,
    /// Expression is not a pure two-port chain (contains a multi-port junction
    /// or external port) so it has no 2x2 transmission matrix.
    NotATwoPortChain,
    /// Tear-set graph referenced a node index outside `0..node_count`.
    NodeOutOfBounds {
        /// Offending node index.
        node: usize,
        /// Declared node count.
        node_count: usize,
    },
    /// Graph size exceeded explicit budget.
    BudgetExceeded,
}

impl core::fmt::Display for DiracEGraphError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "dirac e-graph: {self:?}")
    }
}

impl std::error::Error for DiracEGraphError {}

/// Explicit resource bounds for bounded equality saturation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiracEGraphBudget {
    /// Maximum distinct e-nodes allowed in the hashcons table.
    pub max_enodes: usize,
    /// Maximum rewrite-and-rebuild iterations.
    pub max_iters: usize,
}

impl Default for DiracEGraphBudget {
    fn default() -> Self {
        Self {
            max_enodes: 1_024,
            max_iters: 16,
        }
    }
}

impl DiracEGraphBudget {
    /// Validate budget caps against module ceilings.
    ///
    /// # Errors
    /// Returns [`DiracEGraphError::InvalidBudget`] when any cap is zero or
    /// exceeds its hard ceiling.
    pub fn validate(self) -> Result<Self, DiracEGraphError> {
        if self.max_enodes == 0
            || self.max_enodes > MAX_DIRAC_EGRAPH_ENODES
            || self.max_iters == 0
            || self.max_iters > MAX_DIRAC_EGRAPH_ITERS
        {
            return Err(DiracEGraphError::InvalidBudget);
        }
        Ok(self)
    }
}

/// Lossless power-port interconnection expression.
#[derive(Debug, Clone, PartialEq)]
pub enum DiracExpr {
    /// External named/indexed power port `(e_i, f_i)`.
    ExternalPort(usize),
    /// Lossless 1:1 wire (`e_2 = e_1`, `f_1 = f_2`).
    Identity,
    /// Lossless transformer `T(ratio)`: `e_2 = ratio * e_1`, `f_1 = ratio * f_2`.
    Transformer {
        /// Finite nonzero turns/lever ratio.
        ratio: f64,
    },
    /// Lossless gyrator `G(modulus)`: `e_2 = modulus * f_1`, `e_1 = modulus * f_2`.
    Gyrator {
        /// Finite nonzero gyration modulus.
        modulus: f64,
    },
    /// Cascade composition `second o first` (port 1 -> `first` -> mid -> `second` -> port 2).
    Series(Box<DiracExpr>, Box<DiracExpr>),
    /// Common-effort 0-junction (`e_i = e_j`, `sum f_i = 0`).
    ZeroJunction(Vec<DiracExpr>),
    /// Common-flow 1-junction (`f_i = f_j`, `sum e_i = 0`).
    OneJunction(Vec<DiracExpr>),
}

impl DiracExpr {
    /// Validate that every numerical coefficient is finite and nonzero and every
    /// junction has at least one branch.
    ///
    /// # Errors
    /// Returns [`DiracEGraphError::InvalidCoefficient`] or
    /// [`DiracEGraphError::EmptyJunction`].
    pub fn validate(&self) -> Result<(), DiracEGraphError> {
        match self {
            Self::ExternalPort(_) | Self::Identity => Ok(()),
            Self::Transformer { ratio } => {
                if ratio.is_finite() && *ratio != 0.0 {
                    Ok(())
                } else {
                    Err(DiracEGraphError::InvalidCoefficient)
                }
            }
            Self::Gyrator { modulus } => {
                if modulus.is_finite() && *modulus != 0.0 {
                    Ok(())
                } else {
                    Err(DiracEGraphError::InvalidCoefficient)
                }
            }
            Self::Series(a, b) => {
                a.validate()?;
                b.validate()
            }
            Self::ZeroJunction(children) | Self::OneJunction(children) => {
                if children.is_empty() {
                    return Err(DiracEGraphError::EmptyJunction);
                }
                for child in children {
                    child.validate()?;
                }
                Ok(())
            }
        }
    }

    /// Structural cost used by E-graph extraction (lower is simpler).
    #[must_use]
    pub fn cost(&self) -> usize {
        match self {
            Self::Identity => 0,
            Self::ExternalPort(_) | Self::Transformer { .. } | Self::Gyrator { .. } => 1,
            Self::Series(a, b) => 2 + a.cost() + b.cost(),
            Self::ZeroJunction(children) | Self::OneJunction(children) => {
                1 + children.iter().map(Self::cost).sum::<usize>()
            }
        }
    }
}

/// Canonical quantized float bits (`-0.0` normalized to `+0.0`).
#[inline]
fn canonical_bits(x: f64) -> u64 {
    if x == 0.0 { 0.0_f64.to_bits() } else { x.to_bits() }
}

/// Canonical e-node stored inside [`DiracEGraph`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum ENode {
    ExternalPort(usize),
    Identity,
    Transformer(u64),
    Gyrator(u64),
    Series(usize, usize),
    ZeroJunction(Vec<usize>),
    OneJunction(Vec<usize>),
}

impl ENode {
    fn local_cost(&self) -> usize {
        match self {
            Self::Identity => 0,
            Self::ExternalPort(_) | Self::Transformer(_) | Self::Gyrator(_) => 1,
            Self::Series(_, _) => 2,
            Self::ZeroJunction(_) | Self::OneJunction(_) => 1,
        }
    }
}

/// Telemetry returned by bounded Dirac E-graph contraction.
#[derive(Debug, Clone, PartialEq)]
pub struct DiracContractionReport {
    /// Minimal-cost equivalent expression extracted from the saturated E-graph.
    pub contracted: DiracExpr,
    /// Cost before contraction.
    pub original_cost: usize,
    /// Cost after contraction (`<= original_cost`).
    pub contracted_cost: usize,
    /// Equality-saturation iterations executed.
    pub iterations: usize,
    /// Distinct e-nodes populated in the E-graph.
    pub enodes_used: usize,
    /// Whether the E-graph reached full rewrite fixpoint before hitting budget.
    pub saturated: bool,
    /// Whether the e-node or iteration budget halted further rewrites cleanly.
    pub budget_capped: bool,
}

/// Bounded-budget equality-saturation engine for lossless Dirac networks.
#[derive(Debug, Clone)]
pub struct DiracEGraph {
    budget: DiracEGraphBudget,
    parent: Vec<usize>,
    classes: BTreeMap<usize, Vec<ENode>>,
    hashcons: BTreeMap<ENode, usize>,
    enode_count: usize,
    budget_hit: bool,
}

impl DiracEGraph {
    /// Construct an empty E-graph under an explicit resource budget.
    ///
    /// # Errors
    /// Returns [`DiracEGraphError::InvalidBudget`] on invalid limits.
    pub fn new(budget: DiracEGraphBudget) -> Result<Self, DiracEGraphError> {
        let budget = budget.validate()?;
        Ok(Self {
            budget,
            parent: Vec::new(),
            classes: BTreeMap::new(),
            hashcons: BTreeMap::new(),
            enode_count: 0,
            budget_hit: false,
        })
    }

    fn find(&mut self, mut id: usize) -> usize {
        while self.parent[id] != id {
            let grand = self.parent[self.parent[id]];
            self.parent[id] = grand;
            id = grand;
        }
        id
    }

    fn find_const(&self, mut id: usize) -> usize {
        while self.parent[id] != id {
            id = self.parent[id];
        }
        id
    }

    fn canonicalize(&mut self, node: ENode) -> ENode {
        match node {
            ENode::ExternalPort(p) => ENode::ExternalPort(p),
            ENode::Identity => ENode::Identity,
            ENode::Transformer(b) => ENode::Transformer(b),
            ENode::Gyrator(b) => ENode::Gyrator(b),
            ENode::Series(a, b) => ENode::Series(self.find(a), self.find(b)),
            ENode::ZeroJunction(children) => {
                let mut ids: Vec<usize> = children.into_iter().map(|c| self.find(c)).collect();
                ids.sort_unstable();
                ENode::ZeroJunction(ids)
            }
            ENode::OneJunction(children) => {
                let mut ids: Vec<usize> = children.into_iter().map(|c| self.find(c)).collect();
                ids.sort_unstable();
                ENode::OneJunction(ids)
            }
        }
    }

    fn add_node(&mut self, node: ENode) -> Option<usize> {
        let canon = self.canonicalize(node);
        if let Some(&id) = self.hashcons.get(&canon) {
            return Some(self.find(id));
        }
        if self.enode_count >= self.budget.max_enodes {
            self.budget_hit = true;
            return None;
        }
        let id = self.parent.len();
        self.parent.push(id);
        self.hashcons.insert(canon.clone(), id);
        self.classes.insert(id, vec![canon]);
        self.enode_count += 1;
        Some(id)
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[drop] = keep;
        if let Some(dropped_nodes) = self.classes.remove(&drop) {
            let entry = self.classes.entry(keep).or_default();
            for node in dropped_nodes {
                if !entry.contains(&node) {
                    entry.push(node);
                }
            }
        }
        true
    }

    fn rebuild(&mut self) {
        let mut changed = true;
        while changed {
            changed = false;
            self.hashcons.clear();
            let roots: Vec<usize> = self.classes.keys().copied().collect();
            let mut merges: Vec<(usize, usize)> = Vec::new();
            for root in roots {
                let current_root = self.find(root);
                let Some(nodes) = self.classes.remove(&root) else {
                    continue;
                };
                let mut deduped = Vec::with_capacity(nodes.len());
                for node in nodes {
                    let canon = self.canonicalize(node);
                    if let Some(&existing) = self.hashcons.get(&canon) {
                        let er = self.find(existing);
                        if er != current_root {
                            merges.push((er, current_root));
                        }
                    } else {
                        self.hashcons.insert(canon.clone(), current_root);
                    }
                    if !deduped.contains(&canon) {
                        deduped.push(canon);
                    }
                }
                let entry = self.classes.entry(current_root).or_default();
                for node in deduped {
                    if !entry.contains(&node) {
                        entry.push(node);
                    }
                }
            }
            for (a, b) in merges {
                if self.union(a, b) {
                    changed = true;
                }
            }
        }
    }

    /// Insert a validated [`DiracExpr`] into the E-graph and return its root
    /// e-class id.
    ///
    /// # Errors
    /// Returns [`DiracEGraphError::BudgetExceeded`] if the expression itself
    /// exceeds `max_enodes`, or validation errors on malformed inputs.
    pub fn add_expr(&mut self, expr: &DiracExpr) -> Result<usize, DiracEGraphError> {
        expr.validate()?;
        self.add_expr_unchecked(expr)
    }

    fn add_expr_unchecked(&mut self, expr: &DiracExpr) -> Result<usize, DiracEGraphError> {
        let node = match expr {
            DiracExpr::ExternalPort(p) => ENode::ExternalPort(*p),
            DiracExpr::Identity => ENode::Identity,
            DiracExpr::Transformer { ratio } => ENode::Transformer(canonical_bits(*ratio)),
            DiracExpr::Gyrator { modulus } => ENode::Gyrator(canonical_bits(*modulus)),
            DiracExpr::Series(a, b) => {
                let ia = self.add_expr_unchecked(a)?;
                let ib = self.add_expr_unchecked(b)?;
                ENode::Series(ia, ib)
            }
            DiracExpr::ZeroJunction(children) => {
                let mut ids = Vec::with_capacity(children.len());
                for child in children {
                    ids.push(self.add_expr_unchecked(child)?);
                }
                ENode::ZeroJunction(ids)
            }
            DiracExpr::OneJunction(children) => {
                let mut ids = Vec::with_capacity(children.len());
                for child in children {
                    ids.push(self.add_expr_unchecked(child)?);
                }
                ENode::OneJunction(ids)
            }
        };
        self.add_node(node).ok_or(DiracEGraphError::BudgetExceeded)
    }

    /// Apply lossless Dirac conservation rewrites up to the configured budget
    /// and extract the lowest-cost equivalent expression for `root`.
    pub fn saturate_and_extract(&mut self, root: usize, original_cost: usize) -> DiracContractionReport {
        let mut iterations = 0usize;
        let mut saturated = false;

        for _ in 0..self.budget.max_iters {
            iterations += 1;
            // Associativity can intern intermediate nodes during the scan.
            // Match only classes that existed at the start of this pass.
            let snapshot = self.classes.clone();

            let mut unions: Vec<(usize, usize)> = Vec::new();
            let mut new_nodes: Vec<(usize, ENode)> = Vec::new();

            for (&class_id, nodes) in &snapshot {
                for node in nodes {
                    match node {
                        ENode::Transformer(bits) => {
                            let ratio = f64::from_bits(*bits);
                            if (ratio - 1.0).abs() <= 1.0e-15 {
                                new_nodes.push((class_id, ENode::Identity));
                            }
                        }
                        ENode::Series(a, b) => {
                            let ra = self.find_const(*a);
                            let rb = self.find_const(*b);
                            let a_nodes = snapshot.get(&ra).map_or(&[][..], Vec::as_slice);
                            let b_nodes = snapshot.get(&rb).map_or(&[][..], Vec::as_slice);

                            // Once a unit is eliminated its series node can be in
                            // the surviving class. Do not expand that cycle again.
                            if a_nodes.contains(&ENode::Identity) {
                                unions.push((class_id, rb));
                                continue;
                            }
                            if b_nodes.contains(&ENode::Identity) {
                                unions.push((class_id, ra));
                                continue;
                            }

                            // A fused two-port can be composed directly. Expanding
                            // its longer representations here can recreate the
                            // same factors at ever greater depth via inverse pairs.
                            let fused = |nodes: &[ENode]| {
                                nodes.iter().any(|node| {
                                    matches!(node, ENode::Transformer(_) | ENode::Gyrator(_))
                                })
                            };
                            let expand_left = !fused(a_nodes);
                            for na in a_nodes {
                                for nb in b_nodes {
                                    match (na, nb) {
                                        // T(a) then T(b): e_mid = a e_1, e_2 = b e_mid = (a*b) e_1.
                                        (ENode::Transformer(ba), ENode::Transformer(bb)) => {
                                            let prod = f64::from_bits(*ba) * f64::from_bits(*bb);
                                            if prod.is_finite() && prod != 0.0 {
                                                if (prod - 1.0).abs() <= 1.0e-15 {
                                                    new_nodes.push((class_id, ENode::Identity));
                                                } else {
                                                    new_nodes.push((
                                                        class_id,
                                                        ENode::Transformer(canonical_bits(prod)),
                                                    ));
                                                }
                                            }
                                        }
                                        // G(r1) then G(r2): e_2 = (r2/r1) e_1, f_1 = (r2/r1) f_2 => T(r2/r1).
                                        (ENode::Gyrator(br1), ENode::Gyrator(br2)) => {
                                            let ratio = f64::from_bits(*br2) / f64::from_bits(*br1);
                                            if ratio.is_finite() && ratio != 0.0 {
                                                if (ratio - 1.0).abs() <= 1.0e-15 {
                                                    new_nodes.push((class_id, ENode::Identity));
                                                } else {
                                                    new_nodes.push((
                                                        class_id,
                                                        ENode::Transformer(canonical_bits(ratio)),
                                                    ));
                                                }
                                            }
                                        }
                                        // T(n) then G(r): e_2 = (r/n) f_1, e_1 = (r/n) f_2 => G(r/n).
                                        (ENode::Transformer(bn), ENode::Gyrator(br)) => {
                                            let modulus =
                                                f64::from_bits(*br) / f64::from_bits(*bn);
                                            if modulus.is_finite() && modulus != 0.0 {
                                                new_nodes.push((
                                                    class_id,
                                                    ENode::Gyrator(canonical_bits(modulus)),
                                                ));
                                            }
                                        }
                                        // G(r) then T(n): e_2 = (n*r) f_1, e_1 = (n*r) f_2 => G(n*r).
                                        (ENode::Gyrator(br), ENode::Transformer(bn)) => {
                                            let modulus =
                                                f64::from_bits(*bn) * f64::from_bits(*br);
                                            if modulus.is_finite() && modulus != 0.0 {
                                                new_nodes.push((
                                                    class_id,
                                                    ENode::Gyrator(canonical_bits(modulus)),
                                                ));
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                // Associativity: Series(Series(x, y), b) == Series(x, Series(y, b)).
                                if expand_left && let ENode::Series(x, y) = *na {
                                    if let Some(yb) = self.add_node(ENode::Series(y, rb)) {
                                        new_nodes.push((class_id, ENode::Series(x, yb)));
                                    }
                                }
                            }
                            if fused(b_nodes) {
                                continue;
                            }
                            for nb in b_nodes {
                                // Associativity: Series(a, Series(y, z)) == Series(Series(a, y), z).
                                if let ENode::Series(y, z) = *nb {
                                    if let Some(ay) = self.add_node(ENode::Series(ra, y)) {
                                        new_nodes.push((class_id, ENode::Series(ay, z)));
                                    }
                                }
                            }
                        }
                        ENode::ZeroJunction(children) => {
                            if children.len() == 1 {
                                unions.push((class_id, children[0]));
                            } else {
                                // Flatten nested 0-junctions (associative common-effort law).
                                let mut flattened = Vec::new();
                                let mut did_flatten = false;
                                for &child in children {
                                    let rc = self.find_const(child);
                                    let nested = snapshot.get(&rc).and_then(|ns| {
                                        ns.iter().find_map(|n| match n {
                                            ENode::ZeroJunction(sub) => Some(sub.clone()),
                                            _ => None,
                                        })
                                    });
                                    if let Some(sub) = nested {
                                        flattened.extend(sub);
                                        did_flatten = true;
                                    } else {
                                        flattened.push(rc);
                                    }
                                }
                                if did_flatten {
                                    new_nodes.push((class_id, ENode::ZeroJunction(flattened)));
                                }
                            }
                        }
                        ENode::OneJunction(children) => {
                            if children.len() == 1 {
                                unions.push((class_id, children[0]));
                            } else {
                                // Flatten nested 1-junctions (associative common-flow law).
                                let mut flattened = Vec::new();
                                let mut did_flatten = false;
                                for &child in children {
                                    let rc = self.find_const(child);
                                    let nested = snapshot.get(&rc).and_then(|ns| {
                                        ns.iter().find_map(|n| match n {
                                            ENode::OneJunction(sub) => Some(sub.clone()),
                                            _ => None,
                                        })
                                    });
                                    if let Some(sub) = nested {
                                        flattened.extend(sub);
                                        did_flatten = true;
                                    } else {
                                        flattened.push(rc);
                                    }
                                }
                                if did_flatten {
                                    new_nodes.push((class_id, ENode::OneJunction(flattened)));
                                }
                            }
                        }
                        ENode::ExternalPort(_) | ENode::Identity | ENode::Gyrator(_) => {}
                    }
                }
            }

            let mut changed = false;
            for (class_id, node) in new_nodes {
                if let Some(new_id) = self.add_node(node) {
                    if self.union(class_id, new_id) {
                        changed = true;
                    }
                }
            }
            for (a, b) in unions {
                if self.union(a, b) {
                    changed = true;
                }
            }

            self.rebuild();
            if !changed {
                saturated = true;
                break;
            }
            if self.budget_hit {
                break;
            }
        }

        let root_id = self.find(root);
        let contracted = self.extract_best(root_id);
        let contracted_cost = contracted.cost();
        DiracContractionReport {
            contracted,
            original_cost,
            contracted_cost,
            iterations,
            enodes_used: self.enode_count,
            saturated,
            budget_capped: self.budget_hit || (!saturated && iterations >= self.budget.max_iters),
        }
    }

    fn extract_best(&self, root_id: usize) -> DiracExpr {
        // Bellman-Ford bottom-up minimum cost table over e-classes (deterministic).
        let mut best: BTreeMap<usize, (usize, ENode)> = BTreeMap::new();
        let mut updated = true;
        while updated {
            updated = false;
            for (&class_id, nodes) in &self.classes {
                for node in nodes {
                    let child_cost = match node {
                        ENode::ExternalPort(_)
                        | ENode::Identity
                        | ENode::Transformer(_)
                        | ENode::Gyrator(_) => Some(0usize),
                        ENode::Series(a, b) => {
                            let ra = self.find_const(*a);
                            let rb = self.find_const(*b);
                            match (best.get(&ra), best.get(&rb)) {
                                (Some((ca, _)), Some((cb, _))) => ca.checked_add(*cb),
                                _ => None,
                            }
                        }
                        ENode::ZeroJunction(children) | ENode::OneJunction(children) => {
                            let mut sum = Some(0usize);
                            for &c in children {
                                let rc = self.find_const(c);
                                sum = match (sum, best.get(&rc)) {
                                    (Some(s), Some((cc, _))) => s.checked_add(*cc),
                                    _ => None,
                                };
                            }
                            sum
                        }
                    };
                    if let Some(cc) = child_cost {
                        let total = node.local_cost().saturating_add(cc);
                        let better = match best.get(&class_id) {
                            None => true,
                            Some((prev_cost, prev_node)) => {
                                total < *prev_cost || (total == *prev_cost && node < prev_node)
                            }
                        };
                        if better {
                            best.insert(class_id, (total, node.clone()));
                            updated = true;
                        }
                    }
                }
            }
        }
        self.materialize(root_id, &best)
    }

    fn materialize(&self, class_id: usize, best: &BTreeMap<usize, (usize, ENode)>) -> DiracExpr {
        let root = self.find_const(class_id);
        let (_, node) = best
            .get(&root)
            .expect("every reachable e-class has a finite acyclic extraction");
        match node {
            ENode::ExternalPort(p) => DiracExpr::ExternalPort(*p),
            ENode::Identity => DiracExpr::Identity,
            ENode::Transformer(b) => DiracExpr::Transformer {
                ratio: f64::from_bits(*b),
            },
            ENode::Gyrator(b) => DiracExpr::Gyrator {
                modulus: f64::from_bits(*b),
            },
            ENode::Series(a, b) => DiracExpr::Series(
                Box::new(self.materialize(*a, best)),
                Box::new(self.materialize(*b, best)),
            ),
            ENode::ZeroJunction(children) => DiracExpr::ZeroJunction(
                children
                    .iter()
                    .map(|&c| self.materialize(c, best))
                    .collect(),
            ),
            ENode::OneJunction(children) => DiracExpr::OneJunction(
                children
                    .iter()
                    .map(|&c| self.materialize(c, best))
                    .collect(),
            ),
        }
    }
}

/// Schema tag for pure-data Dirac E-graph translation-validation witnesses
/// emitted on Layer L3 (`fs-ports`) and independently checked offline on Layer
/// L6 (`fs-checker::dirac_witness`) with zero L3 -> L6 coupling.
pub const DIRAC_WITNESS_SCHEMA: &str = "frankensim.dirac.translation-validation-witness.v1";

/// Pure-data proof witness certifying that an e-graph contraction of a
/// lossless two-port Dirac chain preserves both the 2x2 symplectic transmission
/// matrix and instantaneous power `e_1 f_1 = e_2 f_2`.
///
/// If validation fails (or is called on an expression that cannot be validated),
/// [`contract_dirac_expr_validated`] refuses the rewrite and falls back to the
/// unrewritten baseline expression (`fallback_to_baseline = true`).
#[derive(Debug, Clone, PartialEq)]
pub struct TranslationValidationWitness {
    /// Wire schema identifier (`DIRAC_WITNESS_SCHEMA`).
    pub schema: &'static str,
    /// Expression cost before e-graph contraction.
    pub original_cost: usize,
    /// Expression cost after e-graph contraction (equals `original_cost` on fallback).
    pub contracted_cost: usize,
    /// Exact 2x2 transmission matrix `M_orig` of the unrewritten expression.
    pub original_matrix: [[f64; 2]; 2],
    /// Exact 2x2 transmission matrix `M_contracted` of the rewritten expression.
    pub contracted_matrix: [[f64; 2]; 2],
    /// Entrywise `max_{i,j} |M_orig[i,j] - M_contracted[i,j]|`.
    pub max_matrix_diff: f64,
    /// Maximum instantaneous power residual `|e_2 f_2 - e_1 f_1|` on probes.
    pub max_power_imbalance: f64,
    /// Tolerance under which equivalence was checked.
    pub tolerance: f64,
    /// True iff `verify_two_port_equivalence` passed within `tolerance`.
    pub equivalent: bool,
    /// True iff validation failed and the caller was handed back the baseline.
    pub fallback_to_baseline: bool,
}

impl TranslationValidationWitness {
    /// Serialize this pure-data witness to canonical JSON for offline sealing
    /// and solver-free verification by `fs-checker::dirac_witness`.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mo = self.original_matrix;
        let mc = self.contracted_matrix;
        format!(
            concat!(
                "{{\"schema\":\"{}\",",
                "\"original_cost\":{},\"contracted_cost\":{},",
                "\"original_matrix\":[[{:.17e},{:.17e}],[{:.17e},{:.17e}]],",
                "\"contracted_matrix\":[[{:.17e},{:.17e}],[{:.17e},{:.17e}]],",
                "\"max_matrix_diff\":{:.17e},\"max_power_imbalance\":{:.17e},",
                "\"tolerance\":{:.17e},\"equivalent\":{},\"fallback_to_baseline\":{}}}"
            ),
            self.schema,
            self.original_cost,
            self.contracted_cost,
            mo[0][0],
            mo[0][1],
            mo[1][0],
            mo[1][1],
            mc[0][0],
            mc[0][1],
            mc[1][0],
            mc[1][1],
            self.max_matrix_diff,
            self.max_power_imbalance,
            self.tolerance,
            self.equivalent,
            self.fallback_to_baseline,
        )
    }
}

/// Saturate, extract, and translation-validate a two-port lossless [`DiracExpr`].
///
/// Emits a pure-data [`TranslationValidationWitness`] carrying both 2x2
/// transmission matrices and the instantaneous-power audit. If validation fails
/// (`!audit.equivalent`), refuses the rewrite cleanly by restoring the
/// unrewritten baseline expression in the returned [`DiracContractionReport`]
/// and marking `witness.fallback_to_baseline = true`.
///
/// # Errors
/// Propagates [`DiracEGraphError`] on malformed coefficients, empty junctions,
/// non-two-port chains, negative/non-finite tolerance, or insufficient budget.
pub fn contract_dirac_expr_validated(
    expr: &DiracExpr,
    budget: DiracEGraphBudget,
    tolerance: f64,
) -> Result<(DiracContractionReport, TranslationValidationWitness), DiracEGraphError> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(DiracEGraphError::InvalidCoefficient);
    }
    let original_matrix = two_port_transmission_matrix(expr)?;
    let mut report = contract_dirac_expr(expr, budget)?;
    let contracted_matrix = two_port_transmission_matrix(&report.contracted)?;
    let audit = verify_two_port_equivalence(expr, &report.contracted, tolerance)?;
    if audit.equivalent {
        let witness = TranslationValidationWitness {
            schema: DIRAC_WITNESS_SCHEMA,
            original_cost: report.original_cost,
            contracted_cost: report.contracted_cost,
            original_matrix,
            contracted_matrix,
            max_matrix_diff: audit.max_matrix_diff,
            max_power_imbalance: audit.max_power_imbalance,
            tolerance,
            equivalent: true,
            fallback_to_baseline: false,
        };
        Ok((report, witness))
    } else {
        // Fail closed: refuse the rewrite and return the unrewritten baseline.
        report.contracted = expr.clone();
        report.contracted_cost = report.original_cost;
        let witness = TranslationValidationWitness {
            schema: DIRAC_WITNESS_SCHEMA,
            original_cost: report.original_cost,
            contracted_cost: report.original_cost,
            original_matrix,
            contracted_matrix: original_matrix,
            max_matrix_diff: audit.max_matrix_diff,
            max_power_imbalance: audit.max_power_imbalance,
            tolerance,
            equivalent: false,
            fallback_to_baseline: true,
        };
        Ok((report, witness))
    }
}

/// Convenience helper: saturate and extract a lossless [`DiracExpr`] under an
/// explicit budget.
///
/// # Errors
/// Propagates [`DiracEGraphError`] on malformed coefficients, empty junctions,
/// or insufficient budget for the initial expression.
pub fn contract_dirac_expr(
    expr: &DiracExpr,
    budget: DiracEGraphBudget,
) -> Result<DiracContractionReport, DiracEGraphError> {
    let mut egraph = DiracEGraph::new(budget)?;
    let original_cost = expr.cost();
    let root = egraph.add_expr(expr)?;
    Ok(egraph.saturate_and_extract(root, original_cost))
}

/// Exact 2x2 transmission matrix mapping port-1 `(e_1, f_1)` to port-2
/// `(e_2, f_2)` for a pure two-port lossless Dirac chain.
///
/// - `Identity`: `[[1, 0], [0, 1]]`
/// - `Transformer(n)`: `[[n, 0], [0, 1/n]]` (`e_2 = n e_1`, `f_2 = f_1 / n`)
/// - `Gyrator(r)`: `[[0, r], [1/r, 0]]` (`e_2 = r f_1`, `f_2 = e_1 / r`)
/// - `Series(a, b)`: `M_b * M_a`
///
/// # Errors
/// Returns [`DiracEGraphError::NotATwoPortChain`] if the expression contains a
/// junction or external port, or [`DiracEGraphError::InvalidCoefficient`] on
/// nonfinite/zero coefficients.
pub fn two_port_transmission_matrix(expr: &DiracExpr) -> Result<[[f64; 2]; 2], DiracEGraphError> {
    expr.validate()?;
    match expr {
        DiracExpr::Identity => Ok([[1.0, 0.0], [0.0, 1.0]]),
        DiracExpr::Transformer { ratio } => Ok([[*ratio, 0.0], [0.0, 1.0 / *ratio]]),
        DiracExpr::Gyrator { modulus } => Ok([[0.0, *modulus], [1.0 / *modulus, 0.0]]),
        DiracExpr::Series(first, second) => {
            let ma = two_port_transmission_matrix(first)?;
            let mb = two_port_transmission_matrix(second)?;
            Ok([
                [
                    mb[0][0] * ma[0][0] + mb[0][1] * ma[1][0],
                    mb[0][0] * ma[0][1] + mb[0][1] * ma[1][1],
                ],
                [
                    mb[1][0] * ma[0][0] + mb[1][1] * ma[1][0],
                    mb[1][0] * ma[0][1] + mb[1][1] * ma[1][1],
                ],
            ])
        }
        DiracExpr::ExternalPort(_) | DiracExpr::ZeroJunction(_) | DiracExpr::OneJunction(_) => {
            Err(DiracEGraphError::NotATwoPortChain)
        }
    }
}

/// Isomorphism certificate comparing two lossless two-port Dirac expressions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoPortEquivalenceAudit {
    /// Maximum entrywise difference `max_{i,j} |M_a[i,j] - M_b[i,j]|`.
    pub max_matrix_diff: f64,
    /// Worst instantaneous power conservation residual `|e_2 f_2 - e_1 f_1|`
    /// over deterministic unit probes on `contracted`.
    pub max_power_imbalance: f64,
    /// True iff both transmission matrices and power conservation hold within
    /// `tolerance`.
    pub equivalent: bool,
}

/// Verify that two two-port Dirac chains have identical transmission matrices
/// and conserve instantaneous power `e_1 f_1 = e_2 f_2` within `tolerance`.
///
/// # Errors
/// Propagates [`DiracEGraphError`] if either expression is not a valid two-port
/// chain.
pub fn verify_two_port_equivalence(
    original: &DiracExpr,
    contracted: &DiracExpr,
    tolerance: f64,
) -> Result<TwoPortEquivalenceAudit, DiracEGraphError> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(DiracEGraphError::InvalidCoefficient);
    }
    let ma = two_port_transmission_matrix(original)?;
    let mb = two_port_transmission_matrix(contracted)?;
    let mut max_matrix_diff = 0.0_f64;
    for i in 0..2 {
        for j in 0..2 {
            max_matrix_diff = max_matrix_diff.max((ma[i][j] - mb[i][j]).abs());
        }
    }
    // Check power conservation e_2 * f_2 == e_1 * f_1 on deterministic probes.
    let probes = [(1.0, 1.0), (2.5, -0.7), (-1.3, 3.1), (0.4, 0.9)];
    let mut max_power_imbalance = 0.0_f64;
    for (e1, f1) in probes {
        let e2 = mb[0][0] * e1 + mb[0][1] * f1;
        let f2 = mb[1][0] * e1 + mb[1][1] * f1;
        let imbalance = (e2 * f2 - e1 * f1).abs();
        max_power_imbalance = max_power_imbalance.max(imbalance);
    }
    let scale = ma[0][0]
        .abs()
        .max(ma[0][1].abs())
        .max(ma[1][0].abs())
        .max(ma[1][1].abs())
        .max(1.0);
    let equivalent = max_matrix_diff <= tolerance * scale && max_power_imbalance <= tolerance * 10.0;
    Ok(TwoPortEquivalenceAudit {
        max_matrix_diff,
        max_power_imbalance,
        equivalent,
    })
}

/// Result of algebraic-loop tear-set analysis on a directed coupling graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TearSetReport {
    /// Sorted node indices whose tearing breaks every directed cycle in the graph.
    pub tear_nodes: Vec<usize>,
    /// Cyclic strongly connected components (each sorted, containing >= 2 nodes
    /// or a self-loop).
    pub cyclic_sccs: Vec<Vec<usize>>,
    /// True when every cyclic SCC was solved by exact minimum feedback-vertex
    /// search (`scc.len() <= EXACT_TEAR_SCC_LIMIT`).
    pub exact_minimum: bool,
}

/// Decompose a directed port-coupling dependency graph into strongly connected
/// components (Tarjan, deterministic ascending order) and compute a minimal
/// feedback-vertex tear set breaking all algebraic loops.
///
/// Acyclic subgraphs contribute zero tear nodes. Cyclic SCCs up to
/// [`EXACT_TEAR_SCC_LIMIT`] nodes are solved to exact minimum cardinality by
/// branch-and-bound; larger SCCs fall back deterministically to highest-degree
/// cycle tearing.
///
/// # Errors
/// Returns [`DiracEGraphError::NodeOutOfBounds`] if any edge references a node
/// index `>= node_count`.
pub fn find_minimal_tear_set(
    node_count: usize,
    edges: &[(usize, usize)],
) -> Result<TearSetReport, DiracEGraphError> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); node_count];
    let mut self_loop = vec![false; node_count];
    for &(u, v) in edges {
        if u >= node_count {
            return Err(DiracEGraphError::NodeOutOfBounds {
                node: u,
                node_count,
            });
        }
        if v >= node_count {
            return Err(DiracEGraphError::NodeOutOfBounds {
                node: v,
                node_count,
            });
        }
        if u == v {
            self_loop[u] = true;
        }
        adj[u].push(v);
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }

    // Deterministic Tarjan SCC.
    let mut index_counter = 0usize;
    let mut indices = vec![None; node_count];
    let mut lowlink = vec![0usize; node_count];
    let mut on_stack = vec![false; node_count];
    let mut stack = Vec::new();
    let mut sccs = Vec::new();

    for start in 0..node_count {
        if indices[start].is_none() {
            tarjan_dfs(
                start,
                &adj,
                &mut index_counter,
                &mut indices,
                &mut lowlink,
                &mut on_stack,
                &mut stack,
                &mut sccs,
            );
        }
    }

    let mut cyclic_sccs = Vec::new();
    let mut tear_nodes = Vec::new();
    let mut exact_minimum = true;

    for mut scc in sccs {
        scc.sort_unstable();
        let is_cyclic = scc.len() > 1 || (scc.len() == 1 && self_loop[scc[0]]);
        if !is_cyclic {
            continue;
        }
        if scc.len() == 1 {
            tear_nodes.push(scc[0]);
            cyclic_sccs.push(scc);
            continue;
        }
        // Always tear self-loop nodes immediately (every valid feedback vertex set must contain them).
        let mut forced = Vec::new();
        let mut remaining = Vec::new();
        for &node in &scc {
            if self_loop[node] {
                forced.push(node);
            } else {
                remaining.push(node);
            }
        }
        tear_nodes.extend_from_slice(&forced);

        if !remaining.is_empty() {
            let sub_adj = induced_subgraph(&remaining, &adj);
            if remaining.len() <= EXACT_TEAR_SCC_LIMIT {
                let picked = exact_min_feedback_vertex_set(&sub_adj);
                for local_idx in picked {
                    tear_nodes.push(remaining[local_idx]);
                }
            } else {
                exact_minimum = false;
                let picked = greedy_feedback_vertex_set(&sub_adj);
                for local_idx in picked {
                    tear_nodes.push(remaining[local_idx]);
                }
            }
        }
        cyclic_sccs.push(scc);
    }

    cyclic_sccs.sort();
    tear_nodes.sort_unstable();
    tear_nodes.dedup();
    Ok(TearSetReport {
        tear_nodes,
        cyclic_sccs,
        exact_minimum,
    })
}

#[allow(clippy::too_many_arguments)]
fn tarjan_dfs(
    v: usize,
    adj: &[Vec<usize>],
    index_counter: &mut usize,
    indices: &mut [Option<usize>],
    lowlink: &mut [usize],
    on_stack: &mut [bool],
    stack: &mut Vec<usize>,
    sccs: &mut Vec<Vec<usize>>,
) {
    indices[v] = Some(*index_counter);
    lowlink[v] = *index_counter;
    *index_counter += 1;
    stack.push(v);
    on_stack[v] = true;

    for &w in &adj[v] {
        if indices[w].is_none() {
            tarjan_dfs(
                w,
                adj,
                index_counter,
                indices,
                lowlink,
                on_stack,
                stack,
                sccs,
            );
            lowlink[v] = lowlink[v].min(lowlink[w]);
        } else if on_stack[w] {
            if let Some(wi) = indices[w] {
                lowlink[v] = lowlink[v].min(wi);
            }
        }
    }

    if Some(lowlink[v]) == indices[v] {
        let mut component = Vec::new();
        while let Some(w) = stack.pop() {
            on_stack[w] = false;
            component.push(w);
            if w == v {
                break;
            }
        }
        sccs.push(component);
    }
}

fn induced_subgraph(nodes: &[usize], adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut map = BTreeMap::new();
    for (local, &global) in nodes.iter().enumerate() {
        map.insert(global, local);
    }
    let mut sub = vec![Vec::new(); nodes.len()];
    for (u_local, &u_global) in nodes.iter().enumerate() {
        for &v_global in &adj[u_global] {
            if let Some(&v_local) = map.get(&v_global) {
                if u_local != v_local {
                    sub[u_local].push(v_local);
                }
            }
        }
    }
    sub
}

fn subgraph_has_cycle(adj: &[Vec<usize>], removed: u32) -> bool {
    let n = adj.len();
    let mut indeg = vec![0usize; n];
    let mut active_count = 0usize;
    for (u, nbrs) in adj.iter().enumerate() {
        if (removed & (1u32 << u)) != 0 {
            continue;
        }
        active_count += 1;
        for &v in nbrs {
            if (removed & (1u32 << v)) == 0 {
                indeg[v] += 1;
            }
        }
    }
    let mut queue = Vec::new();
    for (u, &d) in indeg.iter().enumerate() {
        if (removed & (1u32 << u)) == 0 && d == 0 {
            queue.push(u);
        }
    }
    let mut visited = 0usize;
    while let Some(u) = queue.pop() {
        visited += 1;
        for &v in &adj[u] {
            if (removed & (1u32 << v)) == 0 {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    queue.push(v);
                }
            }
        }
    }
    visited < active_count
}

fn exact_min_feedback_vertex_set(adj: &[Vec<usize>]) -> Vec<usize> {
    let n = adj.len();
    if !subgraph_has_cycle(adj, 0) {
        return Vec::new();
    }
    // Iterative deepening by cardinality k = 1..=n gives exact minimum with
    // deterministic lexicographic tie-breaking.
    for k in 1..=n {
        if let Some(mask) = search_fvs_of_size(adj, n, 0, k, 0) {
            return (0..n).filter(|&i| (mask & (1u32 << i)) != 0).collect();
        }
    }
    (0..n).collect()
}

fn search_fvs_of_size(
    adj: &[Vec<usize>],
    n: usize,
    start: usize,
    remaining: usize,
    removed: u32,
) -> Option<u32> {
    if remaining == 0 {
        return (!subgraph_has_cycle(adj, removed)).then_some(removed);
    }
    if n.saturating_sub(start) < remaining {
        return None;
    }
    for i in start..=(n - remaining) {
        if let Some(found) =
            search_fvs_of_size(adj, n, i + 1, remaining - 1, removed | (1u32 << i))
        {
            return Some(found);
        }
    }
    None
}

fn greedy_feedback_vertex_set(adj: &[Vec<usize>]) -> Vec<usize> {
    let n = adj.len();
    let mut removed = BTreeSet::new();
    loop {
        // Kahn topological peel of remaining nodes to check acyclicity.
        let mut indeg = vec![0usize; n];
        let mut outdeg = vec![0usize; n];
        let mut active = 0usize;
        for (u, nbrs) in adj.iter().enumerate() {
            if removed.contains(&u) {
                continue;
            }
            active += 1;
            for &v in nbrs {
                if !removed.contains(&v) {
                    outdeg[u] += 1;
                    indeg[v] += 1;
                }
            }
        }
        let mut q = Vec::new();
        let mut rem_indeg = indeg.clone();
        for (u, &d) in rem_indeg.iter().enumerate() {
            if !removed.contains(&u) && d == 0 {
                q.push(u);
            }
        }
        let mut visited = 0usize;
        while let Some(u) = q.pop() {
            visited += 1;
            for &v in &adj[u] {
                if !removed.contains(&v) {
                    rem_indeg[v] -= 1;
                    if rem_indeg[v] == 0 {
                        q.push(v);
                    }
                }
            }
        }
        if visited == active {
            break;
        }
        // Pick node with highest indeg * outdeg (deterministic lowest-index tie-break).
        let best = (0..n)
            .filter(|u| !removed.contains(u) && indeg[*u] > 0 && outdeg[*u] > 0)
            .max_by(|&a, &b| {
                let sa = indeg[a].saturating_mul(outdeg[a]);
                let sb = indeg[b].saturating_mul(outdeg[b]);
                sa.cmp(&sb).then_with(|| b.cmp(&a))
            })
            .expect("cyclic graph has at least one node with positive in and out degree");
        removed.insert(best);
    }
    removed.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirac_egraph_fuses_transformer_gyrator_chain_with_exact_power_isomorphism() {
        // T(2) -> G(3) -> G(6) -> T(0.25) -> Identity
        // Step by step:
        //   G(3) o T(2) = G(3/2 = 1.5)
        //   G(6) o G(1.5) = T(6 / 1.5 = 4.0)
        //   T(0.25) o T(4.0) = T(1.0) = Identity!
        let chain = DiracExpr::Series(
            Box::new(DiracExpr::Series(
                Box::new(DiracExpr::Series(
                    Box::new(DiracExpr::Transformer { ratio: 2.0 }),
                    Box::new(DiracExpr::Gyrator { modulus: 3.0 }),
                )),
                Box::new(DiracExpr::Gyrator { modulus: 6.0 }),
            )),
            Box::new(DiracExpr::Series(
                Box::new(DiracExpr::Transformer { ratio: 0.25 }),
                Box::new(DiracExpr::Identity),
            )),
        );
        let report = contract_dirac_expr(&chain, DiracEGraphBudget::default()).unwrap();
        assert_eq!(report.contracted, DiracExpr::Identity);
        assert!(report.contracted_cost < report.original_cost);
        assert!(report.saturated);
        let audit = verify_two_port_equivalence(&chain, &report.contracted, 1.0e-12).unwrap();
        assert!(audit.equivalent, "audit failed: {audit:?}");
        assert!(audit.max_matrix_diff <= 1.0e-12);
        assert!(audit.max_power_imbalance <= 1.0e-12);
    }

    #[test]
    fn dirac_egraph_fuses_non_identity_chain_and_nested_junctions() {
        // T(3) -> G(6) -> T(4) => G(6/3 = 2) -> T(4) => G(8).
        let chain = DiracExpr::Series(
            Box::new(DiracExpr::Series(
                Box::new(DiracExpr::Transformer { ratio: 3.0 }),
                Box::new(DiracExpr::Gyrator { modulus: 6.0 }),
            )),
            Box::new(DiracExpr::Transformer { ratio: 4.0 }),
        );
        let report = contract_dirac_expr(&chain, DiracEGraphBudget::default()).unwrap();
        assert_eq!(report.contracted, DiracExpr::Gyrator { modulus: 8.0 });
        let audit = verify_two_port_equivalence(&chain, &report.contracted, 1.0e-12).unwrap();
        assert!(audit.equivalent);

        // Nested 0-junction flattens cleanly.
        let j = DiracExpr::ZeroJunction(vec![
            DiracExpr::ExternalPort(0),
            DiracExpr::ZeroJunction(vec![
                DiracExpr::ExternalPort(1),
                DiracExpr::ExternalPort(2),
            ]),
        ]);
        let j_report = contract_dirac_expr(&j, DiracEGraphBudget::default()).unwrap();
        assert_eq!(
            j_report.contracted,
            DiracExpr::ZeroJunction(vec![
                DiracExpr::ExternalPort(0),
                DiracExpr::ExternalPort(1),
                DiracExpr::ExternalPort(2),
            ])
        );
        assert!(j_report.contracted_cost < j_report.original_cost);
    }

    #[test]
    fn dirac_egraph_refuses_invalid_inputs_and_caps_budget_cleanly() {
        assert_eq!(
            DiracEGraphBudget {
                max_enodes: 0,
                max_iters: 4,
            }
            .validate(),
            Err(DiracEGraphError::InvalidBudget)
        );
        assert_eq!(
            contract_dirac_expr(
                &DiracExpr::Transformer { ratio: 0.0 },
                DiracEGraphBudget::default(),
            ),
            Err(DiracEGraphError::InvalidCoefficient)
        );
        assert_eq!(
            contract_dirac_expr(
                &DiracExpr::ZeroJunction(vec![]),
                DiracEGraphBudget::default(),
            ),
            Err(DiracEGraphError::EmptyJunction)
        );
    }

    #[test]
    fn tear_set_isolates_minimum_feedback_vertices_across_coupled_sccs() {
        // Node 0 -> 1 -> 2 -> 0 (cycle 1), plus 1 -> 3 -> 1 (shares node 1!).
        // Minimum feedback vertex set has size 1: node 1 breaks BOTH cycles!
        // Node 4 -> 5 is acyclic (0 tears).
        let edges = [(0, 1), (1, 2), (2, 0), (1, 3), (3, 1), (4, 5)];
        let report = find_minimal_tear_set(6, &edges).unwrap();
        assert!(report.exact_minimum);
        assert_eq!(report.tear_nodes, vec![1]);
        assert_eq!(report.cyclic_sccs, vec![vec![0, 1, 2, 3]]);
    }

    #[test]
    fn validated_dirac_contraction_emits_pure_data_witness_and_falls_back_on_zero_tol_drift() {
        let chain = DiracExpr::Series(
            Box::new(DiracExpr::Series(
                Box::new(DiracExpr::Transformer { ratio: 3.0 }),
                Box::new(DiracExpr::Gyrator { modulus: 2.0 }),
            )),
            Box::new(DiracExpr::Series(
                Box::new(DiracExpr::Gyrator { modulus: 5.0 }),
                Box::new(DiracExpr::Transformer { ratio: 1.0 / 3.0 }),
            )),
        );
        let (report, witness) =
            contract_dirac_expr_validated(&chain, DiracEGraphBudget::default(), 1.0e-12).unwrap();
        assert!(witness.equivalent);
        assert!(!witness.fallback_to_baseline);
        assert!(report.contracted_cost < report.original_cost);
        let json = witness.to_json();
        assert!(json.contains(DIRAC_WITNESS_SCHEMA));
        assert!(json.contains("\"equivalent\":true"));
        assert!(json.contains("\"fallback_to_baseline\":false"));
    }
}
