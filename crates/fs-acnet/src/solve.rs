//! Validation, exact ideal-connection merging, nodal assembly and the dense
//! complex-LU solve, plus the constraint-stamped formulation of the same
//! network.
//!
//! Every element reduces to one terminal law over its terminal node groups,
//! `I_into = Y_term * V - J`. Kirchhoff's current law at a node group is
//! `sum I_into = 0`, so the assembled system is `Y V = J`; known group
//! voltages (the reference and ideal-source groups) move to the right-hand
//! side. The currents of the ideal constraints follow from KCL over their
//! graph ([`crate::constraint`]).

use std::collections::BTreeMap;

use fs_evidence::Color;
use fs_exec::Cx;
use fs_la::eigen_complex::{LuComplex, LuComplexError, lu_complex_with_cancel};
use fs_math::c64::C64;

use crate::constraint::{Edge, EdgeKind, Forest, independent_edges};
use crate::rank::{self, Singular};
use crate::sparse::{NodalMatrix, SparseFactor, SparseFactorStats, SparseMatrix, SparseRefusal};
use crate::zip::ZipLaw;
use crate::{
    AcNetError, BackendKind, DENSE_N_MAX, ElementCurrents, ElementKind, ElementResult, GaugeIsland,
    IndeterminateReason, IslandLink, MAX_CONDUCTORS, MAX_ELEMENTS, MAX_NODES, NetworkReport,
    NetworkSpec, NodeVoltage, PhasorConvention, Residuals, ResultDomain, Symmetry,
    UncertaintyComponents, UncertaintyState, ValueChange,
};

/// Relative asymmetry below which the assembled matrix is complex symmetric.
const SYMMETRY_REL_TOL: f64 = 1e-12;
/// Relative EMF difference below which two ideal constraints on one group agree.
pub(crate) const EMF_REL_TOL: f64 = 1e-12;
/// Evidence estimator identity of the node-merging solve.
const ESTIMATOR: &str = "fs-acnet/dense-lu-nodal-v1";
/// Result-domain model name of the node-merging solve.
const MODEL: &str = "linear-phasor-nodal-v1";
/// Evidence estimator identity of the constraint-stamped solve.
const STAMPED_ESTIMATOR: &str = "fs-acnet/dense-lu-mna-v1";
/// Result-domain model name of the constraint-stamped solve.
const STAMPED_MODEL: &str = "linear-phasor-mna-v1";
/// Validity predicates every successful solve has checked.
pub(crate) const PREDICATES: [&str; 5] = [
    "convention.rms_plus_jwt",
    "elements.linear_single_frequency",
    "topology.every_node_connected",
    NO_FLOATING_ISLAND,
    "ideal.constraints_consistent",
];

/// The predicate of a network with no gauge island.
const NO_FLOATING_ISLAND: &str = "topology.no_floating_island";

/// The predicate a result names in place of `topology.no_floating_island`
/// when its network holds a gauge island, whether windings link it to an
/// energized node set or nothing does: that island was solved with its gauge
/// node held at 0 V, so only differences of its voltages, and its currents,
/// are determined.
pub const FLOATING_GAUGE_PREDICATE: &str = "topology.floating_island_gauge_fixed";

/// The domain predicate of a result with a coupled unit in its network:
/// each pair's resistance holds at the reference temperature its test base
/// states. It is echoed, never corrected (no winding `rho(T)` correction).
pub const COUPLED_UNIT_PREDICATE: &str = "coupled_unit.r_at_stated_reference_temperature";

/// The model, estimator and predicates a report names.
pub(crate) struct ModelLabels {
    pub(crate) model: &'static str,
    pub(crate) estimator: &'static str,
    pub(crate) predicates: &'static [&'static str],
}

/// The node-merging linear solve's labels.
const LINEAR_LABELS: ModelLabels = ModelLabels {
    model: MODEL,
    estimator: ESTIMATOR,
    predicates: &PREDICATES,
};

/// Where a ZIP load sits in an assembled network.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ZipSite {
    /// Its index among the assembled elements.
    pub(crate) element: usize,
    /// The groups of its terminals `a` and `b`.
    pub(crate) groups: [usize; 2],
}

/// One element's terminal law over its terminal groups:
/// `I_into[t] = sum_u y[t][u] V[groups[u]] - j[t]`.
#[derive(Debug, Clone, PartialEq)]
struct Stamp {
    groups: Vec<usize>,
    /// The node of each terminal.
    nodes: Vec<usize>,
    /// `t x t`, row-major.
    y: Vec<C64>,
    j: Vec<C64>,
    /// Terminal `t` has an admittance path to the reference inside the element.
    grounded: Vec<bool>,
    /// The galvanic block of each terminal: an admittance between two
    /// terminals connects their groups only inside one block. A coupled
    /// unit's windings are separate blocks (they couple magnetically, which
    /// fixes no common-mode voltage); every other element is one block.
    galvanic: Vec<usize>,
}

/// An element after merging. Ideal constraints keep their terminal nodes.
#[derive(Debug, Clone, PartialEq)]
enum Prepared {
    Stamped(Stamp),
    Ideal { pos: usize, neg: usize, emf: C64 },
    Tie { a: usize, b: usize },
    Open,
}

#[derive(Debug, Clone, PartialEq)]
struct PreparedElement {
    id: String,
    prepared: Prepared,
}

/// A validated, merged and assembled network: the linear system the solve
/// factors. Exposed so conformance tests can inspect the assembly.
#[derive(Debug, Clone)]
pub struct AssembledNetwork {
    /// Declared node names, sorted.
    pub(crate) nodes: Vec<String>,
    /// Index of the reference node.
    pub(crate) reference: usize,
    /// The group of each node.
    pub(crate) node_group: Vec<usize>,
    group_nodes: Vec<Vec<usize>>,
    /// The held voltage of each known group (the reference's, each ideal
    /// source's, and each gauge island's gauge group at 0 V); `None` for an
    /// unknown group.
    pub(crate) known: Vec<Option<C64>>,
    unknown_of_group: Vec<Option<usize>>,
    /// The gauge islands, each as its sorted node indices (the first is
    /// its gauge node), sorted by gauge node.
    islands: Vec<Vec<usize>>,
    /// What links each island to the energized network.
    island_links: Vec<IslandLink>,
    /// The gauge island of each group, if it is in one.
    island_of_group: Vec<Option<usize>>,
    /// Whether any element is a coupled unit (its resistances hold at their
    /// stated reference temperatures; [`COUPLED_UNIT_PREDICATE`]).
    coupled_units: bool,
    /// The first induction motor by id: a fault study refuses the network.
    pub(crate) induction_motor: Option<String>,
    elements: Vec<PreparedElement>,
    y_uu: NodalMatrix,
    rhs: Vec<C64>,
    /// The declared frequency, in hertz.
    frequency_hz: f64,
    /// Whether ZIP loads were stamped as their reference admittance (the
    /// nonlinear iteration matrix).
    nonlinear: bool,
}

impl AssembledNetwork {
    /// Number of unknown node groups.
    #[must_use]
    pub fn unknowns(&self) -> usize {
        self.rhs.len()
    }

    /// The reduced nodal admittance matrix over unknown groups (row-major)
    /// when it is assembled dense; empty when it is sparse, as it is above
    /// [`DENSE_N_MAX`] ([`AssembledNetwork::sparse_matrix`]).
    #[must_use]
    pub fn matrix(&self) -> &[C64] {
        match &self.y_uu {
            NodalMatrix::Dense(y) => y,
            NodalMatrix::Sparse(_) => &[],
        }
    }

    /// The same matrix when it is assembled sparse.
    #[must_use]
    pub const fn sparse_matrix(&self) -> Option<&SparseMatrix> {
        match &self.y_uu {
            NodalMatrix::Dense(_) => None,
            NodalMatrix::Sparse(y) => Some(y),
        }
    }

    pub(crate) const fn nodal(&self) -> &NodalMatrix {
        &self.y_uu
    }

    /// The elements whose own admittance matrix is not symmetric, by id: an
    /// induction motor at any slip but 1, or a series element with a
    /// nonsymmetric impedance. Windings of any connection and clock number are
    /// symmetric. The backend is chosen from the assembled matrix, which such
    /// an element can leave symmetric.
    #[must_use]
    pub fn nonreciprocal_elements(&self) -> Vec<String> {
        self.elements
            .iter()
            .filter(|e| match &e.prepared {
                Prepared::Stamped(s) => {
                    let t = s.groups.len();
                    let scale = s.y.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                    (0..t).any(|r| {
                        (r + 1..t).any(|c| {
                            (s.y[r * t + c] - s.y[c * t + r]).abs() > SYMMETRY_REL_TOL * scale
                        })
                    })
                }
                _ => false,
            })
            .map(|e| e.id.clone())
            .collect()
    }

    /// The backend this assembly is factored by.
    #[must_use]
    pub const fn backend(&self) -> BackendKind {
        match &self.y_uu {
            NodalMatrix::Dense(_) => BackendKind::DenseLu,
            NodalMatrix::Sparse(_) => BackendKind::SparseLdlt,
        }
    }

    /// The reduced right-hand side (source injections minus known-voltage
    /// couplings).
    #[must_use]
    pub fn rhs(&self) -> &[C64] {
        &self.rhs
    }

    /// The sorted node names belonging to unknown `u`.
    #[must_use]
    pub fn unknown_nodes(&self, u: usize) -> Vec<&str> {
        let Some(group) = self.unknown_of_group.iter().position(|&x| x == Some(u)) else {
            return Vec::new();
        };
        self.group_nodes[group]
            .iter()
            .map(|&n| self.nodes[n].as_str())
            .collect()
    }

    /// The index of the declared node `name`, if it is declared.
    pub(crate) fn node_index(&self, name: &str) -> Option<usize> {
        self.nodes
            .binary_search_by(|node| node.as_str().cmp(name))
            .ok()
    }

    /// The node group of the declared node `name`, if it is declared.
    pub(crate) fn group_of(&self, name: &str) -> Option<usize> {
        Some(self.node_group[self.node_index(name)?])
    }

    /// The unknown that holds `group`'s voltage; `None` for a known group
    /// (the reference's, one an ideal source holds, or a gauge group).
    pub(crate) fn unknown_of(&self, group: usize) -> Option<usize> {
        self.unknown_of_group[group]
    }

    /// Whether `group`'s voltage is held by the network (the reference's,
    /// or an ideal source's). A gauge group is held only by the gauge, so
    /// it is not.
    pub(crate) fn held(&self, group: usize) -> bool {
        self.unknown_of_group[group].is_none() && self.island_of_group[group].is_none()
    }

    /// Whether KCL at `group` is part of the solved network: every unknown
    /// group, and a gauge group (its row is the sum of its island's others,
    /// so the solve meets it without stating it).
    pub(crate) fn kcl_row(&self, group: usize) -> bool {
        self.unknown_of_group[group].is_some() || self.island_of_group[group].is_some()
    }

    /// The gauge node of `group`'s gauge island, if it is in one.
    pub(crate) fn gauge_of(&self, group: usize) -> Option<&str> {
        let island = self.island_of_group[group]?;
        Some(self.nodes[self.islands[island][0]].as_str())
    }

    /// [`AcNetError::IslandCommonMode`] for the first of `nodes` (declared
    /// node names) whose quantity would depend on an island's common-mode
    /// voltage: one node alone in a gauge island (a quantity against the
    /// reference), or two nodes not both in one island or both outside
    /// every island (a quantity across an island's boundary).
    pub(crate) fn common_mode_refusal(&self, nodes: &[&str]) -> Result<(), AcNetError> {
        let groups: Vec<Option<usize>> = nodes.iter().map(|n| self.group_of(n)).collect();
        let island = |g: Option<usize>| g.and_then(|g| self.island_of_group[g]);
        let crossing = match groups.as_slice() {
            [g] => island(*g).is_some(),
            [p, q] => island(*p) != island(*q),
            _ => false,
        };
        if !crossing {
            return Ok(());
        }
        for (name, g) in nodes.iter().zip(&groups) {
            if let Some(gauge) = g.and_then(|g| self.gauge_of(g)) {
                return Err(AcNetError::IslandCommonMode {
                    node: (*name).to_string(),
                    gauge: gauge.to_string(),
                });
            }
        }
        Ok(())
    }

    /// The gauge islands, sorted by gauge node.
    #[must_use]
    pub fn gauge_islands(&self) -> Vec<GaugeIsland> {
        self.islands
            .iter()
            .zip(&self.island_links)
            .map(|(island, &link)| GaugeIsland {
                gauge: self.nodes[island[0]].clone(),
                nodes: island.iter().map(|&n| self.nodes[n].clone()).collect(),
                link,
            })
            .collect()
    }

    /// Whether ideal connections tie `node` to the reference.
    pub(crate) fn at_reference(&self, node: &str) -> bool {
        let n = self.nodes.binary_search_by(|n| n.as_str().cmp(node));
        n.is_ok_and(|n| self.node_group[n] == self.node_group[self.reference])
    }

    /// The node sets the stamped elements couple, by conduction or through
    /// their mutual terms, with the reference's group left out: each its
    /// sorted node indices, sorted by first node. The reference is held at
    /// 0 V, so the network's equations separate into one block per set.
    pub(crate) fn coupled_sets(&self) -> Vec<Vec<usize>> {
        let ref_group = self.node_group[self.reference];
        let mut parent: Vec<usize> = (0..self.known.len()).collect();
        for e in &self.elements {
            let Prepared::Stamped(s) = &e.prepared else {
                continue;
            };
            let t = s.groups.len();
            for (k, &y) in s.y.iter().enumerate() {
                let (p, q) = (s.groups[k / t], s.groups[k % t]);
                if p != ref_group && q != ref_group && !is_zero(y) {
                    union(&mut parent, p, q);
                }
            }
        }
        // A set's root is its smallest group, whose first node is its first.
        let mut sets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (n, &g) in self.node_group.iter().enumerate() {
            if g != ref_group {
                sets.entry(find(&mut parent, g)).or_default().push(n);
            }
        }
        sets.into_values().collect()
    }

    /// The `NumericalRankLoss` of a matrix over this network's nodes from
    /// `s`, where `unknown(n)` is node `n`'s unknown in that matrix (`None`
    /// at a held node, where the mode is zero): the nodes the near-null
    /// mode lives on, and each stamped element's quadratic form `uᴴ·Y·u`
    /// on it.
    fn rank_loss(&self, s: Singular, unknown: impl Fn(usize) -> Option<usize>) -> AcNetError {
        let at: Vec<C64> = (0..self.nodes.len())
            .map(|n| {
                unknown(n)
                    .and_then(|u| s.mode.get(u).copied())
                    .unwrap_or(C64::ZERO)
            })
            .collect();
        let parts: Vec<C64> = self
            .elements
            .iter()
            .filter_map(|e| match &e.prepared {
                Prepared::Stamped(stamp) => {
                    let t = stamp.nodes.len();
                    let u: Vec<C64> = stamp.nodes.iter().map(|&n| at[n]).collect();
                    Some((0..t * t).fold(C64::ZERO, |q, k| {
                        q + u[k / t].conj() * stamp.y[k] * u[k % t]
                    }))
                }
                _ => None,
            })
            .collect();
        AcNetError::NumericalRankLoss(
            s.diagnose(
                self.nodes
                    .iter()
                    .map(String::as_str)
                    .zip(at.iter().copied()),
                parts.into_iter(),
            ),
        )
    }

    /// The first sorted node name of the group unknown `u` holds.
    pub(crate) fn unknown_name(&self, u: usize) -> &str {
        self.unknown_nodes(u).first().copied().unwrap_or("")
    }

    /// The assembled position and terminal groups of two-terminal element
    /// `id` (a ZIP load in the nonlinear assembly).
    pub(crate) fn zip_site(&self, id: &str) -> Option<ZipSite> {
        let element = self
            .elements
            .binary_search_by(|e| e.id.as_str().cmp(id))
            .ok()?;
        let Prepared::Stamped(s) = &self.elements[element].prepared else {
            return None;
        };
        Some(ZipSite {
            element,
            groups: [*s.groups.first()?, *s.groups.get(1)?],
        })
    }

    /// The ideal constraints as graph edges, with the element of each.
    pub(crate) fn constraint_edges(&self) -> (Vec<Edge>, Vec<usize>) {
        let mut edges = Vec::new();
        let mut owner = Vec::new();
        for (i, e) in self.elements.iter().enumerate() {
            let edge = match e.prepared {
                Prepared::Tie { a, b } => Edge {
                    a,
                    b,
                    kind: EdgeKind::Tie,
                },
                Prepared::Ideal { pos, neg, .. } => Edge {
                    a: pos,
                    b: neg,
                    kind: EdgeKind::Source,
                },
                Prepared::Stamped(_) | Prepared::Open => continue,
            };
            edges.push(edge);
            owner.push(i);
        }
        (edges, owner)
    }

    /// Each group's and each node's net current INTO stamped elements,
    /// from their terminal currents `stamped`.
    pub(crate) fn stamped_draws(&self, stamped: &[Option<Vec<C64>>]) -> (Vec<C64>, Vec<C64>) {
        let mut group_sum = vec![C64::ZERO; self.known.len()];
        let mut injection = vec![C64::ZERO; self.nodes.len()];
        for (e, currents) in self.elements.iter().zip(stamped) {
            if let (Prepared::Stamped(s), Some(c)) = (&e.prepared, currents) {
                for (r, &i) in c.iter().enumerate() {
                    group_sum[s.groups[r]] = group_sum[s.groups[r]] + i;
                    injection[s.nodes[r]] = injection[s.nodes[r]] + i;
                }
            }
        }
        (group_sum, injection)
    }

    /// Each stamped element's terminal currents at the node voltages `v`.
    pub(crate) fn stamped_currents(&self, v: &[C64]) -> Vec<Option<Vec<C64>>> {
        self.elements
            .iter()
            .map(|e| match &e.prepared {
                Prepared::Stamped(s) => {
                    let t = s.nodes.len();
                    Some(
                        (0..t)
                            .map(|r| {
                                (0..t).fold(-s.j[r], |acc, c| acc + s.y[r * t + c] * v[s.nodes[c]])
                            })
                            .collect(),
                    )
                }
                Prepared::Ideal { .. } | Prepared::Tie { .. } | Prepared::Open => None,
            })
            .collect()
    }
}

fn finite(z: C64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

fn is_zero(z: C64) -> bool {
    z.re == 0.0 && z.im == 0.0
}

fn non_finite(element: &str, field: &'static str) -> AcNetError {
    AcNetError::NonFinite {
        element: element.to_string(),
        field,
    }
}

fn degenerate(element: &str, reason: &'static str) -> AcNetError {
    AcNetError::DegenerateElement {
        element: element.to_string(),
        reason,
    }
}

/// Union-find with the smaller index as root (deterministic).
pub(crate) fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let (ra, rb) = (find(parent, a), find(parent, b));
    if ra != rb {
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        parent[hi] = lo;
    }
}

/// Inverse of a `k x k` row-major complex matrix, or `None` when singular
/// or when the inverse is not finite.
pub(crate) fn invert(z: &[C64], k: usize) -> Option<Vec<C64>> {
    let lu = lu_complex_with_cancel(z, k, || false).ok()?;
    let mut inv = vec![C64::ZERO; k * k];
    let mut col = vec![C64::ZERO; k];
    for c in 0..k {
        col.fill(C64::ZERO);
        col[c] = C64::ONE;
        lu.solve_with_cancel(&mut col, || false).ok()?;
        for r in 0..k {
            inv[r * k + c] = col[r];
        }
    }
    inv.iter().all(|&v| finite(v)).then_some(inv)
}

/// An element after name resolution and value checks, before merging.
enum Resolved {
    TwoTerminal {
        a: usize,
        b: usize,
        y: C64,
        j: C64,
    },
    Series {
        nodes: Vec<usize>,
        y: Vec<C64>,
        grounded: Vec<bool>,
        galvanic: Vec<usize>,
    },
    Ideal {
        pos: usize,
        neg: usize,
        emf: C64,
    },
    Tie {
        a: usize,
        b: usize,
    },
    Open,
}

#[allow(clippy::too_many_lines)]
fn resolve(
    id: &str,
    kind: &ElementKind,
    index: &BTreeMap<&str, usize>,
) -> Result<Resolved, AcNetError> {
    let node = |name: &str| {
        index
            .get(name)
            .copied()
            .ok_or_else(|| AcNetError::UnknownNode {
                element: id.to_string(),
                node: name.to_string(),
            })
    };
    let pair = |a: &str, b: &str| -> Result<(usize, usize), AcNetError> {
        let (a, b) = (node(a)?, node(b)?);
        if a == b {
            return Err(degenerate(id, "both terminals are the same node"));
        }
        Ok((a, b))
    };
    Ok(match kind {
        ElementKind::Impedance { a, b, z } => {
            let (a, b) = pair(a, b)?;
            if !finite(*z) {
                return Err(non_finite(id, "z"));
            }
            if is_zero(*z) {
                return Err(AcNetError::ZeroImpedance {
                    element: id.to_string(),
                });
            }
            Resolved::TwoTerminal {
                a,
                b,
                y: z.recip(),
                j: C64::ZERO,
            }
        }
        ElementKind::TheveninSource { pos, neg, emf, z } => {
            let (a, b) = pair(pos, neg)?;
            if !finite(*emf) {
                return Err(non_finite(id, "emf"));
            }
            if !finite(*z) {
                return Err(non_finite(id, "z"));
            }
            if is_zero(*z) {
                return Err(AcNetError::ZeroImpedance {
                    element: id.to_string(),
                });
            }
            let y = z.recip();
            Resolved::TwoTerminal {
                a,
                b,
                y,
                j: *emf * y,
            }
        }
        ElementKind::CurrentSource { from, to, current } => {
            let (a, b) = pair(from, to)?;
            if !finite(*current) {
                return Err(non_finite(id, "current"));
            }
            Resolved::TwoTerminal {
                a,
                b,
                y: C64::ZERO,
                j: -*current,
            }
        }
        ElementKind::IdealSource { pos, neg, emf } => {
            let (pos, neg) = pair(pos, neg)?;
            if !finite(*emf) {
                return Err(non_finite(id, "emf"));
            }
            Resolved::Ideal {
                pos,
                neg,
                emf: *emf,
            }
        }
        ElementKind::IdealConnection { a, b } | ElementKind::Switch { a, b, closed: true } => {
            let (a, b) = pair(a, b)?;
            Resolved::Tie { a, b }
        }
        ElementKind::Switch {
            a,
            b,
            closed: false,
        } => {
            pair(a, b)?;
            Resolved::Open
        }
        ElementKind::Series {
            from,
            to,
            z,
            shunt_half,
        } => resolve_series(id, from, to, z, shunt_half.as_deref(), &node)?,
        ElementKind::CoupledUnit(unit) => {
            let y = unit.terminal_admittance(id)?;
            let nodes = unit
                .terminals()
                .into_iter()
                .map(node)
                .collect::<Result<Vec<_>, _>>()?;
            Resolved::Series {
                grounded: vec![false; nodes.len()],
                galvanic: (0..nodes.len()).map(|t| t / 2).collect(),
                nodes,
                y,
            }
        }
        ElementKind::InductionMotor(motor) => Resolved::Series {
            y: motor.terminal_admittance(id)?,
            nodes: motor
                .lines
                .iter()
                .map(|line| node(line))
                .collect::<Result<Vec<_>, _>>()?,
            grounded: vec![false; 3],
            galvanic: vec![0; 3],
        },
        // An autotransformer: its terminals are one galvanic block.
        ElementKind::StepRegulator(regulator) => Resolved::Series {
            y: regulator.terminal_admittance(id)?,
            nodes: regulator
                .terminals()
                .into_iter()
                .map(node)
                .collect::<Result<Vec<_>, _>>()?,
            grounded: vec![false; 3],
            galvanic: vec![0; 3],
        },
        ElementKind::ZipLoad {
            a,
            b,
            v_ref_v,
            s_ref_va,
            zip_p,
            zip_q,
            v_min_v,
        } => {
            let (a, b) = pair(a, b)?;
            let law = ZipLaw::new(id, *v_ref_v, *s_ref_va, *zip_p, *zip_q, *v_min_v)?;
            // The iteration matrix holds the load's admittance at v_ref;
            // the nonlinear solve injects the rest.
            Resolved::TwoTerminal {
                a,
                b,
                y: law.y_ref(),
                j: C64::ZERO,
            }
        }
        ElementKind::CurrentLimitedSource {
            pos,
            neg,
            s_va,
            i_limit_a,
        } => {
            let (a, b) = pair(pos, neg)?;
            let law = ZipLaw::limited_source(id, *s_va, *i_limit_a)?;
            // Nothing in the iteration matrix: the nonlinear solve injects
            // the whole current.
            Resolved::TwoTerminal {
                a,
                b,
                y: law.y_ref(),
                j: C64::ZERO,
            }
        }
    })
}

fn resolve_series(
    id: &str,
    from: &[String],
    to: &[String],
    z: &[C64],
    shunt_half: Option<&[C64]>,
    node: &dyn Fn(&str) -> Result<usize, AcNetError>,
) -> Result<Resolved, AcNetError> {
    let shape = |reason| AcNetError::BadSeriesShape {
        element: id.to_string(),
        reason,
    };
    let k = from.len();
    if k == 0 {
        return Err(shape("no conductors"));
    }
    if to.len() != k {
        return Err(shape("from and to have different lengths"));
    }
    if k > MAX_CONDUCTORS {
        return Err(AcNetError::TooLarge {
            what: "conductors in one series branch",
            count: k,
            limit: MAX_CONDUCTORS,
        });
    }
    if z.len() != k * k {
        return Err(shape("z is not k*k"));
    }
    if shunt_half.is_some_and(|s| s.len() != k * k) {
        return Err(shape("shunt_half is not k*k"));
    }
    if !z.iter().all(|&v| finite(v)) {
        return Err(non_finite(id, "z"));
    }
    if shunt_half.is_some_and(|s| !s.iter().all(|&v| finite(v))) {
        return Err(non_finite(id, "shunt_half"));
    }
    let mut nodes = Vec::with_capacity(2 * k);
    for name in from.iter().chain(to) {
        nodes.push(node(name)?);
    }
    if (0..k).any(|i| nodes[i] == nodes[k + i]) {
        return Err(degenerate(
            id,
            "a conductor starts and ends at the same node",
        ));
    }
    let mut zinv = invert(z, k).ok_or_else(|| AcNetError::SingularSeriesImpedance {
        element: id.to_string(),
    })?;
    // A reciprocal (exactly symmetric) Z has a symmetric inverse; the LU
    // column solves round each side differently, so restore the exact
    // symmetry rather than let rounding fake a nonreciprocal branch.
    if (0..k).all(|r| (0..k).all(|c| z[r * k + c] == z[c * k + r])) {
        for r in 0..k {
            for c in (r + 1)..k {
                let m = (zinv[r * k + c] + zinv[c * k + r]).scale(0.5);
                zinv[r * k + c] = m;
                zinv[c * k + r] = m;
            }
        }
    }
    let t = 2 * k;
    let mut y = vec![C64::ZERO; t * t];
    let mut grounded = vec![false; t];
    for r in 0..k {
        for c in 0..k {
            let v = zinv[r * k + c];
            let sh = shunt_half.map_or(C64::ZERO, |s| s[r * k + c]);
            y[r * t + c] = v + sh;
            y[(k + r) * t + (k + c)] = v + sh;
            y[r * t + (k + c)] = -v;
            y[(k + r) * t + c] = -v;
        }
        let row_grounded = shunt_half.is_some_and(|s| {
            let row = &s[r * k..(r + 1) * k];
            let (g, b) = (row.iter().map(|y| y.re), row.iter().map(|y| y.im));
            !is_zero(C64::new(row_sum(g), row_sum(b)))
        });
        grounded[r] = row_grounded;
        grounded[k + r] = row_grounded;
    }
    Ok(Resolved::Series {
        nodes,
        y,
        grounded,
        galvanic: vec![0; t],
    })
}

/// The sum of one row of a shunt matrix, or zero when it is only the rounding
/// of its terms. A row that sums to zero joins its conductor to the others
/// and to nothing else: a delta bank, or a cable's capacitance to its screen.
pub(crate) fn row_sum(terms: impl Iterator<Item = f64>) -> f64 {
    let add = |(sum, size): (f64, f64), t: f64| (sum + t, size + t.abs());
    let (sum, size) = terms.fold((0.0, 0.0), add);
    if sum.abs() <= 1e-12 * size { 0.0 } else { sum }
}

fn check_names(spec: &NetworkSpec) -> Result<(Vec<String>, BTreeMap<&str, usize>), AcNetError> {
    if spec.nodes.len() > MAX_NODES {
        return Err(AcNetError::TooLarge {
            what: "nodes",
            count: spec.nodes.len(),
            limit: MAX_NODES,
        });
    }
    if spec.elements.len() > MAX_ELEMENTS {
        return Err(AcNetError::TooLarge {
            what: "elements",
            count: spec.elements.len(),
            limit: MAX_ELEMENTS,
        });
    }
    let mut sorted: Vec<&str> = Vec::with_capacity(spec.nodes.len());
    for (index, name) in spec.nodes.iter().enumerate() {
        if name.is_empty() {
            return Err(AcNetError::EmptyName {
                what: "node",
                index,
            });
        }
        sorted.push(name);
    }
    sorted.sort_unstable();
    if let Some(w) = sorted.windows(2).find(|w| w[0] == w[1]) {
        return Err(AcNetError::DuplicateNode {
            node: w[0].to_string(),
        });
    }
    let mut ids: Vec<&str> = Vec::with_capacity(spec.elements.len());
    for (index, e) in spec.elements.iter().enumerate() {
        if e.id.is_empty() {
            return Err(AcNetError::EmptyName {
                what: "element",
                index,
            });
        }
        ids.push(&e.id);
    }
    ids.sort_unstable();
    if let Some(w) = ids.windows(2).find(|w| w[0] == w[1]) {
        return Err(AcNetError::DuplicateElement {
            id: w[0].to_string(),
        });
    }
    let index = sorted.iter().enumerate().map(|(i, &n)| (n, i)).collect();
    Ok((sorted.into_iter().map(str::to_string).collect(), index))
}

/// Validate, merge ideal connections and assemble the reduced nodal system.
///
/// # Errors
/// Any [`AcNetError`] except `Cancelled` and `NumericalRankLoss`;
/// [`AcNetError::NonlinearElement`] for a ZIP load.
pub fn assemble(spec: &NetworkSpec) -> Result<AssembledNetwork, AcNetError> {
    assemble_network(spec, false, None)
}

/// `spec` assembled for its structure alone: a network with a nonlinear
/// element as its iteration matrix, any other as [`assemble`] does.
pub(crate) fn structure(spec: &NetworkSpec) -> Result<AssembledNetwork, AcNetError> {
    let nonlinear = spec.elements.iter().any(|e| e.kind.is_nonlinear());
    assemble_network(spec, nonlinear, None)
}

/// [`assemble`]; with `nonlinear`, a ZIP load is admitted and stamped as
/// its admittance at its reference voltage (the iteration matrix). With no
/// `backend` stated, the matrix is dense up to [`DENSE_N_MAX`] unknown
/// groups and sparse above.
#[allow(clippy::too_many_lines)]
fn assemble_network(
    spec: &NetworkSpec,
    nonlinear: bool,
    backend: Option<BackendKind>,
) -> Result<AssembledNetwork, AcNetError> {
    if !(spec.frequency_hz.is_finite() && spec.frequency_hz > 0.0) {
        return Err(AcNetError::InvalidFrequency {
            value: spec.frequency_hz,
        });
    }
    if spec.convention != PhasorConvention::ACNET {
        return Err(AcNetError::ConventionMismatch {
            expected: PhasorConvention::ACNET,
            actual: spec.convention,
        });
    }
    let (nodes, index) = check_names(spec)?;
    let reference =
        *index
            .get(spec.reference.as_str())
            .ok_or_else(|| AcNetError::UnknownReference {
                reference: spec.reference.clone(),
            })?;

    let mut order: Vec<usize> = (0..spec.elements.len()).collect();
    order.sort_by(|&a, &b| spec.elements[a].id.cmp(&spec.elements[b].id));
    let mut resolved = Vec::with_capacity(order.len());
    let mut touched = vec![false; nodes.len()];
    for &i in &order {
        let e = &spec.elements[i];
        if !nonlinear && e.kind.is_nonlinear() {
            return Err(AcNetError::NonlinearElement {
                element: e.id.clone(),
            });
        }
        let r = resolve(&e.id, &e.kind, &index)?;
        // The nonlinear steady state loads every winding at once, where a
        // non-passive leakage set is not a model of a unit.
        if let (true, ElementKind::CoupledUnit(unit)) = (nonlinear, &e.kind) {
            unit.require_passive(&e.id)?;
        }
        for name in e.kind.terminals() {
            touched[index[name]] = true;
        }
        resolved.push((e.id.clone(), r));
    }
    if let Some(n) = (0..nodes.len()).find(|&n| n != reference && !touched[n]) {
        return Err(AcNetError::FloatingNode {
            node: nodes[n].clone(),
        });
    }

    // Exact merging of ideal ties, then group ids by first sorted member.
    let mut parent: Vec<usize> = (0..nodes.len()).collect();
    for (_, r) in &resolved {
        if let Resolved::Tie { a, b } = r {
            union(&mut parent, *a, *b);
        }
    }
    let mut group_of_root = vec![usize::MAX; nodes.len()];
    let mut node_group = vec![0; nodes.len()];
    let mut group_nodes: Vec<Vec<usize>> = Vec::new();
    for n in 0..nodes.len() {
        let root = find(&mut parent, n);
        if group_of_root[root] == usize::MAX {
            group_of_root[root] = group_nodes.len();
            group_nodes.push(Vec::new());
        }
        node_group[n] = group_of_root[root];
        group_nodes[node_group[n]].push(n);
    }
    let groups = group_nodes.len();
    let ref_group = node_group[reference];

    // Known voltages: the reference holds its group at 0 V; each ideal
    // source holds its positive group.
    let mut known: Vec<Option<C64>> = vec![None; groups];
    known[ref_group] = Some(C64::ZERO);
    for (id, r) in &resolved {
        let Resolved::Ideal { pos, neg, emf } = r else {
            continue;
        };
        if node_group[*neg] != ref_group {
            return Err(AcNetError::Unsupported {
                element: Some(id.clone()),
                what: "an ideal source whose negative terminal is not in the reference node group",
            });
        }
        let g = node_group[*pos];
        if let Some(held) = known[g] {
            let residual = (held - *emf).abs();
            if residual > EMF_REL_TOL * held.abs().max(emf.abs()) {
                return Err(AcNetError::InconsistentIdealSource {
                    element: id.clone(),
                    emf_residual: residual,
                });
            }
        } else {
            known[g] = Some(*emf);
        }
    }

    let elements: Vec<PreparedElement> = resolved
        .into_iter()
        .map(|(id, r)| {
            let prepared = match r {
                Resolved::TwoTerminal { a, b, y, j } => Prepared::Stamped(Stamp {
                    groups: vec![node_group[a], node_group[b]],
                    nodes: vec![a, b],
                    y: vec![y, -y, -y, y],
                    j: vec![j, -j],
                    grounded: vec![false, false],
                    galvanic: vec![0, 0],
                }),
                Resolved::Series {
                    nodes,
                    y,
                    grounded,
                    galvanic,
                } => Prepared::Stamped(Stamp {
                    groups: nodes.iter().map(|&n| node_group[n]).collect(),
                    j: vec![C64::ZERO; nodes.len()],
                    nodes,
                    y,
                    grounded,
                    galvanic,
                }),
                Resolved::Ideal { pos, neg, emf } => Prepared::Ideal { pos, neg, emf },
                Resolved::Tie { a, b } => Prepared::Tie { a, b },
                Resolved::Open => Prepared::Open,
            };
            PreparedElement { id, prepared }
        })
        .collect();

    // Each gauge island's first node holds its group at 0 V.
    let (islands, island_links): (Vec<Vec<usize>>, Vec<IslandLink>) =
        gauge_islands(&elements, &known, &group_nodes, ref_group)
            .into_iter()
            .unzip();
    let mut island_of_group = vec![None; groups];
    for (i, island) in islands.iter().enumerate() {
        for &n in island {
            island_of_group[node_group[n]] = Some(i);
        }
        known[node_group[island[0]]] = Some(C64::ZERO);
    }
    island_injections(&elements, &island_of_group, &islands, &nodes)?;

    let mut unknown_of_group = vec![None; groups];
    let mut unknowns = 0;
    for g in 0..groups {
        if known[g].is_none() {
            unknown_of_group[g] = Some(unknowns);
            unknowns += 1;
        }
    }
    let backend = backend.unwrap_or(if unknowns > DENSE_N_MAX {
        BackendKind::SparseLdlt
    } else {
        BackendKind::DenseLu
    });
    if backend == BackendKind::DenseLu && unknowns > DENSE_N_MAX {
        return Err(AcNetError::TooLarge {
            what: "unknown node groups for the dense backend",
            count: unknowns,
            limit: DENSE_N_MAX,
        });
    }

    let mut dense = match backend {
        BackendKind::DenseLu => vec![C64::ZERO; unknowns * unknowns],
        BackendKind::SparseLdlt => Vec::new(),
    };
    let mut entries = Vec::new();
    let mut rhs = vec![C64::ZERO; unknowns];
    for e in &elements {
        let Prepared::Stamped(s) = &e.prepared else {
            continue;
        };
        let t = s.groups.len();
        for r in 0..t {
            let Some(ur) = unknown_of_group[s.groups[r]] else {
                continue;
            };
            rhs[ur] = rhs[ur] + s.j[r];
            for c in 0..t {
                let v = s.y[r * t + c];
                let gc = s.groups[c];
                if let Some(uc) = unknown_of_group[gc] {
                    if backend == BackendKind::DenseLu {
                        dense[ur * unknowns + uc] = dense[ur * unknowns + uc] + v;
                    } else {
                        entries.push((ur, uc, v));
                    }
                } else {
                    let vk = known[gc].unwrap_or(C64::ZERO);
                    rhs[ur] = rhs[ur] - v * vk;
                }
            }
        }
    }

    let y_uu = match backend {
        BackendKind::DenseLu => NodalMatrix::Dense(dense),
        BackendKind::SparseLdlt => {
            NodalMatrix::Sparse(SparseMatrix::from_entries(unknowns, entries))
        }
    };

    Ok(AssembledNetwork {
        nodes,
        reference,
        node_group,
        group_nodes,
        known,
        unknown_of_group,
        islands,
        island_links,
        island_of_group,
        coupled_units: spec
            .elements
            .iter()
            .any(|e| matches!(e.kind, ElementKind::CoupledUnit(_))),
        induction_motor: spec
            .elements
            .iter()
            .filter(|e| matches!(e.kind, ElementKind::InductionMotor(_)))
            .map(|e| e.id.clone())
            .min(),
        elements,
        y_uu,
        rhs,
        frequency_hz: spec.frequency_hz,
        nonlinear,
    })
}

/// The galvanic components that hold no known group, each a gauge island
/// (its sorted node indices, the first its gauge node), sorted by gauge
/// node. Its link is [`IslandLink::Windings`] when windings link it,
/// directly or through other such components, to a component that holds a
/// known group, and [`IslandLink::Isolated`] otherwise.
///
/// Admittance between two terminals of one galvanic block joins their
/// groups; between two blocks of one element (two windings of a coupled
/// unit) it links their components magnetically.
fn gauge_islands(
    elements: &[PreparedElement],
    known: &[Option<C64>],
    group_nodes: &[Vec<usize>],
    ref_group: usize,
) -> Vec<(Vec<usize>, IslandLink)> {
    let groups = known.len();
    let mut parent: Vec<usize> = (0..groups).collect();
    let mut magnetic: Vec<(usize, usize)> = Vec::new();
    for e in elements {
        let Prepared::Stamped(s) = &e.prepared else {
            continue;
        };
        let t = s.groups.len();
        for r in 0..t {
            if s.grounded[r] {
                union(&mut parent, s.groups[r], ref_group);
            }
            for c in 0..t {
                if r != c && !is_zero(s.y[r * t + c]) && s.groups[r] != s.groups[c] {
                    if s.galvanic[r] == s.galvanic[c] {
                        union(&mut parent, s.groups[r], s.groups[c]);
                    } else {
                        magnetic.push((s.groups[r], s.groups[c]));
                    }
                }
            }
        }
    }
    let root: Vec<usize> = (0..groups).map(|g| find(&mut parent, g)).collect();
    // Spread "linked" from every component that holds a known group over
    // the magnetic links between components.
    let mut links: Vec<Vec<usize>> = vec![Vec::new(); groups];
    for &(a, b) in &magnetic {
        links[root[a]].push(root[b]);
    }
    let mut linked = vec![false; groups];
    let mut stack: Vec<usize> = Vec::new();
    for g in 0..groups {
        if known[g].is_some() && !linked[root[g]] {
            linked[root[g]] = true;
            stack.push(root[g]);
        }
    }
    let energized = linked.clone();
    while let Some(r) = stack.pop() {
        for &s in &links[r] {
            if !linked[s] {
                linked[s] = true;
                stack.push(s);
            }
        }
    }
    let mut island_of_root: Vec<Option<usize>> = vec![None; groups];
    let mut islands: Vec<(Vec<usize>, IslandLink)> = Vec::new();
    for g in 0..groups {
        let r = root[g];
        if energized[r] {
            continue;
        }
        let i = *island_of_root[r].get_or_insert_with(|| {
            let link = if linked[r] {
                IslandLink::Windings
            } else {
                IslandLink::Isolated
            };
            islands.push((Vec::new(), link));
            islands.len() - 1
        });
        islands[i].0.extend_from_slice(&group_nodes[g]);
    }
    // Node indices follow the sorted names, so the smallest is the first
    // node by name.
    for (island, _) in &mut islands {
        island.sort_unstable();
    }
    islands.sort_unstable_by_key(|(island, _)| island[0]);
    islands
}

/// Refuses an element that injects a net current into a gauge island (a
/// current source between the island and a node outside it): nothing
/// returns it, so the network has no steady state, and the gauge would
/// silently absorb it.
fn island_injections(
    elements: &[PreparedElement],
    island_of_group: &[Option<usize>],
    islands: &[Vec<usize>],
    nodes: &[String],
) -> Result<(), AcNetError> {
    for e in elements {
        let Prepared::Stamped(s) = &e.prepared else {
            continue;
        };
        let mut sums: Vec<(usize, C64)> = Vec::new();
        for (r, &g) in s.groups.iter().enumerate() {
            let Some(i) = island_of_group[g] else {
                continue;
            };
            match sums.iter_mut().find(|(k, _)| *k == i) {
                Some(slot) => slot.1 = slot.1 + s.j[r],
                None => sums.push((i, s.j[r])),
            }
        }
        if let Some(&(i, _)) = sums.iter().find(|(_, j)| !is_zero(*j)) {
            let r = s
                .groups
                .iter()
                .position(|&g| island_of_group[g] == Some(i))
                .unwrap_or(0);
            return Err(AcNetError::IslandCommonMode {
                node: nodes[s.nodes[r]].clone(),
                gauge: nodes[islands[i][0]].clone(),
            });
        }
    }
    Ok(())
}

/// A solve with a published factor, and [`rank::factor`], fail only by
/// cancellation: a singular factor is diagnosed inside [`rank::factor`].
pub(crate) fn cancelled(_: LuComplexError) -> AcNetError {
    AcNetError::Cancelled
}

fn symmetry(y: &NodalMatrix, n: usize) -> Symmetry {
    let (scale, asym, worst) = match y {
        NodalMatrix::Dense(y) => {
            let scale = y.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let mut worst = (0, 0);
            let mut asym = 0.0_f64;
            for r in 0..n {
                for c in (r + 1)..n {
                    let d = (y[r * n + c] - y[c * n + r]).abs();
                    if d > asym {
                        asym = d;
                        worst = (r, c);
                    }
                }
            }
            (scale, asym, worst)
        }
        NodalMatrix::Sparse(y) => y.asymmetry(),
    };
    let max_asym_rel = if scale > 0.0 { asym / scale } else { 0.0 };
    if max_asym_rel <= SYMMETRY_REL_TOL {
        Symmetry::ComplexSymmetric { max_asym_rel }
    } else {
        Symmetry::Nonsymmetric {
            max_asym_rel,
            worst,
        }
    }
}

/// Factor `matrix` and solve it for `x` in place, with cancellation; a
/// singular matrix is refused with `diagnose`'s error.
fn factor_and_solve(
    matrix: &[C64],
    x: &mut [C64],
    cx: &Cx<'_>,
    diagnose: impl FnOnce(Singular) -> AcNetError,
) -> Result<(), AcNetError> {
    let n = x.len();
    if n > 0 {
        let lu = rank::factor(matrix, n, &mut || cx.is_cancel_requested())
            .map_err(cancelled)?
            .map_err(diagnose)?;
        lu.solve_with_cancel(x, || cx.is_cancel_requested())
            .map_err(cancelled)?;
    }
    if !x.iter().all(|&v| finite(v)) {
        return Err(AcNetError::NonFiniteSolution);
    }
    cx.checkpoint().map_err(|_| AcNetError::Cancelled)
}

/// A network assembled and factored once, for any number of solves against
/// that one matrix: the steady state, Thevenin columns and (later) fault
/// compensation.
///
/// The factor and the matrix values it factored live together and cannot
/// be changed, so every solve from it is a solve of exactly that matrix. A
/// changed network (an impedance, a temperature, the frequency, a tap, a
/// source, a switch) is a new [`factor`] call, never a reuse: a caller
/// that holds a factor across a change presents the network to
/// [`FactoredNetwork::reuse_for`], which refuses a factor whose values
/// differ ([`AcNetError::FactoredValuesMismatch`]).
#[derive(Debug, Clone)]
pub struct FactoredNetwork {
    asm: AssembledNetwork,
    factor: Factor,
}

/// The factor of an assembly's `y_uu`.
#[derive(Debug, Clone)]
enum Factor {
    /// No group is unknown.
    Empty,
    Dense(LuComplex),
    Sparse(Box<SparseFactor>),
}

/// Assemble and factor `spec`: by dense LU up to [`DENSE_N_MAX`] unknown
/// node groups, and by the sparse `LDLᵀ` backend above.
///
/// # Errors
/// - Any [`AcNetError`] of [`assemble`];
/// - [`AcNetError::NumericalRankLoss`] when the matrix is singular, exactly
///   or to working precision (its 1-norm condition estimate above
///   [`crate::CONDITION_LIMIT`]);
/// - [`AcNetError::SparseNonsymmetric`] for a nonsymmetric matrix above
///   [`DENSE_N_MAX`];
/// - [`AcNetError::TooLarge`] for a sparse factor over its caps;
/// - [`AcNetError::Cancelled`] (polled before assembly, at every pivot and
///   in the estimate's solves).
pub fn factor(spec: &NetworkSpec, cx: &Cx<'_>) -> Result<FactoredNetwork, AcNetError> {
    factor_network(spec, cx, false, None)
}

/// [`factor`] by the stated backend.
///
/// # Errors
/// As [`factor`], except that [`BackendKind::DenseLu`] is refused above
/// [`DENSE_N_MAX`] ([`AcNetError::TooLarge`]) and
/// [`BackendKind::SparseLdlt`] refuses a nonsymmetric matrix of any order.
pub fn factor_with_backend(
    spec: &NetworkSpec,
    backend: BackendKind,
    cx: &Cx<'_>,
) -> Result<FactoredNetwork, AcNetError> {
    factor_network(spec, cx, false, Some(backend))
}

/// The iteration matrix of the nonlinear steady state: [`factor`] with
/// each ZIP load stamped as its admittance at its reference voltage.
pub(crate) fn factor_nonlinear(
    spec: &NetworkSpec,
    cx: &Cx<'_>,
) -> Result<FactoredNetwork, AcNetError> {
    factor_network(spec, cx, true, None)
}

fn factor_network(
    spec: &NetworkSpec,
    cx: &Cx<'_>,
    nonlinear: bool,
    backend: Option<BackendKind>,
) -> Result<FactoredNetwork, AcNetError> {
    cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
    let asm = assemble_network(spec, nonlinear, backend)?;
    let n = asm.unknowns();
    let singular = |s| asm.rank_loss(s, |n| asm.unknown_of_group[asm.node_group[n]]);
    let factor = match &asm.y_uu {
        _ if n == 0 => Factor::Empty,
        NodalMatrix::Dense(y) => rank::factor(y, n, &mut || cx.is_cancel_requested())
            .map_err(cancelled)?
            .map(Factor::Dense)
            .map_err(singular)?,
        NodalMatrix::Sparse(y) => {
            if let Symmetry::Nonsymmetric {
                max_asym_rel,
                worst: (r, c),
            } = symmetry(&asm.y_uu, n)
            {
                return Err(AcNetError::SparseNonsymmetric {
                    unknowns: n,
                    max_asym_rel,
                    row: asm.unknown_name(r).to_string(),
                    column: asm.unknown_name(c).to_string(),
                    elements: asm.nonreciprocal_elements(),
                });
            }
            SparseFactor::new(y, &|| cx.is_cancel_requested())
                .map(|f| Factor::Sparse(Box::new(f)))
                .map_err(|e| match e {
                    SparseRefusal::Cancelled => AcNetError::Cancelled,
                    SparseRefusal::NonFinite => AcNetError::NonFiniteSolution,
                    SparseRefusal::TooLarge { what, count, limit } => {
                        AcNetError::TooLarge { what, count, limit }
                    }
                    SparseRefusal::Singular(s) => singular(s),
                })?
        }
    };
    Ok(FactoredNetwork { asm, factor })
}

/// The first difference between a factored assembly and a presented one:
/// the frequency, then the structure, then each element's stamped values
/// in order. `None` when every value is equal.
fn value_change(factored: &AssembledNetwork, presented: &AssembledNetwork) -> Option<ValueChange> {
    #[allow(clippy::float_cmp)]
    let same_frequency = factored.frequency_hz == presented.frequency_hz;
    if !same_frequency {
        return Some(ValueChange::Frequency {
            factored_hz: factored.frequency_hz,
            presented_hz: presented.frequency_hz,
        });
    }
    let ids = |a: &AssembledNetwork| a.elements.iter().map(|e| e.id.clone()).collect::<Vec<_>>();
    if factored.nodes != presented.nodes
        || factored.reference != presented.reference
        || factored.node_group != presented.node_group
        || factored.group_nodes != presented.group_nodes
        || factored.unknown_of_group != presented.unknown_of_group
        || factored.islands != presented.islands
        || factored.island_links != presented.island_links
        || ids(factored) != ids(presented)
    {
        return Some(ValueChange::Structure);
    }
    factored
        .elements
        .iter()
        .zip(&presented.elements)
        .find(|(f, p)| f.prepared != p.prepared)
        .map(|(f, _)| ValueChange::Element { id: f.id.clone() })
}

impl FactoredNetwork {
    /// The assembled system this factor belongs to.
    #[must_use]
    pub fn assembled(&self) -> &AssembledNetwork {
        &self.asm
    }

    /// What the sparse factorization did; `None` on the dense backend and
    /// when no group is unknown.
    #[must_use]
    pub fn sparse_factor(&self) -> Option<SparseFactorStats> {
        match &self.factor {
            Factor::Sparse(f) => Some(f.stats),
            Factor::Empty | Factor::Dense(_) => None,
        }
    }

    /// This factor, for `spec`, when `spec` assembles to exactly the values
    /// it factored (FE B-W1-ACNET-13 GO (f)): `spec` is assembled again (one
    /// assembly, never a factorization) and compared with the factored
    /// assembly, value for value (`f64` equality). Then every solve from
    /// the factor is a solve of `spec`. Nothing is refactored or patched: a
    /// changed network needs a new [`factor`].
    ///
    /// # Errors
    /// - [`AcNetError::FactoredValuesMismatch`] naming the first difference
    ///   ([`ValueChange`]): the frequency; the structure (the nodes, the
    ///   reference, the ties and closed switches, the gauge islands, or the
    ///   element ids, declaration order aside); or one element's stamped
    ///   values (an impedance, a resistance at another temperature, a tap,
    ///   a source's EMF or impedance);
    /// - any error of [`assemble`] on `spec`, or [`AcNetError::Cancelled`]
    ///   (polled before the assembly).
    pub fn reuse_for(&self, spec: &NetworkSpec, cx: &Cx<'_>) -> Result<&Self, AcNetError> {
        cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
        let presented = assemble_network(spec, self.asm.nonlinear, Some(self.asm.backend()))?;
        match value_change(&self.asm, &presented) {
            Some(change) => Err(AcNetError::FactoredValuesMismatch { change }),
            None => Ok(self),
        }
    }

    /// Solve `Y_uu x = b` for `x` in place with the stored factor.
    pub(crate) fn solve_in_place(&self, b: &mut [C64], cx: &Cx<'_>) -> Result<(), AcNetError> {
        match (&self.factor, &self.asm.y_uu) {
            (Factor::Dense(lu), _) => lu
                .solve_with_cancel(b, || cx.is_cancel_requested())
                .map_err(cancelled)?,
            (Factor::Sparse(f), NodalMatrix::Sparse(y)) => {
                cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
                f.solve(y, b);
            }
            // A sparse factor is only ever made from a sparse assembly.
            (Factor::Sparse(_), NodalMatrix::Dense(_)) | (Factor::Empty, _) => {}
        }
        if !b.iter().all(|&v| finite(v)) {
            return Err(AcNetError::NonFiniteSolution);
        }
        cx.checkpoint().map_err(|_| AcNetError::Cancelled)
    }

    /// Every group's voltage from the unknown groups' `x`; known groups
    /// keep the voltage they are held at.
    pub(crate) fn group_voltages(&self, x: &[C64]) -> Vec<C64> {
        let asm = &self.asm;
        (0..asm.known.len())
            .map(|g| match asm.unknown_of_group[g] {
                Some(u) => x[u],
                None => asm.known[g].unwrap_or(C64::ZERO),
            })
            .collect()
    }

    /// The linear steady state, from the stored factor. Bitwise equal to
    /// [`solve`] of the same spec, however many times it is called.
    ///
    /// # Errors
    /// [`AcNetError::NonFiniteSolution`] or [`AcNetError::Cancelled`]
    /// (polled in the solve and before the report is built).
    pub fn solve(&self, cx: &Cx<'_>) -> Result<NetworkReport, AcNetError> {
        let mut x = self.asm.rhs.clone();
        self.solve_in_place(&mut x, cx)?;
        self.report_at(&x, &[], &LINEAR_LABELS, cx)
    }

    /// `Y_uu x - rhs - injection` over the unknown groups: the KCL
    /// residual of the network at `x` when `injection` is added to the
    /// right-hand side.
    pub(crate) fn kcl_residual(&self, x: &[C64], injection: &[C64]) -> Vec<C64> {
        let asm = &self.asm;
        let n = asm.unknowns();
        (0..n)
            .map(|r| {
                let start = -(asm.rhs[r] + injection[r]);
                match &asm.y_uu {
                    NodalMatrix::Dense(y) => y[r * n..(r + 1) * n]
                        .iter()
                        .zip(x)
                        .fold(start, |acc, (&y, &v)| acc + y * v),
                    NodalMatrix::Sparse(y) => y.row(r).fold(start, |acc, (c, y)| acc + y * x[c]),
                }
            })
            .collect()
    }

    /// `|rhs| + sum |Y_uu| |x|` over the unknown groups: the size of the
    /// terms each row of [`Self::kcl_residual`] adds, injection aside. That
    /// row's rounding is of the order of `f64::EPSILON` times it.
    pub(crate) fn kcl_scale(&self, x: &[C64]) -> Vec<f64> {
        let asm = &self.asm;
        let n = asm.unknowns();
        (0..n)
            .map(|r| {
                let start = asm.rhs[r].abs();
                match &asm.y_uu {
                    NodalMatrix::Dense(y) => y[r * n..(r + 1) * n]
                        .iter()
                        .zip(x)
                        .fold(start, |acc, (&y, &v)| acc + y.abs() * v.abs()),
                    NodalMatrix::Sparse(y) => y
                        .row(r)
                        .fold(start, |acc, (c, y)| acc + y.abs() * x[c].abs()),
                }
            })
            .collect()
    }

    /// The report at the unknown groups' voltages `x`, with the terminal
    /// currents `[i, -i]` of each `(element, i)` in `replaced` in place of
    /// its stamped law.
    pub(crate) fn report_at(
        &self,
        x: &[C64],
        replaced: &[(usize, C64)],
        labels: &ModelLabels,
        cx: &Cx<'_>,
    ) -> Result<NetworkReport, AcNetError> {
        let asm = &self.asm;
        let vg = self.group_voltages(x);
        let groups = vg.len();
        let voltages: Vec<C64> = asm.node_group.iter().map(|&g| vg[g]).collect();
        let mut stamped = asm.stamped_currents(&voltages);
        for &(element, current) in replaced {
            stamped[element] = Some(vec![current, -current]);
        }

        // Per-group KCL sums over unknown groups, and each node's draw into
        // ordinary elements.
        let (group_sum, injection) = asm.stamped_draws(&stamped);
        let kcl_max_abs = (0..groups)
            .filter(|&g| asm.kcl_row(g))
            .fold(0.0_f64, |m, g| m.max(group_sum[g].abs()));

        let (edges, owner) = asm.constraint_edges();
        let forest = Forest::new(asm.nodes.len(), &edges, asm.reference);
        let edge_current = forest.tree_currents(&edges, &injection);
        cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
        Ok(report(
            asm,
            &Solution {
                voltages,
                stamped,
                edges: &edges,
                owner: &owner,
                edge_current,
                indeterminate: forest.indeterminate(),
                kcl_max_abs,
                matrix: &asm.y_uu,
                sparse_factor: self.sparse_factor(),
                unknowns: asm.unknowns(),
                extra: &[],
                model: labels.model,
                estimator: labels.estimator,
                predicates: labels.predicates,
            },
        ))
    }
}

/// Solve the linear steady state of `spec`: [`factor`], then
/// [`FactoredNetwork::solve`].
///
/// Ideal connections and closed switches are merged into node groups. Their
/// currents, and the ideal sources', come from KCL over the constraint
/// graph: an edge that is a bridge carries what the far side draws; an edge
/// on a loop is `Indeterminate`.
///
/// # Errors
/// Any [`AcNetError`]. Cancellation is polled before assembly, inside the
/// factorization and solve, and before the report is built.
pub fn solve(spec: &NetworkSpec, cx: &Cx<'_>) -> Result<NetworkReport, AcNetError> {
    factor(spec, cx)?.solve(cx)
}

/// Solve `spec` with every ideal constraint stamped as a row of its own:
/// the modified nodal system
///
/// ```text
/// [ Y   B ] [ V ]   [ J ]
/// [ B^T 0 ] [ I ] = [ d ]
/// ```
///
/// over every node voltage but the reference's and one current per
/// constraint of a spanning forest of the constraint graph (`d` is the EMF
/// of a source, zero for a tie). Nothing is merged. A constraint outside the
/// forest closes a loop; its row would repeat the others, so it is dropped
/// and its current is `Indeterminate`, as in [`solve`].
///
/// It refuses exactly what [`solve`] refuses, and on the same network gives
/// the same voltages and currents to rounding: an independent formulation,
/// for cross-checking and for callers that want the stamped system.
///
/// # Errors
/// Any [`AcNetError`]; [`AcNetError::TooLarge`] when the stamped system
/// exceeds [`DENSE_N_MAX`].
#[allow(clippy::too_many_lines)] // One stamping pass, its solve and its report.
pub fn solve_constraint_stamped(
    spec: &NetworkSpec,
    cx: &Cx<'_>,
) -> Result<NetworkReport, AcNetError> {
    cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
    let asm = assemble(spec)?;
    let nodes = asm.nodes.len();
    let (edges, owner) = asm.constraint_edges();
    let kept = independent_edges(nodes, &edges);
    // Every node but the reference and each gauge island's gauge node is an
    // unknown; those are held at 0 V.
    let mut held = vec![false; nodes];
    held[asm.reference] = true;
    for island in &asm.islands {
        held[island[0]] = true;
    }
    let mut columns: Vec<Option<usize>> = Vec::with_capacity(nodes);
    let mut free = 0;
    for &h in &held {
        columns.push((!h).then_some(free));
        free += usize::from(!h);
    }
    let m = free + kept.len();
    if m > DENSE_N_MAX {
        return Err(AcNetError::TooLarge {
            what: "unknowns of the constraint-stamped system",
            count: m,
            limit: DENSE_N_MAX,
        });
    }
    let column = |n: usize| columns[n];
    let mut matrix = vec![C64::ZERO; m * m];
    let mut x = vec![C64::ZERO; m];
    for e in &asm.elements {
        let Prepared::Stamped(s) = &e.prepared else {
            continue;
        };
        let t = s.nodes.len();
        for r in 0..t {
            let Some(ur) = column(s.nodes[r]) else {
                continue;
            };
            x[ur] = x[ur] + s.j[r];
            for c in 0..t {
                if let Some(uc) = column(s.nodes[c]) {
                    matrix[ur * m + uc] = matrix[ur * m + uc] + s.y[r * t + c];
                }
            }
        }
    }
    for (k, &e) in kept.iter().enumerate() {
        let row = free + k;
        for (node, sign) in [(edges[e].a, 1.0), (edges[e].b, -1.0)] {
            if let Some(u) = column(node) {
                matrix[u * m + row] = C64::from_re(sign);
                matrix[row * m + u] = C64::from_re(sign);
            }
        }
        if let Prepared::Ideal { emf, .. } = asm.elements[owner[e]].prepared {
            x[row] = emf;
        }
    }
    factor_and_solve(&matrix, &mut x, cx, |s| asm.rank_loss(s, column))?;

    let voltages: Vec<C64> = (0..nodes)
        .map(|n| column(n).map_or(C64::ZERO, |u| x[u]))
        .collect();
    let stamped = asm.stamped_currents(&voltages);
    let mut edge_current = vec![C64::ZERO; edges.len()];
    for (k, &e) in kept.iter().enumerate() {
        edge_current[e] = x[free + k];
    }
    // KCL at every node but the reference (each gauge node's included),
    // constraint currents included.
    let mut node_sum = vec![C64::ZERO; nodes];
    for (e, currents) in asm.elements.iter().zip(&stamped) {
        if let (Prepared::Stamped(s), Some(c)) = (&e.prepared, currents) {
            for (r, &i) in c.iter().enumerate() {
                node_sum[s.nodes[r]] = node_sum[s.nodes[r]] + i;
            }
        }
    }
    for &e in &kept {
        node_sum[edges[e].a] = node_sum[edges[e].a] + edge_current[e];
        node_sum[edges[e].b] = node_sum[edges[e].b] - edge_current[e];
    }
    let kcl_max_abs = (0..nodes)
        .filter(|&n| n != asm.reference)
        .fold(0.0_f64, |acc, n| acc.max(node_sum[n].abs()));

    let forest = Forest::new(nodes, &edges, asm.reference);
    cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
    Ok(report(
        &asm,
        &Solution {
            voltages,
            stamped,
            edges: &edges,
            owner: &owner,
            edge_current,
            indeterminate: forest.indeterminate(),
            kcl_max_abs,
            matrix: &NodalMatrix::Dense(matrix),
            sparse_factor: None,
            unknowns: m,
            extra: &[],
            model: STAMPED_MODEL,
            estimator: STAMPED_ESTIMATOR,
            predicates: &PREDICATES,
        },
    ))
}

/// What one solve path found, before the report is built.
pub(crate) struct Solution<'a> {
    /// Every node's voltage.
    pub(crate) voltages: Vec<C64>,
    /// Each stamped element's terminal currents (`None` for the others).
    pub(crate) stamped: Vec<Option<Vec<C64>>>,
    /// The network's ideal constraints first (one per entry of `owner`),
    /// then any a fault study adds.
    pub(crate) edges: &'a [Edge],
    /// The element of each of the network's edges.
    pub(crate) owner: &'a [usize],
    /// Each edge's current into its `a` terminal (physical for bridges).
    pub(crate) edge_current: Vec<C64>,
    pub(crate) indeterminate: &'a [Option<IndeterminateReason>],
    pub(crate) kcl_max_abs: f64,
    /// The factored matrix, for the symmetry check.
    pub(crate) matrix: &'a NodalMatrix,
    pub(crate) sparse_factor: Option<SparseFactorStats>,
    pub(crate) unknowns: usize,
    /// Results outside the network's elements (fault branches): counted
    /// in the current scale and the power balance, reported elsewhere.
    pub(crate) extra: &'a [ElementResult],
    pub(crate) model: &'static str,
    pub(crate) estimator: &'static str,
    pub(crate) predicates: &'a [&'static str],
}

/// Each element's currents and absorbed power, in element order.
fn element_results(asm: &AssembledNetwork, s: &Solution<'_>) -> Vec<ElementResult> {
    let v = &s.voltages;
    let mut edge_of = vec![None; asm.elements.len()];
    for (edge, &element) in s.owner.iter().enumerate() {
        edge_of[element] = Some(edge);
    }
    let mut results = Vec::with_capacity(asm.elements.len());
    for (i, e) in asm.elements.iter().enumerate() {
        let constraint = edge_of[i].map(|edge| {
            let current = s.edge_current[edge];
            (s.indeterminate[edge], current, s.edges[edge])
        });
        let (currents, power) = match (&e.prepared, &s.stamped[i], constraint) {
            (Prepared::Stamped(st), Some(c), _) => {
                let p = st
                    .nodes
                    .iter()
                    .zip(c)
                    .fold(C64::ZERO, |acc, (&n, &i)| acc + v[n] * i.conj());
                (ElementCurrents::Computed(c.clone()), Some(p))
            }
            // A tie has no voltage across it, whatever its current.
            (Prepared::Tie { .. }, _, Some((None, current, _))) => (
                ElementCurrents::Computed(vec![current, -current]),
                Some(C64::ZERO),
            ),
            (Prepared::Tie { .. }, _, Some((Some(reason), ..))) => {
                (ElementCurrents::Indeterminate(reason), Some(C64::ZERO))
            }
            (Prepared::Ideal { .. }, _, Some((None, current, edge))) => {
                let p = v[edge.a] * current.conj() + v[edge.b] * (-current).conj();
                (ElementCurrents::Computed(vec![current, -current]), Some(p))
            }
            (Prepared::Ideal { .. }, _, Some((Some(reason), ..))) => {
                (ElementCurrents::Indeterminate(reason), None)
            }
            _ => (
                ElementCurrents::Computed(vec![C64::ZERO, C64::ZERO]),
                Some(C64::ZERO),
            ),
        };
        results.push(ElementResult {
            id: e.id.clone(),
            currents,
            power_absorbed: power,
        });
    }
    results
}

pub(crate) fn report(asm: &AssembledNetwork, s: &Solution<'_>) -> NetworkReport {
    let results = element_results(asm, s);
    let current_scale = results
        .iter()
        .chain(s.extra)
        .filter_map(|r| match &r.currents {
            ElementCurrents::Computed(c) => Some(c),
            ElementCurrents::Indeterminate(_) => None,
        })
        .flatten()
        .fold(0.0_f64, |m, i| m.max(i.abs()));
    let kcl_max_abs = s.kcl_max_abs;
    let kcl_relative = if current_scale > 0.0 {
        kcl_max_abs / current_scale
    } else {
        kcl_max_abs
    };
    let (power_balance_abs, power_balance_relative) = if results
        .iter()
        .chain(s.extra)
        .all(|r| r.power_absorbed.is_some())
    {
        let (sum, mag) = results
            .iter()
            .chain(s.extra)
            .filter_map(|r| r.power_absorbed)
            .fold((C64::ZERO, 0.0_f64), |(s, m), p| (s + p, m + p.abs()));
        let abs = sum.abs();
        (Some(abs), Some(if mag > 0.0 { abs / mag } else { 0.0 }))
    } else {
        (None, None)
    };

    let node_voltages = asm
        .nodes
        .iter()
        .zip(&s.voltages)
        .map(|(name, &voltage)| NodeVoltage {
            node: name.clone(),
            voltage,
        })
        .collect();
    let merged_groups = asm
        .group_nodes
        .iter()
        .filter(|g| g.len() > 1)
        .map(|g| g.iter().map(|&n| asm.nodes[n].clone()).collect())
        .collect();

    NetworkReport {
        node_voltages,
        elements: results,
        residuals: Residuals {
            kcl_max_abs,
            kcl_relative,
            power_balance_abs,
            power_balance_relative,
        },
        symmetry: symmetry(s.matrix, s.unknowns),
        nonreciprocal_elements: asm.nonreciprocal_elements(),
        merged_groups,
        gauge_islands: asm.gauge_islands(),
        unknowns: s.unknowns,
        backend: match s.matrix {
            NodalMatrix::Dense(_) => BackendKind::DenseLu,
            NodalMatrix::Sparse(_) => BackendKind::SparseLdlt,
        },
        sparse_factor: s.sparse_factor,
        evidence: Color::Estimated {
            estimator: match s.matrix {
                NodalMatrix::Dense(_) => s.estimator.to_string(),
                NodalMatrix::Sparse(_) => s.estimator.replace("dense-lu", "sparse-ldlt"),
            },
            dispersion: f64::INFINITY,
        },
        domain: ResultDomain {
            model: s.model,
            predicates: s
                .predicates
                .iter()
                .map(|&p| {
                    if p == NO_FLOATING_ISLAND && !asm.island_links.is_empty() {
                        FLOATING_GAUGE_PREDICATE
                    } else {
                        p
                    }
                })
                .chain(asm.coupled_units.then_some(COUPLED_UNIT_PREDICATE))
                .collect(),
            uncertainty: UncertaintyComponents {
                numerical: UncertaintyState::RelativeEstimate(kcl_relative),
                parameter_variability: UncertaintyState::NotStated,
                measurement: UncertaintyState::NotApplicable,
                model_discrepancy: UncertaintyState::Unknown,
            },
        },
    }
}
