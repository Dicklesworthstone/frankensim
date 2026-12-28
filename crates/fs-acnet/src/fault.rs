//! Fault solves by compensation in incidence form (B-W1-ACNET-02 slice 3).
//!
//! A fault is a set of branches, each between two declared nodes: bolted
//! (an ideal connection: impedance exactly zero) or through a fault
//! impedance. With `A` the incidence of the kept branches over the unknown
//! node groups (column `j` is `e_p - e_q`; a known group's entry is
//! dropped, its voltage is held), `Z_F` their impedances and `Z_bus` the
//! inverse of the factored nodal matrix:
//!
//! ```text
//! W   = Z_bus A                               (one solve per column)
//! I_F = (Z_F + A^T W)^-1 (V_pre[p] - V_pre[q])
//! V   = V_pre - W I_F
//! ```
//!
//! `V_pre` is the network's own steady state, from the same factor. Neither
//! terminal needs to be the reference, so an L1-L2 or an L-N fault at a
//! subpanel whose neutral bar is not the reference is the same form.
//!
//! Bolted branches are canonicalized before any solve. Union-find over the
//! node groups joins each bolted branch's terminals; every known group
//! starts as its own class, holding its voltage. A bolted branch is then:
//! - across one group already (an ideal connection joins its terminals):
//!   `redundant_constraint{fault_across_ideal_connection}`; it changes
//!   nothing and is dropped;
//! - inside one class already (other bolted branches join its terminals),
//!   or between two held classes whose voltages agree: a chord,
//!   `redundant_constraint{loop}`; dropped from `A`, and the split among
//!   the loop's members is `Indeterminate(BoltedLoop)`;
//! - between two held classes whose voltages differ (across an ideal
//!   source, or between two of different EMF): a refusal,
//!   [`AcNetError::InconsistentIdealSource`];
//! - otherwise a column of `A`.
//!
//! After the solve, every current comes from the post-fault voltages: the
//! stamped elements' from their terminal laws, and the ideal constraints'
//! (the network's and the bolted branches') by KCL over their graph, as in
//! the steady state. This is one-shot compensation of the network as
//! declared, exact only when every element is fixed and linear.

use std::collections::BTreeSet;

use fs_exec::Cx;
use fs_math::c64::C64;

use crate::constraint::{Edge, EdgeKind, Forest};
use crate::rank::{self, Singular};
use crate::solve::{EMF_REL_TOL, PREDICATES, Solution, cancelled, find, report};
use crate::{
    AcNetError, ElementCurrents, ElementResult, FactoredNetwork, IndeterminateReason,
    MAX_CONDUCTORS, NetworkReport,
};

/// Method label of every fault result here.
const METHOD: &str = "compensation_incidence";
/// Fault-model label: the network as declared, taken as fixed and linear.
const FAULT_MODEL: &str = "as_declared(fixed_linear)";
/// What a fault result does not claim.
const NO_CLAIM: &str = "one-shot compensation of the network as declared, exact only if every \
                        element is fixed and linear; no time regime, decrement, arcing, source \
                        fault-model preparation or equipment duty is claimed";
/// Result-domain model of the post-fault network.
const MODEL: &str = "linear-phasor-fault-compensation-v1";
/// Evidence estimator identity of the post-fault network.
const ESTIMATOR: &str = "fs-acnet/dense-lu-compensation-v1";

/// One fault branch between two declared nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct FaultBranch {
    /// Branch identifier, unique within the fault.
    pub id: String,
    /// The node the fault current leaves the network at.
    pub from: String,
    /// The node it returns at (the reference is allowed).
    pub to: String,
    /// Fault impedance in ohms; exactly zero for a bolted branch.
    pub z_ohm: C64,
}

/// Why a fault branch is redundant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RedundantKind {
    /// It closes a loop of bolted branches (with the network's held
    /// voltages, when it joins two of them that agree).
    Loop,
    /// Its terminals are one node group of the network already.
    FaultAcrossIdealConnection,
}

/// A bolted branch dropped by canonicalization (`redundant_constraint`).
#[derive(Debug, Clone, PartialEq)]
pub struct RedundantConstraint {
    /// The branch.
    pub branch: String,
    /// Its terminals, `from` then `to`.
    pub terminals: [String; 2],
    /// Why it is redundant.
    pub kind: RedundantKind,
}

/// The current the network delivers into the fault at one terminal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TerminalCurrent {
    /// The current INTO the fault's branches at this node, in amperes.
    Computed(C64),
    /// Not determined (the terminal's share is split around a loop).
    Indeterminate(IndeterminateReason),
}

/// One terminal node of a fault.
#[derive(Debug, Clone, PartialEq)]
pub struct FaultTerminal {
    /// The node.
    pub node: String,
    /// The current into the fault there.
    pub current_into_fault: TerminalCurrent,
}

/// A solved fault.
#[derive(Debug, Clone, PartialEq)]
pub struct FaultReport {
    /// `compensation_incidence`.
    pub method: &'static str,
    /// `as_declared(fixed_linear)`.
    pub fault_model: &'static str,
    /// What the result does not claim.
    pub no_claim: &'static str,
    /// Each branch as declared: its currents into its terminals (`from`,
    /// `to`) and its absorbed power (zero for a bolted branch).
    pub branches: Vec<ElementResult>,
    /// Each distinct terminal node, in the order first named.
    pub terminals: Vec<FaultTerminal>,
    /// The bolted branches canonicalization dropped, in declared order.
    pub diagnoses: Vec<RedundantConstraint>,
    /// Independent branches kept in the incidence matrix.
    pub columns: usize,
    /// Largest branch-law residual `|V_from - V_to - Z_F I|` in volts,
    /// over every branch (a dropped one's `I` taken as zero).
    pub branch_law_max_abs: f64,
    /// The post-fault network: node voltages, every element's currents
    /// (the return-path split) and the residuals, fault branches included
    /// in KCL and the power balance.
    pub network: NetworkReport,
}

/// What canonicalization made of one branch.
#[derive(Debug, Clone, Copy)]
enum Role {
    /// Column `j` of the incidence matrix.
    Column(usize),
    /// A bolted chord, dropped from `A` but kept in the constraint graph.
    Chord,
    /// Across one node group; dropped everywhere.
    Across,
}

/// A validated branch over node indices.
struct Branch {
    from: usize,
    to: usize,
    z: C64,
    bolted: bool,
}

fn validate(
    net: &crate::AssembledNetwork,
    branches: &[FaultBranch],
) -> Result<Vec<Branch>, AcNetError> {
    if branches.len() > MAX_CONDUCTORS {
        return Err(AcNetError::TooLarge {
            what: "fault branches",
            count: branches.len(),
            limit: MAX_CONDUCTORS,
        });
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(branches.len());
    for (index, b) in branches.iter().enumerate() {
        if b.id.is_empty() {
            return Err(AcNetError::EmptyName {
                what: "fault branch",
                index,
            });
        }
        if !seen.insert(b.id.as_str()) {
            return Err(AcNetError::DuplicateElement { id: b.id.clone() });
        }
        let node = |name: &str| {
            net.node_index(name).ok_or_else(|| AcNetError::UnknownNode {
                element: b.id.clone(),
                node: name.to_string(),
            })
        };
        let (from, to) = (node(&b.from)?, node(&b.to)?);
        if from == to {
            return Err(AcNetError::DegenerateElement {
                element: b.id.clone(),
                reason: "fault branch terminals coincide",
            });
        }
        if !(b.z_ohm.re.is_finite() && b.z_ohm.im.is_finite()) {
            return Err(AcNetError::NonFinite {
                element: b.id.clone(),
                field: "z_ohm",
            });
        }
        out.push(Branch {
            from,
            to,
            z: b.z_ohm,
            bolted: b.z_ohm.re == 0.0 && b.z_ohm.im == 0.0,
        });
    }
    Ok(out)
}

/// Each branch's role, and the dropped branches' diagnoses.
fn canonicalize(
    net: &crate::AssembledNetwork,
    ids: &[FaultBranch],
    branches: &[Branch],
) -> Result<(Vec<Role>, Vec<RedundantConstraint>), AcNetError> {
    let mut parent: Vec<usize> = (0..net.known.len()).collect();
    // The held voltage of each class, at its root.
    let mut held = net.known.clone();
    let mut roles = Vec::with_capacity(branches.len());
    let mut diagnoses = Vec::new();
    let mut columns = 0;
    for (b, id) in branches.iter().zip(ids) {
        let (gp, gq) = (net.node_group[b.from], net.node_group[b.to]);
        let redundant = |kind| RedundantConstraint {
            branch: id.id.clone(),
            terminals: [id.from.clone(), id.to.clone()],
            kind,
        };
        let role = if !b.bolted {
            columns += 1;
            Role::Column(columns - 1)
        } else if gp == gq {
            diagnoses.push(redundant(RedundantKind::FaultAcrossIdealConnection));
            Role::Across
        } else {
            let (rp, rq) = (find(&mut parent, gp), find(&mut parent, gq));
            let tree = match (rp == rq, held[rp], held[rq]) {
                (true, ..) => false,
                (false, Some(a), Some(b)) => {
                    let residual = (a - b).abs();
                    if residual > EMF_REL_TOL * a.abs().max(b.abs()) {
                        return Err(AcNetError::InconsistentIdealSource {
                            element: id.id.clone(),
                            emf_residual: residual,
                        });
                    }
                    false
                }
                (false, ..) => true,
            };
            let (lo, hi) = (rp.min(rq), rp.max(rq));
            held[lo] = held[lo].or(held[hi]);
            parent[hi] = lo;
            if tree {
                columns += 1;
                Role::Column(columns - 1)
            } else {
                diagnoses.push(redundant(RedundantKind::Loop));
                Role::Chord
            }
        };
        roles.push(role);
    }
    Ok((roles, diagnoses))
}

/// [`AcNetError::FaultRankLoss`] for the singular `matrix` = `Z_F + A^T
/// Z_bus A` over the `kept` branches: its near-null fault currents name
/// their branches' terminals, and its parts are each branch's fault
/// impedance `|w_k|² z_k` and the network the fault sees, `wᴴ (A^T Z_bus A)
/// w`.
fn fault_rank_loss(
    net: &crate::AssembledNetwork,
    kept: &[&Branch],
    matrix: &[C64],
    s: Singular,
) -> AcNetError {
    let m = kept.len();
    let w: Vec<C64> = (0..m)
        .map(|k| s.mode.get(k).copied().unwrap_or(C64::ZERO))
        .collect();
    let impedances: Vec<C64> = kept
        .iter()
        .zip(&w)
        .map(|(b, &wk)| b.z.scale(wk.norm_sq()))
        .collect();
    let whole = (0..m * m).fold(C64::ZERO, |q, k| q + w[k / m].conj() * matrix[k] * w[k % m]);
    let network = impedances.iter().fold(whole, |q, &z| q - z);
    let names: Vec<(&str, C64)> = kept
        .iter()
        .zip(&w)
        .flat_map(|(b, &wk)| {
            [
                (net.nodes[b.from].as_str(), wk),
                (net.nodes[b.to].as_str(), wk),
            ]
        })
        .collect();
    AcNetError::FaultRankLoss(s.diagnose(
        names.into_iter(),
        impedances.into_iter().chain(core::iter::once(network)),
    ))
}

impl FactoredNetwork {
    /// The compensation proper: the post-fault unknowns and the current of
    /// each column (`kept`, in column order).
    fn compensate(
        &self,
        kept: &[&Branch],
        cx: &Cx<'_>,
    ) -> Result<(Vec<C64>, Vec<C64>), AcNetError> {
        let net = self.assembled();
        let n = net.unknowns();
        let m = kept.len();

        // Prefault steady state, then W = Z_bus A one column at a time.
        let mut x = net.rhs().to_vec();
        self.solve_in_place(&mut x, cx)?;
        let v_pre = self.group_voltages(&x);
        let ends = |b: &Branch| {
            (
                net.unknown_of(net.node_group[b.from]),
                net.unknown_of(net.node_group[b.to]),
            )
        };
        let mut w = Vec::with_capacity(m);
        for b in kept {
            let mut column = vec![C64::ZERO; n];
            let (p, q) = ends(b);
            if let Some(p) = p {
                column[p] = column[p] + C64::ONE;
            }
            if let Some(q) = q {
                column[q] = column[q] - C64::ONE;
            }
            self.solve_in_place(&mut column, cx)?;
            w.push(column);
        }

        // (Z_F + A^T W) I_F = A^T V_pre, over full group voltages.
        let mut matrix = vec![C64::ZERO; m * m];
        let mut i_f = vec![C64::ZERO; m];
        for (i, b) in kept.iter().enumerate() {
            let (p, q) = ends(b);
            for (j, wj) in w.iter().enumerate() {
                let at = |u: Option<usize>| u.map_or(C64::ZERO, |u| wj[u]);
                matrix[i * m + j] = at(p) - at(q);
            }
            matrix[i * m + i] = matrix[i * m + i] + b.z;
            i_f[i] = v_pre[net.node_group[b.from]] - v_pre[net.node_group[b.to]];
        }
        if m > 0 {
            let lu = rank::factor(&matrix, m, &mut || cx.is_cancel_requested())
                .map_err(cancelled)?
                .map_err(|s| fault_rank_loss(net, kept, &matrix, s))?;
            lu.solve_with_cancel(&mut i_f, || cx.is_cancel_requested())
                .map_err(cancelled)?;
        }
        if !i_f.iter().all(|i| i.re.is_finite() && i.im.is_finite()) {
            return Err(AcNetError::NonFiniteSolution);
        }
        // V = V_pre - W I_F.
        for (wj, &ij) in w.iter().zip(&i_f) {
            for (xu, &wu) in x.iter_mut().zip(wj) {
                *xu = *xu - wu * ij;
            }
        }
        Ok((x, i_f))
    }

    /// Apply the fault `branches` (at most [`MAX_CONDUCTORS`]) to this
    /// network by compensation in incidence form: the steady state and one
    /// solve per kept branch with the stored factor, then one small dense
    /// solve of `Z_F + A^T Z_bus A`. Many faults reuse one factor.
    ///
    /// # Errors
    /// - [`AcNetError::TooLarge`], [`AcNetError::EmptyName`],
    ///   [`AcNetError::DuplicateElement`], [`AcNetError::UnknownNode`],
    ///   [`AcNetError::DegenerateElement`] or [`AcNetError::NonFinite`]
    ///   for a malformed branch;
    /// - [`AcNetError::InconsistentIdealSource`] for a bolted branch
    ///   between held voltages that differ, naming the branch;
    /// - [`AcNetError::IslandCommonMode`] for a branch with one terminal in
    ///   a gauge island and the other outside it (a ground fault on an
    ///   ungrounded delta: add the branch as a network element and solve
    ///   again, which grounds the island);
    /// - [`AcNetError::FaultRankLoss`] when `Z_F + A^T Z_bus A` is
    ///   singular after canonicalization, exactly or to working precision
    ///   (its 1-norm condition estimate above [`crate::CONDITION_LIMIT`]);
    /// - [`AcNetError::NonFiniteSolution`] or [`AcNetError::Cancelled`]
    ///   (polled in every solve and before the report is built).
    pub fn fault(&self, branches: &[FaultBranch], cx: &Cx<'_>) -> Result<FaultReport, AcNetError> {
        let net = self.assembled();
        if let Some(id) = &net.induction_motor {
            return Err(crate::motor::fault_refusal(id));
        }
        let valid = validate(net, branches)?;
        // A branch inside one gauge island leaves no net current there; one
        // across an island's boundary would be returned by the gauge.
        for b in &valid {
            net.common_mode_refusal(&[net.nodes[b.from].as_str(), net.nodes[b.to].as_str()])?;
        }
        let (roles, diagnoses) = canonicalize(net, branches, &valid)?;
        let kept: Vec<&Branch> = valid
            .iter()
            .zip(&roles)
            .filter(|(_, r)| matches!(r, Role::Column(_)))
            .map(|(b, _)| b)
            .collect();
        let (x, i_f) = self.compensate(&kept, cx)?;
        let vg = self.group_voltages(&x);
        let voltages: Vec<C64> = net.node_group.iter().map(|&g| vg[g]).collect();
        let stamped = net.stamped_currents(&voltages);

        // KCL over unknown groups with the fault columns' currents, and each
        // node's draw into stamped elements and impedance branches.
        let (mut group_sum, draw) = net.stamped_draws(&stamped);
        let mut injection = draw.clone();
        for (b, &ij) in kept.iter().zip(&i_f) {
            let (gp, gq) = (net.node_group[b.from], net.node_group[b.to]);
            group_sum[gp] = group_sum[gp] + ij;
            group_sum[gq] = group_sum[gq] - ij;
            if !b.bolted {
                injection[b.from] = injection[b.from] + ij;
                injection[b.to] = injection[b.to] - ij;
            }
        }
        let kcl_max_abs = (0..group_sum.len())
            .filter(|&g| net.kcl_row(g))
            .fold(0.0_f64, |acc, g| acc.max(group_sum[g].abs()));

        let (edges, owner, edge_of) = constraint_graph(net, &valid, &roles);
        let network_edges = owner.len();
        let forest = Forest::new(net.nodes.len(), &edges, net.reference);
        let edge_current = forest.tree_currents(&edges, &injection);
        let indeterminate = forest.indeterminate();

        let (results, branch_law_max_abs) = branch_results(
            branches,
            &valid,
            &roles,
            &PostFault {
                voltages: &voltages,
                i_f: &i_f,
                edge_of: &edge_of,
                edge_current: &edge_current,
                indeterminate,
            },
        );

        let terminals = terminal_currents(
            net.reference,
            &valid,
            &results,
            &draw,
            &edges[..network_edges],
            &edge_current,
            indeterminate,
        );
        let terminals = terminals
            .into_iter()
            .map(|(node, current_into_fault)| FaultTerminal {
                node: net.nodes[node].clone(),
                current_into_fault,
            })
            .collect();

        cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
        let mut predicates = PREDICATES.to_vec();
        predicates.push("fault.fixed_linear_as_declared");
        let network = report(
            net,
            &Solution {
                voltages,
                stamped,
                edges: &edges,
                owner: &owner,
                edge_current,
                indeterminate,
                kcl_max_abs,
                matrix: net.nodal(),
                sparse_factor: self.sparse_factor(),
                unknowns: net.unknowns(),
                extra: &results,
                model: MODEL,
                estimator: ESTIMATOR,
                predicates: &predicates,
            },
        );
        Ok(FaultReport {
            method: METHOD,
            fault_model: FAULT_MODEL,
            no_claim: NO_CLAIM,
            branches: results,
            terminals,
            diagnoses,
            columns: kept.len(),
            branch_law_max_abs,
            network,
        })
    }
}

/// The post-fault constraint graph: the network's constraints (with the
/// element of each), then the bolted branches that are not across one
/// group, and each branch's edge.
fn constraint_graph(
    net: &crate::AssembledNetwork,
    valid: &[Branch],
    roles: &[Role],
) -> (Vec<Edge>, Vec<usize>, Vec<Option<usize>>) {
    let (mut edges, owner) = net.constraint_edges();
    let mut edge_of = vec![None; valid.len()];
    for (k, (b, role)) in valid.iter().zip(roles).enumerate() {
        if b.bolted && !matches!(role, Role::Across) {
            edge_of[k] = Some(edges.len());
            edges.push(Edge {
                a: b.from,
                b: b.to,
                kind: EdgeKind::Fault,
            });
        }
    }
    (edges, owner, edge_of)
}

/// The post-fault quantities a branch's result is read from.
struct PostFault<'a> {
    /// Every node's post-fault voltage.
    voltages: &'a [C64],
    /// Each column's current.
    i_f: &'a [C64],
    /// Each branch's edge in the constraint graph, if it has one.
    edge_of: &'a [Option<usize>],
    edge_current: &'a [C64],
    indeterminate: &'a [Option<IndeterminateReason>],
}

/// Each branch's currents into its terminals and absorbed power, in
/// declared order, and the largest branch-law residual in volts.
fn branch_results(
    ids: &[FaultBranch],
    valid: &[Branch],
    roles: &[Role],
    post: &PostFault<'_>,
) -> (Vec<ElementResult>, f64) {
    let mut branch_law_max_abs = 0.0_f64;
    let mut results = Vec::with_capacity(valid.len());
    for (k, (b, role)) in valid.iter().zip(roles).enumerate() {
        let across = post.voltages[b.from] - post.voltages[b.to];
        // A bolted branch has no voltage across it, so it absorbs nothing;
        // its current is KCL's over the constraint graph.
        let (currents, power, law) = match (role, post.edge_of[k]) {
            (Role::Across, _) => (
                ElementCurrents::Indeterminate(IndeterminateReason::FaultAcrossIdealConnection),
                C64::ZERO,
                across,
            ),
            (_, Some(e)) => match post.indeterminate[e] {
                None => {
                    let i = post.edge_current[e];
                    (ElementCurrents::Computed(vec![i, -i]), C64::ZERO, across)
                }
                Some(reason) => (ElementCurrents::Indeterminate(reason), C64::ZERO, across),
            },
            (Role::Column(j), None) => {
                let i = post.i_f[*j];
                (
                    ElementCurrents::Computed(vec![i, -i]),
                    across * i.conj(),
                    across - b.z * i,
                )
            }
            // Every chord has an edge; without one it is still on its loop.
            (Role::Chord, None) => (
                ElementCurrents::Indeterminate(IndeterminateReason::BoltedLoop),
                C64::ZERO,
                across,
            ),
        };
        branch_law_max_abs = branch_law_max_abs.max(law.abs());
        results.push(ElementResult {
            id: ids[k].id.clone(),
            currents,
            power_absorbed: Some(power),
        });
    }
    (results, branch_law_max_abs)
}

/// The current into the fault at each distinct terminal node, in the
/// order first named: the sum over its branches when all are determined;
/// else, away from the reference, KCL over everything else at the node
/// (its stamped draw and the network's constraints there, when those are
/// determined); at the reference, minus the sum over the other terminals.
fn terminal_currents(
    reference: usize,
    branches: &[Branch],
    results: &[ElementResult],
    draw: &[C64],
    network_edges: &[Edge],
    edge_current: &[C64],
    indeterminate: &[Option<IndeterminateReason>],
) -> Vec<(usize, TerminalCurrent)> {
    let mut order: Vec<usize> = Vec::new();
    for b in branches {
        for t in [b.from, b.to] {
            if !order.contains(&t) {
                order.push(t);
            }
        }
    }
    let direct = |t: usize| -> Result<C64, IndeterminateReason> {
        let mut sum = C64::ZERO;
        for (b, r) in branches.iter().zip(results) {
            let sign = if b.from == t {
                0
            } else if b.to == t {
                1
            } else {
                continue;
            };
            match &r.currents {
                ElementCurrents::Computed(c) => sum = sum + c[sign],
                ElementCurrents::Indeterminate(reason) => return Err(*reason),
            }
        }
        Ok(sum)
    };
    let complement = |t: usize| -> Option<C64> {
        let mut sum = draw[t];
        for (e, edge) in network_edges.iter().enumerate() {
            let into = if edge.a == t {
                edge_current[e]
            } else if edge.b == t {
                -edge_current[e]
            } else {
                continue;
            };
            indeterminate[e].is_none().then_some(())?;
            sum = sum + into;
        }
        Some(-sum)
    };
    let mut out: Vec<(usize, TerminalCurrent)> = order
        .iter()
        .map(|&t| {
            let current = match direct(t) {
                Ok(i) => TerminalCurrent::Computed(i),
                Err(IndeterminateReason::FaultAcrossIdealConnection) => {
                    TerminalCurrent::Indeterminate(IndeterminateReason::FaultAcrossIdealConnection)
                }
                Err(reason) if t == reference => TerminalCurrent::Indeterminate(reason),
                Err(reason) => complement(t).map_or(
                    TerminalCurrent::Indeterminate(reason),
                    TerminalCurrent::Computed,
                ),
            };
            (t, current)
        })
        .collect();
    // The fault's branches carry no net current: the reference's share is
    // minus the others', when they are all determined.
    if let Some(at) = out.iter().position(|&(t, c)| {
        t == reference
            && matches!(
                c,
                TerminalCurrent::Indeterminate(IndeterminateReason::BoltedLoop)
            )
    }) {
        let others = out.iter().filter(|&&(t, _)| t != reference).try_fold(
            C64::ZERO,
            |acc, &(_, c)| match c {
                TerminalCurrent::Computed(i) => Some(acc + i),
                TerminalCurrent::Indeterminate(_) => None,
            },
        );
        if let Some(sum) = others {
            out[at].1 = TerminalCurrent::Computed(-sum);
        }
    }
    out
}
