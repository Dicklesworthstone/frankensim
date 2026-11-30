//! Validation, exact ideal-connection merging, nodal assembly and the dense
//! complex-LU solve.
//!
//! Every element reduces to one terminal law over its terminal node groups,
//! `I_into = Y_term * V - J`. Kirchhoff's current law at a node group is
//! `sum I_into = 0`, so the assembled system is `Y V = J`; known group
//! voltages (the reference and ideal-source groups) move to the right-hand
//! side.

use std::collections::BTreeMap;

use fs_evidence::Color;
use fs_exec::Cx;
use fs_la::eigen_complex::{LuComplexError, lu_complex_with_cancel};
use fs_math::c64::C64;

use crate::{
    AcNetError, BackendKind, DENSE_N_MAX, ElementCurrents, ElementKind, ElementResult,
    IndeterminateReason, MAX_CONDUCTORS, MAX_ELEMENTS, MAX_NODES, NetworkReport, NetworkSpec,
    NodeVoltage, PhasorConvention, Residuals, ResultDomain, Symmetry, UncertaintyComponents,
    UncertaintyState,
};

/// Relative asymmetry below which the assembled matrix is complex symmetric.
const SYMMETRY_REL_TOL: f64 = 1e-12;
/// Relative EMF difference below which two ideal constraints on one group agree.
const EMF_REL_TOL: f64 = 1e-12;
/// Evidence estimator identity.
const ESTIMATOR: &str = "fs-acnet/dense-lu-nodal-v1";
/// Result-domain model name.
const MODEL: &str = "linear-phasor-nodal-v1";
/// Validity predicates every successful solve has checked.
const PREDICATES: [&str; 5] = [
    "convention.rms_plus_jwt",
    "elements.linear_single_frequency",
    "topology.every_node_connected",
    "topology.no_floating_island",
    "ideal.constraints_consistent",
];

/// One element's terminal law over its terminal groups:
/// `I_into[t] = sum_u y[t][u] V[groups[u]] - j[t]`.
#[derive(Debug, Clone)]
struct Stamp {
    groups: Vec<usize>,
    /// `t x t`, row-major.
    y: Vec<C64>,
    j: Vec<C64>,
    /// Terminal `t` has an admittance path to the reference inside the element.
    grounded: Vec<bool>,
}

#[derive(Debug, Clone)]
enum Prepared {
    Stamped(Stamp),
    Ideal { pos: usize, neg: usize },
    Merged,
    Open,
}

#[derive(Debug, Clone)]
struct PreparedElement {
    id: String,
    prepared: Prepared,
}

/// A validated, merged and assembled network: the linear system the solve
/// factors. Exposed so conformance tests can inspect the assembly.
#[derive(Debug, Clone)]
pub struct AssembledNetwork {
    nodes: Vec<String>,
    node_group: Vec<usize>,
    group_nodes: Vec<Vec<usize>>,
    known: Vec<Option<C64>>,
    holders: Vec<usize>,
    unknown_of_group: Vec<Option<usize>>,
    elements: Vec<PreparedElement>,
    y_uu: Vec<C64>,
    rhs: Vec<C64>,
}

impl AssembledNetwork {
    /// Number of unknown node groups.
    #[must_use]
    pub fn unknowns(&self) -> usize {
        self.rhs.len()
    }

    /// The reduced nodal admittance matrix over unknown groups (row-major).
    #[must_use]
    pub fn matrix(&self) -> &[C64] {
        &self.y_uu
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
fn find(parent: &mut [usize], mut x: usize) -> usize {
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
fn invert(z: &[C64], k: usize) -> Option<Vec<C64>> {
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
        let row_grounded = shunt_half.is_some_and(|s| (0..k).any(|c| !is_zero(s[r * k + c])));
        grounded[r] = row_grounded;
        grounded[k + r] = row_grounded;
    }
    Ok(Resolved::Series { nodes, y, grounded })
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
/// Any [`AcNetError`] except `Cancelled` and `NumericalRankLoss`.
#[allow(clippy::too_many_lines)]
pub fn assemble(spec: &NetworkSpec) -> Result<AssembledNetwork, AcNetError> {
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
        let r = resolve(&e.id, &e.kind, &index)?;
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

    // Known voltages: the reference holds its group at 0 V and counts as one
    // ideal holder; each ideal source holds its positive group.
    let mut known: Vec<Option<C64>> = vec![None; groups];
    let mut holders = vec![0usize; groups];
    known[ref_group] = Some(C64::ZERO);
    holders[ref_group] = 1;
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
        holders[g] += 1;
    }

    let mut unknown_of_group = vec![None; groups];
    let mut unknowns = 0;
    for g in 0..groups {
        if known[g].is_none() {
            unknown_of_group[g] = Some(unknowns);
            unknowns += 1;
        }
    }
    if unknowns > DENSE_N_MAX {
        return Err(AcNetError::TooLarge {
            what: "unknown node groups for the dense backend",
            count: unknowns,
            limit: DENSE_N_MAX,
        });
    }

    let elements: Vec<PreparedElement> = resolved
        .into_iter()
        .map(|(id, r)| {
            let prepared = match r {
                Resolved::TwoTerminal { a, b, y, j } => Prepared::Stamped(Stamp {
                    groups: vec![node_group[a], node_group[b]],
                    y: vec![y, -y, -y, y],
                    j: vec![j, -j],
                    grounded: vec![false, false],
                }),
                Resolved::Series { nodes, y, grounded } => Prepared::Stamped(Stamp {
                    groups: nodes.iter().map(|&n| node_group[n]).collect(),
                    j: vec![C64::ZERO; nodes.len()],
                    y,
                    grounded,
                }),
                Resolved::Ideal { pos, neg, .. } => Prepared::Ideal {
                    pos: node_group[pos],
                    neg: node_group[neg],
                },
                Resolved::Tie { .. } => Prepared::Merged,
                Resolved::Open => Prepared::Open,
            };
            PreparedElement { id, prepared }
        })
        .collect();

    check_islands(&elements, &known, &group_nodes, &nodes, ref_group)?;

    let mut y_uu = vec![C64::ZERO; unknowns * unknowns];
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
                    y_uu[ur * unknowns + uc] = y_uu[ur * unknowns + uc] + v;
                } else {
                    let vk = known[gc].unwrap_or(C64::ZERO);
                    rhs[ur] = rhs[ur] - v * vk;
                }
            }
        }
    }

    Ok(AssembledNetwork {
        nodes,
        node_group,
        group_nodes,
        known,
        holders,
        unknown_of_group,
        elements,
        y_uu,
        rhs,
    })
}

/// Every unknown group must reach a known group through element admittance.
fn check_islands(
    elements: &[PreparedElement],
    known: &[Option<C64>],
    group_nodes: &[Vec<usize>],
    nodes: &[String],
    ref_group: usize,
) -> Result<(), AcNetError> {
    let groups = known.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); groups];
    for e in elements {
        let Prepared::Stamped(s) = &e.prepared else {
            continue;
        };
        let t = s.groups.len();
        for r in 0..t {
            if s.grounded[r] {
                adj[s.groups[r]].push(ref_group);
                adj[ref_group].push(s.groups[r]);
            }
            for c in 0..t {
                if r != c && !is_zero(s.y[r * t + c]) && s.groups[r] != s.groups[c] {
                    adj[s.groups[r]].push(s.groups[c]);
                }
            }
        }
    }
    let mut seen = vec![false; groups];
    let mut stack: Vec<usize> = (0..groups).filter(|&g| known[g].is_some()).collect();
    for &g in &stack {
        seen[g] = true;
    }
    while let Some(g) = stack.pop() {
        for &h in &adj[g] {
            if !seen[h] {
                seen[h] = true;
                stack.push(h);
            }
        }
    }
    let mut island: Vec<String> = (0..groups)
        .filter(|&g| !seen[g])
        .flat_map(|g| group_nodes[g].iter().map(|&n| nodes[n].clone()))
        .collect();
    if island.is_empty() {
        return Ok(());
    }
    island.sort_unstable();
    Err(AcNetError::FloatingIsland { nodes: island })
}

fn lu_error(e: LuComplexError) -> AcNetError {
    match e {
        LuComplexError::Cancelled => AcNetError::Cancelled,
        LuComplexError::Singular { index } => AcNetError::NumericalRankLoss { pivot_index: index },
    }
}

fn symmetry(y: &[C64], n: usize) -> Symmetry {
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

/// Solve the linear steady state of `spec`.
///
/// # Errors
/// Any [`AcNetError`]. Cancellation is polled before assembly, inside the
/// factorization and solve, and before the report is built.
#[allow(clippy::too_many_lines)]
pub fn solve(spec: &NetworkSpec, cx: &Cx<'_>) -> Result<NetworkReport, AcNetError> {
    cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
    let asm = assemble(spec)?;
    let n = asm.unknowns();
    let mut x = asm.rhs.clone();
    if n > 0 {
        let lu =
            lu_complex_with_cancel(&asm.y_uu, n, || cx.is_cancel_requested()).map_err(lu_error)?;
        lu.solve_with_cancel(&mut x, || cx.is_cancel_requested())
            .map_err(lu_error)?;
    }
    if !x.iter().all(|&v| finite(v)) {
        return Err(AcNetError::NonFiniteSolution);
    }
    cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;

    let groups = asm.known.len();
    let vg: Vec<C64> = (0..groups)
        .map(|g| match asm.unknown_of_group[g] {
            Some(u) => x[u],
            None => asm.known[g].unwrap_or(C64::ZERO),
        })
        .collect();

    // Stamped terminal currents and per-group KCL sums.
    let mut group_sum = vec![C64::ZERO; groups];
    let mut stamped: Vec<Option<Vec<C64>>> = Vec::with_capacity(asm.elements.len());
    for e in &asm.elements {
        let Prepared::Stamped(s) = &e.prepared else {
            stamped.push(None);
            continue;
        };
        let t = s.groups.len();
        let currents: Vec<C64> = (0..t)
            .map(|r| (0..t).fold(-s.j[r], |acc, c| acc + s.y[r * t + c] * vg[s.groups[c]]))
            .collect();
        for (r, &i) in currents.iter().enumerate() {
            group_sum[s.groups[r]] = group_sum[s.groups[r]] + i;
        }
        stamped.push(Some(currents));
    }

    let mut results = Vec::with_capacity(asm.elements.len());
    let mut current_scale = 0.0_f64;
    for (e, st) in asm.elements.iter().zip(stamped) {
        let (currents, power) = match (&e.prepared, st) {
            (Prepared::Stamped(s), Some(c)) => {
                let p = s
                    .groups
                    .iter()
                    .zip(&c)
                    .fold(C64::ZERO, |acc, (&g, &i)| acc + vg[g] * i.conj());
                (ElementCurrents::Computed(c), Some(p))
            }
            (Prepared::Ideal { pos, neg }, _) if asm.holders[*pos] == 1 => {
                let i_pos = -group_sum[*pos];
                let p = vg[*pos] * i_pos.conj() + vg[*neg] * (-i_pos).conj();
                (ElementCurrents::Computed(vec![i_pos, -i_pos]), Some(p))
            }
            (Prepared::Ideal { .. }, _) => (
                ElementCurrents::Indeterminate(IndeterminateReason::ParallelIdealSources),
                None,
            ),
            (Prepared::Merged, _) => (
                ElementCurrents::Indeterminate(IndeterminateReason::MergedIdealConnection),
                Some(C64::ZERO),
            ),
            (Prepared::Open | Prepared::Stamped(_), _) => (
                ElementCurrents::Computed(vec![C64::ZERO, C64::ZERO]),
                Some(C64::ZERO),
            ),
        };
        if let ElementCurrents::Computed(c) = &currents {
            current_scale = c.iter().fold(current_scale, |m, v| m.max(v.abs()));
        }
        results.push(ElementResult {
            id: e.id.clone(),
            currents,
            power_absorbed: power,
        });
    }

    let kcl_max_abs = (0..groups)
        .filter(|&g| asm.unknown_of_group[g].is_some())
        .fold(0.0_f64, |m, g| m.max(group_sum[g].abs()));
    let kcl_relative = if current_scale > 0.0 {
        kcl_max_abs / current_scale
    } else {
        kcl_max_abs
    };
    let (power_balance_abs, power_balance_relative) =
        if results.iter().all(|r| r.power_absorbed.is_some()) {
            let (sum, mag) = results
                .iter()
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
        .enumerate()
        .map(|(i, name)| NodeVoltage {
            node: name.clone(),
            voltage: vg[asm.node_group[i]],
        })
        .collect();
    let merged_groups = asm
        .group_nodes
        .iter()
        .filter(|g| g.len() > 1)
        .map(|g| g.iter().map(|&n| asm.nodes[n].clone()).collect())
        .collect();
    cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;

    Ok(NetworkReport {
        node_voltages,
        elements: results,
        residuals: Residuals {
            kcl_max_abs,
            kcl_relative,
            power_balance_abs,
            power_balance_relative,
        },
        symmetry: symmetry(&asm.y_uu, n),
        merged_groups,
        unknowns: n,
        backend: BackendKind::DenseLu,
        evidence: Color::Estimated {
            estimator: ESTIMATOR.to_string(),
            dispersion: f64::INFINITY,
        },
        domain: ResultDomain {
            model: MODEL,
            predicates: PREDICATES.to_vec(),
            uncertainty: UncertaintyComponents {
                numerical: UncertaintyState::RelativeEstimate(kcl_relative),
                parameter_variability: UncertaintyState::NotStated,
                measurement: UncertaintyState::NotApplicable,
                model_discrepancy: UncertaintyState::Unknown,
            },
        },
    })
}
