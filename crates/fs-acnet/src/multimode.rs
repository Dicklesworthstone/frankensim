//! The multimode fault peak, `peak_multimode` (FE §6.3.1, Counterexample E;
//! B-W1-ACNET-14).
//!
//! A fault fed through branches of unequal X/R has one offset per loop, each
//! with its own time constant. The single-branch factor of
//! [`crate::peak_equivalent_xr`] can then be far too low (App. B.16: 26.6 %).
//! This module computes the peak of the linear R–L network itself.
//!
//! **Network.** Every element is one or more branches with constant `R` and
//! `L = X / ω`, mutual terms included. A coupled unit is one branch per
//! winding, tied by its ampere-turn balance, with its core loss and its
//! magnetizing reactance as two further branches across their winding. The
//! declared network is in its own steady state until every fault branch
//! closes at once. A loop basis `i = N y` of the currents Kirchhoff's current
//! law allows gives, with `x = ωt`,
//!
//! `NᵀRN·y + NᵀXN·y' = −Nᵀe·exp(jx)`.
//!
//! **Decay rates.** The plan's pencil `R v = λ L v` needs `L` positive
//! definite, which a loop of resistances alone is not. The same modes are
//! those of `NᵀXN·v = ν·Nᵀ(R + X)N·v`, whose right side is positive definite
//! in every loop that has an impedance, with `λ = ω(1 − ν)/ν`. They come from
//! a Cholesky factor of `Nᵀ(R + X)N` and [`fs_la::eigen::jacobi_eigh`]; each
//! rate is then the quotient of the mode's own `vᵀRv` and `vᵀXv`. Both lie in
//! `[0, 1]`, so no offset grows or oscillates.
//!
//! **Closing angle.** All sources share the closing angle `α`. A current is
//! `√2·Re(Z(x)·exp(jα))` with `Z(x) = S·exp(jx) + Σ T_k·exp(−d_k·x)`, so its
//! largest value over `α` is `√2·|Z(x)|`, reached at `α = −arg Z(x)`. At
//! `x = 0` that is the current before the fault.
//!
//! **Time.** `|Z(x)|` is searched from the instant of closing on by
//! branch and bound. A cell of half-width `r` about `m` holds no value above
//! any of
//! - its left end's sum of magnitudes;
//! - `√(|Z|² + |(|Z|²)'|·r + (B₁² + B₀B₂)·r²)` at `m`, with `B_j` the left
//!   end's bound of the `j`-th derivative;
//! - `|S| + |Σ T_k·exp(−d_k·m)| + r·Σ |T_k|·d_k·exp(−d_k·a)`, which lets one
//!   cell cover many periods of a slow offset.
//!
//! Cells are halved until none can exceed the largest value found by more
//! than the stated relative gap. Everything after the last cell is bounded by
//! the magnitudes that remain there, so the bound covers all later time. When
//! the evaluations run out first, the result carries the wider gap it did
//! reach.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, SQRT_2};

use fs_exec::Cx;
use fs_la::eigen::{MAX_EIGEN_WORK_ELEMENTS, admit_jacobi_eigh, jacobi_eigh};
use fs_la::factor::{Cholesky, FactorRunError, cholesky_cancellable};
use fs_math::c64::C64;
use fs_math::det;

use crate::coupled::min_eigenvalue;
use crate::{
    AcNetError, ElementCurrents, ElementKind, FaultBranch, FaultReport, IndeterminateReason,
    NetworkReport, NetworkSpec, TerminalCurrent, factor,
};

/// What [`peak_multimode`] is, and what it leaves out.
pub const PEAK_MULTIMODE_DOMAIN: &str = "peak_multimode: the largest instantaneous current from the instant of closing on, over every closing angle shared by all sources, when the declared network leaves its own steady state as all fault branches close at once; a linear network of constant R and L (each reactance over the angular frequency), every source holding its magnitude and relative phase; no AC decrement, current limit, capacitance, core saturation, arc or protective-device action";

/// The extremum method [`MultimodePeak`] states.
pub const PEAK_MULTIMODE_METHOD: &str = "bounded_search{time_grid_refined}";

/// The largest disagreement, relative to the largest current of the faulted
/// network, between this module's steady state and the compensation solve's.
/// A wider one refuses the result ([`AcNetError::MultimodeInconsistent`]).
pub const MULTIMODE_STEADY_TOLERANCE: f64 = 1e-8;

/// The smallest relative gap that can be asked for: rounding of the search's
/// own sums is below it.
pub const MIN_MULTIMODE_GAP: f64 = 1e-12;

/// A mode's `vᵀRv` or `vᵀXv`, out of their sum of 1, at or below which it
/// counts as zero: an offset that does not decay, or a loop with no
/// inductance.
const PART_FLOOR: f64 = 1e-12;

/// A mode's part below minus this is a network that is not passive.
const PASSIVE_TOLERANCE: f64 = 1e-8;

/// Relative asymmetry of a series matrix above which it is not reciprocal.
const RECIPROCAL_TOLERANCE: f64 = 1e-12;

/// The smallest pivot of the loop elimination, whose rows have entries of
/// magnitude at most 1.
const PIVOT_FLOOR: f64 = 1e-10;

/// The limits of the calculation, every one stated by the caller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultimodeControls {
    /// The most independent loops (states) to take. The dense eigensolver's
    /// own cap also applies. Its work grows with the cube of this number, and
    /// it does not poll for cancellation.
    pub max_states: usize,
    /// The most evaluations of `|Z(x)|` for one current.
    pub max_evaluations: usize,
    /// The relative gap to close between the peak found and its bound, in
    /// `[1e-12, 0.1]`.
    pub relative_gap: f64,
}

/// Why a network is outside `peak_multimode`'s domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultimodeCause {
    /// A ZIP load: its current is not linear in its voltage.
    NonlinearLoad,
    /// A current-limited source: its limit acts inside the transient.
    CurrentLimitedSource,
    /// An induction motor's steady-state circuit: its rotor flux decays
    /// inside the transient.
    InductionMotor,
    /// A current source, which no loop's voltage balance contains.
    CurrentSource,
    /// Shunt admittance at a series element's ends.
    ShuntAdmittance,
    /// A negative reactance, which is a capacitor and not an inductance.
    CapacitiveReactance,
    /// A negative resistance.
    NegativeResistance,
    /// A series matrix that differs from its transpose.
    NotReciprocal,
    /// A resistance or reactance matrix with a negative eigenvalue: some
    /// currents would gain energy.
    NotPassive,
    /// More independent loops than the stated or the eigensolver's cap.
    StateCount {
        /// The loops found.
        states: usize,
        /// The cap that refused them.
        limit: usize,
    },
}

/// A network outside the domain. Nothing was computed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultimodeOutOfRange {
    /// The first element, in sorted id order, or the first fault branch that
    /// causes it; `None` when no one element does.
    pub element: Option<String>,
    /// Why.
    pub cause: MultimodeCause,
}

/// The peak of one current.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurrentPeak {
    /// Its symmetrical RMS value after the fault, in amperes.
    pub sym_rms_a: f64,
    /// Its RMS value before the fault, in amperes.
    pub prefault_rms_a: f64,
    /// The largest instantaneous value found, in amperes.
    pub peak_a: f64,
    /// No instantaneous value at any time or closing angle is above this, in
    /// amperes, up to `steady_residual_a`.
    pub peak_bound_a: f64,
    /// `peak_a / (√2·sym_rms_a)`; `None` for a current whose steady value
    /// is zero.
    pub factor: Option<f64>,
    /// When the peak occurs, in seconds after closing. Zero is the instant
    /// of closing, where the current is still the one before the fault.
    pub time_s: f64,
    /// The closing angle of the peak in `(−π, π]`: the angle added to every
    /// source's stated phase at the instant of closing.
    pub closing_angle_rad: f64,
    /// `√2` times the difference between the steady value here and the
    /// compensation solve's, in amperes.
    pub steady_residual_a: f64,
    /// Evaluations of `|Z(x)|` spent.
    pub evaluations: usize,
}

impl CurrentPeak {
    /// The numerical uncertainty of `peak_a`, relative to it: the search's
    /// remaining gap plus the steady value's residual. `None` for a current
    /// that is always zero.
    #[must_use]
    pub fn numerical_relative(&self) -> Option<f64> {
        (self.peak_a > 0.0)
            .then(|| (self.peak_bound_a - self.peak_a + self.steady_residual_a) / self.peak_a)
    }
}

/// One current's peak, or why it has none.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PeakCurrent {
    /// The peak.
    Computed(CurrentPeak),
    /// Kirchhoff's laws leave the current's share of a loop of ideal
    /// connections free, as in the phasor solution.
    Indeterminate(IndeterminateReason),
}

/// The peaks of one element's or fault branch's terminal currents.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementPeaks {
    /// Its id.
    pub id: String,
    /// The current into it at each terminal, in terminal order.
    pub currents: Vec<PeakCurrent>,
}

/// The peak of the current into the fault at one node: that phase conductor's
/// fault current.
#[derive(Debug, Clone, PartialEq)]
pub struct TerminalPeak {
    /// The node.
    pub node: String,
    /// The current into the fault there.
    pub current_into_fault: PeakCurrent,
}

/// The multimode peaks of one fault. Each current has its own closing angle
/// and time.
#[derive(Debug, Clone, PartialEq)]
pub struct MultimodePeak {
    /// [`PEAK_MULTIMODE_METHOD`].
    pub method: &'static str,
    /// [`PEAK_MULTIMODE_DOMAIN`].
    pub domain: &'static str,
    /// Independent loops of the faulted network.
    pub states: usize,
    /// The decay rate of the slowest offset, per second; zero for one that
    /// does not decay, `None` without an inductive loop.
    pub slowest_decay_per_s: Option<f64>,
    /// The largest difference from the compensation solve's steady state,
    /// relative to its largest current.
    pub steady_residual_relative: f64,
    /// The current into the fault at each of its nodes, in the order first
    /// named.
    pub terminals: Vec<TerminalPeak>,
    /// Each fault branch, in declared order.
    pub branches: Vec<ElementPeaks>,
    /// Each element, in sorted id order.
    pub elements: Vec<ElementPeaks>,
}

/// What [`peak_multimode`] returns.
#[derive(Debug, Clone, PartialEq)]
pub enum MultimodeOutcome {
    /// The peaks.
    Computed(Box<MultimodePeak>),
    /// The network is outside the domain.
    OutOfRange(MultimodeOutOfRange),
}

/// The multimode peak of the `fault` on `spec` (module docs). For a prepared
/// fault, `spec` is [`crate::PreparedFault::network`].
///
/// # Errors
/// - [`AcNetError::BadMultimodeControls`] for controls out of range;
/// - any error of [`crate::factor`], [`crate::FactoredNetwork::solve`] or
///   [`crate::FactoredNetwork::fault`] on the network and the fault;
/// - [`AcNetError::TooLarge`] when the dense loop elimination exceeds
///   fs-la's dense work cap;
/// - [`AcNetError::MultimodeInconsistent`] when the steady state here and the
///   compensation solve's differ beyond [`MULTIMODE_STEADY_TOLERANCE`];
/// - [`AcNetError::Cancelled`], polled in the solves, the elimination and the
///   factor and between currents.
pub fn peak_multimode(
    spec: &NetworkSpec,
    fault: &[FaultBranch],
    controls: &MultimodeControls,
    cx: &Cx<'_>,
) -> Result<MultimodeOutcome, AcNetError> {
    check_controls(controls)?;
    let mut order: Vec<usize> = (0..spec.elements.len()).collect();
    order.sort_by(|&a, &b| spec.elements[a].id.cmp(&spec.elements[b].id));
    let outside = |element: Option<&str>, cause| {
        Ok(MultimodeOutcome::OutOfRange(MultimodeOutOfRange {
            element: element.map(str::to_string),
            cause,
        }))
    };
    for &i in &order {
        let e = &spec.elements[i];
        if let Some(cause) = element_cause(&e.id, &e.kind) {
            return outside(Some(&e.id), cause);
        }
    }
    let network = factor(spec, cx)?;
    let before = network.solve(cx)?;
    let after = network.fault(fault, cx)?;
    for b in fault {
        if let Some(cause) = scalar_cause(b.z_ohm) {
            return outside(Some(&b.id), cause);
        }
    }

    let mut circuit = Circuit::new(spec, &before);
    let mut element_rows = Vec::with_capacity(order.len());
    for &i in &order {
        element_rows.push(circuit.element(&spec.elements[i].id, &spec.elements[i].kind)?);
    }
    let fault_rows: Vec<Vec<Row>> = fault.iter().map(|b| circuit.fault_branch(b)).collect();
    let loops = match circuit.loops(controls.max_states, cx)? {
        Ok(loops) => loops,
        Err(cause) => return outside(None, cause),
    };
    let Some(modes) = Modes::new(&circuit, &loops, cx)? else {
        return outside(
            Circuit::not_passive(spec, &order),
            MultimodeCause::NotPassive,
        );
    };
    measure(
        &Study {
            spec,
            fault,
            controls,
            modes: &modes,
        },
        &order,
        &element_rows,
        &fault_rows,
        &after,
        cx,
    )
    .map(|peak| MultimodeOutcome::Computed(Box::new(peak)))
}

fn check_controls(c: &MultimodeControls) -> Result<(), AcNetError> {
    let bad = |reason| Err(AcNetError::BadMultimodeControls { reason });
    if c.max_states == 0 {
        return bad("max_states must be at least 1");
    }
    if c.max_evaluations == 0 {
        return bad("max_evaluations must be at least 1");
    }
    if !(c.relative_gap >= MIN_MULTIMODE_GAP && c.relative_gap <= 0.1) {
        return bad("relative_gap must be from 1e-12 to 0.1");
    }
    Ok(())
}

/// Why one impedance is not a resistance and an inductance.
fn scalar_cause(z: C64) -> Option<MultimodeCause> {
    if z.im < 0.0 {
        Some(MultimodeCause::CapacitiveReactance)
    } else if z.re < 0.0 {
        Some(MultimodeCause::NegativeResistance)
    } else {
        None
    }
}

/// Why an element is outside the domain, from the element alone.
fn element_cause(id: &str, kind: &ElementKind) -> Option<MultimodeCause> {
    match kind {
        ElementKind::Impedance { z, .. } | ElementKind::TheveninSource { z, .. } => {
            scalar_cause(*z)
        }
        ElementKind::Series { z, shunt_half, .. } => {
            if shunt_half.iter().flatten().any(|y| y.abs() != 0.0) {
                return Some(MultimodeCause::ShuntAdmittance);
            }
            series_cause(z)
        }
        ElementKind::CoupledUnit(unit) => unit
            .passivity(id)
            .is_ok_and(|p| !p.passive())
            .then_some(MultimodeCause::NotPassive),
        ElementKind::CurrentSource { .. } => Some(MultimodeCause::CurrentSource),
        ElementKind::ZipLoad { .. } => Some(MultimodeCause::NonlinearLoad),
        ElementKind::CurrentLimitedSource { .. } => Some(MultimodeCause::CurrentLimitedSource),
        ElementKind::InductionMotor(_) => Some(MultimodeCause::InductionMotor),
        ElementKind::IdealSource { .. }
        | ElementKind::IdealConnection { .. }
        | ElementKind::StepRegulator(_)
        | ElementKind::Switch { .. } => None,
    }
}

/// A malformed matrix is left for the assembly to refuse.
fn series_cause(z: &[C64]) -> Option<MultimodeCause> {
    let k = z.len().isqrt();
    if k * k != z.len() {
        return None;
    }
    if let Some(cause) = (0..k).find_map(|i| scalar_cause(z[i * k + i])) {
        return Some(cause);
    }
    let scale = z.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    (0..k * k)
        .any(|p| (z[p] - z[(p % k) * k + p / k]).abs() > RECIPROCAL_TOLERANCE * scale)
        .then_some(MultimodeCause::NotReciprocal)
}

/// A current as a signed sum of branch currents.
type Row = Vec<(usize, f64)>;

fn negated(row: &Row) -> Row {
    row.iter().map(|&(b, s)| (b, -s)).collect()
}

/// The network's branches. A branch's current flows from its first node
/// through it to its second, and `v_first − v_second = emf + Σ z·i`.
struct Circuit<'a> {
    before: &'a NetworkReport,
    /// Each element's terminal currents before the fault.
    currents: BTreeMap<&'a str, &'a ElementCurrents>,
    node: BTreeMap<&'a str, usize>,
    reference: usize,
    ends: Vec<(usize, usize)>,
    emf: Vec<C64>,
    /// Current before the fault; zero where it has no impedance to act on.
    start: Vec<C64>,
    /// A branch with no impedance of its own.
    ideal: Vec<bool>,
    /// Own impedance magnitude, `R + X`, which orders the elimination.
    weight: Vec<f64>,
    /// `(row, column, r, x)` of every nonzero impedance entry, in ohms.
    z: Vec<(usize, usize, f64, f64)>,
    /// Each core's ampere-turn balance over its winding branches.
    turns: Vec<Row>,
}

impl<'a> Circuit<'a> {
    fn new(spec: &'a NetworkSpec, before: &'a NetworkReport) -> Self {
        let node: BTreeMap<&str, usize> = spec
            .nodes
            .iter()
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .enumerate()
            .map(|(i, n)| (n, i))
            .collect();
        Self {
            before,
            currents: before
                .elements
                .iter()
                .map(|e| (e.id.as_str(), &e.currents))
                .collect(),
            reference: node[spec.reference.as_str()],
            node,
            ends: Vec::new(),
            emf: Vec::new(),
            start: Vec::new(),
            ideal: Vec::new(),
            weight: Vec::new(),
            z: Vec::new(),
            turns: Vec::new(),
        }
    }

    /// One branch without its impedance.
    fn branch(&mut self, a: &str, b: &str, emf: C64, start: C64) -> usize {
        self.ends.push((self.node[a], self.node[b]));
        self.emf.push(emf);
        self.start.push(start);
        self.ideal.push(true);
        self.weight.push(0.0);
        self.ends.len() - 1
    }

    fn impedance(&mut self, row: usize, column: usize, z: C64) {
        if z.re != 0.0 || z.im != 0.0 {
            self.z.push((row, column, z.re, z.im));
        }
        if row == column {
            self.ideal[row] = false;
            self.weight[row] = z.re + z.im;
        }
    }

    /// The element's current before the fault at terminal `t`. Every
    /// element with an impedance has one.
    fn prior(&self, id: &str, t: usize) -> C64 {
        match self.currents.get(id) {
            Some(ElementCurrents::Computed(c)) => c.get(t).copied().unwrap_or(C64::ZERO),
            _ => C64::ZERO,
        }
    }

    fn voltage(&self, node: &str) -> C64 {
        self.before
            .node_voltages
            .iter()
            .find(|v| v.node == node)
            .map_or(C64::ZERO, |v| v.voltage)
    }

    /// Add the element's branches; its terminal currents as rows.
    fn element(&mut self, id: &str, kind: &ElementKind) -> Result<Vec<Row>, AcNetError> {
        let two = |b: usize| vec![vec![(b, 1.0)], vec![(b, -1.0)]];
        Ok(match kind {
            ElementKind::Impedance { a, b, z } => {
                let k = self.branch(a, b, C64::ZERO, self.prior(id, 0));
                self.impedance(k, k, *z);
                two(k)
            }
            ElementKind::TheveninSource { pos, neg, emf, z } => {
                let k = self.branch(pos, neg, *emf, self.prior(id, 0));
                self.impedance(k, k, *z);
                two(k)
            }
            ElementKind::IdealSource { pos, neg, emf } => {
                two(self.branch(pos, neg, *emf, C64::ZERO))
            }
            ElementKind::IdealConnection { a, b } | ElementKind::Switch { a, b, closed: true } => {
                two(self.branch(a, b, C64::ZERO, C64::ZERO))
            }
            ElementKind::Switch { closed: false, .. } => vec![Vec::new(), Vec::new()],
            ElementKind::Series { from, to, z, .. } => {
                let k = from.len();
                let first = self.ends.len();
                for (i, (a, b)) in from.iter().zip(to).enumerate() {
                    self.branch(a, b, C64::ZERO, self.prior(id, i));
                }
                for (p, &v) in z.iter().enumerate() {
                    self.impedance(first + p / k, first + p % k, v);
                }
                let ahead: Vec<Row> = (0..k).map(|i| vec![(first + i, 1.0)]).collect();
                let back = ahead.iter().map(negated).collect::<Vec<_>>();
                [ahead, back].concat()
            }
            ElementKind::CoupledUnit(unit) => {
                let model = unit.winding_branches(id)?;
                let n = unit.windings.len();
                let first = self.ends.len();
                let across: Vec<C64> = unit
                    .windings
                    .iter()
                    .map(|w| self.voltage(&w.pos) - self.voltage(&w.neg))
                    .collect();
                for (w, winding) in unit.windings.iter().enumerate() {
                    let shunt = model
                        .magnetizing
                        .filter(|&(m, _)| m == w)
                        .map_or(C64::ZERO, |(_, y)| y * across[w]);
                    let start = self.prior(id, 2 * w) - shunt;
                    self.branch(&winding.pos, &winding.neg, C64::ZERO, start);
                }
                for (p, &v) in model.z.iter().enumerate() {
                    self.impedance(first + p / n, first + p % n, v);
                }
                let largest = model.volts.iter().fold(0.0_f64, |m, &v| m.max(v));
                self.turns.push(
                    model
                        .volts
                        .iter()
                        .enumerate()
                        .map(|(w, &v)| (first + w, v / largest))
                        .collect(),
                );
                let mut rows: Vec<Row> = (0..n).map(|w| vec![(first + w, 1.0)]).collect();
                if let Some((w, y)) = model.magnetizing {
                    let winding = &unit.windings[w];
                    // Core loss and magnetizing reactance side by side.
                    for (admittance, z) in [
                        (C64::new(y.re, 0.0), C64::new(1.0 / y.re, 0.0)),
                        (C64::new(0.0, y.im), C64::new(0.0, -1.0 / y.im)),
                    ] {
                        if admittance.abs() > 0.0 {
                            let start = admittance * across[w];
                            let k = self.branch(&winding.pos, &winding.neg, C64::ZERO, start);
                            self.impedance(k, k, z);
                            rows[w].push((k, 1.0));
                        }
                    }
                }
                rows.iter().flat_map(|r| [r.clone(), negated(r)]).collect()
            }
            ElementKind::StepRegulator(r) => {
                // Two windings of `1 : ratio` turns, `z` in the load one.
                let source = self.branch(&r.source, &r.common, C64::ZERO, self.prior(id, 0));
                let load = self.branch(&r.load, &r.common, C64::ZERO, self.prior(id, 1));
                self.impedance(load, load, r.z_ohm);
                self.turns.push(vec![(source, 1.0), (load, r.ratio())]);
                vec![
                    vec![(source, 1.0)],
                    vec![(load, 1.0)],
                    vec![(source, -1.0), (load, -1.0)],
                ]
            }
            // `element_cause` has refused these.
            ElementKind::CurrentSource { .. }
            | ElementKind::ZipLoad { .. }
            | ElementKind::CurrentLimitedSource { .. }
            | ElementKind::InductionMotor(_) => {
                return Err(AcNetError::NonlinearElement {
                    element: id.to_string(),
                });
            }
        })
    }

    fn fault_branch(&mut self, b: &FaultBranch) -> Vec<Row> {
        let k = self.branch(&b.from, &b.to, C64::ZERO, C64::ZERO);
        if b.z_ohm.abs() != 0.0 {
            self.impedance(k, k, b.z_ohm);
        }
        vec![vec![(k, 1.0)], vec![(k, -1.0)]]
    }

    /// The loop basis, or the state count's refusal. Gauss-Jordan elimination
    /// of Kirchhoff's current law and the ampere-turn balances, taking the
    /// branches of least impedance as the tree, so that each loop's own
    /// branch is the largest impedance in it. An ideal branch that closes a
    /// loop of ideal branches carries no determined current; its share is
    /// taken as zero.
    fn loops(
        &self,
        max_states: usize,
        cx: &Cx<'_>,
    ) -> Result<Result<Loops, MultimodeCause>, AcNetError> {
        let m = self.ends.len();
        let nodes = self.node.len();
        let rows = nodes + self.turns.len();
        let entries = rows.saturating_mul(m);
        if entries > MAX_EIGEN_WORK_ELEMENTS {
            return Err(AcNetError::TooLarge {
                what: "entries of the multimode loop elimination",
                count: entries,
                limit: MAX_EIGEN_WORK_ELEMENTS,
            });
        }
        let mut a = vec![0.0; entries];
        for (k, &(p, q)) in self.ends.iter().enumerate() {
            // The reference's row is minus the sum of the others.
            for (n, sign) in [(p, 1.0), (q, -1.0)] {
                if n != self.reference {
                    a[n * m + k] += sign;
                }
            }
        }
        for (t, row) in self.turns.iter().enumerate() {
            for &(k, v) in row {
                a[(nodes + t) * m + k] = v;
            }
        }
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&p, &q| {
            (self.ideal[q].cmp(&self.ideal[p]))
                .then(self.weight[p].total_cmp(&self.weight[q]))
                .then(p.cmp(&q))
        });
        let mut unused = vec![true; rows];
        let mut tree: Vec<(usize, usize)> = Vec::new();
        let mut chords = Vec::new();
        for &c in &order {
            cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
            let mut best = (PIVOT_FLOOR, None);
            for r in (0..rows).filter(|&r| unused[r]) {
                let size = a[r * m + c].abs();
                if size > best.0 {
                    best = (size, Some(r));
                }
            }
            let Some(r) = best.1 else {
                if !self.ideal[c] {
                    chords.push(c);
                }
                continue;
            };
            unused[r] = false;
            tree.push((c, r));
            let pivot = a[r * m + c];
            let row: Vec<f64> = a[r * m..(r + 1) * m].iter().map(|v| v / pivot).collect();
            for (other, line) in a.chunks_exact_mut(m).enumerate() {
                let f = line[c];
                if other != r && f != 0.0 {
                    for (v, &p) in line.iter_mut().zip(&row) {
                        *v -= f * p;
                    }
                    line[c] = 0.0;
                }
            }
            a[r * m..(r + 1) * m].copy_from_slice(&row);
        }
        chords.sort_unstable();
        let q = chords.len();
        if q > max_states {
            return Ok(Err(MultimodeCause::StateCount {
                states: q,
                limit: max_states,
            }));
        }
        if admit_jacobi_eigh(q).is_err() {
            return Ok(Err(MultimodeCause::StateCount {
                states: q,
                limit: (MAX_EIGEN_WORK_ELEMENTS / 4).isqrt(),
            }));
        }
        let mut n = vec![0.0; m * q];
        for (j, &c) in chords.iter().enumerate() {
            n[c * q + j] = 1.0;
            for &(b, r) in &tree {
                n[b * q + j] = -a[r * m + c];
            }
        }
        Ok(Ok(Loops { q, n }))
    }

    /// `(R·M, X·M)` for a matrix with one row per branch.
    fn apply(&self, m: &[f64], q: usize) -> (Vec<f64>, Vec<f64>) {
        let (mut rm, mut xm) = (vec![0.0; m.len()], vec![0.0; m.len()]);
        for &(i, j, r, x) in &self.z {
            for k in 0..q {
                let v = m[j * q + k];
                rm[i * q + k] += r * v;
                xm[i * q + k] += x * v;
            }
        }
        (rm, xm)
    }

    /// The first series matrix with a part that is not positive
    /// semidefinite.
    fn not_passive(spec: &'a NetworkSpec, order: &[usize]) -> Option<&'a str> {
        order.iter().map(|&i| &spec.elements[i]).find_map(|e| {
            let ElementKind::Series { z, from, .. } = &e.kind else {
                return None;
            };
            let negative = |part: fn(&C64) -> f64| {
                let m: Vec<f64> = z.iter().map(part).collect();
                let scale = m.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                min_eigenvalue(m, from.len()) < -RECIPROCAL_TOLERANCE * scale
            };
            (negative(|v| v.re) || negative(|v| v.im)).then_some(e.id.as_str())
        })
    }
}

/// A basis of the branch currents Kirchhoff's current law allows, one column
/// per independent loop.
struct Loops {
    q: usize,
    n: Vec<f64>,
}

/// The faulted network's modes, scaled so that `vᵀ(R + X)v = 1`.
struct Modes {
    q: usize,
    /// Branch currents of each mode, one column per mode.
    v: Vec<f64>,
    /// Each mode's steady amplitude.
    steady: Vec<C64>,
    /// Each mode's amplitude at the instant of closing.
    start: Vec<C64>,
    /// Each mode's decay per radian of `x`.
    decay: Vec<f64>,
}

impl Modes {
    /// `None` when some loop current would gain energy.
    fn new(c: &Circuit<'_>, loops: &Loops, cx: &Cx<'_>) -> Result<Option<Self>, AcNetError> {
        let (q, n) = (loops.q, &loops.n);
        if q == 0 {
            return Ok(Some(Self {
                q,
                v: Vec::new(),
                steady: Vec::new(),
                start: Vec::new(),
                decay: Vec::new(),
            }));
        }
        let (rn, xn) = c.apply(n, q);
        let (mut s, mut x) = (vec![0.0; q * q], vec![0.0; q * q]);
        for ((n, rn), xn) in n
            .chunks_exact(q)
            .zip(rn.chunks_exact(q))
            .zip(xn.chunks_exact(q))
        {
            for i in (0..q).filter(|&i| n[i] != 0.0) {
                for j in 0..q {
                    s[i * q + j] += n[i] * (rn[j] + xn[j]);
                    x[i * q + j] += n[i] * xn[j];
                }
            }
        }
        // Each loop scaled to a unit diagonal.
        let mut scale = Vec::with_capacity(q);
        for i in 0..q {
            let d = s[i * q + i];
            if !(d > 0.0 && d.is_finite()) {
                return Ok(None);
            }
            scale.push(1.0 / det::sqrt(d));
        }
        for i in 0..q {
            for j in 0..q {
                s[i * q + j] *= scale[i] * scale[j];
                x[i * q + j] *= scale[i] * scale[j];
            }
        }
        let l = match cholesky_cancellable(&s, q, || cx.checkpoint().is_err()) {
            Ok(l) => l,
            Err(FactorRunError::Cancelled) => return Err(AcNetError::Cancelled),
            Err(FactorRunError::Factor(_)) => return Ok(None),
        };
        // L⁻¹ X L⁻ᵀ, made exactly symmetric.
        forward(&l, &mut x, q);
        transpose(&mut x, q);
        forward(&l, &mut x, q);
        for i in 0..q {
            for j in 0..i {
                let mean = 0.5 * (x[i * q + j] + x[j * q + i]);
                x[i * q + j] = mean;
                x[j * q + i] = mean;
            }
        }
        cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
        let (_, mut u) = jacobi_eigh(&x, q);
        cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
        backward(&l, &mut u, q);
        for (row, &d) in u.chunks_exact_mut(q).zip(&scale) {
            for v in row {
                *v *= d;
            }
        }
        let mut v = vec![0.0; n.len()];
        for (out, n) in v.chunks_exact_mut(q).zip(n.chunks_exact(q)) {
            for (&f, u) in n.iter().zip(u.chunks_exact(q)).filter(|(f, _)| **f != 0.0) {
                for (o, &u) in out.iter_mut().zip(u) {
                    *o += f * u;
                }
            }
        }
        Ok(Self::parts(c, q, v))
    }

    /// Each mode's rate and amplitudes from its own branch currents.
    fn parts(c: &Circuit<'_>, q: usize, v: Vec<f64>) -> Option<Self> {
        let (rv, xv) = c.apply(&v, q);
        let (mut r, mut x) = (vec![0.0; q], vec![0.0; q]);
        let (mut drive, mut start) = (vec![C64::ZERO; q], vec![C64::ZERO; q]);
        for b in 0..c.ends.len() {
            for k in 0..q {
                let i = b * q + k;
                r[k] += v[i] * rv[i];
                x[k] += v[i] * xv[i];
                drive[k] = drive[k] - c.emf[b].scale(v[i]);
                start[k] = start[k] + c.start[b].scale(rv[i] + xv[i]);
            }
        }
        let mut decay = Vec::with_capacity(q);
        for k in 0..q {
            if !(r[k] >= -PASSIVE_TOLERANCE && x[k] >= -PASSIVE_TOLERANCE) {
                return None;
            }
            decay.push(if r[k] <= PART_FLOOR {
                0.0
            } else {
                r[k] / x[k].max(PART_FLOOR)
            });
        }
        let steady = (0..q)
            .map(|k| drive[k] * C64::new(r[k].max(0.0), x[k].max(0.0)).recip())
            .collect();
        Some(Self {
            q,
            v,
            steady,
            start,
            decay,
        })
    }

    /// The transient of one current.
    fn transient(&self, row: &Row) -> Transient {
        let mut t = Transient {
            steady: C64::ZERO,
            constant: C64::ZERO,
            offsets: Vec::new(),
            dropped: 0.0,
        };
        for k in 0..self.q {
            let w: f64 = row.iter().map(|&(b, s)| s * self.v[b * self.q + k]).sum();
            if w == 0.0 {
                continue;
            }
            t.steady = t.steady + self.steady[k].scale(w);
            let offset = (self.start[k] - self.steady[k]).scale(w);
            if self.decay[k] == 0.0 {
                t.constant = t.constant + offset;
            } else {
                t.offsets.push((offset, self.decay[k]));
            }
        }
        // Offsets lost in the rounding of the sum are kept in the bound only.
        let total: f64 = t.offsets.iter().map(|(w, _)| w.abs()).sum();
        let floor =
            1e-17 * (total + t.constant.abs() + t.steady.abs()) / t.offsets.len().max(1) as f64;
        t.offsets.retain(|(w, _)| {
            let keep = w.abs() > floor;
            if !keep {
                t.dropped += w.abs();
            }
            keep
        });
        t
    }
}

/// `M ← L⁻¹ M`, by rows.
fn forward(l: &Cholesky, m: &mut [f64], q: usize) {
    for i in 0..q {
        let (above, rest) = m.split_at_mut(i * q);
        let row = &mut rest[..q];
        for (j, above) in above.chunks_exact(q).enumerate() {
            let f = l.l(i, j);
            if f != 0.0 {
                for (v, &a) in row.iter_mut().zip(above) {
                    *v -= f * a;
                }
            }
        }
        let d = l.l(i, i);
        for v in row {
            *v /= d;
        }
    }
}

/// `M ← L⁻ᵀ M`, by rows.
fn backward(l: &Cholesky, m: &mut [f64], q: usize) {
    for i in (0..q).rev() {
        let (head, below) = m.split_at_mut((i + 1) * q);
        let row = &mut head[i * q..];
        for (j, below) in below.chunks_exact(q).enumerate() {
            let f = l.l(i + 1 + j, i);
            if f != 0.0 {
                for (v, &b) in row.iter_mut().zip(below) {
                    *v -= f * b;
                }
            }
        }
        let d = l.l(i, i);
        for v in row {
            *v /= d;
        }
    }
}

fn transpose(m: &mut [f64], q: usize) {
    for i in 0..q {
        for j in 0..i {
            m.swap(i * q + j, j * q + i);
        }
    }
}

/// One current's `Z(x) = steady·exp(jx) + constant + Σ w·exp(−d·x)`.
struct Transient {
    steady: C64,
    constant: C64,
    offsets: Vec<(C64, f64)>,
    dropped: f64,
}

/// The magnitudes that bound `Z` and its derivatives from some `x` on.
#[derive(Clone, Copy)]
struct Envelope {
    /// `|constant| + Σ |w|·exp(−d·x)`.
    offsets: f64,
    /// The same sum with one and two factors `d`.
    first: f64,
    second: f64,
}

/// The largest `|Z|` found, where, and what no later or earlier value
/// exceeds.
struct Found {
    value: f64,
    x: f64,
    at: C64,
    bound: f64,
    evaluations: usize,
}

impl Transient {
    /// `Z(x)`, its derivative, and its offsets' sum.
    fn at(&self, x: f64) -> (C64, C64, C64) {
        let (sin, cos) = det::sin_cos(x);
        let turning = self.steady * C64::new(cos, sin);
        let (mut offset, mut slope) = (self.constant, C64::ZERO);
        for &(w, d) in &self.offsets {
            let term = w.scale(det::exp(-d * x));
            offset = offset + term;
            slope = slope - term.scale(d);
        }
        let turned = C64::new(-turning.im, turning.re);
        (turning + offset, turned + slope, offset)
    }

    fn envelope(&self, x: f64) -> Envelope {
        let mut e = Envelope {
            offsets: self.constant.abs() + self.dropped,
            first: 0.0,
            second: 0.0,
        };
        for &(w, d) in &self.offsets {
            let term = w.abs() * det::exp(-d * x);
            e.offsets += term;
            e.first += term * d;
            e.second += term * d * d;
        }
        e
    }

    /// The branch-and-bound search of the module docs.
    fn search(&self, controls: &MultimodeControls) -> Found {
        let steady = self.steady.abs();
        let start = self.at(0.0).0;
        let mut found = Found {
            value: start.abs(),
            x: 0.0,
            at: start,
            bound: start.abs(),
            evaluations: 1,
        };
        let met = |bound: f64, value: f64| bound <= value * (1.0 + controls.relative_gap);
        // The first period sampled evenly, so that the cells below are
        // compared with nearly the peak from the start.
        for i in 1..=64 {
            if found.evaluations < controls.max_evaluations {
                self.try_at(2.0 * PI * f64::from(i) / 64.0, &mut found);
            }
        }
        let mut bound = 0.0_f64;
        let mut begin = 0.0;
        // Each block of cells is as long as everything before it. By the
        // last, every offset that decays at all is gone.
        for block in 0..64 {
            let end = if block == 0 { 2.0 * PI } else { 2.0 * begin };
            let mut cells = vec![(begin, end)];
            while let Some((a, b)) = cells.pop() {
                let e = self.envelope(a);
                let crude = steady + e.offsets;
                if met(crude, found.value) || found.evaluations >= controls.max_evaluations {
                    bound = bound.max(crude);
                    continue;
                }
                let (mid, r) = (0.5 * (a + b), 0.5 * (b - a));
                let (z, dz, offset) = self.try_at(mid, &mut found);
                let slope = 2.0 * (z.re * dz.re + z.im * dz.im).abs();
                let (first, second) = (steady + e.first, steady + e.second);
                let taylor = z.norm_sq() + slope * r + (first * first + crude * second) * r * r;
                let slow = steady + offset.abs() + self.dropped + e.first * r;
                let cell = crude.min(det::sqrt(taylor) + self.dropped).min(slow);
                if met(cell, found.value) || mid <= a || mid >= b {
                    bound = bound.max(cell);
                } else {
                    cells.push((mid, b));
                    cells.push((a, mid));
                }
            }
            begin = end;
            let tail = steady + self.envelope(end).offsets;
            if met(tail, found.value) || found.evaluations >= controls.max_evaluations {
                bound = bound.max(tail);
                break;
            }
        }
        // Rounding of the sums themselves.
        let rounding = 1.0 + 4.0 * f64::EPSILON * (self.offsets.len() as f64 + 4.0);
        found.bound = found.value.max(bound) * rounding;
        found
    }

    /// `Z`, its derivative and its offsets at `x`, kept when it is the
    /// largest so far.
    fn try_at(&self, x: f64, found: &mut Found) -> (C64, C64, C64) {
        let (z, dz, offset) = self.at(x);
        found.evaluations += 1;
        let value = z.abs();
        if value > found.value {
            (found.value, found.x, found.at) = (value, x, z);
        }
        (z, dz, offset)
    }
}

/// What every current of one fault is measured with.
struct Study<'a> {
    spec: &'a NetworkSpec,
    fault: &'a [FaultBranch],
    controls: &'a MultimodeControls,
    modes: &'a Modes,
}

impl Study<'_> {
    /// The peak of the current `row`, whose steady value by compensation is
    /// `phasor`, and the difference between the two steady values.
    fn peak(&self, row: &Row, phasor: C64) -> (CurrentPeak, f64) {
        let t = self.modes.transient(row);
        let found = t.search(self.controls);
        let sym = t.steady.abs();
        let residual = (t.steady - phasor).abs();
        let peak = CurrentPeak {
            sym_rms_a: sym,
            prefault_rms_a: t.at(0.0).0.abs(),
            peak_a: SQRT_2 * found.value,
            peak_bound_a: SQRT_2 * found.bound,
            factor: (sym > 0.0).then(|| found.value / sym),
            time_s: found.x / (2.0 * PI * self.spec.frequency_hz),
            closing_angle_rad: if found.value > 0.0 {
                det::atan2(-found.at.im, found.at.re)
            } else {
                0.0
            },
            steady_residual_a: SQRT_2 * residual,
            evaluations: found.evaluations,
        };
        (peak, residual)
    }

    /// The peaks of one element's terminals.
    fn element(
        &self,
        id: &str,
        rows: &[Row],
        phasors: &ElementCurrents,
        residual: &mut f64,
    ) -> ElementPeaks {
        let mut currents: Vec<PeakCurrent> = Vec::with_capacity(rows.len());
        for (t, row) in rows.iter().enumerate() {
            let current = match phasors {
                ElementCurrents::Indeterminate(reason) => PeakCurrent::Indeterminate(*reason),
                ElementCurrents::Computed(c) => {
                    // The far end of a two-ended branch has the same peak,
                    // half a turn away.
                    let twin = (0..t).find(|&o| rows[o] == negated(row));
                    if let Some(PeakCurrent::Computed(p)) = twin.map(|o| currents[o]) {
                        PeakCurrent::Computed(opposite(p))
                    } else {
                        let (peak, off) = self.peak(row, c.get(t).copied().unwrap_or(C64::ZERO));
                        *residual = residual.max(off);
                        PeakCurrent::Computed(peak)
                    }
                }
            };
            currents.push(current);
        }
        ElementPeaks {
            id: id.to_string(),
            currents,
        }
    }
}

/// The peak of the negated current: every value half a turn away.
fn opposite(p: CurrentPeak) -> CurrentPeak {
    let turned = if p.closing_angle_rad > 0.0 {
        p.closing_angle_rad - PI
    } else {
        p.closing_angle_rad + PI
    };
    CurrentPeak {
        closing_angle_rad: if p.peak_a > 0.0 { turned } else { 0.0 },
        ..p
    }
}

fn measure(
    study: &Study<'_>,
    order: &[usize],
    element_rows: &[Vec<Row>],
    fault_rows: &[Vec<Row>],
    after: &FaultReport,
    cx: &Cx<'_>,
) -> Result<MultimodePeak, AcNetError> {
    let missing = ElementCurrents::Computed(Vec::new());
    let phasors: BTreeMap<&str, &ElementCurrents> = after
        .network
        .elements
        .iter()
        .map(|e| (e.id.as_str(), &e.currents))
        .collect();
    let mut residual = 0.0_f64;
    let mut elements = Vec::with_capacity(order.len());
    for (&i, rows) in order.iter().zip(element_rows) {
        cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
        let id = study.spec.elements[i].id.as_str();
        let phasor = phasors.get(id).copied().unwrap_or(&missing);
        elements.push(study.element(id, rows, phasor, &mut residual));
    }
    let mut branches = Vec::with_capacity(study.fault.len());
    for ((b, rows), r) in study.fault.iter().zip(fault_rows).zip(&after.branches) {
        cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
        branches.push(study.element(&b.id, rows, &r.currents, &mut residual));
    }
    let mut terminals = Vec::with_capacity(after.terminals.len());
    for t in &after.terminals {
        cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
        let current_into_fault = match t.current_into_fault {
            TerminalCurrent::Indeterminate(reason) => PeakCurrent::Indeterminate(reason),
            TerminalCurrent::Computed(phasor) => {
                let mut row = Row::new();
                for (b, rows) in study.fault.iter().zip(fault_rows) {
                    for (node, r) in [&b.from, &b.to].into_iter().zip(rows) {
                        if *node == t.node {
                            row.extend_from_slice(r);
                        }
                    }
                }
                let (peak, off) = study.peak(&row, phasor);
                residual = residual.max(off);
                PeakCurrent::Computed(peak)
            }
        };
        terminals.push(TerminalPeak {
            node: t.node.clone(),
            current_into_fault,
        });
    }
    let largest = after
        .network
        .elements
        .iter()
        .chain(&after.branches)
        .filter_map(|e| match &e.currents {
            ElementCurrents::Computed(c) => Some(c),
            ElementCurrents::Indeterminate(_) => None,
        })
        .flatten()
        .fold(0.0_f64, |m, i| m.max(i.abs()));
    let relative = if largest > 0.0 {
        residual / largest
    } else {
        residual
    };
    if !(relative <= MULTIMODE_STEADY_TOLERANCE) {
        return Err(AcNetError::MultimodeInconsistent { relative });
    }
    let omega = 2.0 * PI * study.spec.frequency_hz;
    let slowest = study
        .modes
        .decay
        .iter()
        .copied()
        .filter(|&d| d < 1.0 / PART_FLOOR * 0.5)
        .min_by(f64::total_cmp);
    Ok(MultimodePeak {
        method: PEAK_MULTIMODE_METHOD,
        domain: PEAK_MULTIMODE_DOMAIN,
        states: study.modes.q,
        slowest_decay_per_s: slowest.map(|d| d * omega),
        steady_residual_relative: relative,
        terminals,
        branches,
        elements,
    })
}
