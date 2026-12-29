//! What a network's switching leaves behind (FE B-W1-ACNET-05, plan §6.3.1
//! "Islanded solves"): the node sets no source reaches, with what "zero"
//! covers there and what their capacitors held, and the energized islands
//! with no path to the reference, with the likely cause.
//!
//! The steady solve already gives every voltage and current
//! ([`crate::solve`], [`crate::solve_nonlinear`]). [`island_report`] adds
//! what a zero, or a voltage relative to a gauge node, does not say. Four
//! questions stay apart (R07): whether a source is connected (this module's
//! node sets), which node the solve pins ([`GaugeIsland`]), whether any
//! modelled path ties a set to the reference (`gauges` here), and what was
//! stored when the switches moved ([`StoredEnergy`]).
//!
//! A phasor steady state discharges nothing. A de-energized set that holds a
//! capacitor therefore carries the energy it held before the switching, from
//! the caller's solve of the network in that state, or names that solve as
//! the missing input. When it discharges is a transient question.
//!
//! The energy is of the capacitances the elements state, in the steady cycle.
//! A coil in the same impedance as its capacitor leaves only their net
//! reactance stated, and the capacitor itself then held more. A direct
//! voltage that still earlier switching left on nodes which only capacitors
//! reach is in no steady cycle. Nor is what the opening itself adds: poles
//! clear one after another, each at its own current zero.

use crate::solve::{row_sum, structure};
use crate::{AcNetError, ElementKind, NetworkReport, NetworkSpec};
use fs_math::c64::C64;

/// What a de-energized set's zero voltages and currents account for.
pub const COUPLING_INCLUDED: [&str; 2] = ["conduction", "coupling_within_declared_elements"];

/// What they do not: a voltage induced through any of these is not claimed
/// to be zero.
pub const COUPLING_EXCLUDED: [&str; 3] = [
    "undeclared_capacitive_coupling_to_energized_circuits",
    "undeclared_inductive_coupling_to_energized_circuits",
    "stored_energy",
];

/// The energy the capacitors of a de-energized set held when the switches
/// moved.
#[derive(Debug, Clone, PartialEq)]
pub enum StoredEnergy {
    /// No declared element of the set has capacitance.
    NoCapacitance,
    /// They held energy, which the steady solve does not discharge.
    Present {
        /// Their ids, sorted.
        elements: Vec<String>,
        /// The largest energy they held together at one instant of the
        /// steady cycle before the switching, in joules, in the stated
        /// capacitances. It is no upper bound on what stayed behind: the
        /// poles of a switch clear at successive current zeros, which leaves
        /// twice as much in an ungrounded three-phase bank.
        prefault_energy_j: f64,
    },
    /// The energy needs an input the caller did not give.
    NotComputed {
        /// `prefault_state`: the solve of the network before the switching,
        /// or of a state before that when these had no voltage across them
        /// in it. `element_capacitance`: a load that absorbs negative vars
        /// states none, and it is not worked out for conductors coupled by
        /// reactances that are not all coils, or by susceptances that are
        /// neither all coils nor all capacitors. Such capacitors have to be
        /// elements of their own.
        missing_input: &'static str,
        /// The ids that need it, sorted.
        elements: Vec<String>,
    },
}

/// A node set no source reaches, conductively or through any declared
/// element's coupling. Its steady voltages and currents are zero within
/// [`COUPLING_INCLUDED`], and nothing is claimed outside it.
#[derive(Debug, Clone, PartialEq)]
pub struct DeEnergizedIsland {
    /// Its nodes, sorted. Nodes tied to the reference are in no set.
    pub nodes: Vec<String>,
    /// The gauge node of each part of it with no path to the reference,
    /// sorted; empty when every node has one.
    pub gauges: Vec<String>,
    /// Open switches with one terminal in the set and the other outside it,
    /// sorted.
    pub open_switches: Vec<String>,
    /// What its capacitors held.
    pub stored_energy: StoredEnergy,
}

/// Why an energized island probably has no path to the reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LikelyCause {
    /// These open switches join it to nodes outside it (ids, sorted).
    OpenSwitch(Vec<String>),
    /// No switch does: the sources and coupled units with a terminal in it
    /// (ids, sorted) feed a system that no declared element bonds.
    NoBond(Vec<String>),
}

impl LikelyCause {
    /// The cause's stable name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::OpenSwitch(_) => "open_switch",
            Self::NoBond(_) => "no_bond",
        }
    }

    /// The elements it names.
    #[must_use]
    pub fn elements(&self) -> &[String] {
        match self {
            Self::OpenSwitch(ids) | Self::NoBond(ids) => ids,
        }
    }
}

/// An energized island with no path to the reference (the plan's
/// `ungrounded_subnetwork{island, likely_cause}`). It is a finding beside the
/// gauge-fixed solve, not a refusal: differences of its voltages, its
/// currents and its powers are computed, and a quantity against the reference
/// lacks an earth reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UngroundedSubnetwork {
    /// Its gauge node.
    pub gauge: String,
    /// Its nodes, sorted.
    pub nodes: Vec<String>,
    /// Why it probably has no path.
    pub likely_cause: LikelyCause,
}

/// Both kinds of island of one network, each sorted by first node.
#[derive(Debug, Clone, PartialEq)]
pub struct IslandReport {
    /// The sets no source reaches.
    pub de_energized: Vec<DeEnergizedIsland>,
    /// The energized islands with no path to the reference.
    pub ungrounded: Vec<UngroundedSubnetwork>,
}

fn is_source(kind: &ElementKind) -> bool {
    matches!(
        kind,
        ElementKind::TheveninSource { .. }
            | ElementKind::IdealSource { .. }
            | ElementKind::CurrentSource { .. }
            | ElementKind::CurrentLimitedSource { .. }
    )
}

/// The open switches of `spec` with exactly one terminal in `inside`.
fn open_switches(spec: &NetworkSpec, inside: &[String]) -> Vec<String> {
    let within = |n: &String| inside.binary_search(n).is_ok();
    let mut ids: Vec<String> = spec
        .elements
        .iter()
        .filter(|e| {
            matches!(&e.kind, ElementKind::Switch { a, b, closed: false } if within(a) != within(b))
        })
        .map(|e| e.id.clone())
        .collect();
    ids.sort_unstable();
    ids
}

/// The capacitors of a set before the switching: `v^T C v / 2` at the angle
/// `t` of the cycle is `(hermitian + Re(bilinear e^{2jt})) / 2` for RMS
/// phasors `v`, so its largest value is `(hermitian + |bilinear|) / 2`.
#[derive(Default)]
struct Charge {
    hermitian: f64,
    bilinear: C64,
}

impl Charge {
    /// The capacitance `farad` between the voltages `p` and `q`.
    fn add(&mut self, farad: f64, p: C64, q: C64) {
        self.hermitian += farad * (p.conj() * q).re;
        self.bilinear = self.bilinear + p * q * C64::new(farad, 0.0);
    }

    fn join(&mut self, other: &Self) {
        self.hermitian += other.hermitian;
        self.bilinear = self.bilinear + other.bilinear;
    }

    fn largest(&self) -> f64 {
        0.5 * (self.hermitian + self.bilinear.abs())
    }
}

/// Part of the network's highest voltage up to which a capacitor counts as
/// having had none across it: a solve leaves rounding there.
const NO_VOLTAGE: f64 = 1e-9;

/// What one conductor of an element holds charge in, or several that the
/// element couples. Conductors it does not couple are apart, because a
/// switching can leave them in different sets.
struct Store<'a> {
    nodes: Vec<&'a str>,
    held: Held,
}

enum Held {
    /// The net negative reactance between the two nodes, as one capacitor.
    Series(C64),
    /// The susceptance in siemens from one of the nodes to another, or to the
    /// reference.
    Shunt(Vec<(f64, usize, Option<usize>)>),
    /// Vars, or reactances that are not of coils alone: no capacitance.
    Unstated,
}

impl Store<'_> {
    /// Its charge at the node voltages `v`, and the energy it would hold with
    /// `NO_VOLTAGE` of `top` across each of its capacitances.
    fn charge(&self, v: &[C64], omega: f64, top: f64) -> (Charge, f64) {
        let mut charge = Charge::default();
        let mut farads = 0.0;
        match &self.held {
            Held::Series(z) => {
                // The capacitor's own voltage: the current times its -j|X|.
                let own = (v[0] - v[1]) / *z * C64::new(0.0, z.im);
                farads = 1.0 / (omega * -z.im);
                charge.add(farads, own, own);
            }
            Held::Shunt(capacitors) => {
                for &(b, p, q) in capacitors {
                    let across = v[p] - q.map_or(C64::ZERO, |q| v[q]);
                    charge.add(b / omega, across, across);
                    farads += b.abs() / omega;
                }
            }
            Held::Unstated => {}
        }
        (charge, farads * (NO_VOLTAGE * top).powi(2))
    }
}

/// The conductors `among` those of the `n x n` matrix `m`, in the groups it
/// couples without the others.
fn coupled(m: &[C64], n: usize, among: &[usize]) -> Vec<Vec<usize>> {
    let mut group: Vec<usize> = (0..n).collect();
    for (i, &r) in among.iter().enumerate() {
        for &s in &among[..i] {
            if m[r * n + s] != C64::ZERO || m[s * n + r] != C64::ZERO {
                let (keep, old) = (group[r].min(group[s]), group[r].max(group[s]));
                for g in group.iter_mut().filter(|g| **g == old) {
                    *g = keep;
                }
            }
        }
    }
    let of = |k: usize| {
        let of_k = among.iter().filter(|&&i| group[i] == k);
        of_k.copied().collect::<Vec<_>>()
    };
    (0..n).map(of).filter(|g| !g.is_empty()).collect()
}

/// The capacitors of the `n x n` shunt matrix `y` that touch the conductors
/// `group`: to the reference, to each other and to the conductors `bonded`.
/// Nodes are positions in `group` followed by `bonded`.
fn capacitors(
    y: &[C64],
    n: usize,
    group: &[usize],
    bonded: &[usize],
) -> Vec<(f64, usize, Option<usize>)> {
    let b = |r: usize, s: usize| f64::midpoint(y[r * n + s].im, y[s * n + r].im);
    let mut out = Vec::new();
    for (i, &r) in group.iter().enumerate() {
        out.push((row_sum((0..n).map(|s| b(r, s))), i, None));
        for (j, &s) in group.iter().chain(bonded).enumerate().skip(i + 1) {
            out.push((-b(r, s), i, Some(j)));
        }
    }
    out
}

/// Whether `v^T m v >= 0` for every `v`, up to rounding: the pivots of
/// Gaussian elimination on the symmetric part of the `n x n` matrix `m`.
fn semidefinite(m: &[f64], n: usize) -> bool {
    let mut a: Vec<f64> = (0..n * n)
        .map(|i| f64::midpoint(m[i], m[i % n * n + i / n]))
        .collect();
    let largest = (0..n).map(|k| a[k * (n + 1)].abs()).fold(0.0, f64::max);
    let near = 1e-12 * largest;
    for k in 0..n {
        let pivot = a[k * (n + 1)];
        if pivot <= near {
            if pivot < -near || (k + 1..n).any(|r| a[r * n + k].abs() > near) {
                return false;
            }
            continue;
        }
        for r in k + 1..n {
            for s in k + 1..n {
                a[r * n + s] -= a[r * n + k] * a[k * n + s] / pivot;
            }
        }
    }
    true
}

/// Everything `kind` can hold charge in, empty when it holds none. `bonded`
/// tells the nodes tied to the reference: conductors that have only such a
/// one in common are apart, because its voltage is given.
fn stores<'a>(kind: &'a ElementKind, bonded: &dyn Fn(&str) -> bool) -> Vec<Store<'a>> {
    let unstated = |z: C64| {
        let nodes = kind.terminals();
        let held = Held::Unstated;
        (z.im < 0.0).then_some(Store { nodes, held })
    };
    let (from, to, z, shunt) = match kind {
        ElementKind::Impedance { a, b, z } if z.im < 0.0 => {
            return vec![Store {
                nodes: vec![a.as_str(), b.as_str()],
                held: Held::Series(*z),
            }];
        }
        ElementKind::TheveninSource { z, .. } => return unstated(*z).into_iter().collect(),
        ElementKind::ZipLoad { s_ref_va, .. } => return unstated(*s_ref_va).into_iter().collect(),
        ElementKind::Series {
            from,
            to,
            z,
            shunt_half,
        } => (from, to, z, shunt_half),
        _ => return Vec::new(),
    };
    let n = from.len();
    let whole = |m: &[C64]| m.len() == n * n;
    if to.len() != n || !whole(z) || shunt.as_ref().is_some_and(|y| !whole(y)) {
        return Vec::new(); // The assembly refuses it.
    }
    let part = |m: &[C64], group: &[usize], sign: f64| -> Vec<f64> {
        let row = |&r: &usize| group.iter().map(move |&s| sign * m[r * n + s].im);
        group.iter().flat_map(row).collect()
    };
    let mut out = Vec::new();
    for group in coupled(z, n, &(0..n).collect::<Vec<_>>()) {
        if semidefinite(&part(z, &group, 1.0), group.len()) {
            continue; // Coils and resistances.
        }
        let ends = |&k: &usize| [from[k].as_str(), to[k].as_str()];
        out.push(Store {
            nodes: group.iter().flat_map(ends).collect(),
            held: match group[..] {
                [k] => Held::Series(z[k * (n + 1)]),
                _ => Held::Unstated,
            },
        });
    }
    let Some(y) = shunt else {
        return out;
    };
    for end in [from, to] {
        let (bonded, free): (Vec<_>, Vec<_>) = (0..n).partition(|&k| bonded(&end[k]));
        for group in coupled(y, n, &free) {
            if semidefinite(&part(y, &group, -1.0), group.len()) {
                continue; // Coils and conductances.
            }
            let held = if semidefinite(&part(y, &group, 1.0), group.len()) {
                Held::Shunt(capacitors(y, n, &group, &bonded))
            } else {
                Held::Unstated
            };
            let conductors = group.iter().chain(&bonded);
            out.push(Store {
                nodes: conductors.map(|&k| end[k].as_str()).collect(),
                held,
            });
        }
    }
    out
}

/// Whether `kind` holds a capacitance, stated or as negative vars.
pub(crate) fn has_capacitance(kind: &ElementKind) -> bool {
    !stores(kind, &|_| false).is_empty()
}

fn stored_energy(
    spec: &NetworkSpec,
    inside: &[String],
    bonded: &dyn Fn(&str) -> bool,
    prefault: Option<&NetworkReport>,
) -> Result<StoredEnergy, AcNetError> {
    let within = |node: &str| inside.binary_search_by(|n| n.as_str().cmp(node)).is_ok();
    let mut found = Vec::new();
    for e in &spec.elements {
        for store in stores(&e.kind, bonded) {
            if store.nodes.iter().any(|n| within(n)) {
                found.push((e.id.as_str(), store));
            }
        }
    }
    found.sort_by_key(|(id, _)| *id);
    // Both ends of a line, or conductors that are apart, share an id.
    let ids = |which: &dyn Fn(usize) -> bool| {
        let mut ids: Vec<String> = (0..found.len())
            .filter(|&k| which(k))
            .map(|k| found[k].0.to_string())
            .collect();
        ids.dedup();
        ids
    };
    if found.is_empty() {
        return Ok(StoredEnergy::NoCapacitance);
    }
    let elements = ids(&|k| matches!(found[k].1.held, Held::Unstated));
    if !elements.is_empty() {
        return Ok(StoredEnergy::NotComputed {
            missing_input: "element_capacitance",
            elements,
        });
    }
    let elements = ids(&|_| true);
    let Some(prefault) = prefault else {
        return Ok(StoredEnergy::NotComputed {
            missing_input: "prefault_state",
            elements,
        });
    };
    let volts = |id: &str, node: &str| {
        prefault
            .node_voltages
            .binary_search_by(|v| v.node.as_str().cmp(node))
            .map(|i| prefault.node_voltages[i].voltage)
            .map_err(|_| AcNetError::UnknownNode {
                element: id.to_string(),
                node: node.to_string(),
            })
    };
    let omega = core::f64::consts::TAU * spec.frequency_hz;
    let all = prefault.node_voltages.iter().map(|v| v.voltage.abs());
    let top = all.fold(0.0, f64::max);
    let mut total = Charge::default();
    let mut empty = Vec::new();
    for (id, store) in &found {
        let at = store.nodes.iter().map(|n| volts(id, n));
        let (charge, none) = store.charge(&at.collect::<Result<Vec<_>, _>>()?, omega, top);
        empty.push(charge.largest() <= none);
        total.join(&charge);
    }
    // No voltage across a capacitor in a steady state says nothing of a
    // direct one: a still earlier state may have left it charged.
    let unknown = ids(&|k| empty[k]);
    Ok(if unknown.is_empty() {
        StoredEnergy::Present {
            elements,
            prefault_energy_j: total.largest(),
        }
    } else {
        StoredEnergy::NotComputed {
            missing_input: "prefault_state",
            elements: unknown,
        }
    })
}

/// The de-energized and the ungrounded islands of `spec`.
///
/// `prefault` is the solved report of the same nodes before the switching
/// (the same network with its switches in their earlier positions). Without
/// it, or when a capacitor had no voltage across it there, the stored energy
/// is reported as not computed.
///
/// # Errors
/// Any refusal of the network's assembly, and [`AcNetError::UnknownNode`] for
/// a capacitive element whose node `prefault` does not have.
pub fn island_report(
    spec: &NetworkSpec,
    prefault: Option<&NetworkReport>,
) -> Result<IslandReport, AcNetError> {
    let asm = structure(spec)?;
    let gauge_islands = asm.gauge_islands();
    let mut de_energized = Vec::new();
    let mut ungrounded = Vec::new();
    for set in asm.coupled_sets() {
        // Node indices follow the sorted names, so `nodes` is sorted.
        let nodes: Vec<String> = set.iter().map(|&n| asm.nodes[n].clone()).collect();
        let within = |name: &str| nodes.binary_search_by(|n| n.as_str().cmp(name)).is_ok();
        let fed = spec
            .elements
            .iter()
            .any(|e| is_source(&e.kind) && e.kind.terminals().iter().any(|t| within(t)));
        let floating = gauge_islands.iter().filter(|g| within(&g.gauge));
        if fed {
            for g in floating {
                let open = open_switches(spec, &g.nodes);
                let likely_cause = if open.is_empty() {
                    let mut feeders: Vec<String> = spec
                        .elements
                        .iter()
                        .filter(|e| {
                            (is_source(&e.kind) || matches!(e.kind, ElementKind::CoupledUnit(_)))
                                && e.kind.terminals().iter().any(|t| {
                                    g.nodes.binary_search_by(|n| n.as_str().cmp(t)).is_ok()
                                })
                        })
                        .map(|e| e.id.clone())
                        .collect();
                    feeders.sort_unstable();
                    LikelyCause::NoBond(feeders)
                } else {
                    LikelyCause::OpenSwitch(open)
                };
                ungrounded.push(UngroundedSubnetwork {
                    gauge: g.gauge.clone(),
                    nodes: g.nodes.clone(),
                    likely_cause,
                });
            }
        } else {
            de_energized.push(DeEnergizedIsland {
                gauges: floating.map(|g| g.gauge.clone()).collect(),
                open_switches: open_switches(spec, &nodes),
                stored_energy: stored_energy(spec, &nodes, &|n| asm.at_reference(n), prefault)?,
                nodes,
            });
        }
    }
    ungrounded.sort_by(|a, b| a.gauge.cmp(&b.gauge));
    Ok(IslandReport {
        de_energized,
        ungrounded,
    })
}
