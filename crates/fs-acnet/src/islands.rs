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

use crate::solve::structure;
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
    /// The capacitive elements were at 0 V throughout the cycle before.
    Uncharged {
        /// Their ids, sorted.
        elements: Vec<String>,
    },
    /// They held energy, which the steady solve does not discharge.
    Present {
        /// Their ids, sorted.
        elements: Vec<String>,
        /// The largest energy they held together at one instant of the
        /// steady cycle before the switching, in joules. The instant of
        /// opening is not known, so this bounds what was trapped.
        prefault_energy_j: f64,
    },
    /// The energy needs an input the caller did not give.
    NotComputed {
        /// `prefault_state`: the solve of the network before the switching.
        /// `element_capacitance`: a load that absorbs negative vars has no
        /// stated capacitance.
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

    fn largest(&self) -> f64 {
        0.5 * (self.hermitian + self.bilinear.abs())
    }
}

/// How an element stores charge.
enum Capacitance<'a> {
    None,
    /// The net negative reactance of a two-terminal impedance.
    Series {
        a: &'a str,
        b: &'a str,
        z: C64,
    },
    /// `Y/2` at each end of a branch, to the reference.
    Shunt {
        ends: [&'a [String]; 2],
        y: &'a [C64],
    },
    /// Vars are declared, not a capacitance.
    Unstated,
}

fn capacitance(kind: &ElementKind) -> Capacitance<'_> {
    match kind {
        ElementKind::Impedance { a, b, z } if z.im < 0.0 => Capacitance::Series { a, b, z: *z },
        ElementKind::Series {
            from,
            to,
            shunt_half: Some(y),
            ..
        } if (0..from.len()).any(|k| y[k * from.len() + k].im > 0.0) => Capacitance::Shunt {
            ends: [from, to],
            y,
        },
        ElementKind::ZipLoad { s_ref_va, .. } if s_ref_va.im < 0.0 => Capacitance::Unstated,
        _ => Capacitance::None,
    }
}

/// Whether `kind` holds a capacitance, stated or as negative vars.
pub(crate) fn has_capacitance(kind: &ElementKind) -> bool {
    !matches!(capacitance(kind), Capacitance::None)
}

fn stored_energy(
    spec: &NetworkSpec,
    inside: &[String],
    prefault: Option<&NetworkReport>,
) -> Result<StoredEnergy, AcNetError> {
    let mut unstated = Vec::new();
    let mut found = Vec::new();
    for e in &spec.elements {
        let touches = e
            .kind
            .terminals()
            .iter()
            .any(|t| inside.binary_search_by(|n| n.as_str().cmp(t)).is_ok());
        if !touches {
            continue;
        }
        match capacitance(&e.kind) {
            Capacitance::None => {}
            Capacitance::Unstated => unstated.push(e.id.clone()),
            c => found.push((e.id.clone(), c)),
        }
    }
    unstated.sort_unstable();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    let ids = |found: &[(String, Capacitance<'_>)]| found.iter().map(|f| f.0.clone()).collect();
    if !unstated.is_empty() {
        return Ok(StoredEnergy::NotComputed {
            missing_input: "element_capacitance",
            elements: unstated,
        });
    }
    if found.is_empty() {
        return Ok(StoredEnergy::NoCapacitance);
    }
    let Some(prefault) = prefault else {
        return Ok(StoredEnergy::NotComputed {
            missing_input: "prefault_state",
            elements: ids(&found),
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
    let mut charge = Charge::default();
    for (id, c) in &found {
        match c {
            Capacitance::Series { a, b, z } => {
                // The capacitor's own voltage: the current times its -j|X|.
                let i = (volts(id, a)? - volts(id, b)?) / *z;
                let v = i * C64::new(0.0, z.im);
                charge.add(1.0 / (omega * -z.im), v, v);
            }
            Capacitance::Shunt { ends, y } => {
                for end in ends {
                    let v = end
                        .iter()
                        .map(|n| volts(id, n))
                        .collect::<Result<Vec<_>, _>>()?;
                    for (r, &p) in v.iter().enumerate() {
                        for (s, &q) in v.iter().enumerate() {
                            charge.add(y[r * v.len() + s].im / omega, p, q);
                        }
                    }
                }
            }
            Capacitance::None | Capacitance::Unstated => {}
        }
    }
    let largest = charge.largest();
    let elements = ids(&found);
    Ok(if largest > 0.0 {
        StoredEnergy::Present {
            elements,
            prefault_energy_j: largest,
        }
    } else {
        StoredEnergy::Uncharged { elements }
    })
}

/// The de-energized and the ungrounded islands of `spec`.
///
/// `prefault` is the solved report of the same nodes before the switching
/// (the same network with its switches in their earlier positions). Without
/// it, a de-energized set that holds a capacitor reports its stored energy as
/// not computed.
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
                stored_energy: stored_energy(spec, &nodes, prefault)?,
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
