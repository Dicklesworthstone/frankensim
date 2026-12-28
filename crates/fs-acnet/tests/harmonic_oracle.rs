//! O2 oracle: fs-phs's harmonic response against the phase-frame solver
//! (FE B-W1-ACNET-07, plan §6.3.5).
//!
//! The two formulations share nothing but the element values. fs-acnet
//! stamps complex branch admittances at one frequency. fs-phs assembles the
//! same R, L, C and M as a port-Hamiltonian descriptor with flux, charge and
//! node-potential states, and solves its harmonic pencil. fs-phs has no
//! combined R + jX branch, so every branch is a chain of its parts through
//! internal nodes, and a magnetic coupling is a `MutualInductance`.
//!
//! Mapping, applied once per value through `fs_qty::semantic::PhasorQty`:
//!
//! | quantity | fs-phs harmonic | fs-acnet |
//! |---|---|---|
//! | time dependence | `exp(-i w t)` | `exp(+j w t)`: conjugate |
//! | amplitude | peak | RMS: divide by sqrt(2) |
//! | impedance | the ratio of two peaks | unchanged by the amplitude |
//! | power | `conj(u) y / 2` of peaks | `V conj(I)` of RMS |
//!
//! Tolerances and their basis are in `oracle_tolerances.json`. One JSONL
//! verdict per case. Agreement shows that two solvers of the same linear
//! equations agree on these networks. It is not evidence about any
//! installation.

use fs_acnet::{
    Element, ElementCurrents, ElementKind, NetworkReport, NetworkSpec, PhasorConvention, solve,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;
use fs_phs::circuit::{
    Branch, CircuitGraph, MutualInductance, assemble_circuit_with_mutual_inductance,
};
use fs_phs::harmonic::{HarmonicBudget, HarmonicModel};
use fs_qty::QtyAny;
use fs_qty::semantic::{ElectricalKind, PhasorAmplitude, PhasorQty, PhasorTimeSign, QuantityKind};
use std::f64::consts::{SQRT_2, TAU};

const FREQUENCIES_HZ: [f64; 3] = [50.0, 60.0, 400.0];

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/harmonic_oracle\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn polar(mag: f64, deg: f64) -> C64 {
    let r = deg.to_radians();
    C64::new(mag * r.cos(), mag * r.sin())
}

// ---- Tolerances -----------------------------------------------------------

/// The registered relative bounds.
struct Tolerances {
    voltage: f64,
    current: f64,
    power: f64,
}

/// One entry a line, `"name": {"relative": x, "basis": "..."}`. A line of
/// any other form, an entry without a basis and a bound above 1e-9 refuse.
fn parse_tolerances(text: &str) -> Result<Vec<(String, f64)>, String> {
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let [open, entries @ .., close] = lines.as_slice() else {
        return Err("no object".into());
    };
    if (*open, *close) != ("{", "}") {
        return Err("not one object".into());
    }
    entries
        .iter()
        .map(|line| {
            let bad = || format!("unreadable entry: {line}");
            let entry = line.strip_suffix(',').unwrap_or(line);
            let (name, rest) = entry.split_once("\": {\"relative\": ").ok_or_else(bad)?;
            let name = name.strip_prefix('"').ok_or_else(bad)?;
            let (bound, basis) = rest.split_once(", \"basis\": \"").ok_or_else(bad)?;
            let basis = basis.strip_suffix("\"}").ok_or_else(bad)?;
            let bound: f64 = bound.parse().map_err(|_| bad())?;
            if basis.trim().is_empty() {
                return Err(format!("{name} records no basis"));
            }
            if !(bound > 0.0 && bound <= 1e-9) {
                return Err(format!("{name}: {bound:e} is outside (0, 1e-9]"));
            }
            Ok((name.to_string(), bound))
        })
        .collect()
}

fn tolerances() -> Tolerances {
    let entries = parse_tolerances(include_str!("oracle_tolerances.json")).expect("tolerances");
    assert_eq!(entries.len(), 3, "an entry no comparison reads");
    let get = |name: &str| {
        let entry = entries.iter().find(|(n, _)| n == name);
        entry.unwrap_or_else(|| panic!("no tolerance {name}")).1
    };
    Tolerances {
        voltage: get("node_voltage"),
        current: get("branch_current"),
        power: get("source_power"),
    }
}

// ---- The convention adapter -----------------------------------------------

/// How a value crosses from fs-phs to fs-acnet. Only `Full` is the mapping;
/// the others are the two mistakes the comparison has to catch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mapping {
    Full,
    NoConjugate,
    NoRms,
}

fn tagged(
    z: C64,
    kind: ElectricalKind,
    amplitude: PhasorAmplitude,
    sign: PhasorTimeSign,
) -> PhasorQty {
    let kind = QuantityKind::Electrical(kind);
    let dims = kind.expected_dims();
    PhasorQty::new(
        QtyAny::new(z.re, dims),
        QtyAny::new(z.im, dims),
        kind,
        amplitude,
    )
    .and_then(|p| p.declare_time_sign(sign))
    .expect("finite electrical phasor")
}

fn untagged(p: PhasorQty) -> C64 {
    C64::new(p.real().value, p.imaginary().value)
}

/// fs-phs harmonic (peak, `exp(-i w t)`) to fs-acnet (RMS, `exp(+j w t)`).
/// A mistaken mapping is a mistaken label: the value is taken to be in the
/// target convention already.
fn from_phs(z: C64, kind: ElectricalKind, mapping: Mapping) -> C64 {
    let amplitude = if mapping == Mapping::NoRms {
        PhasorAmplitude::Rms
    } else {
        PhasorAmplitude::Peak
    };
    let sign = if mapping == Mapping::NoConjugate {
        PhasorTimeSign::PlusJOmegaT
    } else {
        PhasorTimeSign::MinusIOmegaT
    };
    let mapped = tagged(z, kind, amplitude, sign)
        .to_time_sign(PhasorTimeSign::PlusJOmegaT)
        .and_then(|p| p.to_amplitude(PhasorAmplitude::Rms))
        .expect("declared convention");
    untagged(mapped)
}

/// fs-acnet (RMS, `exp(+j w t)`) to fs-phs harmonic (peak, `exp(-i w t)`).
fn to_phs(z: C64, kind: ElectricalKind) -> C64 {
    let mapped = tagged(z, kind, PhasorAmplitude::Rms, PhasorTimeSign::PlusJOmegaT)
        .to_time_sign(PhasorTimeSign::MinusIOmegaT)
        .and_then(|p| p.to_amplitude(PhasorAmplitude::Peak))
        .expect("declared convention");
    untagged(mapped)
}

// ---- The networks ---------------------------------------------------------

/// Series R, L and C from node `a` to node `b`; a zero or `None` part is
/// absent.
struct Leg {
    id: &'static str,
    a: usize,
    b: usize,
    ohms: f64,
    henries: f64,
    farads: Option<f64>,
}

const fn leg(id: &'static str, a: usize, b: usize, ohms: f64, henries: f64) -> Leg {
    Leg {
        id,
        a,
        b,
        ohms,
        henries,
        farads: None,
    }
}

const fn rc(id: &'static str, a: usize, b: usize, ohms: f64, farads: f64) -> Leg {
    Leg {
        id,
        a,
        b,
        ohms,
        henries: 0.0,
        farads: Some(farads),
    }
}

impl Leg {
    fn impedance(&self, omega: f64) -> C64 {
        let capacitive = self.farads.map_or(0.0, |c| 1.0 / (omega * c));
        C64::new(self.ohms, omega.mul_add(self.henries, -capacitive))
    }
}

/// Node 0 is the reference. A source holds `V_pos - V_neg` at its RMS EMF.
struct Net {
    name: &'static str,
    nodes: &'static [&'static str],
    sources: Vec<(&'static str, usize, usize, C64)>,
    legs: Vec<Leg>,
    /// `(leg, leg, M)`: positive currents `a -> b` reinforce flux.
    coupled: Vec<(usize, usize, f64)>,
}

/// 120 V behind a feeder, a resistor and a series R-C branch in parallel.
fn divider() -> Net {
    Net {
        name: "divider",
        nodes: &["gnd", "s", "m"],
        sources: vec![("e", 1, 0, polar(120.0, 0.0))],
        legs: vec![
            leg("feeder", 1, 2, 0.1, 2e-4),
            leg("load_r", 2, 0, 10.0, 0.0),
            rc("load_rc", 2, 0, 5.0, 1e-4),
        ],
        coupled: vec![],
    }
}

/// 277/480 V wye, four wires, three unlike phase loads, one line-to-line
/// load, and the neutral earthed at both ends. The star point is the reference:
/// fs-acnet's ideal sources return to it.
fn four_wire() -> Net {
    Net {
        name: "four_wire",
        nodes: &["sn", "gnd", "sa", "sb", "sc", "a", "b", "c", "n"],
        sources: vec![
            ("ea", 2, 0, polar(277.0, 0.0)),
            ("eb", 3, 0, polar(277.0, -120.0)),
            ("ec", 4, 0, polar(277.0, 120.0)),
        ],
        legs: vec![
            leg("earth_source", 0, 1, 0.2, 0.0),
            leg("line_a", 2, 5, 0.05, 1e-4),
            leg("line_b", 3, 6, 0.05, 1e-4),
            leg("line_c", 4, 7, 0.05, 1e-4),
            leg("line_n", 0, 8, 0.08, 1.2e-4),
            leg("load_an", 5, 8, 8.0, 0.0),
            leg("load_bn", 6, 8, 5.0, 1e-2),
            rc("load_cn", 7, 8, 12.0, 1.5e-4),
            leg("load_ab", 5, 6, 40.0, 2e-2),
            leg("earth_load", 8, 1, 25.0, 0.0),
        ],
        coupled: vec![],
    }
}

/// A coupled go and return conductor feeding a resistor. One loop current,
/// so its answer is also a closed form.
fn go_return() -> Net {
    Net {
        name: "go_return",
        nodes: &["gnd", "s", "a", "b"],
        sources: vec![("e", 1, 0, polar(120.0, 0.0))],
        legs: vec![
            leg("go", 1, 2, 0.12, 5e-4),
            leg("back", 0, 3, 0.15, 7e-4),
            leg("load", 2, 3, 6.0, 0.0),
        ],
        coupled: vec![(0, 1, 3e-4)],
    }
}

/// Two windings with a coupling coefficient of 0.98; energy reaches the
/// secondary circuit only through M.
fn windings() -> Net {
    Net {
        name: "windings",
        nodes: &["gnd", "s", "p", "x"],
        sources: vec![("e", 1, 0, polar(480.0, 0.0))],
        legs: vec![
            leg("feeder", 1, 2, 0.3, 3e-4),
            leg("primary", 2, 0, 0.2, 0.8),
            leg("secondary", 3, 0, 0.01, 0.05),
            leg("load", 3, 0, 0.5, 1e-3),
        ],
        coupled: vec![(1, 2, 0.196)],
    }
}

fn networks() -> [Net; 4] {
    [divider(), four_wire(), go_return(), windings()]
}

/// Node voltages in node order, currents `a -> b` in leg order, and the
/// complex power each source delivers, in fs-acnet's convention.
struct Answer {
    voltages: Vec<C64>,
    currents: Vec<C64>,
    delivered: Vec<C64>,
}

// ---- Through fs-acnet -----------------------------------------------------

fn in_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let stream = StreamKey {
            seed: 7,
            kernel_id: 4107,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            stream,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn pair_id(p: &Leg, q: &Leg) -> String {
    format!("{}+{}", p.id, q.id)
}

/// The network's elements, with every impedance taken at `omega`. A coupled
/// pair is one two-conductor `Series` element.
fn elements(net: &Net, omega: f64) -> Vec<Element> {
    let name = |k: usize| net.nodes[k].to_string();
    let sources = net.sources.iter().map(|&(id, pos, neg, emf)| Element {
        id: id.into(),
        kind: ElementKind::IdealSource {
            pos: name(pos),
            neg: name(neg),
            emf,
        },
    });
    let alone = |k: usize| net.coupled.iter().all(|&(i, j, _)| k != i && k != j);
    let legs = net.legs.iter().enumerate().filter(|&(k, _)| alone(k));
    let legs = legs.map(|(_, l)| Element {
        id: l.id.into(),
        kind: ElementKind::Impedance {
            a: name(l.a),
            b: name(l.b),
            z: l.impedance(omega),
        },
    });
    let pairs = net.coupled.iter().map(|&(i, j, m)| {
        let (p, q) = (&net.legs[i], &net.legs[j]);
        let mutual = C64::new(0.0, omega * m);
        Element {
            id: pair_id(p, q),
            kind: ElementKind::Series {
                from: vec![name(p.a), name(q.a)],
                to: vec![name(p.b), name(q.b)],
                z: vec![p.impedance(omega), mutual, mutual, q.impedance(omega)],
                shunt_half: None,
            },
        }
    });
    sources.chain(legs).chain(pairs).collect()
}

fn entering(report: &NetworkReport, id: &str, terminal: usize) -> C64 {
    let e = report.elements.iter().find(|e| e.id == id);
    match &e.expect("element").currents {
        ElementCurrents::Computed(i) => i[terminal],
        other @ ElementCurrents::Indeterminate(_) => panic!("{id}: {other:?}"),
    }
}

fn acnet(net: &Net, hz: f64) -> Answer {
    let spec = NetworkSpec {
        frequency_hz: hz,
        convention: PhasorConvention::ACNET,
        reference: net.nodes[0].into(),
        nodes: net.nodes.iter().map(|&n| n.into()).collect(),
        elements: elements(net, TAU * hz),
    };
    let report = in_cx(|cx| solve(&spec, cx)).expect("fs-acnet solves the network");
    let voltage = |name: &&str| {
        let node = report.node_voltages.iter().find(|n| n.node == **name);
        node.expect("node").voltage
    };
    let current = |k: usize| {
        let pair = net.coupled.iter().find(|&&(i, j, _)| k == i || k == j);
        pair.map_or_else(
            || entering(&report, net.legs[k].id, 0),
            |&(i, j, _)| {
                let id = pair_id(&net.legs[i], &net.legs[j]);
                entering(&report, &id, usize::from(k == j))
            },
        )
    };
    let delivered = |id: &str| {
        let e = report.elements.iter().find(|e| e.id == id);
        -e.and_then(|e| e.power_absorbed).expect("source power")
    };
    Answer {
        voltages: net.nodes.iter().map(voltage).collect(),
        currents: (0..net.legs.len()).map(current).collect(),
        delivered: net.sources.iter().map(|&(id, ..)| delivered(id)).collect(),
    }
}

// ---- Through fs-phs -------------------------------------------------------

/// Where one leg's current is read in the descriptor's answer.
enum Read {
    /// Ordinal among the inductors.
    Inductor(usize),
    /// Between two graph nodes, through a resistance.
    Resistor(usize, usize, f64),
}

/// The circuit graph, its magnetic couplings, and where to read each leg.
fn graph(net: &Net) -> (CircuitGraph, Vec<MutualInductance>, Vec<Read>) {
    let mut node_count = net.nodes.len();
    let mut branches = Vec::new();
    let mut reads = Vec::new();
    // Graph branch of each leg's inductor, and the inductors so far.
    let mut winding = vec![None; net.legs.len()];
    let mut inductors = 0;
    for (k, l) in net.legs.iter().enumerate() {
        let mut parts = Vec::new();
        if l.ohms > 0.0 {
            parts.push(Branch::Resistor { ohms: l.ohms });
        }
        if l.henries > 0.0 {
            parts.push(Branch::Inductor { henries: l.henries });
        }
        parts.extend(l.farads.map(|farads| Branch::Capacitor { farads }));
        let last = parts.len() - 1;
        let mut at = l.a;
        let mut read = None;
        for (p, part) in parts.into_iter().enumerate() {
            let next = if p == last {
                l.b
            } else {
                node_count += 1;
                node_count - 1
            };
            match part {
                Branch::Inductor { .. } => {
                    winding[k] = Some(branches.len());
                    read = Some(Read::Inductor(inductors));
                    inductors += 1;
                }
                Branch::Resistor { ohms } => read = Some(Read::Resistor(at, next, ohms)),
                _ => {}
            }
            branches.push((at, next, part));
            at = next;
        }
        reads.push(read.expect("a leg has a resistance or an inductance"));
    }
    for (port, &(_, pos, neg, _)) in net.sources.iter().enumerate() {
        branches.push((pos, neg, Branch::VoltageSource { port }));
    }
    let coupled = net.coupled.iter().map(|&(i, j, henries)| MutualInductance {
        branches: (
            winding[i].expect("coupled inductor"),
            winding[j].expect("coupled inductor"),
        ),
        henries,
    });
    let mutual = coupled.collect();
    let graph = CircuitGraph {
        node_count,
        branches,
        transformers: vec![],
    };
    (graph, mutual, reads)
}

/// The harmonic response with every source multiplied by `drive` first, and
/// its answer brought over by `mapping`.
fn phs(net: &Net, hz: f64, drive: f64, mapping: Mapping) -> Answer {
    let (graph, mutual, reads) = graph(net);
    let circuit = assemble_circuit_with_mutual_inductance(&graph, &mutual).expect("circuit");
    let budget = HarmonicBudget {
        max_dimension: 64,
        max_dense_bytes: 2_000_000,
        max_dense_work: 4_000_000,
        relative_residual_tolerance: 1e-13,
    };
    let model = HarmonicModel::from_descriptor(&circuit.system, budget, || false).expect("model");
    let emfs = net.sources.iter().map(|&(.., emf)| emf.scale(drive));
    let input: Vec<C64> = emfs.map(|e| to_phs(e, ElectricalKind::Voltage)).collect();
    let response = model
        .factor(TAU * hz, || false)
        .and_then(|f| f.response(&input, || false))
        .expect("harmonic response");
    let peak = |k: usize| match k {
        0 => C64::ZERO,
        _ => response.state[circuit.node_potential_index[k - 1]],
    };
    let current = |read: &Read| match *read {
        Read::Inductor(k) => response.effort[circuit.flux_index[k]],
        Read::Resistor(a, b, ohms) => (peak(a) - peak(b)).scale(1.0 / ohms),
    };
    // conj(u) y / 2 of exp(-i w t) peaks is V conj(I) of exp(+j w t) RMS.
    let ports = response.port_power_components.iter();
    Answer {
        voltages: (0..net.nodes.len())
            .map(|k| from_phs(peak(k), ElectricalKind::Voltage, mapping))
            .collect(),
        currents: reads
            .iter()
            .map(|r| from_phs(current(r), ElectricalKind::Current, mapping))
            .collect(),
        delivered: ports
            .map(|p| C64::new(p.active_w, p.quadrature_w))
            .collect(),
    }
}

// ---- The comparison -------------------------------------------------------

/// Largest difference over the largest magnitude of `reference`.
fn relative(reference: &[C64], other: &[C64]) -> f64 {
    assert_eq!(reference.len(), other.len());
    let largest = reference.iter().map(|z| z.abs()).fold(0.0, f64::max);
    assert!(largest > 0.0, "nothing to compare against");
    let apart = reference.iter().zip(other).map(|(a, b)| (*a - *b).abs());
    apart.fold(0.0, f64::max) / largest
}

/// Relative differences of node voltages, branch currents, source powers.
fn differences(reference: &Answer, other: &Answer) -> [f64; 3] {
    [
        relative(&reference.voltages, &other.voltages),
        relative(&reference.currents, &other.currents),
        relative(&reference.delivered, &other.delivered),
    ]
}

/// Whether the voltages and currents agree within their registered bounds.
fn agrees([voltage, current, _]: [f64; 3], tol: &Tolerances) -> bool {
    voltage <= tol.voltage && current <= tol.current
}

#[test]
fn four_linear_networks_agree_at_three_frequencies() {
    let tol = tolerances();
    for net in networks() {
        for hz in FREQUENCIES_HZ {
            let d = differences(&acnet(&net, hz), &phs(&net, hz, 1.0, Mapping::Full));
            verdict(
                &format!("o2-{}-{hz}hz", net.name),
                agrees(d, &tol) && d[2] <= tol.power,
                &format!("voltage {:e}, current {:e}, power {:e}", d[0], d[1], d[2]),
            );
        }
    }
}

/// Both answers of the coupled loop against its one-line solution. Taking M
/// with the wrong sign moves the loop inductance from 0.6 mH to 1.8 mH.
#[test]
fn the_coupled_loop_matches_its_closed_form_and_the_sign_of_m_matters() {
    let tol = tolerances();
    let net = go_return();
    let reversed = Net {
        coupled: vec![(0, 1, -3e-4)],
        ..go_return()
    };
    for hz in FREQUENCIES_HZ {
        let loop_z = C64::new(0.12 + 0.15 + 6.0, TAU * hz * (5e-4 + 7e-4 - 2.0 * 3e-4));
        let i = polar(120.0, 0.0) / loop_z;
        let want = [i, -i, i];
        let ours = acnet(&net, hz);
        let theirs = phs(&net, hz, 1.0, Mapping::Full);
        let d = [
            relative(&want, &ours.currents),
            relative(&want, &theirs.currents),
        ];
        verdict(
            &format!("o1-go_return-{hz}hz"),
            d.iter().all(|&d| d <= tol.current),
            &format!("fs-acnet {:e}, fs-phs {:e}", d[0], d[1]),
        );
        let d = differences(&ours, &phs(&reversed, hz, 1.0, Mapping::Full));
        verdict(
            &format!("negative-reversed_m-{hz}hz"),
            !agrees(d, &tol) && d[1] > 1e-3,
            &format!("current {:e} apart", d[1]),
        );
    }
}

/// A comparison that leaves out the conjugation, or the division by sqrt(2),
/// fails on every network at every frequency, by far more than a tolerance.
#[test]
fn leaving_out_either_half_of_the_mapping_fails_the_comparison() {
    let tol = tolerances();
    for net in networks() {
        for hz in FREQUENCIES_HZ {
            let ours = acnet(&net, hz);
            for mapping in [Mapping::NoConjugate, Mapping::NoRms] {
                let d = differences(&ours, &phs(&net, hz, 1.0, mapping));
                verdict(
                    &format!("negative-{mapping:?}-{}-{hz}hz", net.name),
                    !agrees(d, &tol) && d[0] > 1e-3 && d[1] > 1e-3,
                    &format!("voltage {:e}, current {:e} apart", d[0], d[1]),
                );
            }
        }
    }
}

/// Taking the RMS EMF for a peak on the way in and the peak answer for RMS
/// on the way out cancels in every voltage and current of a linear network.
/// Only power shows it: half of what the source delivers.
#[test]
fn an_amplitude_mistake_made_twice_shows_only_in_the_power() {
    let tol = tolerances();
    for net in networks() {
        let ours = acnet(&net, 60.0);
        let twice = phs(&net, 60.0, 1.0 / SQRT_2, Mapping::NoRms);
        let d = differences(&ours, &twice);
        verdict(
            &format!("negative-both_rms-{}", net.name),
            agrees(d, &tol) && d[2] > 0.4,
            &format!("voltage {:e}, current {:e}, power {:e}", d[0], d[1], d[2]),
        );
    }
}

/// Conjugating twice returns the same bits, and scaling by sqrt(2) and back
/// returns the input within four units in the last place.
#[test]
fn the_time_sign_and_amplitude_round_trips_return_the_input() {
    let values = [
        C64::new(120.0, 0.0),
        C64::new(-138.5, 239.889_037),
        C64::new(0.1, -3.7e-9),
        C64::new(-6.02e23, 1.0 / 3.0),
    ];
    let near = |a: f64, b: f64| (a - b).abs() <= 4.0 * f64::EPSILON * a.abs();
    for kind in [ElectricalKind::Voltage, ElectricalKind::Current] {
        for (k, &z) in values.iter().enumerate() {
            let sign = tagged(z, kind, PhasorAmplitude::Rms, PhasorTimeSign::PlusJOmegaT)
                .to_time_sign(PhasorTimeSign::MinusIOmegaT)
                .and_then(|p| p.to_time_sign(PhasorTimeSign::PlusJOmegaT))
                .map(untagged)
                .expect("declared sign");
            let back = from_phs(to_phs(z, kind), kind, Mapping::Full);
            verdict(
                &format!("round_trip-{kind:?}-{k}"),
                (sign.re.to_bits(), sign.im.to_bits()) == (z.re.to_bits(), z.im.to_bits())
                    && near(z.re, back.re)
                    && near(z.im, back.im),
                &format!("{z:?} returned as {back:?}"),
            );
        }
    }
}

/// The two conventions describe one signal: `sqrt(2) Re(X exp(+j w t))` of
/// the RMS phasor is `Re(Y exp(-i w t))` of the mapped one at every instant.
#[test]
fn a_mapped_phasor_is_the_same_signal_in_time() {
    let x = polar(277.0, -37.0);
    let y = to_phs(x, ElectricalKind::Voltage);
    let apart = (0..16).map(|k| {
        let angle = 22.5 * f64::from(k);
        let ours = SQRT_2 * (x * polar(1.0, angle)).re;
        let theirs = (y * polar(1.0, -angle)).re;
        (ours - theirs).abs() / (277.0 * SQRT_2)
    });
    let worst = apart.fold(0.0, f64::max);
    verdict(
        "one_signal",
        worst <= 1e-14,
        &format!("{worst:e} of the peak"),
    );
}

#[test]
fn a_bound_above_1e_9_or_without_a_basis_refuses() {
    let file = |bound: &str, basis: &str| {
        format!("{{\n  \"node_voltage\": {{\"relative\": {bound}, \"basis\": \"{basis}\"}}\n}}\n")
    };
    assert!(parse_tolerances(&file("1e-9", "why")).is_ok());
    for (case, bound, basis) in [
        ("above", "1.1e-9", "why"),
        ("zero", "0", "why"),
        ("nan", "NaN", "why"),
        ("no_basis", "1e-9", " "),
    ] {
        let outcome = parse_tolerances(&file(bound, basis));
        verdict(
            &format!("tolerance-{case}"),
            outcome.is_err(),
            &format!("{outcome:?}"),
        );
    }
    assert!(parse_tolerances("{\n  \"node_voltage\": 1e-9\n}\n").is_err());
}
