//! The sparse backend (FE B-W1-ACNET-09, plan §6.9). A seeded generator of
//! radial four-wire networks (explicit neutral and equipment-grounding
//! conductors, a trunk, laterals, single-phase taps) gives every case.
//!
//! - Agreement with dense LU below `DENSE_N_MAX`: steady state, driving-point
//!   impedances and bolted faults, on radial and on looped networks.
//! - 5,000 buses (about 20,000 unknowns): against an elimination of the tree
//!   written here, one bus at a time, which forms no nodal matrix; linear, and
//!   with ZIP loads by the fixed-point stage. Same bits on a second run (G5).
//! - Pivot growth measured at X/R of 1, 10, 100 and 10⁴: at most 3 without
//!   capacitors (Higham, Math. Comp. 67 (1998), complex symmetric matrices
//!   with positive definite real and imaginary parts), reported with a bank.
//! - The fill of the paired order is that of eliminating the complex matrix.
//! - Refusals: a nonsymmetric matrix, a singular one (as dense LU refuses it),
//!   Newton and the traced family above `DENSE_N_MAX`, and cancellation (G4).
//!
//! No-claim boundary: synthetic networks with declared impedances. Times are
//! printed, not judged. One JSONL verdict per case.

use fs_acnet::{
    AcNetError, BackendKind, ConditionMethod, ContinuationControls, DENSE_N_MAX, Element,
    ElementKind, FaultBranch, NetworkReport, NetworkSpec, NonlinearControls, NonlinearStage,
    PhasorConvention, TerminalCurrent, assemble, factor, factor_with_backend, solve,
    solve_nonlinear, trace_load_family, with_lu_workers,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;
use std::collections::BTreeMap;
use std::time::Instant;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/sparse\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn with_gate<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 9,
                kernel_id: 0x0b09,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    with_gate(&CancelGate::new(), f)
}

const fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn polar(mag: f64, deg: f64) -> C64 {
    let r = deg.to_radians();
    c(mag * r.cos(), mag * r.sin())
}

fn el(id: String, kind: ElementKind) -> Element {
    Element { id, kind }
}

fn imp(id: &str, a: &str, b: &str, z: C64) -> Element {
    let (a, b) = (a.into(), b.into());
    el(id.into(), ElementKind::Impedance { a, b, z })
}

fn net(nodes: Vec<String>, elements: Vec<Element>) -> NetworkSpec {
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes,
        elements,
    }
}

// ---------------------------------------------------------------------------
// The generator
// ---------------------------------------------------------------------------

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const V_LN: f64 = 277.0;
/// The conductors of a three-phase bus: three lines, neutral, equipment
/// ground. A single-phase bus has one line and the last two.
const LETTER: [&str; 5] = ["a", "b", "c", "n", "g"];
const NEUTRAL: usize = 3;
const GROUND: usize = 4;

struct Load {
    /// The conductors it is across.
    ends: (usize, usize),
    z: C64,
}

/// One bus, its feeder from `parent` and its loads.
struct Bus {
    parent: usize,
    conductors: Vec<usize>,
    /// The feeder's series impedance, over `conductors`, row-major.
    z: Vec<C64>,
    loads: Vec<Load>,
}

fn node(bus: usize, conductor: usize) -> String {
    format!("{bus}.{}", LETTER[conductor])
}

/// `buses` buses from `seed`; bus 0 is the source. Every feeder's reactance
/// over resistance is `xr`, or drawn from 0.1 to 1.
fn radial(seed: u64, buses: usize, xr: Option<f64>) -> Vec<Bus> {
    let mut rng = Rng(seed);
    let trunk = (buses / 100).max(6);
    let mut out = vec![Bus {
        parent: 0,
        conductors: vec![0, 1, 2, NEUTRAL, GROUND],
        z: Vec::new(),
        loads: Vec::new(),
    }];
    for k in 1..buses {
        // The trunk, then laterals of about four buses each off it.
        let extends = k <= trunk || rng.unit() < 0.75;
        let parent = if extends { k - 1 } else { rng.below(trunk) + 1 };
        let single = !extends && rng.unit() < 0.5;
        let conductors = if single {
            vec![rng.below(3), NEUTRAL, GROUND]
        } else {
            out[parent].conductors.clone()
        };
        let per_metre = if k <= trunk { 3e-5 } else { 5e-4 };
        let r = per_metre * rng.between(0.5, 2.0) * rng.between(5.0, 40.0);
        let x = r * xr.unwrap_or_else(|| rng.between(0.1, 1.0));
        let n = conductors.len();
        // Each conductor's own reactance on top of what all of them share.
        let z = (0..n * n)
            .map(|i| {
                if i / n == i % n {
                    c(r, 1.6 * x)
                } else {
                    c(0.0, 0.6 * x)
                }
            })
            .collect();
        let mut loads = Vec::new();
        let mut load = |ends| {
            let resistance = rng.between(500.0, 5_000.0);
            let z = c(resistance, resistance * rng.between(0.1, 0.6));
            loads.push(Load { ends, z });
        };
        if k > trunk && k % 2 == 0 {
            conductors
                .iter()
                .filter(|&&line| line < NEUTRAL)
                .for_each(|&line| load((line, NEUTRAL)));
        }
        if k % 5 == 0 && conductors.len() == 5 {
            load((0, 1));
        }
        out.push(Bus {
            parent,
            conductors,
            z,
            loads,
        });
    }
    out
}

fn source_volts(conductor: usize) -> C64 {
    match conductor {
        0..=2 => polar(V_LN, -120.0 * conductor as f64),
        _ => C64::ZERO,
    }
}

/// The network of `buses`, each load as `load(id, a, b, z)`.
fn spec_with(
    buses: &[Bus],
    load: impl Fn(String, String, String, &Load) -> Element,
) -> NetworkSpec {
    let mut nodes = vec!["gnd".to_string()];
    let mut elements = Vec::new();
    for (k, bus) in buses.iter().enumerate() {
        nodes.extend(bus.conductors.iter().map(|&w| node(k, w)));
        if k == 0 {
            for w in 0..NEUTRAL {
                let (pos, neg) = (node(0, w), "gnd".into());
                let emf = source_volts(w);
                elements.push(el(
                    format!("s{w}"),
                    ElementKind::IdealSource { pos, neg, emf },
                ));
            }
            for w in [NEUTRAL, GROUND] {
                let (a, b) = (node(0, w), "gnd".into());
                elements.push(el(format!("e{w}"), ElementKind::IdealConnection { a, b }));
            }
            continue;
        }
        elements.push(el(
            format!("f{k}"),
            ElementKind::Series {
                from: bus
                    .conductors
                    .iter()
                    .map(|&w| node(bus.parent, w))
                    .collect(),
                to: bus.conductors.iter().map(|&w| node(k, w)).collect(),
                z: bus.z.clone(),
                shunt_half: None,
            },
        ));
        for (i, l) in bus.loads.iter().enumerate() {
            let (a, b) = (node(k, l.ends.0), node(k, l.ends.1));
            elements.push(load(format!("l{k}.{i}"), a, b, l));
        }
    }
    net(nodes, elements)
}

fn spec_of(buses: &[Bus]) -> NetworkSpec {
    spec_with(buses, |id, a, b, l| {
        el(id, ElementKind::Impedance { a, b, z: l.z })
    })
}

// ---------------------------------------------------------------------------
// The oracle: elimination of the tree, bus by bus
// ---------------------------------------------------------------------------

/// `A X = B` for `n x n` `A` and `B` with `m` columns, by elimination with
/// partial pivoting.
fn small_solve(mut a: Vec<C64>, mut b: Vec<C64>, n: usize, m: usize) -> Vec<C64> {
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))
            .expect("a row");
        for j in 0..n {
            a.swap(k * n + j, p * n + j);
        }
        for j in 0..m {
            b.swap(k * m + j, p * m + j);
        }
        for i in 0..n {
            if i != k {
                let f = a[i * n + k] / a[k * n + k];
                for j in k..n {
                    a[i * n + j] = a[i * n + j] - f * a[k * n + j];
                }
                for j in 0..m {
                    b[i * m + j] = b[i * m + j] - f * b[k * m + j];
                }
            }
        }
    }
    for i in 0..n {
        for j in 0..m {
            b[i * m + j] = b[i * m + j] / a[i * n + i];
        }
    }
    b
}

/// Every node's voltage. The current a bus's feeder carries is `T V_parent`
/// with `T = (I + Y Z)^-1 Y`, where `Y` is the admittance of the bus's loads
/// and of all the feeders below it.
fn tree_voltages(buses: &[Bus], load: impl Fn(usize, usize) -> C64) -> BTreeMap<String, C64> {
    let mut below: Vec<Vec<C64>> = buses.iter().map(|_| vec![C64::ZERO; 25]).collect();
    let mut carried: Vec<Vec<C64>> = vec![Vec::new(); buses.len()];
    for k in (1..buses.len()).rev() {
        let bus = &buses[k];
        for (i, l) in bus.loads.iter().enumerate() {
            let y = C64::ONE / load(k, i);
            let (p, q) = l.ends;
            for (r, s, sign) in [(p, p, 1.0), (q, q, 1.0), (p, q, -1.0), (q, p, -1.0)] {
                below[k][r * 5 + s] = below[k][r * 5 + s] + y.scale(sign);
            }
        }
        let w = &bus.conductors;
        let n = w.len();
        let y: Vec<C64> = (0..n * n)
            .map(|i| below[k][w[i / n] * 5 + w[i % n]])
            .collect();
        let mut a = vec![C64::ZERO; n * n];
        for i in 0..n {
            for j in 0..n {
                let yz = (0..n).fold(C64::ZERO, |acc, m| acc + y[i * n + m] * bus.z[m * n + j]);
                a[i * n + j] = if i == j { C64::ONE + yz } else { yz };
            }
        }
        let t = small_solve(a, y, n, n);
        for i in 0..n * n {
            let at = w[i / n] * 5 + w[i % n];
            below[bus.parent][at] = below[bus.parent][at] + t[i];
        }
        carried[k] = t;
    }
    let mut volts: Vec<[C64; 5]> = vec![[C64::ZERO; 5]; buses.len()];
    volts[0] = std::array::from_fn(source_volts);
    for (k, bus) in buses.iter().enumerate().skip(1) {
        let w = &bus.conductors;
        let n = w.len();
        let parent = volts[bus.parent];
        let current: Vec<C64> = (0..n)
            .map(|i| {
                (0..n).fold(C64::ZERO, |acc, j| {
                    acc + carried[k][i * n + j] * parent[w[j]]
                })
            })
            .collect();
        for i in 0..n {
            let drop = (0..n).fold(C64::ZERO, |acc, j| acc + bus.z[i * n + j] * current[j]);
            volts[k][w[i]] = parent[w[i]] - drop;
        }
    }
    buses
        .iter()
        .enumerate()
        .flat_map(|(k, bus)| bus.conductors.iter().map(move |&w| (k, w)))
        .map(|(k, w)| (node(k, w), volts[k][w]))
        .collect()
}

fn voltages(r: &NetworkReport) -> BTreeMap<String, C64> {
    r.node_voltages
        .iter()
        .map(|v| (v.node.clone(), v.voltage))
        .collect()
}

/// The largest difference between two sets of voltages, in volts.
fn apart(r: &NetworkReport, other: &BTreeMap<String, C64>) -> f64 {
    r.node_voltages
        .iter()
        .filter(|v| v.node != "gnd")
        .fold(0.0, |m, v| f64::max(m, (v.voltage - other[&v.node]).abs()))
}

// ---------------------------------------------------------------------------
// Agreement with the dense backend
// ---------------------------------------------------------------------------

#[test]
fn the_backends_agree_below_the_dense_limit() {
    for seed in 1..=4_u64 {
        let buses = radial(seed, 90, None);
        let mut spec = spec_of(&buses);
        if seed % 2 == 0 {
            // Close loops: join line a of some distant buses.
            let far: Vec<usize> = (1..buses.len())
                .filter(|&k| buses[k].conductors.contains(&0))
                .collect();
            for (i, pair) in far.chunks(9).filter(|p| p.len() == 9).enumerate() {
                let (a, b) = (node(pair[0], 0), node(pair[8], 0));
                spec.elements
                    .push(imp(&format!("loop{i}"), &a, &b, c(0.02, 0.03)));
            }
        }
        let by = |b| with_cx(|cx| factor_with_backend(&spec, b, cx)).expect("a factor");
        let (dense, sparse) = (by(BackendKind::DenseLu), by(BackendKind::SparseLdlt));
        let at = |f: &fs_acnet::FactoredNetwork| with_cx(|cx| f.solve(cx)).expect("a solution");
        let (d, s) = (at(&dense), at(&sparse));
        let gap = apart(&s, &voltages(&d));
        let labels = d.backend == BackendKind::DenseLu
            && d.sparse_factor.is_none()
            && s.backend == BackendKind::SparseLdlt
            && s.sparse_factor.is_some()
            && format!("{:?}", s.evidence).contains("sparse-ldlt")
            && s.symmetry == d.symmetry;
        verdict(
            &format!("agree/{seed}/steady"),
            gap < 1e-8 * V_LN && labels && s.unknowns > 300,
            &format!("{gap:e} V apart over {} unknowns", s.unknowns),
        );

        let ends = [node(5, 0), node(5, 1), node(5, NEUTRAL)];
        let z = |f: &fs_acnet::FactoredNetwork| {
            with_cx(|cx| f.thevenin(&ends, cx)).expect("a port").z_ohm
        };
        let (zd, zs) = (z(&dense), z(&sparse));
        let scale = zd.iter().fold(0.0, |m, z| f64::max(m, z.abs()));
        let gap = zd
            .iter()
            .zip(&zs)
            .fold(0.0, |m, (a, b)| f64::max(m, (*a - *b).abs()));
        verdict(
            &format!("agree/{seed}/thevenin"),
            gap < 1e-9 * scale,
            &format!("{gap:e} of {scale} ohm"),
        );

        let branch = FaultBranch {
            id: "f".into(),
            from: node(6, 0),
            to: node(6, NEUTRAL),
            z_ohm: C64::ZERO,
        };
        let i = |f: &fs_acnet::FactoredNetwork| {
            let r = with_cx(|cx| f.fault(std::slice::from_ref(&branch), cx)).expect("a fault");
            match r.terminals[0].current_into_fault {
                TerminalCurrent::Computed(i) => i,
                other @ TerminalCurrent::Indeterminate(_) => panic!("{other:?}"),
            }
        };
        let (id, is) = (i(&dense), i(&sparse));
        verdict(
            &format!("agree/{seed}/fault"),
            (id - is).abs() < 1e-9 * id.abs(),
            &format!("{} and {} A", id.abs(), is.abs()),
        );
    }
}

#[test]
fn no_result_depends_on_the_declared_workers() {
    let spec = spec_of(&radial(21, 90, None));
    let solved = |spec: &NetworkSpec, workers| {
        let r = with_lu_workers(workers, || {
            with_cx(|cx| factor_with_backend(spec, BackendKind::DenseLu, cx)?.solve(cx))
        });
        format!("{:?}", r.expect("a solution"))
    };
    let one = solved(&spec, 1);
    let differ: Vec<usize> = [2, 3, 4]
        .into_iter()
        .filter(|&w| solved(&spec, w) != one)
        .collect();
    verdict(
        "workers/same_report",
        differ.is_empty(),
        &format!(
            "{} bytes of report, not those of workers {differ:?}",
            one.len()
        ),
    );
    // Planted: another network's report is not this one's.
    let other = spec_of(&radial(22, 90, None));
    verdict(
        "workers/planted_other_network",
        solved(&other, 4) != one,
        "the comparison sees a difference",
    );
}

/// Both backends on radial four-wire networks up to the dense limit, factor and
/// solve together. Recorded, never judged; optimized builds only.
#[test]
#[ignore = "a benchmark: run it with --release"]
fn dense_against_sparse_timings() {
    for buses in [15, 30, 60, 120, 240, 480] {
        let spec = spec_of(&radial(8, buses, None));
        let mut reports = Vec::new();
        for (backend, workers) in [
            (BackendKind::DenseLu, 1),
            (BackendKind::DenseLu, 4),
            (BackendKind::SparseLdlt, 1),
        ] {
            let mut seconds = Vec::new();
            let mut kept = None;
            for _ in 0..5 {
                let clock = Instant::now();
                let r = with_lu_workers(workers, || {
                    with_cx(|cx| factor_with_backend(&spec, backend, cx)?.solve(cx))
                });
                seconds.push(clock.elapsed().as_secs_f64());
                kept = Some(r.expect("a solution"));
            }
            seconds.sort_by(f64::total_cmp);
            let r = kept.expect("five runs");
            println!(
                "{{\"suite\":\"fs-acnet/sparse\",\"case\":\"timing\",\"backend\":\"{backend:?}\",\"workers\":{workers},\"unknowns\":{},\"optimized\":{},\"median_s\":{:.6},\"runs\":5}}",
                r.unknowns,
                !cfg!(debug_assertions),
                seconds[2],
            );
            reports.push(r);
        }
        let gap = apart(&reports[2], &voltages(&reports[0]));
        assert!(gap < 1e-8 * V_LN, "{gap:e} V apart");
        assert!(reports[0].unknowns <= DENSE_N_MAX);
    }
}

// ---------------------------------------------------------------------------
// 5,000 buses
// ---------------------------------------------------------------------------

#[test]
fn five_thousand_buses_match_the_elimination_of_the_tree() {
    let buses = radial(5_000, 5_000, None);
    let spec = spec_of(&buses);
    let clock = Instant::now();
    let r = with_cx(|cx| solve(&spec, cx)).expect("a solution");
    let elapsed = clock.elapsed();
    let stats = r.sparse_factor.expect("the sparse backend");
    verdict(
        "tree/size",
        r.backend == BackendKind::SparseLdlt
            && (17_000..23_000).contains(&r.unknowns)
            && r.unknowns > DENSE_N_MAX
            && stats.peak_factor_bytes < 1 << 30,
        &format!("{} unknowns in {elapsed:?}; {stats:?}", r.unknowns),
    );
    let gap = apart(&r, &tree_voltages(&buses, |k, i| buses[k].loads[i].z));
    verdict(
        "tree/voltages",
        gap < 1e-8 * V_LN && r.residuals.kcl_max_abs < 1e-6,
        &format!(
            "{gap:e} V apart; KCL within {:e} A",
            r.residuals.kcl_max_abs
        ),
    );
    // Planted: the oracle tells one changed load from the network's.
    let (bus, load) = (1..buses.len())
        .rev()
        .find(|&k| !buses[k].loads.is_empty())
        .map(|k| (k, 0))
        .expect("a load");
    let wrong = tree_voltages(&buses, |k, i| {
        let z = buses[k].loads[i].z;
        if (k, i) == (bus, load) {
            z.scale(0.5)
        } else {
            z
        }
    });
    let gap = apart(&r, &wrong);
    verdict("tree/planted", gap > 1e-4, &format!("{gap:e} V apart"));

    // Each node is a pair of adjacent columns, so the embedding fills what
    // eliminating the complex matrix fills.
    let n = stats.unknowns;
    verdict(
        "tree/fill",
        stats.nnz_l_symbolic == 4 * (stats.nnz_l_complex - n) + 3 * n,
        &format!("{stats:?}"),
    );
    let again = with_cx(|cx| solve(&spec, cx)).expect("a solution");
    let same = again.sparse_factor == r.sparse_factor
        && again
            .node_voltages
            .iter()
            .zip(&r.node_voltages)
            .all(|(a, b)| {
                a.voltage.re.to_bits() == b.voltage.re.to_bits()
                    && a.voltage.im.to_bits() == b.voltage.im.to_bits()
            });
    verdict("tree/rerun", same, "every voltage bit for bit");
}

/// Constant impedance, current and power shares of every ZIP load here.
const SHARES: [f64; 3] = [0.4, 0.3, 0.3];

/// The voltage a load across `ends` is rated at.
fn rated(ends: (usize, usize)) -> f64 {
    if ends.1 == NEUTRAL {
        V_LN
    } else {
        V_LN * 3f64.sqrt()
    }
}

fn zip_spec(buses: &[Bus]) -> NetworkSpec {
    spec_with(buses, |id, a, b, l| {
        let v = rated(l.ends);
        el(
            id,
            ElementKind::ZipLoad {
                a,
                b,
                v_ref_v: v,
                s_ref_va: c(v * v, 0.0) / l.z.conj(),
                zip_p: SHARES,
                zip_q: SHARES,
                v_min_v: 0.5 * v,
            },
        )
    })
}

const CONTROLS: NonlinearControls = NonlinearControls {
    voltage_tol_v: 1e-7,
    power_tol_va: 1e-3,
    fixed_point_max_iterations: 200,
    anderson_depth: 4,
    newton_max_iterations: 5,
};

#[test]
fn five_thousand_buses_of_zip_loads_are_solved_by_the_fixed_point() {
    let buses = radial(77, 5_000, None);
    let spec = zip_spec(&buses);
    let clock = Instant::now();
    let r = with_cx(|cx| solve_nonlinear(&spec, &CONTROLS, cx)).expect("an equilibrium");
    let elapsed = clock.elapsed();
    let at = voltages(&r.network);
    // At its own voltage each load is some impedance: with those in their
    // place, the tree gives the same voltages.
    let equivalent = |k: usize, i: usize| {
        let l = &buses[k].loads[i];
        let u = (at[&node(k, l.ends.0)] - at[&node(k, l.ends.1)]).abs() / rated(l.ends);
        l.z.scale(u * u / (SHARES[0] * u * u + SHARES[1] * u + SHARES[2]))
    };
    let gap = apart(&r.network, &tree_voltages(&buses, equivalent));
    let low = at
        .iter()
        .filter(|(name, _)| [".a", ".b", ".c"].iter().any(|l| name.ends_with(l)))
        .fold(f64::INFINITY, |m, (_, v)| m.min(v.abs()));
    verdict(
        "zip/voltages",
        r.stage == NonlinearStage::FixedPoint
            && r.network.backend == BackendKind::SparseLdlt
            && gap < 1e-6
            && low < 0.995 * V_LN,
        &format!(
            "{gap:e} V apart after {} steps in {elapsed:?}; lowest line {low} V",
            r.fixed_point_iterations
        ),
    );

    // Newton's Jacobian is dense: refused before it is formed.
    let newton_only = NonlinearControls {
        fixed_point_max_iterations: 0,
        ..CONTROLS
    };
    let e = with_cx(|cx| solve_nonlinear(&spec, &newton_only, cx)).expect_err("a refusal");
    let named = matches!(&e, AcNetError::TooLarge { what, count, limit }
        if what.contains("Jacobian") && *count == r.network.unknowns && *limit == DENSE_N_MAX);
    verdict("zip/newton_refused", named, &e.to_string());
    let trace = ContinuationControls {
        initial_step: 0.05,
        min_step: 1e-9,
        max_step: 0.2,
        max_steps: 10,
        nose_load_factor_tol: 1e-9,
    };
    let e = with_cx(|cx| trace_load_family(&spec, &CONTROLS, &trace, cx).err());
    let refused = matches!(&e, Some(AcNetError::TooLarge { .. }));
    verdict("zip/family_refused", refused, &format!("{e:?}"));
}

// ---------------------------------------------------------------------------
// Pivot growth
// ---------------------------------------------------------------------------

/// The largest entry met in eliminating the complex symmetric `a` in `order`
/// without pivoting, over the largest entry of `a`.
fn growth(a: &[C64], n: usize, order: &[usize]) -> f64 {
    let mut m: Vec<C64> = order
        .iter()
        .flat_map(|&r| order.iter().map(move |&k| a[r * n + k]))
        .collect();
    let largest = |m: &[C64]| m.iter().fold(0.0, |x, z| f64::max(x, z.abs()));
    let start = largest(&m);
    let mut peak = start;
    for k in 0..n {
        for i in k + 1..n {
            let f = m[i * n + k] / m[k * n + k];
            if f != C64::ZERO {
                for j in k + 1..n {
                    m[i * n + j] = m[i * n + j] - f * m[k * n + j];
                    peak = peak.max(m[i * n + j].abs());
                }
            }
        }
    }
    peak / start
}

/// `max |b - A x| / (|A| |x| + |b|)` of the sparse solve, in max norms.
fn backward_error(spec: &NetworkSpec) -> (f64, usize) {
    let f = with_cx(|cx| factor_with_backend(spec, BackendKind::SparseLdlt, cx)).expect("factor");
    let at = voltages(&with_cx(|cx| f.solve(cx)).expect("a solution"));
    let asm = f.assembled();
    let a = asm.sparse_matrix().expect("a sparse assembly");
    let x: Vec<C64> = (0..a.n()).map(|u| at[asm.unknown_nodes(u)[0]]).collect();
    let max = |v: &mut dyn Iterator<Item = f64>| v.fold(0.0, f64::max);
    let residual = max(&mut (0..a.n()).map(|r| {
        a.row(r)
            .fold(asm.rhs()[r], |acc, (k, v)| acc - v * x[k])
            .abs()
    }));
    let norm = max(&mut (0..a.n()).map(|r| a.row(r).map(|(_, v)| v.abs()).sum()));
    let scale =
        norm * max(&mut x.iter().map(|z| z.abs())) + max(&mut asm.rhs().iter().map(|z| z.abs()));
    let delayed = f.sparse_factor().expect("stats").pivots_delayed;
    (residual / scale, delayed)
}

#[test]
fn pivot_growth_is_bounded_at_every_x_over_r() {
    for xr in [1.0, 10.0, 100.0, 1e4] {
        let buses = radial(3, 60, Some(xr));
        let plain = spec_of(&buses);
        let mut banked = spec_of(&buses);
        for k in [4, 6] {
            for w in 0..3 {
                let id = format!("cap{k}.{w}");
                let kvar = c(0.0, -3.0);
                banked
                    .elements
                    .push(imp(&id, &node(k, w), &node(k, NEUTRAL), kvar));
            }
        }
        for (name, spec, bound) in [("lines", &plain, Some(3.0)), ("bank", &banked, None)] {
            let asm = assemble(spec).expect("an assembly");
            let n = asm.unknowns();
            let mut shuffled: Vec<usize> = (0..n).collect();
            let mut rng = Rng(17);
            for i in (1..n).rev() {
                shuffled.swap(i, rng.below(i + 1));
            }
            let orders = [(0..n).collect(), (0..n).rev().collect(), shuffled];
            let worst = orders
                .iter()
                .map(|o: &Vec<usize>| growth(asm.matrix(), n, o))
                .fold(0.0, f64::max);
            let (error, delayed) = backward_error(spec);
            verdict(
                &format!("growth/{name}/{xr}"),
                bound.is_none_or(|b| worst <= b) && error < 1e-14,
                &format!(
                    "growth {worst} without pivoting; backward error {error:e}, {delayed} delayed pivots"
                ),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------

fn source(pos: &str, volts: f64) -> Element {
    let (pos, neg, emf) = (pos.into(), "gnd".into(), c(volts, 0.0));
    el("s".into(), ElementKind::IdealSource { pos, neg, emf })
}

fn names(nodes: &[&str]) -> Vec<String> {
    nodes.iter().map(|n| (*n).to_string()).collect()
}

#[test]
fn a_nonsymmetric_matrix_is_refused_and_never_symmetrized() {
    let pair = ElementKind::Series {
        from: names(&["s", "s"]),
        to: names(&["x", "y"]),
        z: vec![c(0.4, 0.9), c(0.05, 0.3), c(0.1, 0.2), c(0.5, 1.1)],
        shunt_half: None,
    };
    let spec = net(
        names(&["gnd", "s", "x", "y"]),
        vec![
            source("s", 230.0),
            el("pair".into(), pair),
            imp("lx", "x", "gnd", c(8.0, 2.0)),
            imp("ly", "y", "gnd", c(9.0, 1.0)),
        ],
    );
    assert!(with_cx(|cx| solve(&spec, cx)).is_ok(), "dense LU takes it");
    let e = with_cx(|cx| factor_with_backend(&spec, BackendKind::SparseLdlt, cx).err());
    let named = matches!(&e, Some(AcNetError::SparseNonsymmetric { unknowns: 2, row, column, .. })
        if row == "x" && column == "y");
    verdict("refuse/nonsymmetric", named, &format!("{e:?}"));
}

#[test]
fn a_singular_matrix_is_refused_as_dense_lu_refuses_it() {
    let draw = |to: &str| {
        let (from, to, current) = ("gnd".into(), to.into(), c(1.0, 0.0));
        el("i".into(), ElementKind::CurrentSource { from, to, current })
    };
    let rank_loss = |spec: &NetworkSpec, backend| match with_cx(|cx| {
        factor_with_backend(spec, backend, cx).err()
    }) {
        Some(AcNetError::NumericalRankLoss(r)) => r,
        other => panic!("{backend:?}: {other:?}"),
    };
    // Equal and opposite reactances: the node's admittance is exactly zero.
    let resonant = net(
        names(&["gnd", "m"]),
        vec![
            imp("l", "m", "gnd", c(0.0, 2.0)),
            imp("c", "m", "gnd", c(0.0, -2.0)),
            draw("m"),
        ],
    );
    // Two nodes tied to the rest by almost nothing.
    let adrift = net(
        names(&["gnd", "p", "q"]),
        vec![
            imp("pq", "p", "q", c(1e-3, 1e-3)),
            imp("leak", "p", "gnd", c(1e18, 0.0)),
            draw("q"),
        ],
    );
    for (case, spec, at) in [
        ("resonant", &resonant, vec!["m"]),
        ("adrift", &adrift, vec!["p", "q"]),
    ] {
        let dense = rank_loss(spec, BackendKind::DenseLu);
        let sparse = rank_loss(spec, BackendKind::SparseLdlt);
        let ok = sparse.terminals == at
            && dense.terminals == at
            && sparse.lossless_resonance_suspected == dense.lossless_resonance_suspected;
        verdict(&format!("refuse/{case}"), ok, &format!("{sparse}"));
    }
    let exact = rank_loss(&resonant, BackendKind::SparseLdlt);
    verdict(
        "refuse/exact",
        exact.method == ConditionMethod::ExactZeroPivot && exact.lossless_resonance_suspected,
        &format!("{exact}"),
    );
}

#[test]
fn the_limit_and_a_cancellation_are_kept() {
    let spec = spec_of(&radial(8, 700, None));
    let unknowns = with_cx(|cx| factor(&spec, cx))
        .expect("a factor")
        .assembled()
        .unknowns();
    let e = with_cx(|cx| factor_with_backend(&spec, BackendKind::DenseLu, cx).err());
    let ok = matches!(e, Some(AcNetError::TooLarge { count, limit, .. })
        if count == unknowns && limit == DENSE_N_MAX);
    verdict("refuse/dense_past_its_limit", ok, &format!("{e:?}"));

    let gate = CancelGate::new();
    gate.request();
    let e = with_gate(&gate, |cx| factor(&spec, cx).err());
    let ok = e == Some(AcNetError::Cancelled);
    verdict("refuse/cancelled", ok, &format!("{e:?}"));
}
