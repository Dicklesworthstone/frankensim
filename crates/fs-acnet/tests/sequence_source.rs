//! fs-acnet's three-phase source with its own zero-sequence impedance (FE
//! plan §5.5, bead B-W1-STUDY-03). One JSONL verdict per case.
//! - Bolted three-phase, line-to-line, line-to-neutral and two-line-to-
//!   neutral faults at its terminals against the sequence formulas, for a
//!   `Z0` of zero, below `Z1`, equal to it and above it, at another angle.
//! - The line-to-neutral fault is 1.5 times the three-phase one at `Z0 = 0`
//!   and equal to it at `Z0 = Z1`.
//! - An unbalanced load behind a neutral that is not the reference, against
//!   the source's own terminal law; and the same source as ideal EMFs behind
//!   a coupled 3 x 3 matrix.
//! - X/R at its terminals, both ways, `(2 X1 + X0) / (2 R1 + R0)`.
//! - `peak_multimode` refuses it below `Z1`, and names the neutral branch.
//! - Every refusal.
//!
//! No-claim boundary: a constant-EMF source at one frequency. Nothing here
//! says what a utility's impedances are.

use fs_acnet::{
    AcNetError, DrivingPoint, Element, ElementCurrents, ElementKind, FaultBranch, FaultReport,
    MultimodeCause, MultimodeControls, MultimodeOutcome, NetworkReport, NetworkSpec,
    PhasorConvention, SequenceSource, TerminalCurrent, factor, peak_multimode, solve, x_over_r,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/sequence-source\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn near(case: &str, got: C64, want: C64) {
    let error = (got - want).abs() / want.abs();
    verdict(
        case,
        error <= 1e-11,
        &format!("got {got:?}, want {want:?}, relative {error:e}"),
    );
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 11,
                kernel_id: 4131,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

const fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

const Z1: C64 = c(0.004, 0.012);

/// `Z0` with its case name: zero, below `Z1` at another angle, equal to it,
/// and above it.
const ZEROS: [(&str, C64); 4] = [
    ("zero", C64::ZERO),
    ("below", c(0.003, 0.002)),
    ("equal", Z1),
    ("above", c(0.02, 0.03)),
];

/// 120 V, in the rotation a, b, c.
fn emf() -> [C64; 3] {
    let h = 120.0 * 0.75_f64.sqrt();
    [c(120.0, 0.0), c(-60.0, -h), c(-60.0, h)]
}

fn source(neutral: &str, z0_ohm: C64) -> SequenceSource {
    SequenceSource {
        lines: ["a", "b", "c"].map(String::from),
        neutral: neutral.into(),
        emf_v: emf(),
        z1_ohm: Z1,
        z2_ohm: Z1,
        z0_ohm,
    }
}

fn net(nodes: &[&str], from: &SequenceSource, more: Vec<Element>) -> NetworkSpec {
    let built = from.elements("util").expect("the source is well formed");
    let nodes = nodes.iter().map(|n| (*n).to_string());
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: nodes.chain(built.star).collect(),
        elements: built.elements.into_iter().chain(more).collect(),
    }
}

fn z(id: &str, a: &str, b: &str, z: C64) -> Element {
    Element {
        id: id.into(),
        kind: ElementKind::Impedance {
            a: a.into(),
            b: b.into(),
            z,
        },
    }
}

fn bolted(from: &str, to: &str) -> FaultBranch {
    FaultBranch {
        id: format!("F-{from}-{to}"),
        from: from.into(),
        to: to.into(),
        z_ohm: C64::ZERO,
    }
}

fn fault(spec: &NetworkSpec, branches: &[FaultBranch]) -> FaultReport {
    with_cx(|cx| factor(spec, cx)?.fault(branches, cx)).expect("the fault solves")
}

/// The current the network delivers into the fault at `node`.
fn into(report: &FaultReport, node: &str) -> C64 {
    let terminal = report.terminals.iter().find(|t| t.node == node);
    match terminal.expect("a fault terminal").current_into_fault {
        TerminalCurrent::Computed(i) => i,
        TerminalCurrent::Indeterminate(reason) => panic!("{node}: {reason:?}"),
    }
}

#[test]
fn terminal_faults_match_the_sequence_formulas() {
    let [ea, eb, ec] = emf();
    for (name, z0) in ZEROS {
        let spec = net(&["gnd", "a", "b", "c"], &source("gnd", z0), Vec::new());
        let case = |what: &str| format!("{what}_z0_{name}");

        let open = with_cx(|cx| solve(&spec, cx)).expect("solves");
        for (node, want) in ["a", "b", "c"].iter().zip([ea, eb, ec]) {
            near(&case(&format!("open_{node}")), voltage(&open, node), want);
        }

        let three = fault(&spec, &[bolted("a", "b"), bolted("b", "c")]);
        near(&case("three_phase"), into(&three, "a"), ea / Z1);

        let lines = fault(&spec, &[bolted("b", "c")]);
        let want = (eb - ec) / Z1.scale(2.0);
        near(&case("line_line"), into(&lines, "b"), want);

        let single = fault(&spec, &[bolted("a", "gnd")]);
        let want = ea.scale(3.0) / (Z1.scale(2.0) + z0);
        near(&case("line_neutral"), into(&single, "a"), want);

        let double = fault(&spec, &[bolted("b", "gnd"), bolted("c", "gnd")]);
        let want = ea.scale(-3.0) / (Z1 + z0.scale(2.0));
        near(
            &case("two_lines_neutral"),
            into(&double, "b") + into(&double, "c"),
            want,
        );
    }
}

/// Taking `Z0 = Z1` where none is stated reads the line-to-neutral fault a
/// third too low against `Z0 = 0`.
#[test]
fn a_zero_z0_gives_one_and_a_half_times_the_three_phase_fault() {
    let ratio = |z0| {
        let spec = net(&["gnd", "a", "b", "c"], &source("gnd", z0), Vec::new());
        let single = into(&fault(&spec, &[bolted("a", "gnd")]), "a").abs();
        let three = fault(&spec, &[bolted("a", "b"), bolted("b", "c")]);
        single / into(&three, "a").abs()
    };
    let (zero, equal) = (ratio(C64::ZERO), ratio(Z1));
    verdict(
        "ratio",
        (zero - 1.5).abs() < 1e-11 && (equal - 1.0).abs() < 1e-11,
        &format!("Z0 = 0 gives {zero}, Z0 = Z1 gives {equal}"),
    );
}

fn voltage(report: &NetworkReport, node: &str) -> C64 {
    let found = report.node_voltages.iter().find(|v| v.node == node);
    found.expect("a node").voltage
}

/// The current out of the source at each line, from its Thevenin elements.
fn out_of(report: &NetworkReport) -> [C64; 3] {
    ["util.a", "util.b", "util.c"].map(|id| {
        let element = report.elements.iter().find(|e| e.id == id);
        match &element.expect("a source element").currents {
            ElementCurrents::Computed(i) => -i[0],
            ElementCurrents::Indeterminate(reason) => panic!("{id}: {reason:?}"),
        }
    })
}

fn unbalanced_load(neutral: &str) -> Vec<Element> {
    vec![
        z("load-a", "a", neutral, c(1.0, 0.2)),
        z("load-b", "b", neutral, c(4.0, 0.0)),
        z("load-ca", "c", "a", c(2.0, 1.0)),
    ]
}

#[test]
fn an_unbalanced_load_sees_the_stated_terminal_law() {
    for (name, z0) in ZEROS {
        // The neutral is grounded through a resistance and carries current.
        let mut more = unbalanced_load("n");
        more.push(z("ground", "n", "gnd", c(0.3, 0.0)));
        more.push(z("stray", "a", "gnd", c(20.0, 0.0)));
        let spec = net(&["gnd", "a", "b", "c", "n"], &source("n", z0), more);
        let report = with_cx(|cx| solve(&spec, cx)).expect("solves");
        let currents = out_of(&report);
        let total = currents[0] + currents[1] + currents[2];
        verdict(
            &format!("the_neutral_is_loaded_z0_{name}"),
            total.abs() > 10.0 && voltage(&report, "n").abs() > 0.1,
            &format!("{total:?}"),
        );
        for (k, line) in ["a", "b", "c"].iter().enumerate() {
            let got = voltage(&report, line) - voltage(&report, "n");
            let want = emf()[k] - Z1 * currents[k] - (z0 - Z1).scale(1.0 / 3.0) * total;
            near(&format!("law_{line}_z0_{name}"), got, want);
        }
    }
}

/// The same source as ideal EMFs behind its phase impedance matrix, which
/// exists only for a `Z0` other than zero.
#[test]
fn the_coupled_matrix_form_gives_the_same_voltages() {
    for (name, z0) in ZEROS.into_iter().skip(1) {
        let source_form = net(
            &["gnd", "a", "b", "c"],
            &source("gnd", z0),
            unbalanced_load("gnd"),
        );
        let mutual = (z0 - Z1).scale(1.0 / 3.0);
        let own = Z1 + mutual;
        let mut elements = unbalanced_load("gnd");
        for (k, emf) in emf().into_iter().enumerate() {
            elements.push(Element {
                id: format!("emf{k}"),
                kind: ElementKind::IdealSource {
                    pos: format!("e{k}"),
                    neg: "gnd".into(),
                    emf,
                },
            });
        }
        elements.push(Element {
            id: "matrix".into(),
            kind: ElementKind::Series {
                from: (0..3).map(|k| format!("e{k}")).collect(),
                to: ["a", "b", "c"].map(String::from).to_vec(),
                z: vec![
                    own, mutual, mutual, mutual, own, mutual, mutual, mutual, own,
                ],
                shunt_half: None,
            },
        });
        let matrix_form = NetworkSpec {
            nodes: ["gnd", "a", "b", "c", "e0", "e1", "e2"]
                .map(String::from)
                .to_vec(),
            elements,
            ..source_form.clone()
        };
        let [one, other] =
            [&source_form, &matrix_form].map(|spec| with_cx(|cx| solve(spec, cx)).expect("solves"));
        for line in ["a", "b", "c"] {
            let case = format!("matrix_{line}_z0_{name}");
            near(&case, voltage(&one, line), voltage(&other, line));
        }
    }
}

#[test]
fn x_over_r_reads_both_impedances() {
    for (name, z0) in ZEROS {
        let spec = net(&["gnd", "a", "b", "c"], &source("gnd", z0), Vec::new());
        let at = DrivingPoint::Between("a".into(), "gnd".into());
        let got = with_cx(|cx| x_over_r(&spec, &at, cx)).expect("a ratio");
        let want = (2.0 * Z1.im + z0.im) / (2.0 * Z1.re + z0.re);
        let complex = got.complex_thevenin.expect("a resistance");
        let separate = got.separate_rx.expect("a resistance").x_over_r;
        verdict(
            &format!("x_over_r_z0_{name}"),
            (complex / want - 1.0).abs() < 1e-11 && (separate / want - 1.0).abs() < 1e-11,
            &format!("complex {complex}, separate {separate}, want {want}"),
        );
    }
}

#[test]
fn the_multimode_peak_refuses_a_z0_below_z1_by_name() {
    let controls = MultimodeControls {
        max_states: 16,
        max_evaluations: 100_000,
        relative_gap: 1e-9,
    };
    for (name, z0) in ZEROS {
        // Lines behind the source, so that every loop has an inductance.
        let more = vec![z("feeder", "a", "bus", c(0.01, 0.002))];
        let spec = net(&["gnd", "a", "b", "c", "bus"], &source("gnd", z0), more);
        let got = with_cx(|cx| peak_multimode(&spec, &[bolted("bus", "gnd")], &controls, cx));
        let got = got.expect("an outcome");
        let refused = match &got {
            MultimodeOutcome::OutOfRange(r) => {
                r.element.as_deref() == Some("util.n")
                    && matches!(
                        r.cause,
                        MultimodeCause::NegativeResistance | MultimodeCause::CapacitiveReactance
                    )
            }
            MultimodeOutcome::Computed(_) => false,
        };
        let below = matches!(name, "zero" | "below");
        verdict(
            &format!("multimode_z0_{name}"),
            refused == below && matches!(got, MultimodeOutcome::Computed(_)) != below,
            &format!("{got:?}"),
        );
    }
}

#[test]
fn an_equal_z0_needs_no_star_point() {
    let equal = source("gnd", Z1).elements("util").expect("well formed");
    let below = source("gnd", C64::ZERO).elements("util").expect("built");
    let ids =
        |elements: &[Element]| -> Vec<String> { elements.iter().map(|e| e.id.clone()).collect() };
    verdict(
        "star_point",
        equal.star.is_none()
            && equal.neutral_ohm == C64::ZERO
            && ids(&equal.elements) == ["util.a", "util.b", "util.c"]
            && below.star.as_deref() == Some("util.s")
            && ids(&below.elements) == ["util.a", "util.b", "util.c", "util.n"],
        &format!("{equal:?} / {below:?}"),
    );
    near("neutral_ohm", below.neutral_ohm, Z1.scale(-1.0 / 3.0));
}

#[test]
fn a_source_that_is_not_one_is_refused() {
    type Change = fn(&mut SequenceSource);
    let changes: [(&str, Change, &str); 8] = [
        ("zero_z1", |s| s.z1_ohm = C64::ZERO, "z1_ohm must not be"),
        (
            "other_z2",
            |s| s.z2_ohm = c(0.004, 0.02),
            "z2_ohm must equal",
        ),
        ("nan", |s| s.z0_ohm = c(f64::NAN, 0.0), "must be finite"),
        (
            "emf",
            |s| s.emf_v[1] = c(0.0, f64::INFINITY),
            "must be finite",
        ),
        (
            "negative_r0",
            |s| s.z0_ohm = c(-1e-3, 0.1),
            "must not be negative",
        ),
        (
            "negative_r1",
            |s| {
                s.z1_ohm = c(-1e-3, 0.1);
                s.z2_ohm = s.z1_ohm;
            },
            "must not be negative",
        ),
        (
            "one_line_twice",
            |s| s.lines[2] = "a".into(),
            "four different",
        ),
        (
            "line_as_neutral",
            |s| s.neutral = "b".into(),
            "four different",
        ),
    ];
    for (case, change, words) in changes {
        let mut changed = source("gnd", C64::ZERO);
        change(&mut changed);
        let got = changed.elements("util");
        verdict(
            case,
            matches!(&got, Err(AcNetError::BadSequenceSource { element, reason })
                if element == "util" && reason.contains(words)),
            &format!("{got:?}"),
        );
    }
}
