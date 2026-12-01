//! FS-K3 bundle segments (B-W1-LINE-01, slice 2): a straight bundle's series
//! impedance stamped as one coupled `Series` element and solved by fs-acnet.
//! One JSONL verdict per case.
//!
//! - O1: App. B.3's branch-circuit drop (12 AWG copper, 30 m one way, 20 A)
//!   against `I 2 l rho / A` at the DC limit, across a span of
//!   resistivities, and at 60 Hz against the skin and loop-inductance
//!   closed forms.
//! - O3: coupled parallel conductors (two per pole). Symmetric arrangements
//!   split the current equally; a grouped one does not at 60 Hz, but does at
//!   the DC limit. Reordering the conductors permutes the currents.
//! - O0: the bundle-current-imbalance diagnostic, zero for a closing bundle
//!   and `|I_remote| / |I_line|` when a fault returns partly outside it.
//!
//! The card-backed form of App. B.3, at each temperature point of the
//! compiled copper and aluminum cards, runs through the `acnet` verb, which
//! resolves the cards. These cases take resistivity as a number.
//!
//! No-claim boundary: nothing here shows that a real cable's geometry or
//! resistivity is right, or that proximity effect is negligible for it.

use core::f64::consts::PI;
use fs_acnet::line::{
    BundleConductor, Filament, LineError, MU_0_H_PER_M, RoundSegment, bundle_current_imbalance,
    internal_impedance_per_metre, segment_impedance, series_impedance_matrix,
};
use fs_acnet::{
    Element, ElementCurrents, ElementKind, NetworkReport, NetworkSpec, PhasorConvention, solve,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// App. B.3: the IACS copper card's resistivity at 20 C [ohm m].
const RHO_20: f64 = 1.7241e-8;
/// App. B.3: 12 AWG area [m^2].
const AREA: f64 = 3.31e-6;
/// App. B.3: one-way run [m].
const ONE_WAY: f64 = 30.0;
/// App. B.3: load current [A].
const LOAD: f64 = 20.0;
/// A declared axis spacing for the pair [m] (no cable's geometry claimed).
const SPACING: f64 = 5e-3;
/// A frequency low enough that every inductive and skin term is below
/// 1e-9 of the resistive drop: the DC limit.
const DC_LIMIT_HZ: f64 = 1e-6;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/line_bundle\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":\"{detail}\"}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn radius() -> f64 {
    (AREA / PI).sqrt()
}

fn conductor(u: f64, v: f64, resistivity_ohm_m: f64) -> BundleConductor {
    BundleConductor {
        position_m: [u, v],
        radius_m: radius(),
        resistivity_ohm_m,
    }
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_string()).collect()
}

fn run(spec: &NetworkSpec) -> NetworkReport {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default())
        .scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 13,
                    kernel_id: 4102,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            solve(spec, &cx)
        })
        .unwrap()
}

fn voltage(report: &NetworkReport, node: &str) -> C64 {
    report
        .node_voltages
        .iter()
        .find(|v| v.node == node)
        .map_or(C64::ZERO, |v| v.voltage)
}

fn currents(report: &NetworkReport, id: &str) -> Vec<C64> {
    let element = report.elements.iter().find(|e| e.id == id).unwrap();
    let ElementCurrents::Computed(currents) = &element.currents else {
        panic!("{id}: currents not computed");
    };
    currents.clone()
}

/// A 120 V source at the panel feeds the bundle; at the far end a load draws
/// `LOAD` amperes from `ld_l` into `ld_n`. Conductor `i` runs from `from[i]`
/// to `to[i]`. Returns the drop `V(src) - V(ld_l) + V(ld_n)` and the
/// conductor currents (positive from `from` to `to`).
fn branch_circuit(
    conductors: &[BundleConductor],
    from: &[&str],
    to: &[&str],
    frequency_hz: f64,
) -> (C64, Vec<C64>) {
    let segment = segment_impedance(conductors, ONE_WAY, frequency_hz).unwrap();
    let line = segment
        .series_element("line", names(from), names(to))
        .unwrap();
    let spec = NetworkSpec {
        frequency_hz,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: names(&["src", "gnd", "ld_l", "ld_n"]),
        elements: vec![
            Element {
                id: "source".into(),
                kind: ElementKind::IdealSource {
                    pos: "src".into(),
                    neg: "gnd".into(),
                    emf: C64::new(120.0, 0.0),
                },
            },
            line,
            Element {
                id: "load".into(),
                kind: ElementKind::CurrentSource {
                    from: "ld_l".into(),
                    to: "ld_n".into(),
                    current: C64::new(LOAD, 0.0),
                },
            },
        ],
    };
    let report = run(&spec);
    let drop = voltage(&report, "src") - voltage(&report, "ld_l") + voltage(&report, "ld_n");
    let k = conductors.len();
    (drop, currents(&report, "line")[..k].to_vec())
}

fn pair(resistivity_ohm_m: f64) -> [BundleConductor; 2] {
    [
        conductor(0.0, 0.0, resistivity_ohm_m),
        conductor(SPACING, 0.0, resistivity_ohm_m),
    ]
}

#[test]
fn o1_branch_circuit_drop_app_b3() {
    // App. B.3's printed figures from its inputs. It prints R = 0.3126 ohm;
    // its own inputs give 60 m x 5.2088e-3 ohm/m = 0.31253 ohm, which is
    // 0.3125 to four figures (reported to FE). The drop and the percentage
    // agree with the printed values.
    let r_per_metre = RHO_20 / AREA;
    let round_trip = 2.0 * ONE_WAY * r_per_metre;
    let closed = LOAD * round_trip;
    let percent = 100.0 * closed / 120.0;
    verdict(
        "o1_app_b3_printed_figures",
        (r_per_metre * 1e3 - 5.209).abs() <= 5e-4
            && (round_trip - 0.31253).abs() <= 5e-6
            && (closed - 6.25).abs() <= 5e-3
            && (percent - 5.2).abs() <= 5e-2,
        &format!(
            "R' {r_per_metre:e} ohm/m (printed 5.209e-3), R {round_trip} ohm (printed 0.3126; 0.3125 to four figures), drop {closed} V (6.25), {percent} % of 120 V (5.2)"
        ),
    );
    // The solve at the DC limit: the in-phase drop is I 2 l rho / A, for
    // resistivities across the copper and aluminum conductor cards' spans.
    for rho in [1.65e-8, RHO_20, 2.2e-8, 2.8264e-8, 3.74e-8] {
        let expected = LOAD * 2.0 * ONE_WAY * rho / AREA;
        let (drop, _) = branch_circuit(&pair(rho), &["src", "gnd"], &["ld_l", "ld_n"], DC_LIMIT_HZ);
        let segment = segment_impedance(&pair(rho), ONE_WAY, DC_LIMIT_HZ).unwrap();
        let r_dc: f64 = segment.r_dc_ohm.iter().sum();
        let error = (drop.re - expected).abs() / expected;
        verdict(
            "o1_app_b3_dc_limit",
            error <= 1e-12
                && drop.im.abs() <= 1e-8 * expected
                && (LOAD * r_dc - expected).abs() <= 1e-14 * expected,
            &format!(
                "rho {rho:e}: drop {}+{}i V, I 2 l rho / A {expected} V, relative {error:e}; I sum(R_dc) {} V",
                drop.re,
                drop.im,
                LOAD * r_dc
            ),
        );
    }
    // At 60 Hz the in-phase drop rises by the skin effect, R_ac / R_dc - 1 =
    // rv^4 / 192, and the quadrature drop is I w L_loop with the two-wire
    // loop form plus both conductors' internal mu0 / (8 pi).
    let frequency = 60.0;
    let omega = 2.0 * PI * frequency;
    let (drop, _) = branch_circuit(&pair(RHO_20), &["src", "gnd"], &["ld_l", "ld_n"], frequency);
    let rv = radius() * (omega * MU_0_H_PER_M / RHO_20).sqrt();
    let excess = drop.re / closed - 1.0;
    let skin = rv.powi(4) / 192.0;
    let (r, d, l) = (radius(), SPACING, ONE_WAY);
    let loop_inductance =
        MU_0_H_PER_M / PI * l * ((d / r).ln() + (r - d) / l + (d * d - r * r) / (4.0 * l * l))
            + MU_0_H_PER_M * l / (4.0 * PI);
    let quadrature = LOAD * omega * loop_inductance;
    let reactive_error = (drop.im - quadrature).abs() / quadrature;
    verdict(
        "o1_app_b3_sixty_hertz",
        (excess - skin).abs() <= 1e-2 * skin && reactive_error <= 1e-6,
        &format!(
            "drop {}+{}i V; in-phase excess {excess:e} vs rv^4/192 {skin:e} (rv {rv}); quadrature {} V vs I w L_loop {quadrature} V, relative {reactive_error:e}",
            drop.re, drop.im, drop.im
        ),
    );
}

/// Two conductors per pole in the order `[La, Lb, Na, Nb]`.
fn parallels(positions: [[f64; 2]; 4]) -> Vec<BundleConductor> {
    positions
        .iter()
        .map(|&[u, v]| conductor(u, v, RHO_20))
        .collect()
}

const PARALLEL_FROM: [&str; 4] = ["src", "src", "gnd", "gnd"];
const PARALLEL_TO: [&str; 4] = ["ld_l", "ld_l", "ld_n", "ld_n"];

#[test]
fn o3_coupled_parallel_conductors() {
    let d = SPACING;
    let symmetric = [
        // A 180 degree rotation about the square's centre maps La to Lb and
        // Na to Nb.
        ("square_diagonal", [[0.0, 0.0], [d, d], [d, 0.0], [0.0, d]]),
        // A mirror about the row's centre maps La to Lb and Na to Nb.
        (
            "flat_mirrored",
            [[0.0, 0.0], [3.0 * d, 0.0], [d, 0.0], [2.0 * d, 0.0]],
        ),
    ];
    for (name, positions) in symmetric {
        let (_, i) = branch_circuit(&parallels(positions), &PARALLEL_FROM, &PARALLEL_TO, 60.0);
        let split_l = (i[0] - i[1]).abs() / i[0].abs();
        let split_n = (i[2] - i[3]).abs() / i[2].abs();
        let kcl = (i[0] + i[1] - C64::new(LOAD, 0.0)).abs() / LOAD;
        let imbalance = bundle_current_imbalance(&i).unwrap();
        verdict(
            "o3_parallels_symmetric_split",
            split_l <= 1e-12 && split_n <= 1e-12 && kcl <= 1e-12 && imbalance <= 1e-12,
            &format!(
                "{name}: La {}+{}i A, Lb {}+{}i A, split L {split_l:e}, split N {split_n:e}, KCL {kcl:e}, imbalance {imbalance:e}",
                i[0].re, i[0].im, i[1].re, i[1].im
            ),
        );
    }
    // Grouped La Lb Na Nb in a row: Lb sits beside the returns, so its loop
    // inductance is lower and it carries more of the current at 60 Hz. At
    // the DC limit only the equal resistances matter.
    let grouped = [[0.0, 0.0], [d, 0.0], [2.0 * d, 0.0], [3.0 * d, 0.0]];
    let (_, ac) = branch_circuit(&parallels(grouped), &PARALLEL_FROM, &PARALLEL_TO, 60.0);
    let (_, dc) = branch_circuit(
        &parallels(grouped),
        &PARALLEL_FROM,
        &PARALLEL_TO,
        DC_LIMIT_HZ,
    );
    let ac_split = (ac[0] - ac[1]).abs() / ac[0].abs();
    let dc_split = (dc[0] - dc[1]).abs() / dc[0].abs();
    verdict(
        "o3_parallels_grouped_split",
        ac[1].abs() > ac[0].abs() && ac_split > 1e-3 && dc_split <= 1e-9,
        &format!(
            "60 Hz: |La| {} A, |Lb| {} A, split {ac_split:e}; DC limit split {dc_split:e}",
            ac[0].abs(),
            ac[1].abs()
        ),
    );
    // Reordering the bundle permutes the currents: [Na, Lb, Nb, La].
    let order = [2, 1, 3, 0];
    let permuted = order.map(|j| grouped[j]);
    let from = order.map(|j| PARALLEL_FROM[j]);
    let to = order.map(|j| PARALLEL_TO[j]);
    let (_, p) = branch_circuit(&parallels(permuted), &from, &to, 60.0);
    let worst = order
        .iter()
        .enumerate()
        .map(|(slot, &j)| (p[slot] - ac[j]).abs() / ac[j].abs())
        .fold(0.0, f64::max);
    verdict(
        "o3_parallels_permutation",
        worst <= 1e-12,
        &format!("worst relative change after reordering {worst:e}"),
    );
}

#[test]
fn o0_imbalance_measures_the_return_outside_the_bundle() {
    // A bolted line-to-EGC fault at the far end, with a remote bond (a
    // resistive bound, 0.5 ohm) from the fault point to the source ground.
    let bundle = pair(RHO_20);
    let segment = segment_impedance(&bundle, ONE_WAY, 60.0).unwrap();
    let line = segment
        .series_element("line", names(&["src", "gnd"]), names(&["fault", "fault"]))
        .unwrap();
    let spec = NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: names(&["src", "gnd", "fault"]),
        elements: vec![
            Element {
                id: "source".into(),
                kind: ElementKind::IdealSource {
                    pos: "src".into(),
                    neg: "gnd".into(),
                    emf: C64::new(120.0, 0.0),
                },
            },
            line,
            Element {
                id: "remote".into(),
                kind: ElementKind::Impedance {
                    a: "fault".into(),
                    b: "gnd".into(),
                    z: C64::new(0.5, 0.0),
                },
            },
        ],
    };
    let report = run(&spec);
    let i = currents(&report, "line");
    let remote = currents(&report, "remote")[0];
    let imbalance = bundle_current_imbalance(&i[..2]).unwrap();
    let expected = remote.abs() / i[0].abs().max(i[1].abs());
    verdict(
        "o0_imbalance_remote_return",
        (imbalance - expected).abs() <= 1e-12 && imbalance > 1e-2,
        &format!(
            "line {} A, EGC {} A, remote {} A: imbalance {imbalance}, |I_remote| / max |i| {expected}",
            i[0].abs(),
            i[1].abs(),
            remote.abs()
        ),
    );
    let direct = bundle_current_imbalance(&[C64::new(20.0, 0.0), C64::new(-12.0, 0.0)]);
    let zero = bundle_current_imbalance(&[C64::ZERO, C64::ZERO]);
    verdict(
        "o0_imbalance_definition",
        direct == Some(0.4) && zero.is_none(),
        &format!("[20, -12] gives {direct:?}; all zero gives {zero:?}"),
    );
}

#[test]
fn o0_segment_matches_the_kernels() {
    let bundle = [
        conductor(0.0, 0.0, RHO_20),
        conductor(SPACING, 0.0, 2.8264e-8),
        conductor(0.5 * SPACING, 0.8 * SPACING, RHO_20),
    ];
    let segment = segment_impedance(&bundle, ONE_WAY, 60.0).unwrap();
    let explicit: Vec<RoundSegment> = bundle
        .iter()
        .map(|c| RoundSegment {
            axis: Filament {
                start: [c.position_m[0], c.position_m[1], 0.0],
                end: [c.position_m[0], c.position_m[1], ONE_WAY],
            },
            radius_m: c.radius_m,
        })
        .collect();
    let rho: Vec<f64> = bundle.iter().map(|c| c.resistivity_ohm_m).collect();
    let z = series_impedance_matrix(&explicit, &rho, 60.0).unwrap();
    let same = segment.z_ohm == z;
    let per_metre = segment.per_metre();
    let worst = per_metre
        .iter()
        .zip(&z)
        .map(|(&p, &v)| (p.scale(ONE_WAY) - v).abs() / v.abs())
        .fold(0.0, f64::max);
    let internal = internal_impedance_per_metre(radius(), RHO_20, 60.0).unwrap();
    let r_dc_ok = (segment.r_dc_ohm[0] - RHO_20 * ONE_WAY / AREA).abs()
        <= 1e-14 * segment.r_dc_ohm[0]
        && segment.r_dc_ohm[0] <= internal.re * ONE_WAY;
    verdict(
        "o0_segment_equals_kernel_matrix",
        same && worst <= 1e-15 && r_dc_ok && segment.conductors() == 3,
        &format!(
            "bitwise equal to series_impedance_matrix {same}, per-metre round trip {worst:e}, R_dc {} ohm",
            segment.r_dc_ohm[0]
        ),
    );
}

#[test]
fn refusals_are_typed() {
    let r = radius();
    let cases: [(&str, Result<_, LineError>, LineError); 5] = [
        (
            "empty_bundle",
            segment_impedance(&[], ONE_WAY, 60.0).map(|_| ()),
            LineError::NotPositive {
                field: "conductors",
                segment: None,
                value: 0.0,
            },
        ),
        (
            "overlapping_conductors",
            segment_impedance(
                &[conductor(0.0, 0.0, RHO_20), conductor(1.5 * r, 0.0, RHO_20)],
                ONE_WAY,
                60.0,
            )
            .map(|_| ()),
            LineError::IntersectingConductors { segments: (0, 1) },
        ),
        (
            "same_position",
            segment_impedance(
                &[conductor(0.0, 0.0, RHO_20), conductor(0.0, 0.0, RHO_20)],
                ONE_WAY,
                60.0,
            )
            .map(|_| ()),
            LineError::IntersectingConductors { segments: (0, 1) },
        ),
        (
            "non_finite_position",
            segment_impedance(
                &[
                    conductor(0.0, 0.0, RHO_20),
                    conductor(f64::NAN, 0.0, RHO_20),
                ],
                ONE_WAY,
                60.0,
            )
            .map(|_| ()),
            LineError::NonFinite {
                field: "position_m",
                segment: Some(1),
            },
        ),
        (
            "zero_length",
            segment_impedance(&pair(RHO_20), 0.0, 60.0).map(|_| ()),
            LineError::NotPositive {
                field: "length_m",
                segment: None,
                value: 0.0,
            },
        ),
    ];
    for (case, got, want) in cases {
        verdict(
            &format!("refusal_{case}"),
            got.as_ref().err() == Some(&want),
            &format!("{got:?}"),
        );
    }
    let segment = segment_impedance(&pair(RHO_20), ONE_WAY, 60.0).unwrap();
    let short_from = segment.series_element("line", names(&["a"]), names(&["b", "c"]));
    let short_to = segment.series_element("line", names(&["a", "b"]), names(&["c"]));
    verdict(
        "refusal_series_shape",
        short_from
            == Err(LineError::ShapeMismatch {
                what: "from",
                expected: 2,
                found: 1,
            })
            && short_to
                == Err(LineError::ShapeMismatch {
                    what: "to",
                    expected: 2,
                    found: 1,
                }),
        &format!("{short_from:?}; {short_to:?}"),
    );
}
