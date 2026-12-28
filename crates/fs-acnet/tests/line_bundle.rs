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
//! - Stranding (slice 3):
//!   - stated as the solid conductor (`A_eff = pi r^2`, `GMR = e^(-1/4) r`),
//!     it reproduces the exact Bessel path up to the stated bounds;
//!   - a stranded pair's resistance is `rho l / A_eff`;
//!   - its loop inductance is the two-wire form at the geometric mean
//!     radius;
//!   - a triplexed balanced set has the three-wire form.
//! - Arrangement helpers (slice 3): flat, triplexed and cradled positions
//!   have the stated spacings. A cradle that does not fit is refused.
//! - Labels and the GMD validity check (slice 3):
//!   - every segment carries proximity `not_modelled`, AC resistance
//!     `skin_only` and inter-segment coupling `not_stamped`;
//!   - a remote return is a purely resistive stamp labelled
//!     `bound_resistive_only`;
//!   - a closing bundle passes the GMD check, and a fault returning
//!     partly outside it does not.
//!
//! The card-backed form of App. B.3, at each temperature point of the
//! compiled copper and aluminum cards, runs through the `acnet` verb, which
//! resolves the cards. These cases take resistivity as a number.
//!
//! No-claim boundary: nothing here shows that a real cable's geometry or
//! resistivity is right, or that proximity effect is negligible for it.

use core::f64::consts::PI;
use fs_acnet::line::{
    BundleConductor, Filament, GmdValidity, LineError, MU_0_H_PER_M, RoundSegment, Stranding,
    bundle_current_imbalance, cradled_positions, flat_positions, gmd_validity,
    internal_impedance_per_metre, remote_return_bound, segment_impedance, series_impedance_matrix,
    touching_pitch, triplexed_positions,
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
        stranding: None,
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
    let huge_half = bundle_current_imbalance(&[
        C64::new(1.5e308, 1.5e308),
        C64::new(-0.75e308, -0.75e308),
    ]);
    let huge_same = bundle_current_imbalance(&[
        C64::new(1.5e308, 1.5e308),
        C64::new(1.5e308, 1.5e308),
    ]);
    let huge_closed = bundle_current_imbalance(&[
        C64::new(1.5e308, 1.5e308),
        C64::new(-1.5e308, -1.5e308),
    ]);
    let subnormal = bundle_current_imbalance(&[C64::new(f64::from_bits(1), 0.0)]);
    let extreme_ok = huge_half.is_some_and(|v| (v - 0.5).abs() <= 1e-15)
        && huge_same.is_some_and(|v| (v - 2.0).abs() <= 1e-15)
        && huge_closed == Some(0.0)
        && subnormal == Some(1.0)
        && matches!(
            gmd_validity(
                &[C64::new(1.5e308, 1.5e308), C64::new(-0.75e308, -0.75e308)],
                0.01
            ),
            Ok(GmdValidity::LeavesBundle { imbalance, .. }) if (imbalance - 0.5).abs() <= 1e-15
        );
    verdict(
        "o0_imbalance_definition",
        direct == Some(0.4) && zero.is_none() && extreme_ok,
        &format!(
            "[20, -12]={direct:?}; zero={zero:?}; huge_half={huge_half:?}; huge_same={huge_same:?}; huge_closed={huge_closed:?}; subnormal={subnormal:?}"
        ),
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

/// A declared stranded 12 AWG conductor: `A_eff` 3.31 mm2 inside a larger
/// outer radius, with a declared GMR factor (no product's values claimed).
const STRANDED_OUTER_RADIUS: f64 = 1.17e-3;
const STRANDED_GMR_FACTOR: f64 = 0.726;

fn stranded(u: f64, v: f64, area_eff_m2: f64, gmr_factor: f64) -> BundleConductor {
    BundleConductor {
        position_m: [u, v],
        radius_m: STRANDED_OUTER_RADIUS,
        resistivity_ohm_m: RHO_20,
        stranding: Some(Stranding {
            area_eff_m2,
            gmr_factor,
        }),
    }
}

/// `w`-scaled loop impedance of conductors 0 and 1 carrying `+I` and `-I`.
fn loop_impedance(z: &[C64]) -> C64 {
    z[0] - z[1] - z[2] + z[3]
}

#[test]
fn o1_stranding_reduces_to_the_solid_conductor() {
    // The solid conductor stated as stranding: A_eff = pi r^2 and
    // GMR = e^(-1/4) r. The self term at the GMR differs from the solid
    // path's external self term plus its internal mu0 l / (8 pi) by
    // (mu0 / 2 pi)(g - r) + O(r^2 / l), and by the solid path's skin change
    // of internal inductance, below rv^4 / 300 of it.
    let r = radius();
    let frequency = 60.0;
    let omega = 2.0 * PI * frequency;
    let as_stranding = |u: f64| BundleConductor {
        stranding: Some(Stranding {
            area_eff_m2: PI * r * r,
            gmr_factor: (-0.25_f64).exp(),
        }),
        ..conductor(u, 0.0, RHO_20)
    };
    let solid = segment_impedance(&pair(RHO_20), ONE_WAY, frequency).unwrap();
    let declared = segment_impedance(
        &[as_stranding(0.0), as_stranding(SPACING)],
        ONE_WAY,
        frequency,
    )
    .unwrap();
    let g = (-0.25_f64).exp() * r;
    let rv = r * (omega * MU_0_H_PER_M / RHO_20).sqrt();
    let resistance = (declared.z_ohm[0].re - solid.z_ohm[0].re).abs() / solid.z_ohm[0].re;
    let reactance = declared.z_ohm[0].im - solid.z_ohm[0].im;
    let end = omega * MU_0_H_PER_M / (2.0 * PI) * (g - r);
    let bound = omega * MU_0_H_PER_M * ONE_WAY / (8.0 * PI) * rv.powi(4) / 300.0
        + omega * MU_0_H_PER_M / (2.0 * PI) * r * r / (4.0 * ONE_WAY);
    let mutual_same = declared.z_ohm[1] == solid.z_ohm[1];
    verdict(
        "o1_stranding_as_solid",
        resistance <= 1e-14 && (reactance - end).abs() <= bound && mutual_same,
        &format!(
            "R relative {resistance:e}; X difference {reactance:e} ohm vs w mu0/2pi (g - r) {end:e} ohm, residual {:e} (allowed {bound:e}); mutual bitwise equal {mutual_same}; the solid path's internal reactance {:e} ohm",
            reactance - end,
            ONE_WAY
                * internal_impedance_per_metre(r, RHO_20, frequency)
                    .unwrap()
                    .im
        ),
    );
}

#[test]
fn o1_stranded_pair_resistance_and_gmr_loop() {
    let (d, l) = (6e-3, ONE_WAY);
    let bundle = [
        stranded(0.0, 0.0, AREA, STRANDED_GMR_FACTOR),
        stranded(d, 0.0, AREA, STRANDED_GMR_FACTOR),
    ];
    // DC: R = rho l / A_eff, also through a solve.
    let expected = LOAD * 2.0 * l * RHO_20 / AREA;
    let segment = segment_impedance(&bundle, l, DC_LIMIT_HZ).unwrap();
    let r_dc_ok = segment
        .r_dc_ohm
        .iter()
        .all(|&r| (r - RHO_20 * l / AREA).abs() <= 1e-15 * r);
    let (drop, _) = branch_circuit(&bundle, &["src", "gnd"], &["ld_l", "ld_n"], DC_LIMIT_HZ);
    let dc_error = (drop.re - expected).abs() / expected;
    verdict(
        "o1_stranded_dc_resistance",
        r_dc_ok && dc_error <= 1e-12 && segment.stranding[0].is_some(),
        &format!(
            "R_dc {} ohm each (rho l / A_eff {} ohm); drop {} V vs I 2 l rho / A_eff {expected} V, relative {dc_error:e}",
            segment.r_dc_ohm[0],
            RHO_20 * l / AREA,
            drop.re
        ),
    );
    // 60 Hz: the loop's inductance is the two-wire form at the GMR, and its
    // resistance rises by the equal-area solid conductor's rv^4 / 192.
    let frequency = 60.0;
    let omega = 2.0 * PI * frequency;
    let z = segment_impedance(&bundle, l, frequency).unwrap().z_ohm;
    let loop_z = loop_impedance(&z);
    let g = STRANDED_GMR_FACTOR * STRANDED_OUTER_RADIUS;
    let gmr_form =
        MU_0_H_PER_M / PI * l * ((d / g).ln() + (g - d) / l + (d * d - g * g) / (4.0 * l * l));
    let tolerance = MU_0_H_PER_M / PI * d * d / (2.0 * l);
    let inductance = loop_z.im / omega;
    let rv_eq = radius() * (omega * MU_0_H_PER_M / RHO_20).sqrt();
    let excess = loop_z.re / (2.0 * RHO_20 * l / AREA) - 1.0;
    let skin = rv_eq.powi(4) / 192.0;
    verdict(
        "o1_stranded_gmr_loop",
        (inductance - gmr_form).abs() <= tolerance && (excess - skin).abs() <= 1e-2 * skin,
        &format!(
            "loop L {inductance:e} H vs mu0/pi l ln(D/GMR) form {gmr_form:e} H, residual {:e} (allowed {tolerance:e}); R rise {excess:e} vs rv^4/192 {skin:e}",
            inductance - gmr_form
        ),
    );
}

#[test]
fn o1_triplexed_balanced_set() {
    // Three stranded conductors triplexed at their touching pitch, carrying
    // a balanced set: per phase L - M -> mu0/(2 pi) l [ln(s/g) + (g - s)/l].
    let pitch = touching_pitch(2.0 * STRANDED_OUTER_RADIUS, 0.38e-3).unwrap();
    let positions = triplexed_positions(pitch).unwrap();
    let distance = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let sides = [
        distance(positions[0], positions[1]),
        distance(positions[1], positions[2]),
        distance(positions[2], positions[0]),
    ];
    let equilateral = sides.iter().all(|&s| (s - pitch).abs() <= 1e-15 * pitch);
    let bundle: Vec<BundleConductor> = positions
        .iter()
        .map(|&[u, v]| stranded(u, v, AREA, STRANDED_GMR_FACTOR))
        .collect();
    let frequency = 60.0;
    let omega = 2.0 * PI * frequency;
    let z = segment_impedance(&bundle, ONE_WAY, frequency)
        .unwrap()
        .z_ohm;
    let positive = (z[0].im - z[1].im) / omega;
    let g = STRANDED_GMR_FACTOR * STRANDED_OUTER_RADIUS;
    let l = ONE_WAY;
    let form = MU_0_H_PER_M / (2.0 * PI) * l * ((pitch / g).ln() + (g - pitch) / l);
    let tolerance = MU_0_H_PER_M / (2.0 * PI) * pitch * pitch / (2.0 * l);
    verdict(
        "o1_triplexed_balanced",
        equilateral && (positive - form).abs() <= tolerance,
        &format!(
            "pitch {pitch} m, sides {sides:?}; L - M {positive:e} H vs mu0/2pi l ln(s/GMR) form {form:e} H, residual {:e} (allowed {tolerance:e})",
            positive - form
        ),
    );
}

#[test]
fn o0_arrangement_helpers() {
    let pitch = touching_pitch(2.05e-3, 0.38e-3).unwrap();
    let distance = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let row = flat_positions(4, pitch).unwrap();
    let flat_ok = (0..4).all(|i| {
        (0..4).all(|j| {
            let expected = (i as f64 - j as f64).abs() * pitch;
            (distance(row[i], row[j]) - expected).abs() <= 1e-15 * pitch
        })
    });
    verdict(
        "o0_flat_positions",
        (pitch - 2.81e-3).abs() <= 1e-18 && flat_ok,
        &format!("pitch {pitch} m (2.05 mm + 2 x 0.38 mm); row {row:?}"),
    );
    // Cradled in a raceway of 2.6 pitches: every centre on the circle of
    // radius (D - s)/2, neighbours touching, the middle one at the bottom,
    // the outer pair apart by more than one pitch.
    let raceway = 2.6 * pitch;
    let cradle = cradled_positions(pitch, raceway).unwrap();
    let ring = 0.5 * (raceway - pitch);
    let on_ring = cradle
        .iter()
        .all(|&p| (distance(p, [0.0, 0.0]) - ring).abs() <= 1e-15 * ring);
    let touching = (distance(cradle[0], cradle[1]) - pitch).abs() <= 1e-14 * pitch
        && (distance(cradle[1], cradle[2]) - pitch).abs() <= 1e-14 * pitch;
    let outer = distance(cradle[0], cradle[2]);
    verdict(
        "o0_cradled_positions",
        on_ring
            && touching
            && cradle[1].map(f64::to_bits) == [0.0, -ring].map(f64::to_bits)
            && cradle[0][0].to_bits() == (-cradle[2][0]).to_bits()
            && outer > pitch,
        &format!("raceway {raceway} m: {cradle:?}; outer pair {outer} m"),
    );
    // At the fitting limit D = s (1 + 2/sqrt 3) the outer pair touch.
    let limit = pitch * (1.0 + 2.0 / 3.0_f64.sqrt()) * (1.0 + 1e-12);
    let tight = cradled_positions(pitch, limit).unwrap();
    let tight_outer = distance(tight[0], tight[2]);
    let refused = cradled_positions(pitch, 2.1 * pitch);
    verdict(
        "o0_cradled_fit_limit",
        (tight_outer - pitch).abs() <= 1e-9 * pitch
            && refused
                == Err(LineError::UnsupportedArrangement {
                    what: "cradled_does_not_fit",
                }),
        &format!(
            "at the limit the outer pair are {tight_outer} m apart (pitch {pitch} m); at 2.1 pitches: {refused:?}"
        ),
    );
}

#[test]
fn refusals_of_stranding_and_arrangements() {
    let outer_area = PI * STRANDED_OUTER_RADIUS * STRANDED_OUTER_RADIUS;
    let cases: [(&str, Result<(), LineError>, LineError); 6] = [
        (
            "area_beyond_outer_circle",
            segment_impedance(
                &[
                    stranded(0.0, 0.0, AREA, STRANDED_GMR_FACTOR),
                    stranded(SPACING, 0.0, 1.01 * outer_area, STRANDED_GMR_FACTOR),
                ],
                ONE_WAY,
                60.0,
            )
            .map(|_| ()),
            LineError::InvalidStranding {
                segment: 1,
                what: "area_exceeds_outer_circle",
            },
        ),
        (
            "gmr_factor_above_one",
            segment_impedance(&[stranded(0.0, 0.0, AREA, 1.2)], ONE_WAY, 60.0).map(|_| ()),
            LineError::InvalidStranding {
                segment: 0,
                what: "gmr_factor_above_one",
            },
        ),
        (
            "gmr_factor_zero",
            segment_impedance(&[stranded(0.0, 0.0, AREA, 0.0)], ONE_WAY, 60.0).map(|_| ()),
            LineError::NotPositive {
                field: "gmr_factor",
                segment: Some(0),
                value: 0.0,
            },
        ),
        (
            "negative_insulation",
            touching_pitch(2e-3, -1e-4).map(|_| ()),
            LineError::NotPositive {
                field: "insulation_thickness_m",
                segment: None,
                value: -1e-4,
            },
        ),
        (
            "empty_row",
            flat_positions(0, 1e-3).map(|_| ()),
            LineError::NotPositive {
                field: "count",
                segment: None,
                value: 0.0,
            },
        ),
        (
            "cradle_in_too_small_a_raceway",
            cradled_positions(3e-3, 6e-3).map(|_| ()),
            LineError::UnsupportedArrangement {
                what: "cradled_does_not_fit",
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
}

#[test]
fn labels_and_gmd_validity() {
    let segment = segment_impedance(
        &[
            conductor(0.0, 0.0, RHO_20),
            stranded(SPACING, 0.0, AREA, STRANDED_GMR_FACTOR),
        ],
        ONE_WAY,
        60.0,
    )
    .unwrap();
    let labels = segment.labels();
    let models = [0, 1, 2].map(|i| segment.internal_inductance_model(i));
    verdict(
        "labels_segment",
        labels
            == [
                ("proximity", "not_modelled"),
                ("ac_resistance", "skin_only"),
                ("inter_segment_coupling", "not_stamped"),
            ]
            && models == [Some("bessel_exact"), Some("gmr_low_frequency"), None],
        &format!("labels {labels:?}; internal inductance models {models:?}"),
    );

    // A closing bundle: App. B.3's pair feeding its load.
    let (_, closing) = branch_circuit(&pair(RHO_20), &["src", "gnd"], &["ld_l", "ld_n"], 60.0);
    let closes = gmd_validity(&closing, 1e-9).unwrap();
    verdict(
        "gmd_validity_closing",
        matches!(closes, GmdValidity::Closes { imbalance } if imbalance <= 1e-12),
        &format!("{closes:?}"),
    );

    // A bolted line-to-EGC fault whose current returns partly through a
    // remote bond, stamped as the labelled resistive bound.
    let line = segment_impedance(&pair(RHO_20), ONE_WAY, 60.0)
        .unwrap()
        .series_element("line", names(&["src", "gnd"]), names(&["fault", "fault"]))
        .unwrap();
    let (remote, label) = remote_return_bound("remote", "fault", "gnd", 0.5).unwrap();
    let resistive = matches!(
        &remote.kind,
        ElementKind::Impedance { a, b, z } if a == "fault" && b == "gnd" && z.re.to_bits() == 0.5_f64.to_bits() && z.im.to_bits() == 0.0_f64.to_bits()
    );
    verdict(
        "remote_return_bound",
        resistive && label == ("remote_return_inductance", "bound_resistive_only"),
        &format!("{remote:?} labelled {label:?}"),
    );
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
            remote,
        ],
    };
    let report = run(&spec);
    let i = currents(&report, "line");
    let expected = currents(&report, "remote")[0].abs() / i[0].abs().max(i[1].abs());
    let leaves = gmd_validity(&i[..2], 1e-9).unwrap();
    verdict(
        "gmd_validity_leaving",
        matches!(
            leaves,
            GmdValidity::LeavesBundle { imbalance, tolerance }
                if (imbalance - expected).abs() <= 1e-12 && tolerance.to_bits() == 1e-9_f64.to_bits()
        ),
        &format!("{leaves:?}; |I_remote| / max |i| {expected}"),
    );

    let none = gmd_validity(&[C64::ZERO, C64::ZERO], 1e-9);
    let zero_tolerance = gmd_validity(&closing, 0.0);
    let nan = gmd_validity(&[C64::ONE, C64::new(f64::NAN, 0.0)], 1e-9);
    let free = remote_return_bound("remote", "a", "b", 0.0).map(|_| ());
    verdict(
        "gmd_validity_edges_and_refusals",
        none == Ok(GmdValidity::NoCurrent)
            && zero_tolerance
                == Err(LineError::NotPositive {
                    field: "tolerance",
                    segment: None,
                    value: 0.0,
                })
            && nan
                == Err(LineError::NonFinite {
                    field: "currents",
                    segment: Some(1),
                })
            && free
                == Err(LineError::NotPositive {
                    field: "resistance_ohm",
                    segment: None,
                    value: 0.0,
                }),
        &format!("{none:?}; {zero_tolerance:?}; {nan:?}; {free:?}"),
    );
}

/// A 120 V source feeds a loaded pair and an unloaded one of `idle_m` metres.
/// Returns the largest node voltage and the conductor currents of both.
fn loaded_and_idle(idle_m: f64) -> (f64, Vec<C64>, Vec<C64>) {
    let stretch = |id: &str, length_m: f64, from: [&str; 2], to: [&str; 2]| {
        segment_impedance(&pair(RHO_20), length_m, 60.0)
            .unwrap()
            .series_element(id, names(&from), names(&to))
            .unwrap()
    };
    let between = |id: &str, a: &str, b: &str, ohm: f64| Element {
        id: id.into(),
        kind: ElementKind::Impedance {
            a: a.into(),
            b: b.into(),
            z: C64::from_re(ohm),
        },
    };
    let report = run(&NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: names(&["emf", "src", "gnd", "ld_l", "ld_n", "off_l", "off_n"]),
        elements: vec![
            Element {
                id: "source".into(),
                kind: ElementKind::IdealSource {
                    pos: "emf".into(),
                    neg: "gnd".into(),
                    emf: C64::new(120.0, 0.0),
                },
            },
            between("supply", "emf", "src", 0.02),
            stretch("loaded", ONE_WAY, ["src", "gnd"], ["ld_l", "ld_n"]),
            between("load", "ld_l", "ld_n", 6.0),
            stretch("idle", idle_m, ["src", "gnd"], ["off_l", "off_n"]),
        ],
    });
    let largest = report
        .node_voltages
        .iter()
        .fold(0.0_f64, |m, n| m.max(n.voltage.abs()));
    let loaded = currents(&report, "loaded")[..2].to_vec();
    let idle = currents(&report, "idle")[..2].to_vec();
    (largest, loaded, idle)
}

#[test]
fn rounding_in_an_idle_segment_is_no_current() {
    let lengths = [0.7, 3.1, 9.3, 12.5, 17.1, 21.3, 30.0, 61.7];
    let mut misread = 0;
    let mut largest_noise = 0.0_f64;
    for metres in lengths {
        let (voltage, loaded, idle) = loaded_and_idle(metres);
        let segment = segment_impedance(&pair(RHO_20), metres, 60.0).unwrap();
        let floor = segment.idle_current_a(voltage);
        let noise = idle.iter().fold(0.0_f64, |m, i| m.max(i.abs()));
        largest_noise = largest_noise.max(noise / floor);
        misread += usize::from(matches!(
            gmd_validity(&idle, 1e-8),
            Ok(GmdValidity::LeavesBundle { .. })
        ));
        let read = segment.solved_gmd_validity(&idle, voltage, 1e-8);
        verdict(
            "idle_segment_has_no_current",
            read == Ok(GmdValidity::NoCurrent) && noise < 0.1 * floor && floor < 1e-6,
            &format!("{metres} m: {read:?}; {noise:e} A against {floor:e} A"),
        );
        // The segment beside it carries its load and closes.
        let read = segment_impedance(&pair(RHO_20), ONE_WAY, 60.0)
            .unwrap()
            .solved_gmd_validity(&loaded, voltage, 1e-8);
        verdict(
            "loaded_segment_closes",
            matches!(read, Ok(GmdValidity::Closes { .. })),
            &format!("{read:?}"),
        );
    }
    // The currents alone do not tell an idle segment from a return outside it.
    verdict(
        "idle_segment_without_its_voltage",
        misread > 0,
        &format!(
            "{misread} of {} idle segments read as leaving the bundle; largest noise {largest_noise:e} of the level",
            lengths.len()
        ),
    );
}

#[test]
fn a_current_above_the_idle_level_is_judged() {
    let segment = segment_impedance(&pair(RHO_20), ONE_WAY, 60.0).unwrap();
    let floor = segment.idle_current_a(120.0);
    let one_sided = |amps: f64| [C64::from_re(amps), C64::ZERO];
    let below = segment.solved_gmd_validity(&one_sided(0.5 * floor), 120.0, 1e-8);
    let above = segment.solved_gmd_validity(&one_sided(2.0 * floor), 120.0, 1e-8);
    // The level follows the network's voltage and the segment's impedance.
    let shorter = segment_impedance(&pair(RHO_20), 0.1 * ONE_WAY, 60.0)
        .unwrap()
        .idle_current_a(120.0);
    verdict(
        "idle_level",
        below == Ok(GmdValidity::NoCurrent)
            && matches!(above, Ok(GmdValidity::LeavesBundle { .. }))
            && (segment.idle_current_a(240.0) / floor - 2.0).abs() < 1e-12
            && shorter > 5.0 * floor,
        &format!("{floor:e} A: below {below:?}, above {above:?}; {shorter:e} A at a tenth"),
    );
    // A dead network has no current, and nothing else is let through by the level.
    let dead = segment.solved_gmd_validity(&[C64::ZERO, C64::ZERO], 0.0, 1e-8);
    let nan = segment.solved_gmd_validity(&[C64::ONE, C64::new(f64::NAN, 0.0)], 120.0, 1e-8);
    let voltage = segment.solved_gmd_validity(&one_sided(1.0), f64::INFINITY, 1e-8);
    let tolerance = segment.solved_gmd_validity(&[C64::ZERO, C64::ZERO], 120.0, 0.0);
    verdict(
        "idle_level_refusals",
        dead == Ok(GmdValidity::NoCurrent)
            && nan
                == Err(LineError::NonFinite {
                    field: "currents",
                    segment: Some(1),
                })
            && voltage
                == Err(LineError::NonFinite {
                    field: "largest_voltage_v",
                    segment: None,
                })
            && matches!(
                tolerance,
                Err(LineError::NotPositive {
                    field: "tolerance",
                    ..
                })
            ),
        &format!("{dead:?}; {nan:?}; {voltage:?}; {tolerance:?}"),
    );
}
