//! FS-K3 kernels (B-W1-LINE-01): O1 oracles computed independently of the
//! kernels, O3 symmetry and scaling, and planted negatives for every
//! refusal class. One JSONL verdict per case.
//!
//! The oracles:
//! - Neumann's double integral for two parallel filaments, with the inner
//!   integral in closed form and the outer one by composite Gauss-Legendre
//!   quadrature;
//! - an independent power series for `J0` and `J1` of complex argument, and
//!   the three-term Hankel asymptote of the internal impedance;
//! - Grover's closed forms for a straight round wire and for a rectangle of
//!   round wire, and the GMD loop forms for symmetric two- and three-wire
//!   bundles whose currents close;
//! - segmentation invariance: one run split into 1, 3 and 10 coupled
//!   pieces, and fs-acnet solves through `ElementKind::Series` at 1, 3 and
//!   8 pieces (`k <= 16`).
//!
//! No-claim boundary: these cases check the kernels against mathematics.
//! They are not evidence that a real cable's geometry, resistivity or the
//! neglected proximity effect are right.

use core::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};
use fs_acnet::line::{
    Filament, LineError, MU_0_H_PER_M, RoundSegment, internal_impedance_per_metre,
    partial_inductance_matrix, partial_mutual_inductance, partial_self_inductance,
    series_impedance_matrix,
};
use fs_acnet::{
    AcNetError, Element, ElementCurrents, ElementKind, NetworkReport, NetworkSpec,
    PhasorConvention, solve,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

const RHO_CU: f64 = 1.7241e-8;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/line_kernels\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":\"{detail}\"}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn segment(start: [f64; 3], end: [f64; 3], radius_m: f64) -> RoundSegment {
    RoundSegment {
        axis: Filament { start, end },
        radius_m,
    }
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs())
}

/// 16-point Gauss-Legendre nodes and weights on [-1, 1], computed by Newton
/// iteration on the Legendre recurrence.
fn gauss_legendre_16() -> ([f64; 16], [f64; 16]) {
    let n = 16;
    let (mut x, mut w) = ([0.0; 16], [0.0; 16]);
    for i in 0..n {
        let mut t = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, t);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * t * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let dp = n as f64 * (t * p1 - p0) / (t * t - 1.0);
            let step = p1 / dp;
            t -= step;
            if step.abs() < 1e-16 {
                let (mut q0, mut q1) = (1.0, t);
                for k in 2..=n {
                    let q2 = ((2 * k - 1) as f64 * t * q1 - (k - 1) as f64 * q0) / k as f64;
                    q0 = q1;
                    q1 = q2;
                }
                let dq = n as f64 * (t * q1 - q0) / (t * t - 1.0);
                x[i] = t;
                w[i] = 2.0 / ((1.0 - t * t) * dq * dq);
                break;
            }
        }
    }
    (x, w)
}

/// Neumann's double integral for parallel filaments on [a0, a1] and [b0, b1],
/// `d` apart, both oriented along the coordinate: the inner integral is
/// `asinh((x - b0)/d) - asinh((x - b1)/d)`, the outer one composite
/// Gauss-Legendre with panels no wider than `d / 2`.
fn neumann_parallel(a0: f64, a1: f64, b0: f64, b1: f64, d: f64) -> f64 {
    let (nodes, weights) = gauss_legendre_16();
    let panels = (((a1 - a0) / (0.5 * d)).ceil() as usize).clamp(64, 400_000);
    let width = (a1 - a0) / panels as f64;
    let mut sum = 0.0;
    for p in 0..panels {
        let mid = a0 + (p as f64 + 0.5) * width;
        for (t, w) in nodes.iter().zip(&weights) {
            let x = mid + 0.5 * width * t;
            sum += w * 0.5 * width * (((x - b0) / d).asinh() - ((x - b1) / d).asinh());
        }
    }
    1e-7 * sum
}

#[test]
fn o1_mutual_matches_neumann_quadrature() {
    // (a0, a1, b0, b1, d): aligned, offset, separated, unequal, close.
    let cases = [
        (0.0, 1.0, 0.0, 1.0, 0.05),
        (0.0, 1.0, 0.3, 1.7, 0.05),
        (0.0, 1.0, 2.0, 3.0, 0.01),
        (0.0, 2.5, 0.5, 1.0, 0.2),
        (0.0, 0.4, -0.1, 0.6, 0.004),
    ];
    for (a0, a1, b0, b1, d) in cases {
        let a = segment([a0, 0.0, 0.0], [a1, 0.0, 0.0], 1e-4);
        let b = segment([b0, d, 0.0], [b1, d, 0.0], 1e-4);
        let kernel = partial_mutual_inductance(&a, &b).unwrap();
        let oracle = neumann_parallel(a0, a1, b0, b1, d);
        // Antiparallel: the same pair with b reversed has the opposite sign.
        let reversed = segment([b1, d, 0.0], [b0, d, 0.0], 1e-4);
        let anti = partial_mutual_inductance(&a, &reversed).unwrap();
        let error = relative(kernel, oracle);
        verdict(
            "o1_mutual_neumann",
            error <= 1e-10 && anti.to_bits() == (-kernel).to_bits(),
            &format!(
                "[{a0},{a1}]x[{b0},{b1}] d={d}: kernel {kernel:e} H, quadrature {oracle:e} H, relative {error:e}; reversed {anti:e}"
            ),
        );
    }
    // Perpendicular filaments couple with exactly zero mutual inductance.
    let a = segment([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1e-3);
    let b = segment([1.0, 0.0, 0.0], [1.0, 0.5, 0.0], 1e-3);
    let m = partial_mutual_inductance(&a, &b).unwrap();
    verdict("o1_perpendicular_zero", m == 0.0, &format!("{m:e}"));
}

/// The internal inductance per metre at low frequency, from the kernel, and
/// the independent expansion `Im(Z_int)/w = mu0/(8 pi) (1 - rv^4/384 + ...)`.
#[test]
fn o1_single_segment_matches_grover() {
    let radius = 1e-3;
    let frequency = 1.0;
    let omega = 2.0 * PI * frequency;
    let rv = radius * (omega * MU_0_H_PER_M / RHO_CU).sqrt();
    let internal = internal_impedance_per_metre(radius, RHO_CU, frequency).unwrap();
    for ratio in [100.0, 1000.0, 10_000.0] {
        let length = ratio * radius;
        let total = partial_self_inductance(length, radius).unwrap() + length * internal.im / omega;
        // Grover (1946) ch. 5, straight round wire at low frequency:
        // L = mu0 l / (2 pi) [ln(2l/r) - 3/4]. The GMD kernel adds the end
        // term mu0 r / (2 pi) and a remainder of order r^2 / l.
        let grover = MU_0_H_PER_M * length / (2.0 * PI) * ((2.0 * ratio).ln() - 0.75);
        let end = MU_0_H_PER_M * radius / (2.0 * PI);
        let tolerance = MU_0_H_PER_M / (2.0 * PI) * radius / (2.0 * ratio)
            + MU_0_H_PER_M * length / (8.0 * PI) * rv.powi(4) / 300.0;
        let gap = total - grover - end;
        verdict(
            "o1_grover_single_segment",
            gap.abs() <= tolerance,
            &format!(
                "l/r={ratio}: total {total:e} H, Grover {grover:e} H, gap after the end term {gap:e} (allowed {tolerance:e})"
            ),
        );
    }
}

/// `(zeta / 2) J0(zeta) / J1(zeta)`, `zeta = rv sqrt(-i)`, by the defining
/// power series in plain complex f64.
fn series_ratio(rv: f64) -> C64 {
    let zeta = C64::new(rv * FRAC_1_SQRT_2, -rv * FRAC_1_SQRT_2);
    let q = zeta * zeta.scale(0.25);
    let (mut j0, mut j1_over) = (C64::ZERO, C64::ZERO);
    let mut term = C64::ONE;
    for k in 0..400 {
        let kf = f64::from(k);
        if k > 0 {
            term = -(term * q).scale(1.0 / (kf * kf));
        }
        j0 = j0 + term;
        j1_over = j1_over + term.scale(1.0 / (kf + 1.0));
        if term.abs() < 1e-40 * j0.abs() {
            break;
        }
    }
    // J1(zeta) = (zeta / 2) * j1_over.
    j0 / j1_over
}

#[test]
fn o1_skin_matches_series_and_asymptote() {
    let radius = 1e-3;
    let dc = RHO_CU / (PI * radius * radius);
    let frequency_for = |rv: f64| (rv / radius).powi(2) * RHO_CU / MU_0_H_PER_M / (2.0 * PI);
    // Against the independent series. Its own cancellation grows like
    // exp(0.29 rv), so the tolerance follows it.
    for rv in [0.05, 0.3, 1.0, 2.5, 6.0, 10.0, 20.0, 40.0] {
        let z = internal_impedance_per_metre(radius, RHO_CU, frequency_for(rv)).unwrap();
        let ratio = z.scale(1.0 / dc);
        let oracle = series_ratio(rv);
        let tolerance = 1e-13 * (0.3 * rv).exp().max(10.0);
        let error = (ratio - oracle).abs() / oracle.abs();
        verdict(
            "o1_skin_series",
            error <= tolerance,
            &format!(
                "rv={rv}: Z/Rdc {}+{}i, series {}+{}i, relative {error:e} (allowed {tolerance:e})",
                ratio.re, ratio.im, oracle.re, oracle.im
            ),
        );
    }
    // Low frequency: R/Rdc - 1 = rv^4/192 and X/(w Rdc) -> the uniform
    // current's mu0/(8 pi).
    let rv = 0.2;
    let z = internal_impedance_per_metre(radius, RHO_CU, frequency_for(rv)).unwrap();
    let excess = z.re / dc - 1.0;
    let lint = z.im / (2.0 * PI * frequency_for(rv)) / (MU_0_H_PER_M / (8.0 * PI));
    verdict(
        "o1_skin_low_frequency",
        relative(excess, rv.powi(4) / 192.0) <= 1e-3 && (lint - 1.0).abs() <= rv.powi(4) / 300.0,
        &format!(
            "rv={rv}: R/Rdc-1 {excess:e} vs rv^4/192 {:e}; internal L / (mu0/8pi) {lint}",
            rv.powi(4) / 192.0
        ),
    );
    // High frequency, x = a/delta = rv/sqrt(2). Hankel's expansions of H0
    // and H1 to third order give (zeta/2) J0/J1 = i zeta/2 + 1/4
    // - 3i/(16 zeta) - 3/(16 zeta^2) + ..., that is R/Rdc = x/2 + 1/4
    // + 3/(32x) + O(1/x^3) and X/Rdc = x/2 - 3/(32x) - 3/(32x^2) + O(1/x^3).
    // The bound adds the Bessel ratio's own precision: its continued
    // fraction stops at a 1e-12 relative step, so 1e-11 of x.
    for rv in [50.0, 200.0, 1000.0, 1e5] {
        let z = internal_impedance_per_metre(radius, RHO_CU, frequency_for(rv)).unwrap();
        let x = rv / SQRT_2;
        let r = z.re / dc - (0.5 * x + 0.25 + 3.0 / (32.0 * x));
        let xx = z.im / dc - (0.5 * x - 3.0 / (32.0 * x) - 3.0 / (32.0 * x * x));
        let bound = 1.0 / (x * x * x) + 1e-11 * x;
        verdict(
            "o1_skin_high_frequency",
            r.abs() <= bound && xx.abs() <= bound,
            &format!("rv={rv}: R/Rdc residual {r:e}, X/Rdc residual {xx:e}, bound {bound:e}"),
        );
    }
}

fn contract(matrix: &[f64], weights: &[f64]) -> f64 {
    let k = weights.len();
    let mut sum = 0.0;
    for i in 0..k {
        for j in 0..k {
            sum += weights[i] * matrix[i * k + j] * weights[j];
        }
    }
    sum
}

#[test]
fn o1_gmd_reduction_for_closing_bundles() {
    let (length, radius, spacing) = (50.0, 1e-3, 8e-3);
    // Two wires, go and return.
    let go = segment([0.0, 0.0, 0.0], [length, 0.0, 0.0], radius);
    let back = segment([0.0, spacing, 0.0], [length, spacing, 0.0], radius);
    let l = partial_inductance_matrix(&[go, back]).unwrap();
    let per_metre = contract(&l, &[1.0, -1.0]) / length;
    let gmd = MU_0_H_PER_M / PI * (spacing / radius).ln();
    let end = MU_0_H_PER_M / PI * (radius - spacing) / length;
    let tolerance = MU_0_H_PER_M / PI * spacing * spacing / (2.0 * length * length);
    verdict(
        "o1_gmd_two_wire",
        (per_metre - gmd - end).abs() <= tolerance,
        &format!(
            "loop {per_metre:e} H/m, mu0/pi ln(D/r) {gmd:e}, end term {end:e}, residual {:e} (allowed {tolerance:e})",
            per_metre - gmd - end
        ),
    );
    // Three wires on an equilateral triangle, balanced currents summing to
    // zero: per-phase L - M -> mu0/(2 pi) ln(D/r).
    let h = spacing * 3.0_f64.sqrt() / 2.0;
    let phases = [
        segment([0.0, 0.0, 0.0], [length, 0.0, 0.0], radius),
        segment([0.0, spacing, 0.0], [length, spacing, 0.0], radius),
        segment([0.0, 0.5 * spacing, h], [length, 0.5 * spacing, h], radius),
    ];
    let l3 = partial_inductance_matrix(&phases).unwrap();
    let positive = (l3[0] - l3[1]) / length;
    let mutuals_equal = relative(l3[1], l3[2]) <= 1e-14 && relative(l3[1], l3[5]) <= 1e-14;
    let gmd3 = MU_0_H_PER_M / (2.0 * PI) * (spacing / radius).ln();
    let end3 = 0.5 * end;
    verdict(
        "o1_gmd_three_wire",
        mutuals_equal && (positive - gmd3 - end3).abs() <= 0.5 * tolerance,
        &format!(
            "L-M {positive:e} H/m, mu0/2pi ln(D/r) {gmd3:e}, residual {:e}",
            positive - gmd3 - end3
        ),
    );
}

fn net(frequency_hz: f64, nodes: Vec<String>, elements: Vec<Element>) -> NetworkSpec {
    NetworkSpec {
        frequency_hz,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes,
        elements,
    }
}

fn run(spec: &NetworkSpec) -> Result<NetworkReport, AcNetError> {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 11,
                kernel_id: 4101,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        solve(spec, &cx)
    })
}

/// Drives a chain of conductors `n0 -> n1 -> ... -> gnd` stamped as one
/// coupled `Series` element from a 1 V ideal source at `n0`, and returns
/// the chain's impedance `1 V / I`.
fn chain_impedance(z: Vec<C64>, frequency_hz: f64) -> C64 {
    let k = (z.len() as f64).sqrt() as usize;
    let name = |i: usize| {
        if i == k {
            "gnd".to_string()
        } else {
            format!("n{i}")
        }
    };
    let nodes: Vec<String> = (0..=k).map(name).collect();
    let elements = vec![
        Element {
            id: "source".into(),
            kind: ElementKind::IdealSource {
                pos: "n0".into(),
                neg: "gnd".into(),
                emf: C64::ONE,
            },
        },
        Element {
            id: "line".into(),
            kind: ElementKind::Series {
                from: (0..k).map(name).collect(),
                to: (1..=k).map(name).collect(),
                z,
                shunt_half: None,
            },
        },
    ];
    let report = run(&net(frequency_hz, nodes, elements)).unwrap();
    let line = report.elements.iter().find(|e| e.id == "line").unwrap();
    let ElementCurrents::Computed(currents) = &line.currents else {
        panic!("line currents not computed");
    };
    C64::ONE / currents[0]
}

#[test]
fn o1_rectangle_of_four_stamped_sides_matches_grover() {
    let (a, b, radius, frequency) = (1.0, 0.5, 1e-3, 60.0);
    let sides = [
        segment([0.0, 0.0, 0.0], [a, 0.0, 0.0], radius),
        segment([a, 0.0, 0.0], [a, b, 0.0], radius),
        segment([a, b, 0.0], [0.0, b, 0.0], radius),
        segment([0.0, b, 0.0], [0.0, 0.0, 0.0], radius),
    ];
    let l = partial_inductance_matrix(&sides).unwrap();
    let loop_l = contract(&l, &[1.0; 4]);
    // Grover (1946) ch. 5, rectangle of round wire, external part:
    // mu0/pi [a ln(2a/r) + b ln(2b/r) + 2 sqrt(a^2+b^2) - a asinh(a/b)
    //         - b asinh(b/a) - 2(a+b)]; the GMD kernel adds mu0/pi 2r.
    let grover = MU_0_H_PER_M / PI
        * (a * (2.0 * a / radius).ln()
            + b * (2.0 * b / radius).ln()
            + 2.0 * (a * a + b * b).sqrt()
            - a * (a / b).asinh()
            - b * (b / a).asinh()
            - 2.0 * (a + b));
    let end = MU_0_H_PER_M / PI * 2.0 * radius;
    let tolerance = MU_0_H_PER_M / PI * radius * radius * (1.0 / a + 1.0 / b) / 2.0;
    let gap = loop_l - grover - end;
    // Planted negative: dropping the opposite sides' mutuals must fail.
    let diagonal: f64 = (0..4).map(|i| l[i * 4 + i]).sum();
    verdict(
        "o1_rectangle_grover",
        gap.abs() <= tolerance && (diagonal - grover - end).abs() > 1e3 * tolerance,
        &format!(
            "loop {loop_l:e} H, Grover {grover:e} H, residual {gap:e} (allowed {tolerance:e}); self terms only {diagonal:e} H"
        ),
    );
    // The same four sides through an fs-acnet solve.
    let z = series_impedance_matrix(&sides, &[RHO_CU; 4], frequency).unwrap();
    let internal = internal_impedance_per_metre(radius, RHO_CU, frequency).unwrap();
    let solved = chain_impedance(z, frequency);
    let omega = 2.0 * PI * frequency;
    let expected = C64::new(0.0, omega * loop_l) + internal.scale(2.0 * (a + b));
    let error = (solved - expected).abs() / expected.abs();
    verdict(
        "o1_rectangle_solve",
        error <= 1e-12,
        &format!(
            "solved {}+{}i ohm, matrix {}+{}i ohm, relative {error:e}",
            solved.re, solved.im, expected.re, expected.im
        ),
    );
}

/// A two-wire run of `pieces` coaxial pieces per conductor, go along +x and
/// return along -x, in current order.
fn two_wire(pieces: usize, length: f64, spacing: f64, radius: f64) -> Vec<RoundSegment> {
    let step = length / pieces as f64;
    let mut segments: Vec<RoundSegment> = (0..pieces)
        .map(|i| {
            segment(
                [i as f64 * step, 0.0, 0.0],
                [(i + 1) as f64 * step, 0.0, 0.0],
                radius,
            )
        })
        .collect();
    segments.extend((0..pieces).rev().map(|i| {
        segment(
            [(i + 1) as f64 * step, spacing, 0.0],
            [i as f64 * step, spacing, 0.0],
            radius,
        )
    }));
    segments
}

#[test]
fn o1_segmentation_invariance() {
    let (length, spacing, radius, frequency) = (30.0, 6e-3, 1.026e-3, 60.0);
    let loop_impedance = |pieces: usize| {
        let segments = two_wire(pieces, length, spacing, radius);
        let z = series_impedance_matrix(&segments, &vec![RHO_CU; 2 * pieces], frequency).unwrap();
        z.iter().fold(C64::ZERO, |sum, &v| sum + v)
    };
    let whole = loop_impedance(1);
    for pieces in [3, 10] {
        let split = loop_impedance(pieces);
        let error = (split - whole).abs() / whole.abs();
        verdict(
            "o1_segmentation_matrix",
            error <= 1e-12,
            &format!(
                "{pieces} pieces: {}+{}i ohm vs whole {}+{}i ohm, relative {error:e}",
                split.re, split.im, whole.re, whole.im
            ),
        );
    }
    for pieces in [1, 3, 8] {
        let segments = two_wire(pieces, length, spacing, radius);
        let z = series_impedance_matrix(&segments, &vec![RHO_CU; 2 * pieces], frequency).unwrap();
        let solved = chain_impedance(z, frequency);
        let error = (solved - whole).abs() / whole.abs();
        verdict(
            "o1_segmentation_solve",
            error <= 1e-11,
            &format!(
                "{pieces} pieces solved through Series (k={}): relative {error:e}",
                2 * pieces
            ),
        );
    }
    // Without inter-piece mutuals the per-segment stamps drift by about
    // (n-1)(D-r) mu0/pi: small for a closing bundle, but not zero.
    let segments = two_wire(10, length, spacing, radius);
    let l = partial_inductance_matrix(&segments).unwrap();
    let k = segments.len();
    let full = contract(&l, &vec![1.0; k]);
    let mut blocks = 0.0;
    for piece in 0..10 {
        let (go, back) = (piece, k - 1 - piece);
        blocks += l[go * k + go] + l[back * k + back] + 2.0 * l[go * k + back];
    }
    let drift = relative(blocks, full);
    let expected = MU_0_H_PER_M / PI * 9.0 * (spacing - radius) / full;
    verdict(
        "o1_segmentation_without_mutuals",
        drift > 1e-4 && relative(drift, expected) <= 1e-2,
        &format!(
            "per-piece stamps only: relative drift {drift:e}, (n-1)(D-r) mu0/pi estimate {expected:e}"
        ),
    );
}

#[test]
fn o3_symmetry_scaling_and_positive_definiteness() {
    // Triplexed 12 AWG with an equipment grounding conductor beside it.
    let r = 1.026e-3;
    let pitch = 2.0 * r + 2.0 * 0.38e-3;
    let h = pitch * 3.0_f64.sqrt() / 2.0;
    let bundle = |scale: f64| {
        [
            [0.0, 0.0],
            [pitch, 0.0],
            [0.5 * pitch, h],
            [1.5 * pitch + 0.5 * pitch, 0.0],
        ]
        .map(|[y, z]| {
            segment(
                [0.0, y * scale, z * scale],
                [12.0 * scale, y * scale, z * scale],
                r * scale,
            )
        })
    };
    let l = partial_inductance_matrix(&bundle(1.0)).unwrap();
    let symmetric =
        (0..4).all(|i| (0..4).all(|j| l[i * 4 + j].to_bits() == l[j * 4 + i].to_bits()));
    // Neumann's integral is homogeneous of degree one in length.
    let scaled = partial_inductance_matrix(&bundle(2.5)).unwrap();
    let worst = l
        .iter()
        .zip(&scaled)
        .map(|(&a, &b)| relative(2.5 * a, b))
        .fold(0.0, f64::max);
    // Cholesky of the real symmetric matrix: a passive inductance matrix is
    // positive definite.
    let mut c = l.clone();
    let mut definite = true;
    for j in 0..4 {
        let mut d = c[j * 4 + j];
        for p in 0..j {
            d -= c[j * 4 + p] * c[j * 4 + p];
        }
        if d <= 0.0 {
            definite = false;
            break;
        }
        let d = d.sqrt();
        c[j * 4 + j] = d;
        for i in j + 1..4 {
            let mut v = c[i * 4 + j];
            for p in 0..j {
                v -= c[i * 4 + p] * c[j * 4 + p];
            }
            c[i * 4 + j] = v / d;
        }
    }
    verdict(
        "o3_symmetry_scaling_definite",
        symmetric && worst <= 1e-13 && definite,
        &format!(
            "symmetric {symmetric}, worst length-scaling error {worst:e}, positive definite {definite}"
        ),
    );
    // Reactance is linear in frequency once the internal part is removed.
    let z60 = series_impedance_matrix(&bundle(1.0), &[RHO_CU; 4], 60.0).unwrap();
    let z180 = series_impedance_matrix(&bundle(1.0), &[RHO_CU; 4], 180.0).unwrap();
    let off_diagonal = relative(z180[1].im, 3.0 * z60[1].im) <= 1e-14 && z60[1].re == 0.0;
    verdict(
        "o3_frequency_scaling",
        off_diagonal,
        &format!(
            "mutual reactance 60 Hz {:e} ohm, 180 Hz {:e} ohm",
            z60[1].im, z180[1].im
        ),
    );
}

#[test]
fn refusals_are_typed() {
    let r = 1e-3;
    let a = segment([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], r);
    let cases: [(&str, Result<f64, LineError>, LineError); 5] = [
        (
            "segment_angle",
            partial_mutual_inductance(&a, &segment([0.0, 0.1, 0.0], [1.0, 0.2, 0.0], r)),
            LineError::UnsupportedConfiguration {
                what: "segment_angle",
                segments: (0, 1),
            },
        ),
        (
            "coaxial_overlap",
            partial_mutual_inductance(&a, &segment([0.5, 0.0, 0.0], [1.5, 0.0, 0.0], r)),
            LineError::IntersectingConductors { segments: (0, 1) },
        ),
        (
            "side_by_side_overlap",
            partial_mutual_inductance(&a, &segment([0.0, 1.5 * r, 0.0], [1.0, 1.5 * r, 0.0], r)),
            LineError::IntersectingConductors { segments: (0, 1) },
        ),
        (
            "offset_end_to_end",
            partial_mutual_inductance(&a, &segment([1.0, 1.5 * r, 0.0], [2.0, 1.5 * r, 0.0], r)),
            LineError::UnsupportedConfiguration {
                what: "axis_offset_below_radii",
                segments: (0, 1),
            },
        ),
        (
            "zero_length",
            partial_mutual_inductance(&a, &segment([2.0, 0.0, 0.0], [2.0, 0.0, 0.0], r)),
            LineError::NotPositive {
                field: "length",
                segment: Some(1),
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
    let skin = internal_impedance_per_metre(1e-6, RHO_CU, 1e-6);
    verdict(
        "refusal_skin_range",
        matches!(skin, Err(LineError::SkinOutsideRange { segment: 0, .. })),
        &format!("{skin:?}"),
    );
    // FE passes this text through to its outputs, so it carries none of
    // L-5's claim words (whole tokens, case-insensitive).
    let text = skin.err().map(|e| e.to_string()).unwrap_or_default();
    let claim = text
        .split(|ch: char| !ch.is_ascii_alphanumeric())
        .map(str::to_ascii_lowercase)
        .find(|t| {
            [
                "verified",
                "compliant",
                "certified",
                "guaranteed",
                "safe",
                "complete",
            ]
            .contains(&t.as_str())
        });
    verdict(
        "refusal_skin_range_text_has_no_claim_word",
        text.contains("tested Bessel range") && claim.is_none(),
        &format!("{text}; claim word {claim:?}"),
    );
    let shape = series_impedance_matrix(&[a], &[RHO_CU, RHO_CU], 60.0);
    verdict(
        "refusal_shape",
        shape
            == Err(LineError::ShapeMismatch {
                what: "resistivity_ohm_m",
                expected: 1,
                found: 2,
            }),
        &format!("{shape:?}"),
    );
    let nan = partial_self_inductance(f64::NAN, r);
    verdict(
        "refusal_non_finite",
        nan == Err(LineError::NonFinite {
            field: "length_m",
            segment: None,
        }),
        &format!("{nan:?}"),
    );
}
