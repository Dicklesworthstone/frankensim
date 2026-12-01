//! fs-acnet symmetrical components and voltage unbalance (B-W1-ACNET-06
//! slice 1). One JSONL verdict per case.
//! - Balanced sets of both rotations, and sets synthesized from chosen
//!   components, recover their components.
//! - A balanced wye's line-to-line set is `sqrt(3)∠±30°` times its line
//!   set, and every line set's line-to-line components are `1 - a^2` and
//!   `1 - a` times the line set's own.
//! - Two oracles that use magnitudes only: a 13-14-15 triangle of
//!   line-to-line voltages, whose maximum deviation is 1/14 and whose
//!   negative-sequence ratio has a closed form, and that closed form on
//!   generated sets.
//! - Metamorphic relations: bitwise under `x 2^k`, `x j`, `x -1`, a
//!   conjugate with the rotation flipped and an exact reference shift; to
//!   rounding under relabelling the phases and any reference shift.
//! - Every refusal, and no refusal text uses L-5's claim words or says
//!   `unverified`.
//!
//! No-claim boundary: ratios of phasors only. Nothing here compares a ratio
//! with any limit, and neither definition says what any machine tolerates.

use fs_acnet::{
    Rotation, SequenceComponents, SequenceError, VoltageUnbalance, sequence_components,
    voltage_unbalance,
};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/sequence\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

const fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn polar(mag: f64, deg: f64) -> C64 {
    let r = deg.to_radians();
    c(mag * r.cos(), mag * r.sin())
}

/// `a = 1∠120°` and `a^2`, as the module writes them.
const A: C64 = C64::new(-0.5, 0.866_025_403_784_438_6);
const A2: C64 = C64::new(-0.5, -0.866_025_403_784_438_6);

fn dist(x: C64, y: C64) -> f64 {
    (x - y).abs()
}

fn rel(x: f64, y: f64) -> f64 {
    (x - y).abs() / x.abs().max(y.abs())
}

/// Deterministic generator (splitmix64) of numbers in `[-1, 1)`.
struct Gen(u64);

impl Gen {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let unit = f64::from(u32::try_from(z >> 40).unwrap()) / f64::from(1_u32 << 24);
        2.0 * unit - 1.0
    }

    /// An unbalanced line set: a 277 V `abc` wye with every magnitude
    /// within 15 % and every angle within 8° of balance, a common angle and
    /// a neutral shift of up to 40 V.
    fn line_set(&mut self) -> [C64; 3] {
        let theta = 180.0 * self.next();
        let shift = polar(40.0 * self.next().abs(), 180.0 * self.next());
        [0.0, -120.0, 120.0].map(|base| {
            polar(
                277.0 * (1.0 + 0.15 * self.next()),
                theta + base + 8.0 * self.next(),
            ) + shift
        })
    }
}

fn line_sets() -> Vec<[C64; 3]> {
    let mut g = Gen(0x5EC0_0006);
    let mut sets: Vec<[C64; 3]> = (0..24).map(|_| g.line_set()).collect();
    // One line at the reference (an open phase seen from the neutral).
    sets.push([polar(277.0, 0.0), polar(277.0, -120.0), c(0.0, 0.0)]);
    sets
}

#[test]
fn balanced_sets_are_all_positive_sequence_when_stated_correctly() {
    for (mag, deg) in [(1.0, 0.0), (277.0, 30.0), (7_200.0, -97.5), (1e-3, 211.0)] {
        let v = polar(mag, deg);
        for (rotation, set) in [
            (Rotation::Abc, [v, A2 * v, A * v]),
            (Rotation::Acb, [v, A * v, A2 * v]),
        ] {
            let s = sequence_components(set, rotation).unwrap();
            let r = sequence_components(
                set,
                match rotation {
                    Rotation::Abc => Rotation::Acb,
                    Rotation::Acb => Rotation::Abc,
                },
            )
            .unwrap();
            let pass = dist(s.positive, v) <= 1e-15 * mag
                && s.zero.abs() <= 1e-15 * mag
                && s.negative.abs() <= 1e-15 * mag
                && dist(r.negative, v) <= 1e-15 * mag
                && r.positive.abs() <= 1e-15 * mag;
            verdict(
                &format!("balanced/{rotation:?}/{mag}V-at-{deg}deg"),
                pass,
                &format!(
                    "stated: X1 {:?} vs {v:?}, |X0| {:e}, |X2| {:e}; reversed: X2 {:?}, |X1| {:e}",
                    s.positive,
                    s.zero.abs(),
                    s.negative.abs(),
                    r.negative,
                    r.positive.abs()
                ),
            );
        }
    }
}

#[test]
fn sets_synthesized_from_components_recover_them() {
    let mut g = Gen(0x5EC0_0001);
    let mut worst = 0.0_f64;
    for i in 0..16 {
        let x0 = polar(50.0 * g.next(), 180.0 * g.next());
        let x1 = polar(400.0 * (1.0 + 0.5 * g.next()), 180.0 * g.next());
        let x2 = polar(60.0 * g.next(), 180.0 * g.next());
        let scale = x0.abs().max(x1.abs()).max(x2.abs());
        for rotation in [Rotation::Abc, Rotation::Acb] {
            // abc: X_b = X0 + a^2 X1 + a X2; acb exchanges a and a^2.
            let (p, q) = match rotation {
                Rotation::Abc => (A2, A),
                Rotation::Acb => (A, A2),
            };
            let set = [x0 + x1 + x2, x0 + p * x1 + q * x2, x0 + q * x1 + p * x2];
            let s = sequence_components(set, rotation).unwrap();
            let e = dist(s.zero, x0)
                .max(dist(s.positive, x1))
                .max(dist(s.negative, x2))
                / scale;
            worst = worst.max(e);
            verdict(
                &format!("synthesis/{i}/{rotation:?}"),
                e <= 1e-15,
                &format!("largest component error {e:e} of the largest component"),
            );
        }
    }
    verdict(
        "synthesis/worst",
        worst <= 1e-15,
        &format!("worst {worst:e} over 32 sets"),
    );
}

/// `sqrt(3)∠30°`: `1 - a^2`, the abc line-to-line factor.
fn ll_factor(rotation: Rotation) -> C64 {
    let h = 0.866_025_403_784_438_6;
    match rotation {
        Rotation::Abc => c(1.5, h),
        Rotation::Acb => c(1.5, -h),
    }
}

#[test]
fn line_to_line_components_are_the_line_components_times_sqrt3_at_30_degrees() {
    // A balanced wye.
    let v = polar(277.0, 12.0);
    let u = voltage_unbalance([v, A2 * v, A * v], Rotation::Abc).unwrap();
    let expect = ll_factor(Rotation::Abc) * v;
    let pass = u
        .magnitudes_v
        .iter()
        .all(|m| rel(*m, 3f64.sqrt() * 277.0) <= 1e-15)
        && dist(u.sequences.positive, expect) <= 1e-15 * 480.0
        && u.max_deviation_ratio <= 1e-15
        && u.negative_sequence_ratio <= 1e-15;
    verdict(
        "line-to-line/balanced-wye",
        pass,
        &format!(
            "|V_LL| {:?} vs sqrt(3) x 277 = {}; V1 {:?} vs {expect:?}; ratios {:e} and {:e}",
            u.magnitudes_v,
            3f64.sqrt() * 277.0,
            u.sequences.positive,
            u.max_deviation_ratio,
            u.negative_sequence_ratio
        ),
    );
    // Every generated set, both rotations: V1_LL = (1 - a^2) V1 and
    // V2_LL = (1 - a) V2 (abc), so the ratio is the line set's.
    let mut worst = 0.0_f64;
    for (i, set) in line_sets().into_iter().enumerate() {
        for rotation in [Rotation::Abc, Rotation::Acb] {
            let line = sequence_components(set, rotation).unwrap();
            let u = voltage_unbalance(set, rotation).unwrap();
            let k1 = ll_factor(rotation);
            let k2 = ll_factor(match rotation {
                Rotation::Abc => Rotation::Acb,
                Rotation::Acb => Rotation::Abc,
            });
            let scale = 3f64.sqrt() * line.positive.abs().max(line.negative.abs());
            let e = (dist(u.sequences.positive, k1 * line.positive)
                .max(dist(u.sequences.negative, k2 * line.negative))
                .max(u.sequences.zero.abs())
                / scale)
                .max(rel(
                    u.negative_sequence_ratio,
                    line.negative.abs() / line.positive.abs(),
                ));
            worst = worst.max(e);
            verdict(
                &format!("line-to-line/set-{i}/{rotation:?}"),
                e <= 1e-14,
                &format!("largest error {e:e}"),
            );
        }
    }
    verdict(
        "line-to-line/worst",
        worst <= 1e-14,
        &format!("worst {worst:e} over 50 cases"),
    );
}

/// The negative-sequence ratio of a closed line-to-line set from its
/// magnitudes alone: `sqrt((1 - r) / (1 + r))`, `r = sqrt(3 - 6 beta)`,
/// `beta = sum |V|^4 / (sum |V|^2)^2`.
fn closed_form(m: [f64; 3]) -> f64 {
    let s2: f64 = m.iter().map(|x| x * x).sum();
    let s4: f64 = m.iter().map(|x| x.powi(4)).sum();
    let r = (3.0 - 6.0 * s4 / (s2 * s2)).sqrt();
    ((1.0 - r) / (1.0 + r)).sqrt()
}

#[test]
fn a_13_14_15_triangle_has_its_exact_deviation_and_closed_form_ratio() {
    // Lines at (0, 0), (14k, 0) and (5k, 12k): |V_ab| 14k, |V_bc| 15k,
    // |V_ca| 13k, so the average is 14k and the largest deviation k.
    for k in [30.0, 32.0, 2.5] {
        let lines = [c(0.0, 0.0), c(14.0 * k, 0.0), c(5.0 * k, 12.0 * k)];
        // beta from the exact integers: (13^4 + 14^4 + 15^4) / (13^2 + 14^2 + 15^2)^2.
        let r = (3.0 - 6.0 * 117_602.0 / 348_100.0_f64).sqrt();
        let oracle = ((1.0 - r) / (1.0 + r)).sqrt();
        let abc = voltage_unbalance(lines, Rotation::Abc).unwrap();
        let acb = voltage_unbalance(lines, Rotation::Acb).unwrap();
        // The vertices' order decides which reading turns forward: the
        // closed form is the one below 1, and the two are reciprocals.
        let (ra, rc) = (abc.negative_sequence_ratio, acb.negative_sequence_ratio);
        let pass = [abc, acb].iter().all(|u| {
            rel(u.max_deviation_ratio, 1.0 / 14.0) <= 4e-16 && rel(u.average_v, 14.0 * k) <= 4e-16
        }) && rel(ra.min(rc), oracle) <= 1e-13
            && rel(ra * rc, 1.0) <= 1e-15;
        verdict(
            &format!("triangle-13-14-15/k{k}"),
            pass,
            &format!(
                "magnitudes {:?}; deviation ratio {} vs 1/14 = {}; |V2|/|V1| abc {ra}, acb {rc}, closed form {oracle}",
                abc.magnitudes_v,
                abc.max_deviation_ratio,
                1.0 / 14.0
            ),
        );
    }
}

#[test]
fn the_sizing_examples_give_their_hand_values() {
    // Line-to-line magnitudes 480, 470 and 460 V: lines at (0, 0),
    // (-480, 0) and (x, y), with 960 x + 480^2 = 470^2 - 460^2 (x exact)
    // and y > 0, so that abc reads the set forward.
    let x = -230.3125;
    let lines = [
        c(0.0, 0.0),
        c(-480.0, 0.0),
        c(x, (460.0_f64 * 460.0 - x * x).sqrt()),
    ];
    let u = voltage_unbalance(lines, Rotation::Abc).unwrap();
    let oracle = closed_form([480.0, 470.0, 460.0]);
    let pass = u
        .magnitudes_v
        .iter()
        .zip([480.0, 470.0, 460.0])
        .all(|(m, w)| rel(*m, w) <= 1e-15)
        && rel(u.max_deviation_ratio, 10.0 / 470.0) <= 1e-13
        && (100.0 * u.max_deviation_ratio - 2.1277).abs() <= 5e-5
        && rel(u.negative_sequence_ratio, oracle) <= 1e-12
        && (100.0 * u.negative_sequence_ratio - 2.4576).abs() <= 5e-5
        && (u.sequences.positive.abs() - 469.929).abs() <= 5e-4
        && (u.sequences.negative.abs() - 11.549).abs() <= 5e-4;
    verdict(
        "sizing/480-470-460",
        pass,
        &format!(
            "magnitudes {:?}; deviation ratio {} vs 10/470 = {}; |V2|/|V1| {} vs closed form {oracle}; |V1| {}, |V2| {}",
            u.magnitudes_v,
            u.max_deviation_ratio,
            10.0 / 470.0,
            u.negative_sequence_ratio,
            u.sequences.positive.abs(),
            u.sequences.negative.abs()
        ),
    );
    // 277∠0, 260∠-120, 277∠120 (abc): the sum is 17∠60, so X0 = 17/3∠60,
    // X1 = (277 + 260 + 277)/3 = 814/3 and X2 = 17/3∠-60, exactly.
    let set = [polar(277.0, 0.0), polar(260.0, -120.0), polar(277.0, 120.0)];
    let s = sequence_components(set, Rotation::Abc).unwrap();
    let want = [
        polar(17.0 / 3.0, 60.0),
        c(814.0 / 3.0, 0.0),
        polar(17.0 / 3.0, -60.0),
    ];
    let e = dist(s.zero, want[0])
        .max(dist(s.positive, want[1]))
        .max(dist(s.negative, want[2]));
    verdict(
        "sizing/277-260-277",
        e <= 1e-12,
        &format!(
            "X0 {:?}, X1 {:?}, X2 {:?}; largest error {e:e} V",
            s.zero, s.positive, s.negative
        ),
    );
}

#[test]
fn the_negative_sequence_ratio_equals_its_magnitude_only_closed_form() {
    let mut worst = 0.0_f64;
    let mut least = f64::INFINITY;
    for (i, set) in line_sets().into_iter().enumerate() {
        let u = voltage_unbalance(set, Rotation::Abc).unwrap();
        let oracle = closed_form(u.magnitudes_v);
        least = least.min(oracle);
        // The closed form loses digits as 1 - r -> 0: its error is about
        // 1e-16 / (2 ratio^2) relative.
        let limit = 1e-15 / (oracle * oracle);
        let e = rel(u.negative_sequence_ratio, oracle);
        worst = worst.max(e * oracle * oracle);
        verdict(
            &format!("closed-form/set-{i}"),
            oracle >= 5e-3 && e <= limit,
            &format!(
                "{} vs {oracle} ({e:e} relative, limit {limit:e})",
                u.negative_sequence_ratio
            ),
        );
    }
    verdict(
        "closed-form/range",
        least >= 5e-3,
        &format!("smallest ratio {least}; worst error x ratio^2 {worst:e}"),
    );
}

fn map_unbalance(u: &VoltageUnbalance, f: impl Fn(C64) -> C64, k: f64) -> VoltageUnbalance {
    let g = |s: SequenceComponents| SequenceComponents {
        zero: f(s.zero),
        positive: f(s.positive),
        negative: f(s.negative),
    };
    VoltageUnbalance {
        line_to_line_v: u.line_to_line_v.map(&f),
        magnitudes_v: u.magnitudes_v.map(|m| m * k),
        average_v: u.average_v * k,
        max_deviation_ratio: u.max_deviation_ratio,
        sequences: g(u.sequences),
        negative_sequence_ratio: u.negative_sequence_ratio,
    }
}

#[test]
fn exact_transformations_change_the_result_bitwise() {
    let flip = |r: Rotation| match r {
        Rotation::Abc => Rotation::Acb,
        Rotation::Acb => Rotation::Abc,
    };
    let mut cases = 0;
    for (i, set) in line_sets().into_iter().enumerate() {
        for rotation in [Rotation::Abc, Rotation::Acb] {
            let u = voltage_unbalance(set, rotation).unwrap();
            let s = sequence_components(set, rotation).unwrap();
            for e in [-20, -1, 1, 20] {
                let k = 2f64.powi(e);
                let scaled = voltage_unbalance(set.map(|v| v.scale(k)), rotation).unwrap();
                let ss = sequence_components(set.map(|v| v.scale(k)), rotation).unwrap();
                let pass = scaled == map_unbalance(&u, |z| z.scale(k), k)
                    && ss.positive == s.positive.scale(k)
                    && ss.negative == s.negative.scale(k)
                    && ss.zero == s.zero.scale(k);
                verdict(&format!("bitwise/set-{i}/{rotation:?}/x2^{e}"), pass, "");
                cases += 1;
            }
            let j = |z: C64| c(-z.im, z.re);
            let neg = |z: C64| c(-z.re, -z.im);
            let conj = |z: C64| c(z.re, -z.im);
            let turned = voltage_unbalance(set.map(j), rotation).unwrap();
            let negated = voltage_unbalance(set.map(neg), rotation).unwrap();
            let mirrored = voltage_unbalance(set.map(conj), flip(rotation)).unwrap();
            let pass = turned == map_unbalance(&u, j, 1.0)
                && negated == map_unbalance(&u, neg, 1.0)
                && mirrored == map_unbalance(&u, conj, 1.0);
            verdict(
                &format!("bitwise/set-{i}/{rotation:?}/j-minus-conjugate"),
                pass,
                "",
            );
            let stated = sequence_components(set, flip(rotation)).unwrap();
            verdict(
                &format!("bitwise/set-{i}/{rotation:?}/statement"),
                stated.positive == s.negative
                    && stated.negative == s.positive
                    && stated.zero == s.zero,
                "",
            );
            cases += 3;
        }
    }
    // An exact neutral shift: integer phasors, so every difference is exact.
    let lines = [c(0.0, 0.0), c(420.0, 0.0), c(150.0, 360.0)];
    let shifted = lines.map(|v| v + c(37.0, -211.0));
    let pass = voltage_unbalance(lines, Rotation::Abc).unwrap()
        == voltage_unbalance(shifted, Rotation::Abc).unwrap();
    verdict("bitwise/exact-neutral-shift", pass, "");
    verdict(
        "bitwise/count",
        cases == 350,
        &format!("{cases} relations over 25 sets and both rotations"),
    );
}

#[test]
fn relabelling_and_any_reference_shift_change_nothing_but_rounding() {
    let mut worst = 0.0_f64;
    for (i, set) in line_sets().into_iter().enumerate() {
        let [va, vb, vc] = set;
        let u = voltage_unbalance(set, Rotation::Abc).unwrap();
        let variants = [
            ("cyclic", voltage_unbalance([vb, vc, va], Rotation::Abc)),
            (
                "swap-bc-stated-acb",
                voltage_unbalance([va, vc, vb], Rotation::Acb),
            ),
            (
                "shift",
                voltage_unbalance(set.map(|v| v + polar(120.0, 75.0)), Rotation::Abc),
            ),
        ];
        for (name, w) in variants {
            let w = w.unwrap();
            let e = rel(w.negative_sequence_ratio, u.negative_sequence_ratio)
                .max(rel(w.max_deviation_ratio, u.max_deviation_ratio))
                .max(rel(w.sequences.positive.abs(), u.sequences.positive.abs()));
            worst = worst.max(e);
            verdict(
                &format!("rounding/set-{i}/{name}"),
                e <= 1e-13,
                &format!("largest relative change {e:e}"),
            );
        }
    }
    verdict(
        "rounding/worst",
        worst <= 1e-13,
        &format!("worst {worst:e} over 75 cases"),
    );
}

#[test]
fn refusals_are_typed() {
    let ok = c(277.0, 0.0);
    let cases: [(&str, Result<(), SequenceError>, SequenceError); 8] = [
        (
            "components-nan-at-1",
            sequence_components([ok, c(f64::NAN, 0.0), ok], Rotation::Abc).map(|_| ()),
            SequenceError::NonFinite { index: 1 },
        ),
        (
            "components-overflow",
            sequence_components([c(1.7e308, 0.0); 3], Rotation::Abc).map(|_| ()),
            SequenceError::NonFiniteResult,
        ),
        (
            "unbalance-infinity-at-2",
            voltage_unbalance([ok, ok, c(0.0, f64::INFINITY)], Rotation::Abc).map(|_| ()),
            SequenceError::NonFinite { index: 2 },
        ),
        (
            "unbalance-nan-at-0-first",
            voltage_unbalance([c(f64::NAN, 0.0), c(f64::NAN, 0.0), ok], Rotation::Acb).map(|_| ()),
            SequenceError::NonFinite { index: 0 },
        ),
        (
            "unbalance-line-to-line-overflow",
            voltage_unbalance([c(1e308, 0.0), c(-1e308, 0.0), ok], Rotation::Abc).map(|_| ()),
            SequenceError::NonFiniteResult,
        ),
        (
            "unbalance-magnitude-sum-overflow",
            // A balanced wye at 4e307 V: the components stay finite, the
            // sum of the line-to-line magnitudes (2.1e308) does not.
            {
                let v = polar(4e307, 15.0);
                voltage_unbalance([v, A2 * v, A * v], Rotation::Abc).map(|_| ())
            },
            SequenceError::NonFiniteResult,
        ),
        (
            "unbalance-one-potential",
            voltage_unbalance([polar(277.0, 10.0); 3], Rotation::Abc).map(|_| ()),
            SequenceError::ZeroAverage,
        ),
        (
            // The positive-sequence sum underflows to zero at the smallest
            // subnormal; the magnitudes do not.
            "unbalance-zero-positive-sequence",
            voltage_unbalance([c(5e-324, 0.0), c(0.0, 0.0), c(0.0, 0.0)], Rotation::Abc)
                .map(|_| ()),
            SequenceError::NoPositiveSequence,
        ),
    ];
    for (name, got, want) in cases {
        verdict(
            &format!("refuse/{name}"),
            got == Err(want),
            &format!("{got:?} vs {want:?}: {want}"),
        );
    }
}

const L5_WORDS: [&str; 6] = [
    "verified",
    "compliant",
    "certified",
    "guaranteed",
    "safe",
    "complete",
];

#[test]
fn no_refusal_text_says_unverified_or_uses_a_claim_word() {
    let texts = [
        SequenceError::NonFinite { index: 0 }.to_string(),
        SequenceError::NonFiniteResult.to_string(),
        SequenceError::ZeroAverage.to_string(),
        SequenceError::NoPositiveSequence.to_string(),
    ];
    let mut hits = Vec::new();
    let mut count = 0;
    for text in &texts {
        for t in text
            .split(|ch: char| !ch.is_ascii_alphanumeric())
            .filter(|t| !t.is_empty())
            .map(str::to_ascii_lowercase)
        {
            count += 1;
            if t == "unverified" || L5_WORDS.contains(&t.as_str()) {
                hits.push(t);
            }
        }
    }
    verdict(
        "words/refusals",
        hits.is_empty() && count > 30,
        &format!("{} texts, {count} tokens; hits {hits:?}", texts.len()),
    );
}
