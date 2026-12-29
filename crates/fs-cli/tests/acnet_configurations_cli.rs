//! The transformer configurations and system groundings of FE B-W1-ACNET-11
//! through the built `frankensim acnet`: open delta, open wye-open delta,
//! high-leg delta, Scott-T, zigzag grounding, buck and boost, an
//! autotransformer, and a derived system grounded solidly, through a
//! resistor, through an impedance, at a corner and not at all. The expected
//! values are closed forms worked out in a separate program; fs-acnet's own
//! suite (`tests/configurations.rs`) derives them. Planted: wrong connections
//! of the same units. One JSON line per case.
//!
//! No-claim boundary: declared `%Z` at one frequency, independent cores. Not
//! evidence of any real unit's impedances or of a permitted grounding.

use std::path::PathBuf;
use std::process::{Command, Output};

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-configurations\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

/// Runs the built command on a network at 60 Hz with reference `gnd`.
fn ask(name: &str, nodes: &[&str], elements: &[String], tail: &str) -> Output {
    let body = format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd","{}"],
  "elements":[{}]{tail}}}"#,
        nodes.join("\",\""),
        elements.join(",\n    ")
    );
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("acnet_configurations_{name}.json"));
    std::fs::write(&path, body).unwrap();
    Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(["acnet", &path.display().to_string(), "--json"])
        .output()
        .unwrap()
}

/// The receipt of a request that solves.
fn solved(name: &str, nodes: &[&str], elements: &[String], tail: &str) -> String {
    let out = ask(name, nodes, elements, tail);
    let said = String::from_utf8_lossy(&out.stderr);
    verdict(
        &format!("{name}/exit"),
        out.status.code() == Some(0),
        &format!("{:?} {said}", out.status.code()),
    );
    String::from_utf8(out.stdout).unwrap()
}

/// The numbers up to the first `end` after `key`.
fn numbers(text: &str, key: &str, end: char) -> Vec<f64> {
    let from = text.find(key).unwrap_or_else(|| panic!("{key} in {text}")) + key.len();
    let to = from + text[from..].find(end).expect("an end");
    let parts = text[from..to].split(',');
    parts.map(|n| n.parse().expect("a number")).collect()
}

/// `[re, im]` of a node's voltage.
fn volts(receipt: &str, node: &str) -> [f64; 2] {
    let v = numbers(receipt, &format!("{{\"node\":\"{node}\",\"v\":["), ']');
    [v[0], v[1]]
}

/// The magnitude of the current into an element's first terminal.
fn amps(receipt: &str, id: &str) -> f64 {
    let key = format!("{{\"id\":\"{id}\",\"currents_into_terminals\":[[");
    let i = numbers(receipt, &key, ']');
    i[0].hypot(i[1])
}

fn size(v: [f64; 2]) -> f64 {
    v[0].hypot(v[1])
}

fn near(got: f64, want: f64, rel: f64) -> bool {
    (got - want).abs() <= rel * want.abs()
}

fn impedance(id: &str, a: &str, b: &str, z: [f64; 2]) -> String {
    format!(r#"{{"id":"{id}","kind":"impedance","a":"{a}","b":"{b}","z":{z:?}}}"#)
}

fn tie(id: &str, a: &str, b: &str) -> String {
    format!(r#"{{"id":"{id}","kind":"ideal_connection","a":"{a}","b":"{b}"}}"#)
}

fn emf(id: &str, pos: &str, v: f64, deg: f64) -> String {
    let (s, c) = deg.to_radians().sin_cos();
    let e = [v * c, v * s];
    format!(r#"{{"id":"{id}","kind":"ideal_source","pos":"{pos}","neg":"gnd","emf":{e:?}}}"#)
}

/// Positive-sequence sources on H1, H2 and H3 for a line voltage.
fn supply(v_line: f64) -> Vec<String> {
    (0..3)
        .map(|k| {
            let (id, pos) = (format!("s{k}"), format!("H{}", k + 1));
            emf(&id, &pos, v_line / 3f64.sqrt(), -120.0 * f64::from(k))
        })
        .collect()
}

/// One core of `s_va`: windings `(id, pos, neg, volts)`, and every pair's
/// `[R%, X%]` in the order 01, 02, 12. `more` is further fields.
fn core(
    id: &str,
    s_va: f64,
    windings: &[(&str, &str, &str, f64)],
    pct: &[[f64; 2]],
    more: &str,
) -> String {
    let wound: Vec<String> = windings
        .iter()
        .map(|(id, pos, neg, v)| {
            format!(r#"{{"id":"{id}","pos":"{pos}","neg":"{neg}","v_rated_v":{v:?},"tap":1}}"#)
        })
        .collect();
    let n = windings.len();
    let pairs = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j)));
    let leakage: Vec<String> = pairs
        .zip(pct)
        .map(|((i, j), [r, x])| {
            format!(
                r#"{{"windings":["{}","{}"],"r_pct":{r:?},"x_pct":{x:?},"base":{{"s_va":{s_va:?},"taps":[1,1],"reference_temperature_c":85}}}}"#,
                windings[i].0, windings[j].0
            )
        })
        .collect();
    format!(
        r#"{{"id":"{id}","kind":"coupled_unit","s_rated_va":{s_va:?},"windings":[{}],"leakage":[{}]{more}}}"#,
        wound.join(","),
        leakage.join(",")
    )
}

const S: f64 = 50_000.0;
const PCT: [f64; 2] = [1.2, 1.6];

#[test]
fn open_delta_and_open_wye_banks_carry_a_three_phase_load() {
    // Two units to 240 V across a-b and b-c, corner b grounded, under a wye
    // load of 2 + j1 ohm: the same two currents from either high side.
    let v_ln = 480.0 / 3f64.sqrt();
    for (name, high, v_high, nodes) in [
        (
            "open_delta",
            [("H1", "H2"), ("H2", "H3")],
            480.0,
            vec!["H1", "H2", "H3", "a", "b", "c", "m"],
        ),
        (
            "open_wye",
            [("H1", "N"), ("H2", "N")],
            v_ln,
            vec!["H1", "H2", "H3", "N", "a", "b", "c", "m"],
        ),
    ] {
        let mut e = supply(480.0);
        for (id, h, x) in [("ab", high[0], ("a", "b")), ("bc", high[1], ("b", "c"))] {
            let windings = [("H", h.0, h.1, v_high), ("X", x.0, x.1, 240.0)];
            e.push(core(id, S, &windings, &[PCT], ""));
        }
        e.push(tie("corner", "b", "gnd"));
        if nodes.contains(&"N") {
            e.push(tie("hn", "N", "gnd"));
        }
        for p in ["a", "b", "c"] {
            e.push(impedance(&format!("l{p}"), p, "m", [2.0, 1.0]));
        }
        let r = solved(name, &nodes, &e, "");
        let (a, c) = (amps(&r, "la"), amps(&r, "lc"));
        verdict(
            name,
            near(a, 61.414_490_614_375_49, 1e-9) && near(c, 61.576_595_790_957_07, 1e-9),
            &format!("{a} and {c} A"),
        );
    }
}

#[test]
fn a_high_leg_delta_has_one_leg_at_208_v() {
    let mut e = supply(480.0);
    let lighting = [
        ("H", "H1", "H2", 480.0),
        ("X1X2", "a", "gnd", 120.0),
        ("X2X3", "gnd", "b", 120.0),
    ];
    let pct = [[1.8, 1.92], [1.8, 1.92], [2.4, 1.28]];
    e.push(core("ab", S, &lighting, &pct, ""));
    let power = [("H", "H2", "H3", 480.0), ("X", "b", "c", 240.0)];
    e.push(core("bc", S, &power, &[PCT], ""));
    let power = [("H", "H3", "H1", 480.0), ("X", "c", "a", 240.0)];
    e.push(core("ca", S, &power, &[PCT], ""));
    let r = solved("high_leg", &["H1", "H2", "H3", "a", "b", "c"], &e, "");
    let v = ["a", "b", "c"].map(|n| size(volts(&r, n)));
    verdict(
        "high_leg",
        near(v[0], 120.0, 1e-9)
            && near(v[1], 120.0, 1e-9)
            && near(v[2], 207.846_096_908_265_25, 1e-9),
        &format!("{v:?} V"),
    );
}

#[test]
fn a_scott_t_pair_makes_two_phases_of_three() {
    let nodes = ["H1", "H2", "H3", "O", "main", "teaser"];
    let tiny = [1e-4, 1e-4];
    let bank = |teaser_v: f64| {
        let mut e = supply(480.0);
        let main = [
            ("P1", "H2", "O", 240.0),
            ("P2", "O", "H3", 240.0),
            ("S", "main", "gnd", 120.0),
        ];
        e.push(core("m", S, &main, &[tiny; 3], ""));
        let teaser = [("P", "H1", "O", teaser_v), ("S", "teaser", "gnd", 120.0)];
        e.push(core("t", S, &teaser, &[tiny], ""));
        e
    };
    let height = 240.0 * 3f64.sqrt();
    let r = solved("scott_t", &nodes, &bank(height), "");
    let (m, t) = (volts(&r, "main"), volts(&r, "teaser"));
    verdict(
        "scott_t/voltages",
        near(size(m), 120.0, 1e-9)
            && near(size(t), 120.0, 1e-9)
            && (m[0] * t[0] + m[1] * t[1]).abs() < 1e-6,
        &format!("main {m:?} V, teaser {t:?} V, a quarter turn apart"),
    );
    // 3 + j1 ohm on each secondary: 9,107.4 VA from three equal lines.
    let mut e = bank(height);
    e.push(impedance("lm", "main", "gnd", [3.0, 1.0]));
    e.push(impedance("lt", "teaser", "gnd", [3.0, 1.0]));
    let r = solved("scott_t_loaded", &nodes, &e, "");
    let i = ["s0", "s1", "s2"].map(|id| amps(&r, id));
    verdict(
        "scott_t/loaded",
        i.iter().all(|i| near(*i, 10.954_451_150_103_324, 1e-6)),
        &format!("{i:?} A"),
    );
    // Planted: a teaser of 480 V turns, not 0.866 of them.
    let r = solved("scott_t_full_turns", &nodes, &bank(480.0), "");
    let short = size(volts(&r, "teaser"));
    verdict(
        "scott_t/planted-full-turns",
        near(short, 60.0 * 3f64.sqrt(), 1e-6),
        &format!("{short} V"),
    );
}

#[test]
fn a_zigzag_unit_carries_the_ground_fault_of_an_ungrounded_system() {
    let current = |name: &str, zigzag: bool| {
        let mut e = Vec::new();
        for (k, line) in ["a", "b", "c"].into_iter().enumerate() {
            let angle = [0.0f64, -120.0, -240.0][k].to_radians();
            let v = 480.0 / 3f64.sqrt();
            let phasor = [v * angle.cos(), v * angle.sin()];
            e.push(format!(
                r#"{{"id":"s{k}","kind":"thevenin_source","pos":"{line}","neg":"sn","emf":{phasor:?},"z":[0.02,0.1]}}"#
            ));
            // Planted: the second winding of the same core, not the next.
            let own = format!("x{k}");
            let next = format!("x{}", (k + 2) % 3);
            let joint = if zigzag { &next } else { &own };
            e.push(core(
                &format!("z{k}"),
                15_000.0,
                &[("Z", line, &own, 160.0), ("G", "N", joint, 160.0)],
                &[[1.0, 3.0]],
                r#","magnetizing":{"winding":"Z","g_pct":0.1,"b_pct":0.5}"#,
            ));
        }
        e.push(impedance("rn", "N", "gnd", [1.0, 0.0]));
        e.push(tie("fault", "a", "gnd"));
        let nodes = ["a", "b", "c", "sn", "N", "x0", "x1", "x2"];
        amps(&solved(name, &nodes, &e, ""), "rn")
    };
    let expect = 271.014_432_810_934_07;
    let got = current("zigzag", true);
    verdict("zigzag", near(got, expect, 1e-9), &format!("{got} A"));
    let wrong = current("zigzag_miswired", false);
    verdict(
        "zigzag/planted-miswired",
        !near(wrong, expect, 0.05),
        &format!("{wrong} A"),
    );
}

#[test]
fn buck_boost_and_autotransformer_connections_follow_their_turns() {
    // 240 V to 24 V, 1 kVA, 2 + j3 %, its low winding in series with 10 + j4.
    for (name, low, expect) in [
        ("boost", ("out", "in"), 263.581_021_820_317_74),
        ("buck", ("in", "out"), 215.657_199_671_169_05),
    ] {
        let windings = [("H", "in", "gnd", 240.0), ("X", low.0, low.1, 24.0)];
        let e = [
            emf("s", "in", 240.0, 0.0),
            core("t", 1_000.0, &windings, &[[2.0, 3.0]], ""),
            impedance("load", "out", "gnd", [10.0, 4.0]),
        ];
        let v = size(volts(&solved(name, &["in", "out"], &e, ""), "out"));
        verdict(name, near(v, expect, 1e-9), &format!("{v} V"));
    }
    // 480 V across two 240 V windings of 10 kVA, 10 ohm at their joint.
    let windings = [("A", "in", "tap", 240.0), ("B", "tap", "gnd", 240.0)];
    let e = [
        emf("s", "in", 480.0, 0.0),
        core("t", 10_000.0, &windings, &[[2.0, 3.0]], ""),
        impedance("load", "tap", "gnd", [10.0, 0.0]),
    ];
    let r = solved("autotransformer", &["in", "tap"], &e, "");
    let (load, source) = (amps(&r, "load"), amps(&r, "s"));
    verdict(
        "autotransformer",
        near(load, 23.930_856_472_052_998, 1e-9) && near(source, load / 2.0, 1e-9),
        &format!("{load} A to the load, {source} A from the source"),
    );
}

/// A 500 kVA unit of 1 + j4.9 % from a 4,160 V delta to 480 V.
fn derived(low: &str, clock: u8, kind: &str, ground: Option<String>) -> Vec<String> {
    let mut e = supply(4_160.0);
    e.push(format!(
        r#"{{"id":"t","kind":"three_phase_bank","s_rated_va":500000,"high":{{"lines":["H1","H2","H3"],"connection":"delta","v_line_v":4160,"tap":1}},"low":{{"lines":["a","b","c"],{low},"v_line_v":480,"tap":1}},"clock":{clock},"core":"{kind}","r_pct":1,"x_pct":4.9,"base":{{"s_va":500000,"taps":[1,1],"reference_temperature_c":85}}}}"#
    ));
    e.extend(ground);
    e
}

const WYE: &str = r#""connection":"wye","neutral":"n""#;
const WITH_NEUTRAL: [&str; 7] = ["H1", "H2", "H3", "a", "b", "c", "n"];
const FAULT: &str = r#","faults":[{"id":"f","branches":[{"id":"g","from":"a","to":"gnd"}]}]"#;

/// The magnitude of the current into the first fault's first terminal.
fn fault_amps(receipt: &str) -> f64 {
    let faults = &receipt[receipt.find("\"faults\":[").expect("faults")..];
    numbers(faults, "\"magnitude_a\":", ',')[0]
}

#[test]
fn each_system_grounding_sets_its_ground_fault_current() {
    for (name, ground, expect) in [
        ("solid", tie("g", "n", "gnd"), 12_025.725_703_442_939),
        (
            "hrg",
            impedance("g", "n", "gnd", [55.4, 0.0]),
            5.001_896_344_034_777,
        ),
        (
            "impedance",
            impedance("g", "n", "gnd", [0.1, 0.4]),
            636.586_835_632_601_7,
        ),
    ] {
        let e = derived(WYE, 1, "single_phase", Some(ground));
        let got = fault_amps(&solved(name, &WITH_NEUTRAL, &e, FAULT));
        verdict(name, near(got, expect, 1e-9), &format!("{got} A"));
    }
    let delta = r#""connection":"delta""#;
    let e = derived(delta, 0, "single_phase", Some(tie("g", "b", "gnd")));
    let nodes = &WITH_NEUTRAL[..6];
    let got = fault_amps(&solved("corner_grounded", nodes, &e, FAULT));
    verdict(
        "corner_grounded",
        near(got, 10_414.583_958_125_073, 1e-9),
        &format!("{got} A"),
    );

    // Ungrounded: no fault current against ground without an earth reference,
    // and a first fault puts the other lines at line-to-line voltage.
    let e = derived(WYE, 1, "single_phase", None);
    let out = ask("ungrounded", &WITH_NEUTRAL, &e, FAULT);
    let said = String::from_utf8_lossy(&out.stderr);
    verdict(
        "ungrounded/refused",
        out.status.code() == Some(4) && said.contains("acnet.island_common_mode"),
        &said,
    );
    let e = derived(WYE, 1, "single_phase", Some(tie("first", "a", "gnd")));
    let r = solved("first_fault", &WITH_NEUTRAL, &e, "");
    let v = ["b", "c", "n"].map(|n| size(volts(&r, n)));
    verdict(
        "ungrounded/first-fault",
        near(v[0], 480.0, 1e-9) && near(v[1], 480.0, 1e-9) && near(v[2], 480.0 / 3f64.sqrt(), 1e-9),
        &format!("{v:?} V"),
    );
}

#[test]
fn a_three_limb_core_is_refused_without_its_zero_sequence_data() {
    let refused = |low: &str, clock: u8, name: &str| {
        let e = derived(low, clock, "three_limb", Some(tie("g", "a", "gnd")));
        let nodes = &WITH_NEUTRAL[..if clock == 0 { 6 } else { 7 }];
        let out = ask(&format!("three_limb_{name}"), nodes, &e, "");
        let said = String::from_utf8_lossy(&out.stderr).into_owned();
        verdict(
            &format!("three_limb/{name}"),
            out.status.code() == Some(4)
                && said.contains("acnet.missing_input")
                && said.contains(r#""element":"t","input":"zero_sequence_magnetizing""#),
            &said,
        );
    };
    refused(WYE, 1, "delta-wye");
    refused(r#""connection":"delta""#, 0, "delta-delta");

    // With 1 / (0.2 - j1.5) % of positive- and 5 + j50 % of zero-sequence
    // magnetizing across the low side: Z1 is the leakage beside the first and
    // Z0 the leakage beside the second, since the delta closes the leakage's
    // zero-sequence path. I = 3 E / (2 Z1 + Z0).
    let single = derived(WYE, 1, "single_phase", Some(tie("g", "n", "gnd")));
    let single = fault_amps(&solved("single_phase", &WITH_NEUTRAL, &single, FAULT));
    let mut e = derived(WYE, 1, "three_limb", Some(tie("g", "n", "gnd")));
    e[3] = e[3].replace(
        r#""core":"three_limb","#,
        r#""core":"three_limb","magnetizing":{"side":"low","g_pct":0.2,"b_pct":1.5,"zero_sequence":{"r_pct":5,"x_pct":50}},"#,
    );
    let r = solved("three_limb_stated", &WITH_NEUTRAL, &e, FAULT);
    let got = fault_amps(&r);
    verdict(
        "three_limb/stated",
        near(got, 12_395.387_852_149_051, 1e-9) && got > 1.03 * single,
        &format!("{got} A, and {single} A from single-phase cores"),
    );
}

#[test]
fn a_five_limb_or_shell_core_says_that_its_phases_are_not_coupled() {
    // The solver has three single-phase cores, so the fault current is theirs.
    let alone = derived(WYE, 1, "single_phase", Some(tie("g", "n", "gnd")));
    let alone = solved("no_note", &WITH_NEUTRAL, &alone, FAULT);
    let says = "is not modelled, so zero sequence magnetizes it like positive sequence";
    for kind in ["five_limb", "shell"] {
        let e = derived(WYE, 1, kind, Some(tie("g", "n", "gnd")));
        let r = solved(kind, &WITH_NEUTRAL, &e, FAULT);
        verdict(
            kind,
            r.contains(says) && near(fault_amps(&r), fault_amps(&alone), 1e-12),
            &format!("{} A", fault_amps(&r)),
        );
    }
    // Planted: three single-phase cores share no flux and need no note.
    verdict(
        "single_phase/no-note",
        !alone.contains("is not modelled, so"),
        "no note on the core",
    );
}
