//! `frankensim acnet` above fs-acnet's dense limit (FE bead B-W1-ACNET-09):
//! a 3,000-node chain against its closed form, the receipt's backend fields,
//! a small network's receipt without them, and the refusal of a nonsymmetric
//! matrix of that size. A delta-wye bank by both backends, and a complex ratio
//! (B-W1-ACNET-16). fs-acnet's own suites (`tests/sparse.rs`,
//! `tests/routing.rs`) hold the numerical cases.

use std::fmt::Write as _;
use std::path::PathBuf;

use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-cli/acnet-sparse\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn run(name: &str, body: &str) -> fs_cli::CommandOutput {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("acnet_sparse_{name}.json"));
    std::fs::write(&path, body).unwrap();
    let path = path.display().to_string();
    fs_cli::run(["acnet".to_string(), path, "--json".to_string()])
}

/// 120 V at `p0`, then `links` links of `0.01 + j0.02` ohm to `p{links}`, and
/// `more` elements.
fn chain(links: usize, more: &str) -> String {
    let mut nodes = String::from("\"gnd\"");
    let mut elements =
        String::from(r#"{"id":"s","kind":"ideal_source","pos":"p0","neg":"gnd","emf":[120,0]}"#);
    for k in 0..=links {
        let _ = write!(nodes, ",\"p{k}\"");
        if k > 0 {
            let _ = write!(
                elements,
                r#",{{"id":"z{k}","kind":"impedance","a":"p{}","b":"p{k}","z":[0.01,0.02]}}"#,
                k - 1
            );
        }
    }
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":[{nodes}],"elements":[{elements}{more}]}}"#
    )
}

/// The two numbers of the `[re, im]` after `key` in `text`.
fn complex_after(text: &str, key: &str) -> [f64; 2] {
    let at = text.find(key).expect("key present") + key.len();
    let tail = &text[at..];
    let body = &tail[1..tail.find(']').expect("a pair")];
    let mut parts = body.split(',').map(|n| n.parse().expect("number"));
    [parts.next().expect("re"), parts.next().expect("im")]
}

#[test]
fn a_network_past_the_dense_limit_is_solved_and_says_how() {
    const LINKS: usize = 3_000;
    let load =
        format!(r#",{{"id":"load","kind":"impedance","a":"p{LINKS}","b":"gnd","z":[30,60]}}"#);
    let out = run("chain", &chain(LINKS, &load));
    verdict("chain/exit", out.exit_code == 0, &out.stderr);
    // The links are 30 + j60 ohm in all, so the load holds half the voltage
    // and the middle of the chain three quarters of it.
    let v = |k: usize| complex_after(&out.stdout, &format!("{{\"node\":\"p{k}\",\"v\":"));
    let (end, middle) = (v(LINKS), v(LINKS / 2));
    let off = |[re, im]: [f64; 2], volts: f64| (re - volts).hypot(im);
    verdict(
        "chain/closed-form",
        off(end, 60.0) < 1e-6 && off(middle, 90.0) < 1e-6,
        &format!("{end:?} and {middle:?} V"),
    );
    let fields = [
        "\"unknowns\":3000,\"backend\":\"sparse_ldlt\",\"sparse_factor\":{\"nnz_matrix\":8998,",
        "\"pivots_delayed\":",
        "sparse-ldlt",
    ];
    let missing: Vec<&str> = fields
        .into_iter()
        .filter(|f| !out.stdout.contains(f))
        .collect();
    verdict(
        "chain/backend",
        missing.is_empty(),
        &format!("missing {missing:?}"),
    );

    let small = run(
        "small",
        &chain(
            3,
            r#",{"id":"load","kind":"impedance","a":"p3","b":"gnd","z":[1,0]}"#,
        ),
    );
    verdict(
        "small/backend",
        small.exit_code == 0
            && small
                .stdout
                .contains("\"unknowns\":3,\"backend\":\"dense_lu\",\"evidence\":")
            && !small.stdout.contains("sparse"),
        &small.stderr,
    );
}

/// A request on `nodes` (after `gnd`) with `elements` and `tail`.
fn request(nodes: &[String], elements: &[String], tail: &str) -> String {
    let nodes: Vec<String> = nodes.iter().map(|n| format!("\"{n}\"")).collect();
    format!(
        r#"{{"schema":"frankensim.acnet.request.v1","frequency_hz":60,
  "convention":{{"time_sign":"plus_j_omega_t","amplitude":"rms"}},
  "reference":"gnd","nodes":["gnd",{}],"elements":[{}]{tail}}}"#,
        nodes.join(","),
        elements.join(",")
    )
}

fn impedance(id: &str, a: &str, b: &str, z: C64) -> String {
    format!(
        r#"{{"id":"{id}","kind":"impedance","a":"{a}","b":"{b}","z":[{:?},{:?}]}}"#,
        z.re, z.im
    )
}

fn thevenin(id: &str, pos: &str, emf: C64, z: C64) -> String {
    format!(
        r#"{{"id":"{id}","kind":"thevenin_source","pos":"{pos}","neg":"gnd","emf":[{:?},{:?}],"z":[{:?},{:?}]}}"#,
        emf.re, emf.im, z.re, z.im
    )
}

/// `z` ohm from `from` to `to` in `links` equal links.
fn links(
    from: &str,
    to: &str,
    links: usize,
    z: C64,
    nodes: &mut Vec<String>,
    elements: &mut Vec<String>,
) {
    let mut last = from.to_string();
    for k in 1..=links {
        let next = if k == links {
            to.to_string()
        } else {
            format!("p{k}")
        };
        elements.push(impedance(
            &format!("k{k}"),
            &last,
            &next,
            z.scale(1.0 / links as f64),
        ));
        nodes.push(next.clone());
        last = next;
    }
}

/// A 500 kVA delta-wye bank behind 4,160 V with `neutral` ohm from its
/// neutral to ground, unequal loads, and one more load behind `count` links.
/// Two faults: X1 to ground, and X2 to X3.
fn bank(clock: u32, neutral: C64, count: usize) -> String {
    let mut nodes = ["H1", "H2", "H3", "X1", "X2", "X3", "N"]
        .map(String::from)
        .to_vec();
    let mut elements = Vec::new();
    for (line, degrees) in [("1", 0.0_f64), ("2", -120.0), ("3", 120.0)] {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let volts = C64::new(cos, sin).scale(4_160.0 / 3f64.sqrt());
        let high = format!("H{line}");
        elements.push(thevenin(
            &format!("s{line}"),
            &high,
            volts,
            C64::new(0.05, 0.35),
        ));
        for node in [high, format!("X{line}")] {
            elements.push(impedance(
                &format!("c{node}"),
                &node,
                "gnd",
                C64::new(0.0, -40_000.0),
            ));
        }
    }
    elements.push(format!(
        r#"{{"id":"t","kind":"three_phase_bank","s_rated_va":500000,
    "high":{{"lines":["H1","H2","H3"],"connection":"delta","v_line_v":4160,"tap":1}},
    "low":{{"lines":["X1","X2","X3"],"connection":"wye","neutral":"N","v_line_v":480,"tap":1}},
    "clock":{clock},"core":"single_phase","r_pct":1.1,"x_pct":5.2,"base":{{"s_va":500000,"taps":[1,1],"reference_temperature_c":75}}}}"#
    ));
    elements.push(impedance("ng", "N", "gnd", neutral));
    for (id, node, z) in [
        ("l1", "X1", C64::new(2.0, 0.5)),
        ("l2", "X2", C64::new(3.0, 1.0)),
        ("l3", "X3", C64::new(4.0, 0.2)),
        ("far", "end", C64::new(8.0, 2.0)),
    ] {
        elements.push(impedance(id, node, "gnd", z));
    }
    links(
        "X1",
        "end",
        count,
        C64::new(0.1, 0.2),
        &mut nodes,
        &mut elements,
    );
    request(
        &nodes,
        &elements,
        r#","faults":[{"id":"lg","branches":[{"id":"f","from":"X1","to":"gnd","z_ohm":[0,0]}]},{"id":"ll","branches":[{"id":"f","from":"X2","to":"X3","z_ohm":[0,0]}]}]"#,
    )
}

/// The largest distance between two lists of complex numbers.
fn apart(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(p, q)| (p[0] - q[0]).hypot(p[1] - q[1]))
        .fold(0.0, f64::max)
}

#[test]
fn a_delta_wye_bank_agrees_between_the_backends() {
    let mut to_ground = Vec::new();
    for clock in [1, 11] {
        for (grounding, neutral) in [
            ("solid", C64::new(1e-6, 0.0)),
            ("impedance", C64::new(0.4, 0.0)),
            ("open", C64::new(0.0, -40_000.0)),
        ] {
            let read = |count: usize, backend: &str| {
                let case = format!("bank{clock}_{grounding}_{count}");
                let out = run(&case, &bank(clock, neutral, count));
                verdict(
                    &format!("{case}/backend"),
                    out.exit_code == 0
                        && out.stdout.contains(&format!("\"backend\":\"{backend}\"")),
                    &out.stderr,
                );
                let volts = ["H1", "X1", "X2", "X3", "N", "end"]
                    .map(|n| complex_after(&out.stdout, &format!("{{\"node\":\"{n}\",\"v\":")));
                let amperes = ["lg", "ll"].map(|f| {
                    let from = out.stdout.find(&format!("\"id\":\"{f}\""));
                    let fault = &out.stdout[from.expect("the fault")..];
                    complex_after(fault, "\"current_into_fault\":")
                });
                (volts, amperes)
            };
            let (dense, sparse) = (read(1, "dense_lu"), read(2_100, "sparse_ldlt"));
            let (volts, amperes) = (apart(&dense.0, &sparse.0), apart(&dense.1, &sparse.1));
            verdict(
                &format!("bank{clock}_{grounding}/agrees"),
                volts < 1e-7 && amperes < 1e-5,
                &format!("{volts:e} V and {amperes:e} A apart"),
            );
            let [re, im] = dense.1[0];
            to_ground.push(re.hypot(im));
        }
    }
    // The neutral decides the current to ground, and the clock does not.
    verdict(
        "bank/grounding",
        to_ground[0] > 9e3
            && (800.0..1_000.0).contains(&to_ground[1])
            && to_ground[2] < 300.0
            && (0..3).all(|k| (to_ground[k] - to_ground[k + 3]).abs() < 1e-6),
        &format!("{to_ground:?} A"),
    );
}

/// A phase shifter: `4 - j12` S behind an ideal ratio of 1 at 30 degrees, with
/// an exciting admittance. Its matrix is not symmetric, whatever its size.
#[test]
fn a_complex_ratio_takes_dense_lu_or_is_refused() {
    let (series, exciting) = (C64::new(4.0, -12.0), C64::new(0.02, -0.15));
    let (sin, cos) = 30f64.to_radians().sin_cos();
    let ratio = C64::new(cos, sin);
    // [[hh, hx], [xh, series]], given as its inverse.
    let hh = series.scale(1.0 / ratio.norm_sq()) + exciting;
    let (hx, xh) = (-(series / ratio.conj()), -(series / ratio));
    let det = series * exciting;
    let z: Vec<String> = [series / det, -hx / det, -xh / det, hh / det]
        .iter()
        .map(|z| format!("[{:?},{:?}]", z.re, z.im))
        .collect();
    let shifter = format!(
        r#"{{"id":"shifter","kind":"series","from":["h","x"],"to":["gnd","gnd"],"z":[{}]}}"#,
        z.join(",")
    );
    let (source, load) = (C64::new(0.05, 0.2), C64::new(6.0, 1.5));
    let body = |count: usize| {
        let mut nodes = vec!["h".to_string(), "x".to_string()];
        let mut elements = vec![
            thevenin("s", "h", C64::new(240.0, 0.0), source),
            shifter.clone(),
            impedance("load", "x", "gnd", load),
        ];
        links(
            "x",
            "end",
            count,
            C64::new(2.0, 4.0),
            &mut nodes,
            &mut elements,
        );
        request(&nodes, &elements, "")
    };
    let small = run("shifter", &body(0));
    let fields = [
        "\"backend\":\"dense_lu\"",
        "\"symmetry\":{\"class\":\"nonsymmetric\"",
        "\"nonreciprocal_elements\":[\"shifter\"]}",
    ];
    verdict(
        "shifter/dense",
        small.exit_code == 0 && fields.iter().all(|f| small.stdout.contains(f)),
        &small.stderr,
    );
    // Closed form: eliminate x, then h.
    let across = -xh / (series + C64::ONE / load);
    let at_h = C64::new(240.0, 0.0) / source / (C64::ONE / source + hh + hx * across);
    let want = [at_h, across * at_h].map(|v| [v.re, v.im]);
    let got =
        ["h", "x"].map(|n| complex_after(&small.stdout, &format!("{{\"node\":\"{n}\",\"v\":")));
    verdict(
        "shifter/closed-form",
        apart(&got, &want) < 1e-9,
        &format!("{got:?} against {want:?} V"),
    );
    let large = run("shifter_large", &body(2_100));
    verdict(
        "shifter/large-refused",
        large.exit_code == 4
            && large.stdout.is_empty()
            && large.stderr.contains("\"acnet.sparse_nonsymmetric\"")
            && large
                .stderr
                .contains(r#"worst between \"h\" and \"x\", from elements [\"shifter\"]"#),
        &large.stderr,
    );
}

#[test]
fn a_nonsymmetric_network_past_the_dense_limit_is_refused() {
    let motor = r#",{"id":"m","kind":"induction_motor","lines":["p2500","p2600","p2700"],"stator_ohm":[0.641,1.106],"magnetizing_ohm":[0,26.3],"rotor_ohm":[0.332,0.464],"slip":0.022}"#;
    let out = run("motor", &chain(3_000, motor));
    verdict(
        "motor/refused",
        out.exit_code == 4
            && out.stdout.is_empty()
            && out.stderr.contains("acnet.sparse_nonsymmetric")
            && out.stderr.contains("p2500")
            && out.stderr.contains("from elements"),
        &format!("exit {} {}", out.exit_code, out.stderr),
    );

    // Below the limit dense LU takes the same motor, and the receipt names it.
    let small = run(
        "small_motor",
        &chain(
            6,
            &motor
                .replace("p2500", "p2")
                .replace("p2600", "p4")
                .replace("p2700", "p6"),
        ),
    );
    let named = "\"nonreciprocal_elements\":[\"m\"]}";
    verdict(
        "motor/dense",
        small.exit_code == 0
            && small.stdout.contains("\"backend\":\"dense_lu\"")
            && small
                .stdout
                .contains("\"symmetry\":{\"class\":\"nonsymmetric\"")
            && small.stdout.contains(named),
        &small.stderr,
    );
    let plain = run("no_motor", &chain(6, ""));
    verdict(
        "no_motor/unnamed",
        plain.exit_code == 0 && !plain.stdout.contains("nonreciprocal"),
        &plain.stderr,
    );
}
