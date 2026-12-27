//! `structure-run` from a request file to its report, through the public CLI.
//!
//! Expected numbers are hand formulas. The report is read as text by a small
//! path reader, so these tests do not share the command's own JSON code.

use std::path::{Path, PathBuf};

use fs_cli::{CommandOutput, exit, run};

const E: f64 = 200.0e9;
const G: f64 = 77.0e9;
const IY: f64 = 1.5e-5;
const IZ: f64 = 4.0e-5;

/// A fresh directory of this test process.
fn directory(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("structure-run-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    path
}

struct Parts {
    model_extra: &'static str,
    members: String,
    releases: &'static str,
    supports: String,
    springs: &'static str,
    nodes: String,
    actions: Vec<(&'static str, String)>,
    combinations: &'static str,
    analyses: String,
    outputs: &'static str,
}

/// A 4 m member on the x axis, fixed at its left end, loaded at the free end.
fn cantilever() -> Parts {
    Parts {
        model_extra: "",
        members: member("beam", "a", "b", "euler_bernoulli"),
        releases: "",
        supports: support("a", [true; 6]),
        springs: "",
        nodes: format!("{},{}", node("a", [0.0; 3]), node("b", [4.0, 0.0, 0.0])),
        actions: vec![
            ("tip", nodal("b", [0.0, 0.0, -1000.0])),
            ("push", nodal("b", [-500.0, 0.0, 0.0])),
        ],
        combinations: r#"{"id":"both","factors":{"tip":1.5,"push":2.0}}"#,
        analyses: statics(&["tip", "both"]),
        outputs: r#"{"displacements":true,"reactions":true,"member_forces":{"stations":3,"demand_extrema":true}}"#,
    }
}

fn node(id: &str, x: [f64; 3]) -> String {
    format!(r#"{{"id":"{id}","position_m":{x:?}}}"#)
}

fn member(id: &str, i: &str, j: &str, theory: &str) -> String {
    format!(
        r#"{{"id":"{id}","nodes":["{i}","{j}"],"section":"s","material":"m","theory":"{theory}","section_z":[0,0,1]}}"#
    )
}

fn support(node: &str, fixed: [bool; 6]) -> String {
    format!(r#"{{"node":"{node}","fixed_dofs":{fixed:?}}}"#)
}

fn actions(nodal: &str, member: &str, prescribed: &str) -> String {
    format!(
        r#"{{"kind":"actions","nodal":[{nodal}],"member":[{member}],"prescribed":[{prescribed}],"eigenstrain":[]}}"#
    )
}

fn nodal(node: &str, force: [f64; 3]) -> String {
    actions(
        &format!(r#"{{"node":"{node}","force_n":{force:?},"moment_nm":[0,0,0]}}"#),
        "",
        "",
    )
}

fn statics(cases: &[&str]) -> String {
    format!(r#"{{"id":"st","kind":"linear_static","cases":{cases:?}}}"#)
}

fn request(p: &Parts) -> String {
    let records: Vec<String> = p
        .actions
        .iter()
        .map(|(name, record)| format!(r#""{name}":{record}"#))
        .collect();
    let cases: Vec<String> = p
        .actions
        .iter()
        .map(|(name, _)| format!(r#"{{"id":"{name}","actions":"{name}"}}"#))
        .collect();
    format!(
        r#"{{"schema":"frankensim.structure-run.request.v0",
"pin":{{"frankensim_commit":"c0ffee","binary_blake3":"blake3:00"}},
"model":{{"frame":"z_up_si","frame_transform_from_bcc":[[1,0,0],[0,0,-1],[0,1,0]],
"nodes":[{}],"members":[{}],"releases":[{}],"supports":[{}],"springs":[{}]{}}},
"records":{{"s":{{"kind":"beam_section","area_m2":6e-3,"iy_m4":{IY:e},"iz_m4":{IZ:e},"torsion_m4":3e-7}},
"m":{{"kind":"elastic_material","young_pa":{E:e},"shear_pa":{G:e},"density_kg_m3":7850}},{}}},
"loads":{{"cases":[{}],"combinations":[{}]}},
"analyses":[{}],"outputs":{},
"numerics":{{"scales":{{"length_m":3,"force_n":1e4,"rotation_rad":1}},
"classification":{{"rank_band":[1e-14,1e-13],"null_residual_tol":5e-15,"response_tol":1e-6,"soft_stiffness":1e-3,"symmetry_tol":1e-10,"allow_2x2":true}}}},
"budget":{{"max_iterations":400}},"seed":7}}"#,
        p.nodes,
        p.members,
        p.releases,
        p.supports,
        p.springs,
        p.model_extra,
        records.join(","),
        cases.join(","),
        p.combinations,
        p.analyses,
        p.outputs,
    )
}

fn invoke(name: &str, text: &str) -> (CommandOutput, PathBuf) {
    let directory = directory(name);
    let input = directory.join("request.json");
    std::fs::write(&input, text).unwrap();
    let out = directory.join("out");
    let output = run([
        "--json".to_owned(),
        "structure-run".to_owned(),
        input.display().to_string(),
        out.display().to_string(),
    ]);
    (output, out.join("report.json"))
}

fn report(name: &str, parts: &Parts) -> String {
    let (output, path) = invoke(name, &request(parts));
    assert_eq!(output.exit_code, exit::SUCCESS, "{}", output.stderr);
    std::fs::read_to_string(path).unwrap()
}

/// The text after the first `key` that follows all earlier keys in order.
#[track_caller]
fn at<'a>(json: &'a str, keys: &[&str]) -> &'a str {
    let mut rest = json;
    for key in keys {
        let place = rest
            .find(key)
            .unwrap_or_else(|| panic!("`{key}` of {keys:?} is not in {json}"));
        rest = &rest[place + key.len()..];
    }
    rest
}

/// The numbers of the array or single value that follows.
#[track_caller]
fn numbers(json: &str, keys: &[&str]) -> Vec<f64> {
    let rest = at(json, keys).trim_start_matches(['"', ':']);
    let end = rest.find([']', '}']).unwrap_or(rest.len());
    let one = !rest.starts_with('[');
    rest[..end]
        .trim_start_matches('[')
        .split(',')
        .take(if one { 1 } else { usize::MAX })
        .map(|n| n.parse().unwrap_or_else(|_| panic!("`{n}` in {keys:?}")))
        .collect()
}

#[track_caller]
fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        ((actual - expected) / expected).abs() <= tolerance,
        "{actual:e} is not {expected:e}"
    );
}

#[test]
fn a_cantilever_reports_hand_values_for_a_case_and_a_combination() {
    let json = report("cantilever", &cantilever());
    let deflection = -1000.0 * 64.0 / (3.0 * E * IY);
    let tip = ["\"id\":\"tip\"", "\"node\":\"b\"", "\"translation_m\""];
    close(numbers(&json, &tip)[2], deflection, 1e-11);
    let both = ["\"id\":\"both\"", "\"node\":\"b\"", "\"translation_m\""];
    close(numbers(&json, &both)[2], 1.5 * deflection, 1e-11);
    let force = numbers(&json, &["\"id\":\"both\"", "\"reactions\"", "\"force\""]);
    close(force[0], 1000.0, 1e-11);
    close(force[2], 1500.0, 1e-11);
    close(force[4], -6000.0, 1e-11);
    let extrema = [
        "\"id\":\"tip\"",
        "\"extrema\"",
        "\"moment_y_nm\"",
        "\"value\"",
    ];
    let peak = numbers(&json, &extrema)[0];
    let other = numbers(
        &json,
        &[
            "\"id\":\"tip\"",
            "\"moment_y_nm\"",
            "\"minimum\"",
            "\"value\"",
        ],
    )[0];
    close(peak.abs().max(other.abs()), 4000.0, 1e-11);
    assert!(json.contains(r#""result_kind":"signed_static_state""#));
    assert!(json.contains(
        r#""completeness":{"demonstrated":1,"required":1,"scope":"requested_analyses"}"#
    ));
    assert!(
        json.contains(r#""requested":{"frankensim_commit":"c0ffee","binary_blake3":"blake3:00"}"#)
    );
    assert!(json.contains(r#""NOT_RUN":[]"#));
}

#[test]
fn a_member_that_runs_through_a_node_is_reported_whole() {
    let mut parts = cantilever();
    parts.nodes = format!("{},{}", parts.nodes, node("hang", [1.0, 0.0, -0.2]));
    parts.members = parts.members.replace(
        r#""nodes":["a","b"]"#,
        r#""nodes":["a","b"],"through_nodes":["hang"]"#,
    );
    // A nodal load at the hanger and a member load given in whole-member metres.
    parts.actions = vec![(
        "both",
        actions(
            r#"{"node":"hang","force_n":[0,0,-1000],"moment_nm":[0,0,0]}"#,
            r#"{"kind":"point","member":"beam","axes":"member","at_m":3,"force_n":[0,0,-500],"moment_nm":[0,0,0]}"#,
            "",
        ),
    )];
    parts.combinations = "";
    parts.analyses = statics(&["both"]);
    let json = report("through", &parts);
    assert_eq!(json.matches(r#""member":"beam""#).count(), 1);
    close(
        numbers(&json, &["\"member\":\"beam\"", "\"length_m\""])[0],
        4.0,
        1e-14,
    );
    let forces = numbers(&json, &["\"end_forces\"", "\"i\""]);
    close(forces[2], 1500.0, 1e-11);
    close(forces[4].abs(), 1000.0 * 1.0 + 500.0 * 3.0, 1e-11);
    // Shear steps from 1500 to 500 N at the hanger.
    let shear = numbers(&json, &["\"stations\"", "\"x_m\":2", "\"forces\""]);
    close(shear[2].abs(), 500.0, 1e-11);
    // Free end: each load bends the beam up to itself, then it runs straight.
    let end = |p: f64, a: f64| p * a * a * (3.0 * 4.0 - a) / (6.0 * E * IY);
    let tip = numbers(&json, &["\"node\":\"b\"", "\"translation_m\""]);
    close(tip[2], end(-1000.0, 1.0) + end(-500.0, 3.0), 1e-11);

    let outside = request(&parts).replace("[1.0, 0.0, -0.2]", "[5.0, 0.0, -0.2]");
    let (output, path) = invoke("through-outside", &outside);
    assert_eq!(output.exit_code, exit::REFUSED);
    assert!(output.stderr.contains("through nodes"), "{}", output.stderr);
    assert!(!path.exists());
}

#[test]
fn balance_and_energy_are_separate_and_settlement_work_is_counted() {
    // V-SM-01: a static spring under F: u = F / k, stored energy k u^2 / 2.
    let mut p = cantilever();
    p.members = member("beam", "a", "b", "euler_bernoulli");
    p.supports = support("a", [false, true, true, true, true, true]);
    p.springs = r#"{"id":"k","node":"a","stiffness":[2e6,0,0,0,0,0]}"#;
    p.combinations = "";
    p.analyses = statics(&["push"]);
    let json = report("spring", &p);
    let u = -500.0 / 2.0e6;
    close(
        numbers(&json, &["\"node\":\"a\"", "\"translation_m\""])[0],
        u,
        1e-11,
    );
    close(
        numbers(&json, &["\"spring_reactions\"", "\"force\""])[0],
        500.0,
        1e-11,
    );
    let stored = 0.5 * 2.0e6 * u * u + 0.5 * 500.0 * 500.0 * 4.0 / (E * 6e-3);
    close(
        numbers(&json, &["\"energy\"", "\"strain_energy_j\""])[0],
        stored,
        1e-11,
    );
    assert!(numbers(&json, &["\"balance\"", "\"force_error\""])[0] < 1e-12);
    assert!(numbers(&json, &["\"energy\"", "\"error\""])[0] < 1e-10);
    let balance = at(&json, &["\"balance\":{"]);
    assert!(!balance[..balance.find('}').unwrap()].contains("energy"));

    // A fixed-fixed beam whose right end sinks by d: R = 12 E I d / L^3.
    let mut p = cantilever();
    p.supports = format!("{},{}", support("a", [true; 6]), support("b", [true; 6]));
    p.actions = vec![(
        "sink",
        actions("", "", r#"{"node":"b","dof":"uz","value":-0.002}"#),
    )];
    p.combinations = "";
    p.analyses = statics(&["sink"]);
    let json = report("settlement", &p);
    let work = 0.5 * 12.0 * E * IY / 64.0 * 0.002 * 0.002;
    close(numbers(&json, &["\"support_work_j\""])[0], work, 1e-11);
    close(numbers(&json, &["\"strain_energy_j\""])[0], work, 1e-11);
}

#[test]
fn changing_the_stations_changes_no_extremum() {
    let mut p = cantilever();
    p.supports = format!(
        "{},{}",
        support("a", [true, true, true, true, false, false]),
        support("b", [false, true, true, true, false, false])
    );
    p.actions = vec![(
        "point",
        actions(
            "",
            r#"{"kind":"point","member":"beam","axes":"member","at_m":0.548,"force_n":[0,0,-6000],"moment_nm":[0,0,0]}"#,
            "",
        ),
    )];
    p.combinations = "";
    p.analyses = statics(&["point"]);
    let mut extrema = Vec::new();
    for (name, stations) in [("st0", "0"), ("st11", "11"), ("st51", "51")] {
        let text = request(&p).replace("\"stations\":3", &format!("\"stations\":{stations}"));
        let (output, path) = invoke(name, &text);
        assert_eq!(output.exit_code, exit::SUCCESS, "{}", output.stderr);
        let json = std::fs::read_to_string(path).unwrap();
        assert_eq!(json.contains("\"stations\":["), stations != "0");
        let block = at(&json, &["\"extrema\":"]);
        extrema.push(block[..block.find("}}}").unwrap()].to_owned());
    }
    assert!(extrema.windows(2).all(|w| w[0] == w[1]));
    let peak = 6000.0 * 0.548 * (4.0 - 0.548) / 4.0;
    let moment = at(&extrema[0], &["\"moment_y_nm\""]);
    let largest = numbers(moment, &["\"value\""])[0]
        .abs()
        .max(numbers(moment, &["\"minimum\"", "\"value\""])[0].abs());
    close(largest, peak, 1e-11);
}

#[test]
fn a_mechanism_is_a_finding_without_displacements() {
    let mut p = cantilever();
    p.supports = support("a", [true, true, true, true, false, true]);
    p.combinations = "";
    p.analyses = statics(&["tip"]);
    let (output, path) = invoke("mechanism", &request(&p));
    assert_eq!(output.exit_code, exit::SUCCESS);
    let json = std::fs::read_to_string(path).unwrap();
    assert!(json.contains(r#""class":"mechanism""#));
    assert!(json.contains(r#""kind":"rigid_body""#));
    assert!(json.contains(r#"{"node":"b","dof":"uz"}"#));
    assert!(!json.contains("translation_m"));
    assert!(json.contains(r#""demonstrated":0"#));
}

#[test]
fn a_released_torque_names_the_member_ends() {
    let mut p = cantilever();
    p.supports = format!("{},{}", support("a", [true; 6]), support("b", [true; 6]));
    p.releases = r#"{"member":"beam","node":"a","released_dofs":[false,false,false,true,false,false]},{"member":"beam","node":"b","released_dofs":[false,false,false,true,false,false]}"#;
    p.actions = vec![
        (
            "torque",
            actions(
                "",
                r#"{"kind":"point","member":"beam","axes":"member","at_m":1,"force_n":[0,0,0],"moment_nm":[25,0,0]}"#,
                "",
            ),
        ),
        (
            "down",
            actions(
                "",
                r#"{"kind":"uniform","member":"beam","axes":"global","from_m":0,"force_n_per_m":[0,0,-900]}"#,
                "",
            ),
        ),
    ];
    p.combinations = "";
    p.analyses = statics(&["torque", "down"]);
    let json = report("torque", &p);
    let torque = at(&json, &["\"id\":\"torque\""]);
    assert!(torque.starts_with(r#","termination":{"class":"mechanism""#));
    assert!(torque.contains(r#"{"member":"beam","end":"i","dof":"rx"}"#));
    let down = at(&json, &["\"id\":\"down\""]);
    assert!(down.starts_with(r#","termination":{"class":"converged"}"#));
    // w L^2 / 12 at a fixed end.
    let force = numbers(down, &["\"reactions\"", "\"force\""]);
    close(force[4].abs(), 900.0 * 16.0 / 12.0, 1e-11);
}

#[test]
fn buckling_reports_the_euler_load_and_its_exclusions() {
    let mut p = cantilever();
    let count = 8;
    p.nodes = (0..=count)
        .map(|i| node(&format!("n{i}"), [0.5 * f64::from(i), 0.0, 0.0]))
        .collect::<Vec<_>>()
        .join(",");
    p.members = (0..count)
        .map(|i| {
            member(
                &format!("m{i}"),
                &format!("n{i}"),
                &format!("n{}", i + 1),
                "euler_bernoulli",
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    p.supports = support("n0", [true; 6]);
    p.actions = vec![("push", nodal("n8", [-1000.0, 0.0, 0.0]))];
    p.combinations = "";
    p.analyses =
        r#"{"id":"b","kind":"buckling","base_case":"push","n":1,"released_ends":"independent"}"#
            .into();
    let json = report("buckling", &p);
    // A cantilever column buckles at pi^2 E I / (2 L)^2 about its weak axis.
    let euler = std::f64::consts::PI.powi(2) * E * IY / 64.0;
    close(
        numbers(&json, &["\"load_factor\""])[0] * 1000.0,
        euler,
        1e-3,
    );
    assert!(json.contains(
        r#""buckling_modes_excluded":["torsional","flexural_torsional","lateral_torsional"]"#
    ));
    assert!(json.contains(r#""spectrum_completeness":"not_certified""#));
    assert!(json.contains(r#""result_kind":"linearized_buckling_mode""#));
}

#[test]
fn what_is_not_shipped_is_listed_and_never_ignored() {
    // An unshipped kind does not stop the others.
    let mut p = cantilever();
    p.analyses = format!(
        r#"{},{{"id":"m","kind":"modal","n_modes":3}}"#,
        statics(&["tip"])
    );
    let json = report("kinds", &p);
    assert!(json.contains(r#""NOT_RUN":[{"analysis":"m","kind":"modal","reason":"not_shipped"}]"#));
    assert!(json.contains(r#""completeness":{"demonstrated":1,"required":2,"#));

    // A model feature without an implementation stops everything.
    let mut p = cantilever();
    p.model_extra = r#","masses":{"b":100},"constraints":[]"#;
    p.analyses = statics(&["tip"]);
    let (output, path) = invoke("features", &request(&p));
    assert_eq!(output.exit_code, exit::UNAVAILABLE);
    let json = std::fs::read_to_string(path).unwrap();
    assert!(json.contains(r#"{"feature":"masses","reason":"not_shipped"}"#));
    assert!(json.contains(r#""reason":"model_feature_not_shipped""#));
    assert!(json.contains(r#""analyses":[]"#) && !json.contains("translation_m"));
}

#[test]
fn bad_requests_are_refused_by_place_and_write_nothing() {
    let good = request(&cantilever());
    for (name, from, to, place) in [
        ("unknown", "\"seed\":7", "\"seed\":7,\"extra\":1", "extra"),
        (
            "missing",
            "\"torsion_m4\":3e-7",
            "\"torsion_m4\":null",
            "records.s.torsion_m4",
        ),
        (
            "nan",
            "\"density_kg_m3\":7850",
            "\"density_kg_m3\":NaN",
            "invalid JSON",
        ),
        (
            "huge",
            "\"density_kg_m3\":7850",
            "\"density_kg_m3\":1e999",
            "not finite",
        ),
        (
            "node",
            "\"nodes\":[\"a\",\"b\"]",
            "\"nodes\":[\"a\",\"c\"]",
            "model.members[0].nodes[1]",
        ),
        ("mirror", "[0,0,-1]", "[0,0,1]", "frame_transform_from_bcc"),
        (
            "kind",
            "\"kind\":\"linear_static\"",
            "\"kind\":\"linear\"",
            "analyses[0].kind",
        ),
        (
            "shear",
            "\"theory\":\"euler_bernoulli\"",
            "\"theory\":\"timoshenko\"",
            "model.members[0].theory",
        ),
        ("schema", "request.v0", "request.v1", "schema"),
    ] {
        assert!(good.contains(from), "{name}");
        let (output, path) = invoke(name, &good.replacen(from, to, 1));
        assert_eq!(output.exit_code, exit::REFUSED, "{name}: {}", output.stdout);
        assert!(output.stderr.contains(place), "{name}: {}", output.stderr);
        assert!(!path.exists(), "{name} wrote a report");
    }
}

#[test]
fn a_report_is_repeatable_and_never_replaced() {
    let text = request(&cantilever());
    let (_, first) = invoke("once", &text);
    let (_, second) = invoke("again", &text);
    let bytes = std::fs::read(&first).unwrap();
    assert_eq!(bytes, std::fs::read(second).unwrap());
    let (output, _) = invoke("once", &text.replace("\"seed\":7", "\"seed\":8"));
    assert_eq!(output.exit_code, exit::INPUT);
    assert!(output.stderr.contains("cli-structure-output-exists"));
    assert_eq!(bytes, std::fs::read(&first).unwrap());
    let left: Vec<_> = std::fs::read_dir(first.parent().unwrap())
        .unwrap()
        .collect();
    assert_eq!(left.len(), 1, "a partial file was left behind");
}

/// A ledger changes nothing in the report. A refused request writes no ledger.
#[test]
fn a_finished_run_is_recorded_in_the_ledger_that_the_caller_names() {
    let run_with_ledger = |name: &str, text: &str| {
        let directory = directory(name);
        let paths = ["request.json", "out", "runs.db"].map(|file| directory.join(file));
        std::fs::write(&paths[0], text).unwrap();
        let output = run([
            "--json".to_owned(),
            "structure-run".to_owned(),
            paths[0].display().to_string(),
            paths[1].display().to_string(),
            "--ledger".to_owned(),
            paths[2].display().to_string(),
        ]);
        (output, paths)
    };
    let text = request(&cantilever());
    let (plain, unledgered) = invoke("without-ledger", &text);
    assert!(!plain.stdout.contains("\"ledger\""));
    let (output, [_, out, ledger]) = run_with_ledger("with-ledger", &text);
    assert_eq!(output.exit_code, exit::SUCCESS, "{}", output.stderr);
    assert_eq!(
        std::fs::read(out.join("report.json")).unwrap(),
        std::fs::read(unledgered).unwrap()
    );
    let id = at(&output.stdout, &["\"ledger\"", "\"run_id\":\""]);
    let id = &id[..id.find('"').unwrap()];
    assert!(id.starts_with("verb-structure-run-"), "{id}");
    let reopened = run([
        "--json".to_owned(),
        "report".to_owned(),
        id.to_owned(),
        ledger.display().to_string(),
    ]);
    assert_eq!(reopened.exit_code, exit::SUCCESS, "{}", reopened.stderr);

    let (refused, [_, _, ledger]) = run_with_ledger("refused-ledger", "{}");
    assert_eq!(refused.exit_code, exit::REFUSED);
    assert!(!ledger.exists());
}
