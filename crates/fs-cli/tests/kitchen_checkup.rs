//! The stopwatch checkup (`frankensim-hzfis.6`) against measured references, and through the
//! command.
//!
//! Reference acceptance: the two readings a lab heat-up gives (the start, and the end at its
//! measured time), run through the checkup, must give back the input the lab measured inside the
//! checkup's 95 % interval: the ASTM F1361 fryer's mean preheat input, and the ASTM F1521 gas
//! burner's and induction hob's measured inputs, run by run. The interval carries the committed
//! grade's model error, so the gas burner's (graded "outside", 6.1 K) is wide; the +/-10 % width
//! F1521 allows a reported result is asserted for the fryer and the induction hob.
//!
//! End to end: `frankensim kitchen-checkup` on planted faults, with readings drawn from the model
//! at the planted truth by a probe good to 1 F and a phone clock good to 3 s (seeded): a healthy
//! fryer, 240 V elements on a 208 V supply, one of three elements open, and a gas burner firing at
//! 60 % of its rating; then two refusals. Each case logs the fitted fraction, its interval, the top
//! cause and the wall time (`cargo test -p fs-cli --test kitchen_checkup -- --nocapture`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use fs_cli::kitchen_appliance::{
    BTU_J, EMISSIVITY_ALUMINIUM_BRIGHT, EMISSIVITY_STAINLESS_POLISHED, FRYPOT_SHEET_14GA_M,
    FryerSpec, HobBurner, INCH_M, LB_KG, PanBase, PotSpec, f_to_k, k_to_f,
};
use fs_cli::kitchen_checkup::{
    Appliance, CHECKUP_READINGS_SCHEMA, Conditions, KITCHEN_CHECKUP_FILE, KITCHEN_CHECKUP_HTML,
    KITCHEN_CHECKUP_OBSERVATIONS, KITCHEN_CHECKUP_SCHEMA, Noise, Params, Reading, fit,
    parse_checkup, synthetic_readings,
};
use fs_multiphase::OilCardV1;
use fs_scenario::kitchen::{JsonValue, barometric_pressure_pa, parse_canonical_json};

/// Btu/(lb F) in J/(kg K).
const BTU_PER_LB_F_J_PER_KG_K: f64 = 4_186.8;
/// The scenario fryer preset the F1361 grade takes the oil split and set point from.
const PRESET_ARCHETYPE: &str = "ARCH-FRYER-ELEC-50LB";
const PRESET_SCENARIO: &str =
    "data/kitchens/appliances/wave2a/kx_fryer_01_commercial_fryers.fsim.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/kitchen_checkup")
}

fn read_json(path: &Path) -> JsonValue {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    parse_canonical_json(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

fn at<'a>(v: &'a JsonValue, path: &str) -> &'a JsonValue {
    let mut cur = v;
    for key in path.split('.') {
        cur = match cur {
            JsonValue::Object(m) => m.get(key).unwrap_or_else(|| panic!("no {path}")),
            _ => panic!("{path}: {key} is not inside an object"),
        };
    }
    cur
}

fn num(v: &JsonValue, path: &str) -> f64 {
    match at(v, path) {
        JsonValue::Number(x) => *x,
        other => panic!("{path} is not a number: {other:?}"),
    }
}

fn text<'a>(v: &'a JsonValue, path: &str) -> &'a str {
    match at(v, path) {
        JsonValue::String(s) => s,
        other => panic!("{path} is not a string: {other:?}"),
    }
}

fn arr<'a>(v: &'a JsonValue, path: &str) -> &'a [JsonValue] {
    match at(v, path) {
        JsonValue::Array(a) => a,
        other => panic!("{path} is not an array: {other:?}"),
    }
}

// ---------------------------------------------------------------------------------------------
// Reference acceptance
// ---------------------------------------------------------------------------------------------

#[test]
fn f1361_preheat_readings_give_back_the_measured_input() {
    let r = read_json(
        &root().join("data/kitchens/references/astm-f1361/f1361-electric-fryer-17kw-50lb.json"),
    );
    let scenario = read_json(&root().join(PRESET_SCENARIO));
    let fixture = arr(&scenario, "fixtures")
        .iter()
        .find(|f| text(f, "archetype_id") == PRESET_ARCHETYPE)
        .expect("the fryer preset");
    let rated_w = num(&r, "appliance.rated_input_kw") * 1_000.0;
    // As the F1361 grade: the oil split and set point from the scenario preset, the vat from the
    // report, the canola card (the report does not name the frying medium). The elements run at
    // their rating voltage, so the fitted fraction of nameplate is the delivered input's.
    let app = Appliance::Fryer {
        spec: FryerSpec {
            rated_w,
            element_rated_v: 208.0,
            supply_v: 208.0,
            active_oil_kg: num(fixture, "si_parameters.active_oil_kg"),
            coldzone_oil_kg: num(fixture, "si_parameters.coldzone_oil_kg"),
            vat_width_m: num(&r, "appliance.vat_width_in") * INCH_M,
            vat_depth_m: num(&r, "appliance.vat_depth_in") * INCH_M,
            vat_height_m: num(&r, "appliance.vat_height_in") * INCH_M,
            setpoint_k: num(fixture, "si_parameters.setpoint_k"),
            frypot_sheet_m: FRYPOT_SHEET_14GA_M,
            thermostat_differential_k: 4.0 / 1.8,
            sensor_tau_s: 20.0,
            oil: OilCardV1::canola_refined(),
        },
        elements: None,
    };
    let room_k = f_to_k(num(&r, "preheat.ambient_f"));
    let duration_s = num(&r, "preheat.duration_min") * 60.0;
    let measured_w = num(&r, "preheat.energy_kwh") * 3.6e6 / duration_s;
    let cond = Conditions {
        room_k,
        p_pa: barometric_pressure_pa(num(&r, "site.elevation_m")).expect("ISA pressure"),
        off_s: None,
    };
    let readings = [
        Reading {
            t_s: 0.0,
            temp_k: room_k,
        },
        Reading {
            t_s: duration_s,
            temp_k: f_to_k(num(&r, "preheat.final_f")),
        },
    ];
    let noise = Noise {
        probe_k: 0.5 / 1.8,
        clock_s: 1.0,
        model_k: app.model_error_k().expect("the fryer preheat is graded"),
    };
    let started = Instant::now();
    let fit = fit(&app, &cond, &readings, &noise).expect("the F1361 preheat fits");
    let f = fit.fraction();
    let (lo, hi) = (f.lo95() * rated_w, f.hi95() * rated_w);
    eprintln!(
        "case=checkup-reference-f1361 measured_w={measured_w:.0} fitted_w={:.0} lo95_w={lo:.0} \
         hi95_w={hi:.0} sd_readings={:.4} sd={:.4} model_k={:.3} runs={} wall_ms={}",
        f.value * rated_w,
        f.sd_readings,
        f.sd,
        noise.model_k,
        fit.forward_runs,
        started.elapsed().as_millis()
    );
    assert!(
        (lo..=hi).contains(&measured_w),
        "the 95 % interval {lo:.0}-{hi:.0} W must hold the measured {measured_w:.0} W"
    );
    assert!(
        hi - lo < 0.2 * measured_w,
        "the interval {lo:.0}-{hi:.0} W must be narrower than +/-10 % of {measured_w:.0} W"
    );
}

fn f1521_runs(id: &str, assert_width: bool) {
    let r = read_json(&root().join(format!("data/kitchens/references/astm-f1521/{id}.json")));
    let gas = text(&r, "family") == "gas-ranges-and-woks";
    let (nameplate_w, measured_w) = if gas {
        (
            num(&r, "appliance.rated_input_btu_h") * BTU_J / 3_600.0,
            num(&r, "appliance.measured_input_btu_h") * BTU_J / 3_600.0,
        )
    } else {
        (
            num(&r, "appliance.rated_input_kw") * 1_000.0,
            num(&r, "appliance.measured_input_kw") * 1_000.0,
        )
    };
    let p_pa = barometric_pressure_pa(num(&r, "site.elevation_m")).expect("ISA pressure");
    for (i, run) in arr(&r, "runs").iter().enumerate() {
        // As the F1521 grade: the lidded pot of water, bright aluminium (gas) or polished
        // stainless (induction); the burner's exhaust passes the gas pot's side wall.
        let pot = PotSpec {
            water_kg: num(&r, "load.water_lb") * LB_KG,
            vessel_kg: num(run, "vessel_lb") * LB_KG,
            vessel_cp: num(&r, "vessel.cp_btu_lb_f") * BTU_PER_LB_F_J_PER_KG_K,
            diameter_m: num(&r, "vessel.diameter_in") * INCH_M,
            height_m: num(&r, "vessel.height_in") * INCH_M,
            emissivity: if gas {
                EMISSIVITY_ALUMINIUM_BRIGHT
            } else {
                EMISSIVITY_STAINLESS_POLISHED
            },
        };
        let app = if gas {
            Appliance::GasHob {
                input_hhv_w: nameplate_w,
                pot,
                burner: HobBurner::default(),
            }
        } else {
            Appliance::InductionHob {
                input_w: nameplate_w,
                supply_v: num(&r, "appliance.supply_v"),
                pot,
                pan: PanBase::default(),
            }
        };
        let cond = Conditions {
            room_k: f_to_k(num(run, "ambient_f")),
            p_pa,
            off_s: None,
        };
        let readings = [
            Reading {
                t_s: 0.0,
                temp_k: f_to_k(num(run, "t_initial_f")),
            },
            Reading {
                t_s: num(run, "time_min") * 60.0,
                temp_k: f_to_k(num(run, "t_final_f")),
            },
        ];
        let noise = Noise {
            probe_k: 0.5 / 1.8,
            clock_s: 1.0,
            model_k: app.model_error_k().expect("the F1521 heat-up is graded"),
        };
        let started = Instant::now();
        let fit = fit(&app, &cond, &readings, &noise)
            .unwrap_or_else(|e| panic!("{id} run {}: {e}", i + 1));
        let f = fit.fraction();
        let (lo, hi) = (f.lo95() * nameplate_w, f.hi95() * nameplate_w);
        eprintln!(
            "case=checkup-reference-{id} run={} measured_w={measured_w:.0} fitted_w={:.0} \
             lo95_w={lo:.0} hi95_w={hi:.0} sd_readings={:.4} sd={:.4} model_k={:.3} runs={} \
             wall_ms={}",
            i + 1,
            f.value * nameplate_w,
            f.sd_readings,
            f.sd,
            noise.model_k,
            fit.forward_runs,
            started.elapsed().as_millis()
        );
        assert!(
            (lo..=hi).contains(&measured_w),
            "{id} run {}: the 95 % interval {lo:.0}-{hi:.0} W must hold the measured \
             {measured_w:.0} W",
            i + 1
        );
        if assert_width {
            assert!(
                hi - lo < 0.2 * measured_w,
                "{id} run {}: the interval {lo:.0}-{hi:.0} W must be narrower than +/-10 % of \
                 {measured_w:.0} W",
                i + 1
            );
        }
    }
}

#[test]
fn f1521_gas_heat_ups_give_back_the_measured_input() {
    f1521_runs("f1521-gas-open-top-28k", false);
}

#[test]
fn f1521_induction_heat_ups_give_back_the_measured_input() {
    f1521_runs("f1521-induction-hob-2p6kw", true);
}

// ---------------------------------------------------------------------------------------------
// End to end
// ---------------------------------------------------------------------------------------------

/// Readings JSON of `readings` (Fahrenheit, whole-minute times).
fn readings_json(test: &str, room_k: f64, readings: &[Reading]) -> String {
    let mut s = format!(
        "{{\"schema\":\"{CHECKUP_READINGS_SCHEMA}\",\"test\":\"{test}\",\
         \"started_utc\":\"2026-11-30T06:00:00Z\",\"unit\":\"F\",\"room\":{:.1},\
         \"probe_sigma\":1.0,\"clock_sigma_s\":3.0,\"readings\":[",
        k_to_f(room_k)
    );
    for (i, r) in readings.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(
            s,
            "{{\"min\":{:.2},\"temp\":{:.1}}}",
            r.t_s / 60.0,
            k_to_f(r.temp_k)
        );
    }
    s.push_str("]}\n");
    s
}

fn frankensim(spec: &Path, readings: &Path, out: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .arg("--json")
        .arg("kitchen-checkup")
        .args([spec, readings, out])
        .output()
        .expect("run frankensim")
}

struct Case {
    name: &'static str,
    spec: &'static str,
    truth: f64,
    start_f: f64,
    minutes: &'static [f64],
    top_cause: &'static str,
}

#[allow(clippy::too_many_lines)]
fn run_case(case: &Case) {
    let started = Instant::now();
    let spec_path = fixtures().join(case.spec);
    let spec_text = fs::read_to_string(&spec_path).expect("spec");
    let room_k = f_to_k(72.0);
    // The spec as the command reads it, through a placeholder pair of readings; the planted truth's
    // readings are then drawn from the same model.
    let placeholder = readings_json(
        if case.spec.starts_with("fryer") {
            "cold-oil-preheat"
        } else {
            "water-heat-up"
        },
        room_k,
        &[
            Reading {
                t_s: 0.0,
                temp_k: room_k,
            },
            Reading {
                t_s: 120.0,
                temp_k: room_k + 10.0,
            },
        ],
    );
    let parsed = parse_checkup(&spec_text, &placeholder, &fixtures()).expect("spec parses");
    let truth = Params {
        fraction: case.truth,
        ..Params::nominal(f_to_k(case.start_f))
    };
    let times: Vec<f64> = case.minutes.iter().map(|m| m * 60.0).collect();
    let readings = synthetic_readings(
        &parsed.appliance,
        &parsed.conditions,
        &truth,
        &times,
        1.0 / 1.8,
        3.0,
        2_026,
    )
    .expect("planted readings");
    let dir =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("kitchen_checkup_{}", case.name));
    fs::create_dir_all(&dir).expect("case dir");
    let readings_path = dir.join("readings.json");
    fs::write(
        &readings_path,
        readings_json(parsed.appliance.test(), room_k, &readings),
    )
    .expect("write readings");
    let out = dir.join("out");
    let o = frankensim(&spec_path, &readings_path, &out);
    let stdout = String::from_utf8_lossy(&o.stdout);
    let stderr = String::from_utf8_lossy(&o.stderr);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}: stdout {stdout}\nstderr {stderr}",
        case.name
    );
    let report = read_json(&out.join(KITCHEN_CHECKUP_FILE));
    assert_eq!(text(&report, "schema"), KITCHEN_CHECKUP_SCHEMA);
    let (value, lo, hi) = (
        num(&report, "fit.delivered_fraction.value"),
        num(&report, "fit.delivered_fraction.lo95"),
        num(&report, "fit.delivered_fraction.hi95"),
    );
    let causes = arr(&report, "causes");
    let top = text(&causes[0], "cause");
    let observations = read_json(&out.join(KITCHEN_CHECKUP_OBSERVATIONS));
    let n_obs = arr(&observations, "observations").len();
    let html = fs::read_to_string(out.join(KITCHEN_CHECKUP_HTML)).expect("report.html");
    let consequences = match at(&report, "consequences") {
        JsonValue::Object(m) => m.clone(),
        other => panic!("consequences: {other:?}"),
    };
    let not_computed = match &report {
        JsonValue::Object(m) => m.get("not_computed").cloned(),
        _ => None,
    };
    eprintln!(
        "case=checkup-e2e-{} truth={:.4} fraction={value:.4} lo95={lo:.4} hi95={hi:.4} \
         top_cause={top:?} observations={n_obs} consequences={:?} not_computed={not_computed:?} \
         wall_ms={}",
        case.name,
        case.truth,
        consequences.keys().collect::<Vec<_>>(),
        started.elapsed().as_millis()
    );
    assert!(
        (lo..=hi).contains(&case.truth),
        "{}: the 95 % interval {lo:.4}-{hi:.4} must hold the planted {:.4}",
        case.name,
        case.truth
    );
    assert!(
        top.starts_with(case.top_cause),
        "{}: top cause {top:?}, expected {:?}",
        case.name,
        case.top_cause
    );
    assert!(
        n_obs > 0,
        "{}: the readings reach the nightly filter",
        case.name
    );
    assert!(
        html.contains("<h1>Checkup: ") && html.contains("% of its nameplate"),
        "{}: the card names the appliance and the delivered input",
        case.name
    );
    let preheat = consequences.get("preheat").expect("preheat minutes");
    let extra = num(preheat, "extra_min");
    assert!(extra.is_finite(), "{}: extra preheat minutes", case.name);
    if case.truth < 0.9 {
        assert!(
            extra > 0.0,
            "{}: a derated appliance preheats longer, got {extra:.2} min",
            case.name
        );
    }
    assert!(
        consequences.contains_key("per_year"),
        "{}: the spec's tariff and preheat count give a cost a year",
        case.name
    );
    if case.spec.starts_with("fryer") {
        let recovery = consequences.get("recovery").expect("recovery seconds");
        let extra_s = num(recovery, "extra_s");
        if case.truth < 0.9 {
            assert!(
                extra_s > 0.0,
                "{}: a derated fryer recovers more slowly, got {extra_s:.1} s",
                case.name
            );
        }
    }
    let plan: Vec<f64> = arr(&report, "reading_plan.minutes")
        .iter()
        .map(|m| match m {
            JsonValue::Number(x) => *x,
            other => panic!("plan minute {other:?}"),
        })
        .collect();
    assert!(
        plan.len() >= 2 && plan.iter().all(|m| m.fract() == 0.0),
        "{}: the reading plan is whole minutes: {plan:?}",
        case.name
    );
    // Same inputs, same bytes.
    let again = dir.join("again");
    let o2 = frankensim(&spec_path, &readings_path, &again);
    assert_eq!(o2.status.code(), Some(0));
    assert_eq!(
        fs::read(out.join(KITCHEN_CHECKUP_FILE)).expect("report"),
        fs::read(again.join(KITCHEN_CHECKUP_FILE)).expect("report again"),
        "{}: the report is deterministic",
        case.name
    );
}

#[test]
fn checkup_e2e_healthy_fryer() {
    run_case(&Case {
        name: "healthy-fryer",
        spec: "fryer-208v.spec.json",
        truth: 1.0,
        start_f: 72.0,
        minutes: &[0.0, 2.0, 4.0, 6.0],
        top_cause: "Delivering its nameplate input",
    });
}

#[test]
fn checkup_e2e_240v_elements_on_208v() {
    run_case(&Case {
        name: "240v-elements",
        spec: "fryer-240v-elements.spec.json",
        truth: (208.0_f64 / 240.0).powi(2),
        start_f: 72.0,
        minutes: &[0.0, 2.0, 4.0, 6.0],
        top_cause: "Elements rated 240 V on a 208 V supply",
    });
}

#[test]
fn checkup_e2e_one_element_open() {
    run_case(&Case {
        name: "one-element-open",
        spec: "fryer-208v.spec.json",
        truth: 2.0 / 3.0,
        start_f: 72.0,
        minutes: &[0.0, 2.0, 4.0, 6.0, 8.0],
        top_cause: "1 of 3 elements open",
    });
}

#[test]
fn checkup_e2e_gas_burner_under_firing() {
    run_case(&Case {
        name: "gas-under-firing",
        spec: "gas-burner.spec.json",
        truth: 0.6,
        start_f: 68.0,
        minutes: &[0.0, 5.0, 10.0, 15.0],
        top_cause: "Under-firing",
    });
}

#[test]
fn checkup_e2e_refusals_name_their_reason() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_checkup_refusals");
    fs::create_dir_all(&dir).expect("dir");
    let spec_path = fixtures().join("fryer-208v.spec.json");
    let room_k = f_to_k(72.0);
    let mut cases: BTreeMap<&str, (Vec<Reading>, &str)> = BTreeMap::new();
    cases.insert(
        "first-minute",
        (
            vec![
                Reading {
                    t_s: 0.0,
                    temp_k: room_k,
                },
                Reading {
                    t_s: 30.0,
                    temp_k: room_k + 4.0,
                },
                Reading {
                    t_s: 60.0,
                    temp_k: room_k + 12.0,
                },
            ],
            "first minute",
        ),
    );
    cases.insert(
        "falling",
        (
            vec![
                Reading {
                    t_s: 0.0,
                    temp_k: room_k,
                },
                Reading {
                    t_s: 120.0,
                    temp_k: room_k + 50.0,
                },
                Reading {
                    t_s: 240.0,
                    temp_k: room_k + 40.0,
                },
            ],
            "fall while the appliance heats",
        ),
    );
    for (name, (readings, want)) in &cases {
        let readings_path = dir.join(format!("{name}.readings.json"));
        fs::write(
            &readings_path,
            readings_json("cold-oil-preheat", room_k, readings),
        )
        .expect("write readings");
        let o = frankensim(&spec_path, &readings_path, &dir.join(format!("{name}-out")));
        let stderr = String::from_utf8_lossy(&o.stderr);
        eprintln!(
            "case=checkup-e2e-refusal-{name} exit={:?} stderr={}",
            o.status.code(),
            stderr.trim()
        );
        assert_eq!(o.status.code(), Some(4), "{name}: refused");
        assert!(stderr.contains(want), "{name}: {stderr}");
    }
    let o = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(["kitchen-checkup", "only-one-argument"])
        .output()
        .expect("run frankensim");
    assert_eq!(
        o.status.code(),
        Some(2),
        "a wrong argument count is a usage error"
    );
}
