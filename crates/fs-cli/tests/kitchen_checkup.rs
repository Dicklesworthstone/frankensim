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

use fs_assimilate::nonlinear::iterated::IteratedOutcome;
use fs_cli::kitchen_appliance::{
    BTU_J, EMISSIVITY_ALUMINIUM_BRIGHT, EMISSIVITY_STAINLESS_POLISHED, FRYPOT_SHEET_14GA_M,
    FryerSpec, HobBurner, INCH_M, LB_KG, PanBase, PotSpec, f_to_k, k_to_f,
};
use fs_cli::kitchen_checkup::{
    Appliance, CHECKUP_READINGS_SCHEMA, Conditions, CorrelatedCheckupNoise, KITCHEN_CHECKUP_FILE,
    KITCHEN_CHECKUP_HTML, KITCHEN_CHECKUP_OBSERVATIONS, KITCHEN_CHECKUP_SCHEMA, Noise, Param,
    Params, Reading, Z95, checkup_in, compare_heatup_plans_at_equal_time, fit, fit_correlated,
    parse_checkup, protocol_reading_plan, synthetic_readings,
};
use fs_cli::kitchen_uq::GradeResidual;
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

/// The shipped 17 kW fryer file with the preheat a laboratory measured on such a fryer: the
/// interval the card gives holds the input the laboratory metered, because it counts the model's
/// own miss, and the shortfall is put down first to a supply below the 208 V of the file. The
/// laboratory's was 205 V.
#[test]
fn a_laboratory_preheat_is_inside_the_interval_of_the_card() {
    let r = read_json(
        &root().join("data/kitchens/references/astm-f1361/f1361-electric-fryer-17kw-50lb.json"),
    );
    let (room, last) = (num(&r, "preheat.ambient_f"), num(&r, "preheat.final_f"));
    let minutes = num(&r, "preheat.duration_min");
    let readings = format!(
        "{{\"schema\":\"{CHECKUP_READINGS_SCHEMA}\",\"test\":\"cold-oil-preheat\",\
         \"started_utc\":\"2016-10-01T09:00:00Z\",\"unit\":\"F\",\"room\":{room},\
         \"probe_sigma\":0.5,\"clock_sigma_s\":1,\"readings\":[{{\"min\":0,\"temp\":{room}}},\
         {{\"min\":{minutes},\"temp\":{last}}}]}}"
    );
    let spec = fs::read_to_string(fixtures().join("fryer-208v.spec.json")).expect("spec");
    let (report, html, _) = checkup_in(&spec, &readings, &fixtures()).expect("a checkup");
    let measured =
        num(&r, "preheat.energy_kwh") * 60.0 / minutes / num(&r, "appliance.rated_input_kw");
    let interval = "fit.delivered_fraction_with_model_error";
    let (lo, hi) = (
        num(&report, &format!("{interval}.lo95")),
        num(&report, &format!("{interval}.hi95")),
    );
    let cause = text(&arr(&report, "causes")[0], "cause");
    eprintln!("case=checkup-laboratory measured={measured:.4} lo95={lo:.4} hi95={hi:.4} {cause}");
    assert!(
        (lo..=hi).contains(&measured),
        "{measured:.4} is outside {lo:.4}-{hi:.4}"
    );
    assert!(cause.contains("a supply below 208 V"), "{cause}");
    assert!(html.contains("own miss on a published test"), "{html}");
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

/// A misspelt optional name used to leave its line out of the answer without a word.
#[test]
fn a_name_that_nobody_reads_is_refused_with_its_place() {
    let read = |name: &str| fs::read_to_string(fixtures().join(name)).expect("fixture");
    let spec = read("fryer-240v-elements.spec.json");
    let readings = read("fryer-240v-elements.readings.json");
    let refused = |spec: &str, readings: &str| match parse_checkup(spec, readings, &fixtures()) {
        Ok(_) => String::new(),
        Err(e) => e,
    };
    assert_eq!(refused(&spec, &readings), "");
    for (name, wrong, place) in [
        ("elements", "element_count", "spec"),
        ("operation", "operations", "spec"),
        ("preheats_per_year", "preheats", "spec.operation"),
    ] {
        let changed = spec.replacen(&format!("\"{name}\""), &format!("\"{wrong}\""), 1);
        assert_ne!(changed, spec, "{name} is in the fixture");
        let said = refused(&changed, &readings);
        let want = format!("{place} has a field \"{wrong}\"");
        assert!(said.contains(&want), "{name}: {said}");
    }
    let changed = readings.replacen("\"unit\"", "\"switched_off\": 5, \"unit\"", 1);
    let said = refused(&spec, &changed);
    assert!(
        said.contains("readings has a field \"switched_off\""),
        "{said}"
    );
}

// ---------------------------------------------------------------------------------------------
// Correlated assimilation, AF-713 gates, OED protocol groups, and GradeResidual isolation
// (frankensim-jm0o9.3.4)
// ---------------------------------------------------------------------------------------------

fn benchmark_fryer(elements: Option<usize>) -> Appliance {
    Appliance::Fryer {
        spec: FryerSpec {
            rated_w: 17_000.0,
            element_rated_v: 208.0,
            supply_v: 208.0,
            active_oil_kg: 17.9,
            coldzone_oil_kg: 4.78,
            vat_width_m: 14.0 * INCH_M,
            vat_depth_m: 18.0 * INCH_M,
            vat_height_m: 7.5 * INCH_M,
            setpoint_k: f_to_k(350.0),
            frypot_sheet_m: FRYPOT_SHEET_14GA_M,
            thermostat_differential_k: 4.0 / 1.8,
            sensor_tau_s: 20.0,
            oil: OilCardV1::canola_refined(),
        },
        elements,
    }
}

fn benchmark_room() -> Conditions {
    Conditions {
        room_k: f_to_k(72.0),
        p_pa: 101_325.0,
        off_s: None,
    }
}

fn winkler_interval_score(lo: f64, hi: f64, truth: f64, alpha: f64) -> f64 {
    let width = hi - lo;
    let penalty = if truth < lo {
        (2.0 / alpha) * (lo - truth)
    } else if truth > hi {
        (2.0 / alpha) * (truth - hi)
    } else {
        0.0
    };
    width + penalty
}

#[test]
fn correlated_checkup_200_seeds_meets_af713_gates_and_logs_covariance() {
    // Pre-declared AF-713 gates (recorded on frankensim-jm0o9.3.4 before execution).
    const MIN_COVERAGE_FRAC: f64 = 0.90;
    const MAX_MEAN_ABS_ERROR: f64 = 0.015;
    const MAX_MEAN_WIDTH95: f64 = 0.060;
    const MAX_MEAN_INTERVAL_SCORE: f64 = 0.085;
    const TIMES: [f64; 4] = [0.0, 90.0, 180.0, 270.0];

    let app = benchmark_fryer(None);
    let cond = benchmark_room();
    let (probe_k, clock_s) = (1.0 / 1.8, 3.0);
    let corr_noise =
        CorrelatedCheckupNoise::from_probe_tolerance(probe_k, clock_s, 0.25 / 1.8).expect("noise");

    let (mut covered, mut stationary, mut total) = (0usize, 0usize, 0usize);
    let (mut sum_abs_err, mut sum_width, mut sum_score) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut dummy_abs_err, mut dummy_width, mut dummy_score) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut logged_once = false;

    for (derate, seeds) in [(1.0, 67u64), (0.75, 67), (0.67, 66)] {
        let truth = Params {
            fraction: derate,
            ..Params::nominal(cond.room_k)
        };
        for seed in 0..seeds {
            let readings =
                synthetic_readings(&app, &cond, &truth, &TIMES, probe_k, clock_s, 19_000 + seed)
                    .expect("synthetic readings");
            let cf = fit_correlated(&app, &cond, &readings, &corr_noise).expect("correlated fit");
            assert!(
                matches!(
                    cf.outcome,
                    IteratedOutcome::Stationary
                        | IteratedOutcome::LineSearchStalled
                        | IteratedOutcome::StepStalled
                ),
                "unexpected outcome {:?}",
                cf.outcome
            );
            if cf.outcome == IteratedOutcome::Stationary {
                stationary += 1;
            }
            assert_eq!(cf.fit.model_k, 0.0);
            assert!(
                cf.covariance_log
                    .starts_with("cov_source=probe tolerance rho="),
                "{}",
                cf.covariance_log
            );
            assert!(cf.covariance_rho > 0.0 && cf.covariance_rho < 1.0);
            if !logged_once {
                eprintln!("case=checkup-e2e-correlated-200 {}", cf.covariance_log);
                logged_once = true;
            }
            let f = cf.fit.fraction();
            let (lo, hi) = (f.lo95(), f.hi95());
            if (lo..=hi).contains(&derate) {
                covered += 1;
            }
            sum_abs_err += (f.value - derate).abs();
            sum_width += hi - lo;
            sum_score += winkler_interval_score(lo, hi, derate, 0.05);

            dummy_abs_err += (1.0 - derate).abs();
            dummy_width += 2.0 * Z95 * 0.5;
            dummy_score += winkler_interval_score(1.0 - Z95 * 0.5, 1.0 + Z95 * 0.5, derate, 0.05);
            total += 1;
        }
    }
    assert_eq!(total, 200);
    let cov_frac = covered as f64 / total as f64;
    let mae = sum_abs_err / total as f64;
    let mean_w = sum_width / total as f64;
    let mean_is = sum_score / total as f64;
    eprintln!(
        "case=checkup-e2e-af713 seeds={total} stationary={stationary} covered={covered} \
         cov={cov_frac:.3} mae={mae:.5} mean_width95={mean_w:.5} \
         mean_interval_score={mean_is:.5}"
    );
    assert!(
        stationary * 2 >= total,
        "at least 50% of seeds must reach Stationary directly (got {stationary}/{total})"
    );
    assert!(cov_frac >= MIN_COVERAGE_FRAC);
    assert!(mae <= MAX_MEAN_ABS_ERROR);
    assert!(mean_w <= MAX_MEAN_WIDTH95);
    assert!(mean_is <= MAX_MEAN_INTERVAL_SCORE);
    // Wide prior-mean-only estimator must fail the AF-713 gates.
    assert!(dummy_abs_err / total as f64 > MAX_MEAN_ABS_ERROR);
    assert!(dummy_width / total as f64 > MAX_MEAN_WIDTH95);
    assert!(dummy_score / total as f64 > MAX_MEAN_INTERVAL_SCORE);
}

#[test]
fn oed_protocol_groups_equal_time_and_grade_residual_isolation_hold_at_crate_boundary() {
    let app = benchmark_fryer(Some(3));
    let cond = benchmark_room();
    let truth = Params {
        fraction: 0.85,
        ..Params::nominal(cond.room_k)
    };
    let times = [0.0, 90.0, 180.0, 270.0];
    let readings =
        synthetic_readings(&app, &cond, &truth, &times, 0.5, 2.0, 401).expect("readings");
    let noise = Noise {
        probe_k: 0.5,
        clock_s: 2.0,
        model_k: 0.0,
    };
    let base_fit = fit(&app, &cond, &readings, &noise).expect("base fit");

    let cmp = compare_heatup_plans_at_equal_time(&app, &cond, &noise, &base_fit, 4, 360.0)
        .expect("equal-time OED comparison");
    assert_eq!(cmp.oed_plan.total_time_s, cmp.uniform_plan.total_time_s);
    assert!(cmp.oed_plan.sd_fraction <= cmp.uniform_plan.sd_fraction + 1.0e-12);
    assert!(cmp.oed_plan.sd_fraction <= cmp.legacy_greedy_plan.sd_fraction + 1.0e-12);

    let mut cond_proto = benchmark_room();
    cond_proto.off_s = Some(16.0 * 60.0);
    let corr_noise = CorrelatedCheckupNoise::from_probe_tolerance(0.3, 1.0, 0.1).expect("noise");
    let plan_1 =
        protocol_reading_plan(&app, &cond_proto, &corr_noise, truth, 25.0 * 60.0, 1).expect("1g");
    let plan_3 =
        protocol_reading_plan(&app, &cond_proto, &corr_noise, truth, 25.0 * 60.0, 3).expect("3g");
    assert_eq!(plan_3.selected_groups.len(), 3);
    assert!(plan_3.log_determinant_gain > plan_1.log_determinant_gain);
    for prm in [
        Param::Fraction,
        Param::StartK,
        Param::LossScale,
        Param::OffsetK,
    ] {
        assert!(plan_3.freed_params.contains(&prm), "missing {prm:?}");
    }

    // Crate-boundary GradeResidual isolation: perturbing report-only GradeResidual leaves
    // operational bytes, covariance, estimates, and log line bit-identical.
    let mut cf_a = fit_correlated(&app, &cond, &readings, &corr_noise).expect("fit a");
    let mut cf_b = cf_a.clone();
    cf_a.attach_report_only_grade_residuals(vec![
        GradeResidual::from_graded_row(
            "f1361-electric-fryer-17kw-50lb",
            "commercial-deep-fryers",
            "astm-f1361-preheat",
            "verified-inside",
            0.1,
            "K",
        )
        .expect("r1"),
    ]);
    cf_b.attach_report_only_grade_residuals(vec![
        GradeResidual::from_graded_row(
            "f1361-electric-fryer-17kw-50lb",
            "commercial-deep-fryers",
            "astm-f1361-preheat",
            "outside",
            999.0,
            "K",
        )
        .expect("r2"),
    ]);
    assert_eq!(cf_a.operational_bytes(), cf_b.operational_bytes());
    assert_eq!(cf_a.fit.covariance, cf_b.fit.covariance);
    assert_eq!(cf_a.fit.estimates, cf_b.fit.estimates);
    // Refuses holdout/graded covariance source names.
    assert!(
        corr_noise
            .with_calibration_source("GRADED.error holdout residual", 1.6)
            .is_err()
    );
}
