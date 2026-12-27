//! ASTM F1361 fryer preheat grade, computed from the kitchen oil-vat component.
//!
//! The Food Service Technology Center runs an open fryer's preheat once: the fryer heats its
//! frying medium at full input from room temperature until the oil at the cook-zone thermocouple
//! reaches the calibrated thermostat set point, and the report gives the duration, the end
//! temperature and the energy. The brand-free references under
//! `data/kitchens/references/astm-f1361/` carry those numbers. For each one, this test runs the
//! `fs-multiphase` deep-fryer vat (an active fry zone over a stably stratified cold zone) through
//! the same preheat, with the oil charge split as the scenario's fryer preset splits it, and
//! builds the `kitchengrade` grade request: the measured and predicted oil temperature at the
//! measured preheat time (the one graded observable), the null-baseline inputs, the rulers, the
//! vat's energy and mass audit, and the measured and predicted time, energy and idle loss for the
//! record.
//!
//! The same report's idle test gives a second request per reference (`<id>-idle`): the fryer
//! holding the test's average oil temperature in the test's room air, its idle energy rate graded
//! as energy over `kitchengrade`'s 600 s grid. The candidate is the `kitchen_appliance` operating
//! day (the same vat under an on/off thermostat), its mean electric power over the whole
//! thermostat cycles that start between one and three hours after switch-on.
//!
//! The heavy-load test gives a third (`<id>-heavy-load`): production capacity and cooking-energy
//! efficiency over five counted loads of frozen fries, graded against the means of the report's
//! replicates. The candidate is a `kitchen_appliance::FryerRun` driven the way the standard runs
//! the test: each basket of fries is a porous food body in the fry-zone oil, lifted when it has lost
//! its target weight, and the next load goes in once the oil has recovered.
//!
//! As in `kitchen_f1521_grade.rs`, a reference with a committed request
//! (`requests/<id>.request.json`) must match what the model computes now, number for number
//! (relative 1e-9), and the committed receipts in `data/kitchens/grades/<family>/receipt.jsonl` are
//! `kitchengrade grade` runs over those request files. For every reference whose request is
//! missing or stale the test prints the request it would write, between `--- BEGIN` and `--- END`
//! lines, and a stale one fails the test once every reference has been rendered
//! (`cargo test -p fs-cli --test kitchen_f1361_grade -- --nocapture`).

mod kitchen_grade_pin;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_cli::kitchen_appliance::{
    DayAppliance, EMISSIVITY_STAINLESS_POLISHED, EMISSIVITY_WATER, FRYPOT_SHEET_14GA_M, FoodLoad,
    FryerRun, FryerSpec, FryerVat, INCH_M, LB_KG, Lifted, LoadEnd, OperatingDay, VatFoodStreams,
    run_day,
};
use fs_cli::kitchen_food::{
    Boundary, ClosureFamily, FoodBody, FoodCard, FoodGeometry, FoodSpec, Surface, find_food_card,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_multiphase::{MOLAR_MASS_H2O_KG_MOL, OilCardV1};
use fs_ports::component::Component;
use fs_scenario::kitchen::{
    JsonValue, assert_wire_oem_clean, barometric_pressure_pa, parse_canonical_json,
};
use fs_thermochem::UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K;

/// KQ0 conservation ceiling used by every kitchen grade.
const KQ0_LIMIT: f64 = 1.0e-9;
/// Vat step [s]; the component may ask for a shorter one.
const STEP_S: f64 = 1.0;
/// Loose ruler: the 10% ceiling ASTM F1521 puts on a reported result's uncertainty, the ruler the
/// range-top grades use. The F1361 text was not at hand to check its own clause.
const LOOSE_FRACTION: f64 = 0.10;
/// The scenario fryer whose preset this grade uses, and the scenario file that holds it.
const PRESET_ARCHETYPE: &str = "ARCH-FRYER-ELEC-50LB";
const PRESET_SCENARIO: &str =
    "data/kitchens/appliances/wave2a/kx_fryer_01_commercial_fryers.fsim.json";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn f_to_k(f: f64) -> f64 {
    (f - 32.0) / 1.8 + 273.15
}

// ---------------------------------------------------------------------------------------------
// Reading the brand-free reference and the scenario preset
// ---------------------------------------------------------------------------------------------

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

/// One F1361 fryer report, in SI.
struct Reference {
    id: String,
    family: String,
    file: String,
    raw: JsonValue,
    oil_kg: f64,
    rated_w: f64,
    vat_w_m: f64,
    vat_d_m: f64,
    vat_h_m: f64,
    elevation_m: f64,
    /// Preheat: room temperature, which is also the oil's start temperature [K].
    room_k: f64,
    /// Preheat: oil temperature at the end of the preheat [K].
    final_k: f64,
    duration_s: f64,
    energy_j: f64,
    idle_room_k: f64,
    idle_oil_k: f64,
    idle_w: f64,
    first_date: String,
}

fn load_reference(path: &Path) -> Reference {
    let text_raw =
        fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_wire_oem_clean(&text_raw)
        .unwrap_or_else(|e| panic!("{} must stay brand-free: {e}", path.display()));
    let raw = parse_canonical_json(&text_raw).expect("reference is valid JSON");
    assert_eq!(text(&raw, "schema"), "frankensim-kitchen-reference-v1");
    assert_eq!(
        text(&raw, "family"),
        "commercial-deep-fryers",
        "{}: no F1361 model for this family",
        path.display()
    );
    // The report prints the preheat rate (whole F per minute): a check on the transcription.
    let (ambient_f, final_f, minutes) = (
        num(&raw, "preheat.ambient_f"),
        num(&raw, "preheat.final_f"),
        num(&raw, "preheat.duration_min"),
    );
    let rate = (final_f - ambient_f) / minutes;
    let printed = num(&raw, "preheat.rate_f_per_min");
    assert!(
        (rate - printed).abs() <= 0.5,
        "{}: preheat rate {rate:.2} F/min from the printed numbers, the report prints {printed}",
        path.display()
    );
    Reference {
        id: text(&raw, "id").to_string(),
        family: text(&raw, "family").to_string(),
        file: path.file_name().unwrap().to_string_lossy().into_owned(),
        oil_kg: num(&raw, "appliance.oil_capacity_lb") * LB_KG,
        rated_w: num(&raw, "appliance.rated_input_kw") * 1_000.0,
        vat_w_m: num(&raw, "appliance.vat_width_in") * INCH_M,
        vat_d_m: num(&raw, "appliance.vat_depth_in") * INCH_M,
        vat_h_m: num(&raw, "appliance.vat_height_in") * INCH_M,
        elevation_m: num(&raw, "site.elevation_m"),
        room_k: f_to_k(ambient_f),
        final_k: f_to_k(final_f),
        duration_s: minutes * 60.0,
        energy_j: num(&raw, "preheat.energy_kwh") * 3.6e6,
        idle_room_k: f_to_k(num(&raw, "idle.ambient_f")),
        idle_oil_k: f_to_k(num(&raw, "idle.oil_f")),
        idle_w: num(&raw, "idle.energy_rate_kw") * 1_000.0,
        first_date: text(&raw, "heavy_load.first_test_date").to_string(),
        raw,
    }
}

/// The scenario's electric 50 lb fryer preset (`kx_fryer_01`): how its oil charge splits between
/// the fry zone above the elements and the cold zone below them, its thermostat set point and its
/// rating. The grade takes the split from here, not from the report, which does not give it.
struct Preset {
    active_kg: f64,
    coldzone_kg: f64,
    setpoint_k: f64,
    rated_w: f64,
}

fn load_preset() -> Preset {
    let path = repo_root().join(PRESET_SCENARIO);
    let raw = parse_canonical_json(
        &fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display())),
    )
    .expect("fryer scenario is valid JSON");
    let JsonValue::Array(fixtures) = at(&raw, "fixtures") else {
        panic!("{PRESET_SCENARIO}: fixtures must be an array")
    };
    let fixture = fixtures
        .iter()
        .find(|f| text(f, "archetype_id") == PRESET_ARCHETYPE)
        .unwrap_or_else(|| panic!("{PRESET_SCENARIO} has no {PRESET_ARCHETYPE} fixture"));
    assert_eq!(text(fixture, "heating_source"), "ElectricResistance");
    Preset {
        active_kg: num(fixture, "si_parameters.active_oil_kg"),
        coldzone_kg: num(fixture, "si_parameters.coldzone_oil_kg"),
        setpoint_k: num(fixture, "si_parameters.setpoint_k"),
        rated_w: num(fixture, "rated_power_w"),
    }
}

/// UTC seconds at 00:00 of an ISO `YYYY-MM-DD` date (days-from-civil, proleptic Gregorian).
fn utc_midnight_s(date: &str) -> i64 {
    let p: Vec<i64> = date
        .split('-')
        .map(|x| x.parse().expect("ISO date"))
        .collect();
    let (y, m, d) = (p[0] - i64::from(p[1] <= 2), p[1], p[2]);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    (era * 146_097 + doe - 719_468) * 86_400
}

// ---------------------------------------------------------------------------------------------
// Heat lost by the vat to room air
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// The vat model
// ---------------------------------------------------------------------------------------------

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 1361,
            kernel_id: 1361,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

/// What the vat model predicts for one preheat, plus the numbers that explain it.
struct Prediction {
    /// Active (fry-zone) oil temperature at the measured preheat time [K].
    temp_at_sample_k: f64,
    /// Time at which the active oil reaches the report's final preheat temperature [s].
    time_to_final_s: f64,
    energy_residual_rel: f64,
    mass_residual_rel: f64,
    assumptions: Vec<String>,
    computed: Vec<(&'static str, f64)>,
}

#[allow(clippy::too_many_lines)]
fn predict(r: &Reference, preset: &Preset, p_pa: f64, input_w: f64) -> Prediction {
    // The preheat runs at the measured mean input, so the spec's nameplate, voltage and
    // thermostat fields play no part here.
    let spec = FryerSpec {
        rated_w: preset.rated_w,
        element_rated_v: 208.0,
        supply_v: 208.0,
        active_oil_kg: preset.active_kg,
        coldzone_oil_kg: preset.coldzone_kg,
        vat_width_m: r.vat_w_m,
        vat_depth_m: r.vat_d_m,
        vat_height_m: r.vat_h_m,
        setpoint_k: preset.setpoint_k,
        frypot_sheet_m: FRYPOT_SHEET_14GA_M,
        thermostat_differential_k: 1.0,
        sensor_tau_s: 1.0,
        oil: OilCardV1::canola_refined(),
    };
    let mut vat = FryerVat::new(&spec, r.room_k).expect("fryer vat");
    let geometry = vat.geometry();
    let (frypot_kg, frypot_c) = (vat.frypot_kg, vat.frypot_c_j_k);
    let water_start = vat.state.m_h2o_liq_kg;
    let stored = |v: &FryerVat| {
        let e = v.vat().stored_energy_j(&v.state).expect("stored energy");
        let m = v
            .vat()
            .stored_mass_kg(&v.state)
            .expect("stored mass")
            .expect("the vat reports its mass");
        (e, m)
    };
    let (e_start, m_start) = stored(&vat);

    let mut t_s = 0.0_f64;
    let (mut port_energy_j, mut port_mass_kg, mut heat_in_j) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut crossing, mut sample) = (None, None);
    let (mut coldzone_at_sample, mut loss_at_sample) = (0.0_f64, 0.0_f64);
    let (mut below, mut shortened, mut steps) = (0usize, 0usize, 0usize);
    let max_rel_step_defect = with_cx(|cx| {
        let mut worst = 0.0_f64;
        while crossing.is_none() || sample.is_none() {
            assert!(
                t_s < 7_200.0,
                "the vat did not reach {} K within two hours",
                r.final_k
            );
            // The preheat runs with empty baskets. `step` audits the first law, mass, carried
            // species and hydrolysis stoichiometry of each committed step.
            let st = vat
                .step(
                    STEP_S,
                    input_w,
                    &[],
                    VatFoodStreams::default(),
                    r.room_k,
                    p_pa,
                    cx,
                )
                .expect("vat step");
            let dt = st.dt_s;
            below += st.below;
            shortened += st.shortened;
            port_energy_j += st.port_energy_in_j;
            worst = worst.max(st.balance_defect_j.abs() / (dt * input_w));
            port_mass_kg += st.port_mass_in_kg;

            let (a, b) = (st.t_liq_before_k, st.t_liq_after_k);
            if crossing.is_none() && b >= r.final_k {
                crossing = Some(if a >= r.final_k {
                    t_s
                } else {
                    t_s + dt * (r.final_k - a) / (b - a)
                });
            }
            if sample.is_none() && t_s + dt >= r.duration_s {
                let f = (r.duration_s - t_s) / dt;
                sample = Some(a + (b - a) * f);
                coldzone_at_sample =
                    st.t_coldzone_before_k + (st.t_coldzone_after_k - st.t_coldzone_before_k) * f;
                loss_at_sample = st.loss_w;
            }
            heat_in_j += input_w * dt;
            t_s += dt;
            steps += 1;
        }
        worst
    });
    let (e_end, m_end) = stored(&vat);
    let energy_residual_rel = ((e_end - e_start) - port_energy_j).abs() / heat_in_j;
    let mass_residual_rel = ((m_end - m_start) - port_mass_kg).abs() / m_start;
    let mut idle_below = 0usize;
    let idle_loss_w = vat
        .loss_w(r.idle_oil_k, r.idle_room_k, p_pa, &mut idle_below)
        .expect("idle loss");
    let state = &vat.state;

    Prediction {
        temp_at_sample_k: sample.unwrap(),
        time_to_final_s: crossing.unwrap(),
        energy_residual_rel: energy_residual_rel.max(max_rel_step_defect),
        mass_residual_rel,
        assumptions: [
            vat_assumptions(r, preset, &vat, "preheat's mid-span"),
            vec![
                "The input is held constant at the preheat's mean electrical power, the report's \
                 preheat energy over its duration: the report gives no power trace, and the \
                 thermostat may open shortly before the preheat ends."
                    .into(),
            ],
        ]
        .concat(),
        computed: vec![
            ("preheat_mean_input_w", input_w),
            (
                "measured_full_input_w",
                num(&r.raw, "appliance.measured_input_kw") * 1_000.0,
            ),
            ("active_oil_kg", preset.active_kg),
            ("coldzone_oil_kg", preset.coldzone_kg),
            ("active_oil_depth_m", geometry.wetted_h_m),
            ("frypot_steel_kg", frypot_kg),
            ("frypot_heat_capacity_j_k", frypot_c),
            ("coldzone_temp_k_at_sample", coldzone_at_sample),
            ("vat_loss_w_at_sample", loss_at_sample),
            ("trace_water_start_kg", water_start),
            ("trace_water_end_kg", state.m_h2o_liq_kg),
            ("steps", steps as f64),
            ("shortened_steps", shortened as f64),
            ("loss_evaluations_below_correlation_range", below as f64),
            ("predicted_idle_loss_w", idle_loss_w),
            ("measured_idle_rate_w", r.idle_w),
        ],
    }
}

/// What every F1361 grade request says about the vat: the oil split, the vat preset, the frypot
/// steel (its specific heat taken at `mid_span`) and the heat lost to room air.
fn vat_assumptions(r: &Reference, preset: &Preset, vat: &FryerVat, mid_span: &str) -> Vec<String> {
    let (cz_ua, frypot_kg) = (vat.cold_zone_ua_w_k, vat.frypot_kg);
    let (cp_steel, t_mid) = (vat.cp_steel_j_kg_k, vat.t_mid_k);
    vec![
        format!(
            "The oil charge splits as the scenario's {PRESET_ARCHETYPE} preset splits it \
             ({PRESET_SCENARIO}): {} kg in the fry zone above the elements and {} kg in the \
             cold zone below them, {:.1} lb in all, the report's capacity. The report does not \
             give the split.",
            preset.active_kg,
            preset.coldzone_kg,
            (preset.active_kg + preset.coldzone_kg) / LB_KG
        ),
        format!(
            "The vat is the fs-multiphase deep-fryer preset: the two zones exchange heat \
             through a stratified conductance of {cz_ua} W/K, and the oil is its refined \
             canola card (the report does not name the frying medium)."
        ),
        format!(
            "The elements put the whole input into the fry-zone oil; their own metal is not \
             modelled. The frypot side walls beside the fry-zone oil, {:.2} kg of 14-gauge \
             (0.0781 in) AISI 304 over the report's {} x {} in vat, follow the oil \
             temperature (specific heat {cp_steel:.1} J/(kg K), Fundamentals of Heat and Mass \
             Transfer, 6th ed., 2007, Table A.1, at the {mid_span} {t_mid:.1} K). The sheet \
             gauge is an assumption; the report says only stainless steel.",
            frypot_kg,
            num(&r.raw, "appliance.vat_width_in"),
            num(&r.raw, "appliance.vat_depth_in")
        ),
        format!(
            "Heat lost to room air: the oil's free surface by natural convection (ASHRAE \
             horizontal-plate cards) and radiation (emissivity {EMISSIVITY_WATER}, water's, \
             Fundamentals of Heat and Mass Transfer, 6th ed., 2007, Table A.11); the frypot \
             side walls beside the fry-zone oil by natural convection (the vertical-plate \
             correlation of International Journal of Heat and Mass Transfer, 1975) and \
             radiation (polished stainless, {EMISSIVITY_STAINLESS_POLISHED}). The cabinet is not \
             modelled (the walls see room air); the cold-zone walls and the frypot above the oil \
             line are not counted."
        ),
    ]
}

// ---------------------------------------------------------------------------------------------
// The idle test
// ---------------------------------------------------------------------------------------------

/// The idle day runs from switch-on; the oil settles for an hour after the preheat starts, and
/// the rate is the mean over the whole thermostat cycles that start in the next two hours.
const IDLE_SETTLE_S: f64 = 3_600.0;
const IDLE_END_S: f64 = 10_800.0;
/// Thermostat of the idle day: the report gives neither its differential nor its bulb lag.
const IDLE_DIFFERENTIAL_F: f64 = 6.0;
const IDLE_SENSOR_TAU_S: f64 = 30.0;
/// `kitchengrade` runs the null baselines on a `[0, 600] s` grid when the reference has no
/// trace, so a rate is graded as the energy it delivers over 600 s.
const GRADER_WINDOW_S: f64 = 600.0;

/// The day model's fryer holding the idle test's oil temperature.
struct IdlePrediction {
    /// Mean electric power over the whole cycles [W].
    rate_w: f64,
    /// The elements' input at the test voltage [W].
    full_input_w: f64,
    energy_residual_rel: f64,
    mass_residual_rel: f64,
    assumptions: Vec<String>,
    computed: Vec<(&'static str, f64)>,
}

fn predict_idle(r: &Reference, preset: &Preset, p_pa: f64) -> IdlePrediction {
    let supply_v = num(&r.raw, "idle.test_v");
    let offset_k = declared_idle_offset_k(r, preset, p_pa);
    let spec = idle_spec(r, preset, r.idle_oil_k + offset_k);
    // The vat the day builds, for the numbers the assumptions quote.
    let vat = FryerVat::new(&spec, r.idle_room_k).expect("fryer vat");
    let day = OperatingDay {
        horizon_s: IDLE_END_S,
        step_s: STEP_S,
        room_k: r.idle_room_k,
        p_pa,
        on: vec![(0.0, IDLE_END_S)],
        setpoints: Vec::new(),
        settings: Vec::new(),
        loads: Vec::new(),
        door_openings: Vec::new(),
        steam: Vec::new(),
        water: Vec::new(),
    };
    let trace =
        with_cx(|cx| run_day(&DayAppliance::Fryer(spec.clone()), &day, cx)).expect("idle day");
    let (start, end, cycles) = trace
        .whole_cycles(&trace.electric_w, IDLE_SETTLE_S, IDLE_END_S)
        .expect("the thermostat cycles at idle");
    let rate_w = trace.mean_over(&trace.electric_w, start, end);
    let totals = &trace.totals;
    let preheat_s = trace
        .preheats()
        .next()
        .expect("the fryer comes up to temperature");
    IdlePrediction {
        rate_w,
        full_input_w: spec.full_input_w(),
        energy_residual_rel: totals.energy_residual_rel.max(totals.max_step_defect_rel),
        mass_residual_rel: totals.mass_residual_rel.expect("the vat audits its mass"),
        assumptions: [
            vat_assumptions(r, preset, &vat, "mid-span from room temperature to the set point,"),
            vec![
                format!(
                    "The elements are rated {:.0} W at 208 V and the idle test ran at {supply_v:.0} V, \
                     so the full input is {:.0} W (resistive elements scale with the square of \
                     the voltage).",
                    spec.rated_w,
                    spec.full_input_w()
                ),
                format!(
                    "The thermostat switches with a {IDLE_DIFFERENTIAL_F} F differential (on {} F \
                     below its set point, off {} F above), read through a {IDLE_SENSOR_TAU_S} s \
                     first-order bulb lag. The report gives neither the differential nor the lag.",
                    IDLE_DIFFERENTIAL_F / 2.0,
                    IDLE_DIFFERENTIAL_F / 2.0
                ),
                format!(
                    "The idle test's average oil temperature, {} F, is a reported test condition \
                     and the model is held to it: the set point is offset by {offset_k:+.4} K, \
                     found by bisection, so that the mean fry-zone oil over the graded whole \
                     cycles equals it (model.computed.mean_oil_temp_k). The offset is matched to \
                     the oil temperature, never to the graded rate (frankensim-jm0o9.1.10).",
                    num(&r.raw, "idle.oil_f")
                ),
                format!(
                    "The day starts cold at switch-on in the idle test's room air. The rate is the \
                     mean electric power over the whole thermostat cycles that start between \
                     {IDLE_SETTLE_S} s and {IDLE_END_S} s after switch-on."
                ),
            ],
        ]
        .concat(),
        computed: vec![
            ("full_input_w", spec.full_input_w()),
            ("supply_v", supply_v),
            ("set_point_k", spec.setpoint_k),
            ("set_point_offset_k", offset_k),
            ("report_oil_temp_k", r.idle_oil_k),
            ("preheat_s", preheat_s),
            ("window_start_s", start),
            ("window_end_s", end),
            ("whole_cycles", cycles as f64),
            ("predicted_idle_rate_w", rate_w),
            ("measured_idle_rate_w", r.idle_w),
            ("duty_fraction", rate_w / spec.full_input_w()),
            (
                "mean_oil_temp_k",
                trace.mean_over(&trace.medium_k, start, end),
            ),
            (
                "mean_heat_to_room_w",
                trace.mean_over(&trace.room_heat_w, start, end),
            ),
            ("steps", trace.t_s.len() as f64),
            ("max_step_defect_rel", totals.max_step_defect_rel),
        ],
    }
}

// ---------------------------------------------------------------------------------------------
// The heavy-load cooking test
// ---------------------------------------------------------------------------------------------

/// The fryer idles at its set point until an hour after switch-on, then the first load drops.
const HEAVY_SETTLE_S: f64 = 3_600.0;
/// Past these a load has not cooked, or the oil has not recovered: the model fails the procedure.
const HEAVY_COOK_LIMIT_S: f64 = 1_200.0;
const HEAVY_RECOVERY_LIMIT_S: f64 = 600.0;
/// The fries: the frozen shoestring card, one piece in the porous solver.
const FRY_CARD: &str = "potato-fry-shoestring-frozen";
const FRY_CELLS: usize = 8;
/// Length of the representative piece. Its ends are not heated, so the length only sets how many
/// pieces the body stands for.
const FRY_LENGTH_IN: f64 = 3.0;
/// A constant surface coefficient while fries give off steam: the middle of the 700-1100
/// W/(m^2 K) nucleate-boiling range (Journal of Food Engineering, 1996). The lumped null
/// baseline and the fixed-oil piece use it. The model does not: its fryer computes the
/// coefficient each step from the vat and the fries' own steam (frankensim-jm0o9.2.8).
const FRY_H_W_M2_K: f64 = 900.0;
/// F1361's energy to food: water's latent heat of fusion and of vaporization [Btu/lb], and the
/// temperature the fries' sensible heat runs to [F].
const FUSION_BTU_LB: f64 = 144.0;
const VAPORIZATION_BTU_LB: f64 = 970.0;
const BOIL_F: f64 = 212.0;
/// International Table Btu [J], and Btu/(lb F) in J/(kg K).
const BTU_J: f64 = 1_055.055_852_62;
const BTU_LB_F_J_KG_K: f64 = 4_186.8;
/// Two-sided Student t at 0.975 for 1..=5 degrees of freedom (NIST/SEMATECH e-Handbook of
/// Statistical Methods, Table 1.3.6.7.2), for the replicate U95 as the F1521 grade takes it.
const T975: [f64; 5] = [12.706, 4.303, 3.182, 2.776, 2.571];

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// Replicate uncertainty `U95 = t(0.975, n-1) s / sqrt(n)`.
fn u95(xs: &[f64]) -> f64 {
    let n = xs.len();
    assert!(
        (2..=T975.len() + 1).contains(&n),
        "U95 of {n} replicates: the t table covers 2 to {}",
        T975.len() + 1
    );
    let m = mean(xs);
    let var = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1) as f64;
    T975[n - 2] * var.sqrt() / (n as f64).sqrt()
}

/// F1361 energy to food [Btu]: the sensible heat of `initial_lb` of fries at `cp` from `t0_f` to
/// 212 F, the latent heat of fusion of their water (initial moisture `moisture`, a fraction) and
/// the latent heat of vaporization of the water that left.
fn f1361_food_btu(initial_lb: f64, t0_f: f64, moisture: f64, cp: f64, water_out_lb: f64) -> f64 {
    initial_lb * cp * (BOIL_F - t0_f)
        + initial_lb * moisture * FUSION_BTU_LB
        + water_out_lb * VAPORIZATION_BTU_LB
}

/// The report's heavy-load replicates: each one's production capacity [lb/h] and cooking-energy
/// efficiency [%], checked against the raw numbers it prints beside them.
fn heavy_replicates(r: &Reference) -> (Vec<f64>, Vec<f64>) {
    let hl = |k: &str| num(&r.raw, &format!("heavy_load.{k}"));
    let JsonValue::Array(reps) = at(&r.raw, "heavy_load.replicate_data") else {
        panic!("{}: heavy_load.replicate_data must be an array", r.file)
    };
    assert_eq!(reps.len(), hl("replicates") as usize, "{}", r.file);
    let counted_lb = (hl("loads") - 1.0) * hl("load_lb");
    let (mut caps, mut effs) = (Vec::new(), Vec::new());
    for (i, rep) in reps.iter().enumerate() {
        let initial = num(rep, "initial_lb");
        let (fin, test_min) = (num(rep, "final_lb"), num(rep, "test_time_min"));
        assert!(
            (initial - counted_lb).abs() < 1e-9,
            "replicate {i}: {initial} lb weighed, five counted loads are {counted_lb} lb"
        );
        let cap = num(rep, "production_capacity_lb_h");
        assert!(
            (initial / test_min * 60.0 - cap).abs() <= 0.06,
            "replicate {i}: {initial} lb over {test_min} min is not the printed {cap} lb/h"
        );
        let loss = 100.0 * (1.0 - fin / initial);
        assert!(
            (loss - num(rep, "weight_loss_pct")).abs() <= 0.06,
            "replicate {i}: weight loss {loss:.2} %"
        );
        let water_out = initial * hl("fries_initial_moisture_pct") / 100.0
            - fin * num(rep, "final_moisture_pct") / 100.0;
        let food = f1361_food_btu(
            initial,
            hl("fries_initial_f"),
            hl("fries_initial_moisture_pct") / 100.0,
            hl("fries_cp_btu_lb_f"),
            water_out,
        );
        let eff = num(rep, "efficiency_pct");
        let from_raw = 100.0 * food / (num(rep, "energy_wh") * 3_600.0 / BTU_J);
        assert!(
            (from_raw - eff).abs() <= 0.1,
            "replicate {i}: F1361 efficiency {from_raw:.2} % from the printed numbers, the report \
             prints {eff}"
        );
        caps.push(cap);
        effs.push(eff);
    }
    // The summary page prints the means and the U95 of these.
    for (xs, avg, u, what) in [
        (
            &caps,
            "production_capacity_lb_h",
            "production_capacity_u95_lb_h",
            "capacity",
        ),
        (
            &effs,
            "efficiency_pct",
            "efficiency_u95_abs_pct",
            "efficiency",
        ),
    ] {
        assert!((mean(xs) - hl(avg)).abs() <= 0.051, "{what} mean");
        assert!((u95(xs) - hl(u)).abs() <= 0.051, "{what} U95 {}", u95(xs));
    }
    (caps, effs)
}

/// The day model's fryer through the heavy-load test.
struct HeavyPrediction {
    /// The counted loads' initial weight over the test window [kg/s].
    production_kg_s: f64,
    /// F1361 energy to the model's fries over the electric energy in the window [%].
    efficiency_pct: f64,
    full_input_w: f64,
    setpoint_k: f64,
    /// Heated (curved) surface of the fries per kg [m^2/kg].
    fry_area_m2_kg: f64,
    energy_residual_rel: f64,
    mass_residual_rel: f64,
    assumptions: Vec<String>,
    computed: Vec<(String, f64)>,
    /// The run's fryer, pressure and load weight, and its trace: each load's drop and lift, the
    /// step end times, the fry-zone oil at each step end and the food's in-oil steam over each
    /// step (frankensim-jm0o9.1.12.2 replays the bubble coefficient from these).
    spec: FryerSpec,
    p_pa: f64,
    load_kg: f64,
    drops: Vec<f64>,
    lifts: Vec<f64>,
    trace_t_s: Vec<f64>,
    trace_medium_k: Vec<f64>,
    trace_vapour_kg_s: Vec<f64>,
}

#[allow(clippy::too_many_lines)]
fn predict_heavy(r: &Reference, preset: &Preset, p_pa: f64) -> HeavyPrediction {
    let hl = |k: &str| num(&r.raw, &format!("heavy_load.{k}"));
    let supply_v = hl("test_v");
    let room_k = f_to_k(hl("ambient_f"));
    let setpoint_k = f_to_k(hl("oil_f"));
    let band_k = hl("recovery_band_f") / 1.8;
    let target = hl("target_weight_loss_pct") / 100.0;
    let (loads, baskets) = (hl("loads") as usize, hl("baskets_per_load") as usize);
    let load_kg = hl("load_lb") * LB_KG;
    let spec = FryerSpec {
        rated_w: preset.rated_w,
        element_rated_v: 208.0,
        supply_v,
        active_oil_kg: preset.active_kg,
        coldzone_oil_kg: preset.coldzone_kg,
        vat_width_m: r.vat_w_m,
        vat_depth_m: r.vat_d_m,
        vat_height_m: r.vat_h_m,
        setpoint_k,
        frypot_sheet_m: FRYPOT_SHEET_14GA_M,
        thermostat_differential_k: IDLE_DIFFERENTIAL_F / 1.8,
        sensor_tau_s: IDLE_SENSOR_TAU_S,
        oil: OilCardV1::canola_refined(),
    };
    let vat = FryerVat::new(&spec, room_k).expect("fryer vat");
    // The vessel's immersed coefficient in still oil and fully agitated, at the set point.
    let (h_still, h_saturated) = {
        let mut state = vat.state.clone();
        state.t_liq_k = setpoint_k;
        let v = vat.vat();
        (
            v.effective_immersed_htc_w_m2_k(&state, 0.0, 0.0),
            v.effective_immersed_htc_w_m2_k(&state, 0.0, 1.0e3),
        )
    };
    let (_, card_text) = find_food_card(&repo_root(), FRY_CARD).expect("fry card");
    let card = FoodCard::parse(FRY_CARD, &card_text).expect("fry card parses");
    let rho = card.get("proximate", "rho_ref_20c").expect("fry density");
    let moisture = card.water_fraction().expect("fry water");
    // A square cut of side a, heated on its four long faces, has the volume-to-surface ratio a/4
    // of a cylinder of radius a/2 heated on its curved face.
    let radius_m = 0.5 * hl("fries_cut_in") * INCH_M;
    let basket_loads: Vec<FoodLoad> = (0..baskets)
        .map(|basket| FoodLoad {
            at_s: 0.0,
            duration_s: 0.0,
            basket,
            food: FoodSpec {
                card: card.clone(),
                family: ClosureFamily::PlantTissue,
                geometry: FoodGeometry::Cylinder {
                    radius_m,
                    length_m: FRY_LENGTH_IN * INCH_M,
                },
                n_cells: FRY_CELLS,
            },
            mass_kg: load_kg / baskets as f64,
            t0_k: f_to_k(hl("fries_initial_f")),
        })
        .collect();

    let (drops, lifts, ready, lifted, trace) = with_cx(|cx| {
        let mut run = FryerRun::new(&spec, room_k, p_pa).expect("fryer run");
        assert!(
            run.baskets() >= baskets,
            "the vat has {} baskets",
            run.baskets()
        );
        for l in &basket_loads {
            run.check_load(l.basket, l).expect("fry load");
        }
        run.switch(true);
        while run.t_s() < HEAVY_SETTLE_S - 1.0e-9 {
            run.step(STEP_S, setpoint_k, cx).expect("preheat and idle");
        }
        let (mut drops, mut lifts, mut ready, mut lifted) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for load in 0..loads {
            let dropped = run.t_s();
            drops.push(dropped);
            for l in &basket_loads {
                run.drop_in(load * baskets + l.basket, l, LoadEnd::MassLoss(target))
                    .expect("drop");
            }
            let mut out = Vec::new();
            while out.len() < baskets {
                out.extend(run.step(STEP_S, setpoint_k, cx).expect("fry"));
                assert!(
                    run.t_s() - dropped < HEAVY_COOK_LIMIT_S,
                    "load {load} did not lose {target} of its mass in {HEAVY_COOK_LIMIT_S} s"
                );
            }
            let out_at = run.t_s();
            lifts.push(out_at);
            // Ready to reload once the fry-zone oil is back within the band of the set point.
            while run.oil_k() < setpoint_k - band_k {
                run.step(STEP_S, setpoint_k, cx).expect("recover");
                assert!(
                    run.t_s() - out_at < HEAVY_RECOVERY_LIMIT_S,
                    "the oil did not recover from load {load} in {HEAVY_RECOVERY_LIMIT_S} s"
                );
            }
            ready.push(run.t_s());
            lifted.extend(out);
        }
        (drops, lifts, ready, lifted, run.finish().expect("finish"))
    });

    // The first load stabilizes the fryer; the window runs from the second load's drop to the
    // recovery after the last.
    let counted: Vec<&Lifted> = lifted.iter().filter(|l| l.load >= baskets).collect();
    assert_eq!(counted.len(), (loads - 1) * baskets);
    let counted_kg = (loads - 1) as f64 * load_kg;
    let (start, end) = (drops[1], ready[loads - 1]);
    let window_s = end - start;
    let production_kg_s = counted_kg / window_s;
    let energy_j = trace.mean_over(&trace.electric_w, start, end) * window_s;
    let water_out_kg: f64 = counted.iter().map(|l| l.account.water_out_kg).sum();
    let food_btu = f1361_food_btu(
        counted_kg / LB_KG,
        hl("fries_initial_f"),
        moisture,
        hl("fries_cp_btu_lb_f"),
        water_out_kg / LB_KG,
    );
    let efficiency_pct = 100.0 * food_btu * BTU_J / energy_j;
    let final_kg: f64 = counted
        .iter()
        .map(|l| l.body.initial_mass_kg() * (1.0 - l.body.mass_loss_fraction()))
        .sum();
    let final_water_kg: f64 = counted.iter().map(|l| l.body.water_kg()).sum();
    let heat_in_j: f64 = counted.iter().map(|l| l.account.heat_in_j).sum();
    let oil_in_kg: f64 = counted.iter().map(|l| l.account.oil_in_kg).sum();
    let food_j_per_kg = food_btu * BTU_J / counted_kg;
    let low_k = |a: f64, b: f64| {
        trace
            .t_s
            .iter()
            .zip(&trace.medium_k)
            .filter(|&(&t, _)| t > a && t <= b)
            .map(|(_, &k)| k)
            .fold(f64::INFINITY, f64::min)
    };
    let cook: Vec<f64> = (0..loads).map(|i| lifts[i] - drops[i]).collect();
    let recovery: Vec<f64> = (0..loads).map(|i| ready[i] - lifts[i]).collect();

    let totals = &trace.totals;
    let food_energy_rel = lifted
        .iter()
        .map(|l| l.energy_residual_rel().max(l.account.max_enthalpy_defect))
        .fold(0.0, f64::max);
    let food_mass_rel = lifted
        .iter()
        .map(|l| l.account.max_mass_defect)
        .fold(0.0, f64::max);
    let preheat_s = trace
        .preheats()
        .next()
        .expect("the fryer comes up to temperature");
    let to_lb_h = 3_600.0 / LB_KG;
    let mut computed: Vec<(String, f64)> = vec![
        ("full_input_w".into(), spec.full_input_w()),
        ("supply_v".into(), supply_v),
        ("set_point_k".into(), setpoint_k),
        ("preheat_s".into(), preheat_s),
        ("window_start_s".into(), start),
        ("window_end_s".into(), end),
    ];
    for i in 0..loads {
        let n = i + 1;
        computed.push((format!("load_{n}_cook_s"), cook[i]));
        computed.push((format!("load_{n}_recovery_s"), recovery[i]));
        computed.push((format!("load_{n}_oil_low_k"), low_k(drops[i], ready[i])));
    }
    computed.extend([
        ("mean_cook_s".into(), mean(&cook[1..])),
        ("measured_cook_s".into(), hl("cook_time_min") * 60.0),
        ("mean_recovery_s".into(), mean(&recovery[1..])),
        ("measured_recovery_s".into(), hl("recovery_s")),
        (
            "predicted_production_lb_h".into(),
            production_kg_s * to_lb_h,
        ),
        (
            "measured_production_lb_h".into(),
            hl("production_capacity_lb_h"),
        ),
        ("predicted_efficiency_pct".into(), efficiency_pct),
        ("measured_efficiency_pct".into(), hl("efficiency_pct")),
        ("predicted_energy_rate_w".into(), energy_j / window_s),
        (
            "measured_energy_rate_w".into(),
            hl("energy_rate_kw") * 1_000.0,
        ),
        (
            "predicted_energy_to_food_btu_lb".into(),
            food_btu / (counted_kg / LB_KG),
        ),
        (
            "measured_energy_to_food_btu_lb".into(),
            hl("energy_to_food_btu_lb"),
        ),
        (
            "predicted_energy_to_equipment_btu_lb".into(),
            energy_j / BTU_J / (counted_kg / LB_KG),
        ),
        (
            "measured_energy_to_equipment_btu_lb".into(),
            hl("energy_to_equipment_btu_lb"),
        ),
        (
            "weight_loss_pct".into(),
            100.0 * (1.0 - final_kg / counted_kg),
        ),
        (
            "final_moisture_pct".into(),
            100.0 * final_water_kg / final_kg,
        ),
        ("initial_moisture_pct".into(), 100.0 * moisture),
        ("oil_uptake_kg".into(), oil_in_kg),
        ("heat_into_fries_j".into(), heat_in_j),
        (
            "input_limited_capacity_lb_h".into(),
            spec.full_input_w() / food_j_per_kg * to_lb_h,
        ),
        ("fry_area_m2_per_kg".into(), 2.0 / (rho * radius_m)),
        ("steps".into(), trace.t_s.len() as f64),
        ("max_step_defect_rel".into(), totals.max_step_defect_rel),
        ("max_food_energy_residual_rel".into(), food_energy_rel),
    ]);

    HeavyPrediction {
        production_kg_s,
        efficiency_pct,
        full_input_w: spec.full_input_w(),
        setpoint_k,
        fry_area_m2_kg: 2.0 / (rho * radius_m),
        energy_residual_rel: totals
            .energy_residual_rel
            .max(totals.max_step_defect_rel)
            .max(food_energy_rel),
        mass_residual_rel: totals
            .mass_residual_rel
            .expect("the vat audits its mass")
            .max(food_mass_rel),
        assumptions: [
            vat_assumptions(
                r,
                preset,
                &vat,
                "mid-span from room temperature to the set point,",
            ),
            vec![
                format!(
                    "The elements are rated {:.0} W at 208 V and the heavy-load test ran at \
                     {supply_v:.0} V, so the full input is {:.0} W.",
                    spec.rated_w,
                    spec.full_input_w()
                ),
                format!(
                    "The thermostat holds the fry-zone oil at the test's calibrated {} F average \
                     with the idle grade's {IDLE_DIFFERENTIAL_F} F switching differential and \
                     {IDLE_SENSOR_TAU_S} s bulb lag (the report gives neither).",
                    hl("oil_f")
                ),
                format!(
                    "The fries are the {FRY_CARD} food card (USDA FoodData Central 170451, frozen \
                     shoestring fries as purchased: {:.2} % water). Each {} in square-cut fry is \
                     a cylinder of radius {} in heated on its curved face, the same \
                     volume-to-surface ratio, in {FRY_CELLS} cells of the porous solver, at {} F \
                     when it goes in. The food card supplies the Krischer series fraction \
                     {} for internal conduction. The oil reaches them through the vat's immersed \
                     coefficient as their own steam agitates it, at the fry-zone oil \
                     temperature at the start of each {STEP_S} s step: the steam all the \
                     baskets gave off in the step before, as a superficial velocity through the \
                     vat's free surface at the vapour's density at the oil temperature, drives \
                     the fs-multiphase vessel's bubble-agitated coefficient ({h_still:.0} W/(m^2 \
                     K) in still oil at the set point, at most {h_saturated:.0}). The water the \
                     fries give off goes into the oil at the enthalpy they booked for it, so the \
                     oil pays its superheat, and the oil they take up, in the oil and on the \
                     lift, leaves the vat.",
                    100.0 * moisture,
                    hl("fries_cut_in"),
                    0.5 * hl("fries_cut_in"),
                    hl("fries_initial_f"),
                    card.get("proximate", "krischer_anisotropy")
                        .expect("fry structure")
                ),
                format!(
                    "The procedure: switch-on cold in the test's {} F room air, idle until \
                     {HEAVY_SETTLE_S} s, then {loads} loads of {} lb, each split between \
                     {baskets} baskets. A basket comes out at the end of the first step in which \
                     its fries have lost {} % of their mass (water out less oil taken up); the \
                     next load goes in as soon as the fry-zone oil is back within {} F of the set \
                     point. The first load stabilizes the fryer; the test window runs from the \
                     second load's drop to the recovery after the last.",
                    hl("ambient_f"),
                    hl("load_lb"),
                    hl("target_weight_loss_pct"),
                    hl("recovery_band_f")
                ),
                "Production capacity is the counted loads' initial weight over the window. \
                 Cooking-energy efficiency is F1361's energy to food for the model's fries (their \
                 initial weight at the standard's 0.695 Btu/(lb F) from their initial temperature \
                 to 212 F, the latent heat of fusion of their water at 144 Btu/lb, 970 Btu/lb for \
                 the water the model drove off) over the electric energy in the window. The \
                 heat the model's oil actually put into the fries is in model.computed."
                    .to_string(),
            ],
        ]
        .concat(),
        computed,
        p_pa,
        load_kg,
        trace_t_s: trace.t_s.clone(),
        trace_medium_k: trace.medium_k.clone(),
        trace_vapour_kg_s: trace.vapour_kg_s.clone(),
        drops,
        lifts,
        spec,
    }
}

// ---------------------------------------------------------------------------------------------
// The grade request
// ---------------------------------------------------------------------------------------------

/// Minimal ordered JSON writer: numbers use Rust's shortest round-trip form.
enum J {
    N(f64),
    S(String),
    B(bool),
    I(i64),
    Null,
    A(Vec<J>),
    O(Vec<(String, J)>),
}

fn o(fields: Vec<(&str, J)>) -> J {
    J::O(
        fields
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    )
}

fn s(x: &str) -> J {
    J::S(x.to_string())
}

impl J {
    fn write(&self, out: &mut String, indent: usize) {
        let pad = |n: usize| "  ".repeat(n);
        match self {
            J::N(x) => {
                assert!(x.is_finite(), "non-finite number in grade request");
                out.push_str(&format!("{x:?}"));
            }
            J::I(x) => out.push_str(&x.to_string()),
            J::S(x) => {
                out.push('"');
                for c in x.chars() {
                    match c {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            J::B(b) => out.push_str(if *b { "true" } else { "false" }),
            J::Null => out.push_str("null"),
            J::A(items) if items.iter().all(|i| matches!(i, J::N(_) | J::I(_))) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write(out, indent);
                }
                out.push(']');
            }
            J::A(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                for (i, item) in items.iter().enumerate() {
                    out.push_str(&pad(indent + 1));
                    item.write(out, indent + 1);
                    out.push_str(if i + 1 < items.len() { ",\n" } else { "\n" });
                }
                out.push_str(&pad(indent));
                out.push(']');
            }
            J::O(fields) if fields.is_empty() => out.push_str("{}"),
            J::O(fields) => {
                out.push_str("{\n");
                for (i, (k, v)) in fields.iter().enumerate() {
                    out.push_str(&format!("{}\"{k}\": ", pad(indent + 1)));
                    v.write(out, indent + 1);
                    out.push_str(if i + 1 < fields.len() { ",\n" } else { "\n" });
                }
                out.push_str(&pad(indent));
                out.push('}');
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn build_request(r: &Reference, preset: &Preset) -> (String, J) {
    // The preset must be this fryer's class: same rating and the report's oil capacity.
    assert!(
        (preset.rated_w - r.rated_w).abs() < 1.0,
        "{PRESET_ARCHETYPE} is rated {} W, the report's fryer {} W",
        preset.rated_w,
        r.rated_w
    );
    assert!(
        (preset.active_kg + preset.coldzone_kg - r.oil_kg).abs() < 0.05,
        "{PRESET_ARCHETYPE} holds {} kg of oil, the report's fryer {} kg",
        preset.active_kg + preset.coldzone_kg,
        r.oil_kg
    );
    let p = barometric_pressure_pa(r.elevation_m).expect("ISA pressure");
    // Both sides are driven at the preheat's mean electrical power.
    let input_w = r.energy_j / r.duration_s;
    let pred = predict(r, preset, p, input_w);
    let (t0, t1, t_pre) = (r.room_k, r.final_k, r.duration_s);

    // The one graded observable is the trace: the oil temperature at the measured preheat time.
    // The report runs the preheat once, so no replicate spread exists. Strict ruler: the precision
    // the report prints its numbers to (start temperature to 0.1 F, end temperature to 1 F,
    // duration to 0.01 min, each +/- half a unit, the time turned into a temperature by the mean
    // heating rate), combined in quadrature. Loose ruler: 10% of the preheat time, as a
    // temperature. Both over sqrt(2) for the two-point RMSE.
    let rate_k_s = (t1 - t0) / t_pre;
    let strict =
        ((0.05_f64 / 1.8).powi(2) + (0.5_f64 / 1.8).powi(2) + (rate_k_s * 0.3).powi(2)).sqrt();
    let rulers = o(vec![(
        "core_rmse_c",
        o(vec![
            ("strict_bound", J::N(strict / 2f64.sqrt())),
            (
                "loose_bound",
                J::N(rate_k_s * LOOSE_FRACTION * t_pre / 2f64.sqrt()),
            ),
        ]),
    )]);

    // Null baselines: the preheat spreadsheet. All of the input (immersed elements, no published
    // preheat efficiency) heats the whole oil charge, at the canola card's specific heat at the
    // middle of the span from room to the set point, toward the preset's set point.
    let oil = OilCardV1::canola_refined();
    let t_mid = 0.5 * (t0 + preset.setpoint_k);
    let cp_oil = oil.cp_ref_j_kg_k + oil.dcp_dt_j_kg_k2 * (t_mid - oil.t_ref_k);
    let eta = 1.0;
    let net_w = input_w * eta;
    let top = r.vat_w_m * r.vat_d_m;
    let physical_inputs = o(vec![
        ("is_heating", J::B(true)),
        ("initial_temp_k", J::N(t0)),
        ("ambient_or_setpoint_k", J::N(preset.setpoint_k)),
        ("rated_power_w", J::N(input_w)),
        ("static_efficiency", J::N(eta)),
        ("mass_kg", J::N(r.oil_kg)),
        ("specific_heat_j_per_kg_k", J::N(cp_oil)),
        (
            "const_h_w_per_m2_k",
            J::N(net_w / (preset.setpoint_k - t0) / top),
        ),
        ("surface_area_m2", J::N(top)),
        ("fldt_carrier_phi", J::N(1.0)),
        ("fldt_decay_k_per_s", J::N(0.0)),
        ("fldt_base_duration_s", J::N(0.0)),
        (
            "fldt_slope_s_per_kg",
            J::N(cp_oil * (preset.setpoint_k - t0) / net_w),
        ),
        ("fldt_static_yield_loss_pct", J::N(0.0)),
        ("crew_count", J::I(0)),
        ("turns", J::I(0)),
        ("base_dock_out_min", J::N(0.0)),
    ]);

    let trace = |label: &str, end_k: f64| {
        o(vec![
            ("label", s(label)),
            ("timestamps_s", J::A(vec![J::N(0.0), J::N(t_pre)])),
            ("values", J::A(vec![J::N(t0), J::N(end_k)])),
            ("unit", s("K")),
        ])
    };
    let mut computed: Vec<(String, J)> = pred
        .computed
        .iter()
        .map(|(k, v)| (k.to_string(), J::N(*v)))
        .collect();
    computed.push(("site_pressure_pa".into(), J::N(p)));
    computed.push(("measured_time_s".into(), J::N(t_pre)));
    computed.push(("predicted_time_s".into(), J::N(pred.time_to_final_s)));
    computed.push(("measured_energy_j".into(), J::N(r.energy_j)));
    computed.push((
        "predicted_energy_j".into(),
        J::N(input_w * pred.time_to_final_s),
    ));

    let request = o(vec![
        ("schema", s("frankensim-kitchen-grade-request-v1")),
        ("family", s(&r.family)),
        ("scenario_id", s(&r.id)),
        (
            "scenario_timestamp_utc_s",
            J::I(utc_midnight_s(&r.first_date)),
        ),
        ("qualification_tier", s("KQ1")),
        (
            "holdout_manifest",
            J::S(format!("../manifests/{}.json", r.family)),
        ),
        ("reference_path", J::S(format!("../{}", r.file))),
        ("calibration_used_ids", J::A(vec![])),
        ("physical_inputs", physical_inputs),
        (
            "reference",
            o(vec![
                ("core_temp_k", trace("measured oil temperature", t1)),
                ("scalars", o(vec![])),
            ]),
        ),
        (
            "candidate",
            o(vec![
                (
                    "core_temp_k",
                    trace("model fry-zone oil temperature", pred.temp_at_sample_k),
                ),
                ("scalars", o(vec![])),
            ]),
        ),
        (
            "conservation",
            o(vec![
                ("energy_residual_rel", J::N(pred.energy_residual_rel)),
                ("mass_residual_rel", J::N(pred.mass_residual_rel)),
                ("elemental_residual_rel", J::Null),
                ("kq0_limit", J::N(KQ0_LIMIT)),
            ]),
        ),
        ("rulers", rulers),
        (
            "render_git_sha",
            s("0000000000000000000000000000000000000000"),
        ),
        (
            "model",
            o(vec![
                (
                    "component",
                    s(
                        "fs-multiphase deep-fryer vat: fry-zone oil with trace moisture, \
                       hydrolysis and venting, over a stably stratified cold zone, on the \
                       janaf-298.15K-formation enthalpy datum",
                    ),
                ),
                (
                    "assumptions",
                    J::A(pred.assumptions.iter().map(|a| s(a)).collect()),
                ),
                ("computed", J::O(computed)),
            ]),
        ),
        (
            "notes",
            J::A(vec![
                s(
                    "Reference: the report's single preheat run, from room temperature to the \
                   final preheat temperature it prints. The one graded observable is the trace: \
                   the measured start and end oil temperature at the measured preheat time, \
                   against the model's fry-zone oil temperature at that time. Time and energy \
                   are not graded as scalars: no null baseline predicts a preheat time, and the \
                   nulls run on the reference's timestamps, so their energy is input x the \
                   measured time. model.computed gives the measured and predicted time and \
                   energy, and the model's heat loss at the report's idle temperature against \
                   its measured idle rate (not graded).",
                ),
                s(
                    "Rulers: one run gives no replicate spread. Strict = the precision of the \
                   printed numbers (start 0.1 F, end 1 F, duration 0.01 min, each +/- half a \
                   unit, in quadrature, the time through the mean heating rate); loose = 10% of \
                   the preheat time, the ceiling ASTM F1521 puts on a reported result's \
                   uncertainty and the range-top grades use. Both over sqrt(2) for the two-point \
                   RMSE.",
                ),
                J::S(format!(
                    "Nulls: the preheat spreadsheet. The preheat's mean electrical power, {:.0} W \
                     (the report's {} kWh over {} min; the model is driven at the same power), \
                     heats the whole {} lb charge at efficiency {eta} (immersed elements; no \
                     published preheat efficiency exists), with the canola card's specific heat \
                     at {t_mid:.1} K, {cp_oil:.1} J/(kg K), toward the preset's {:.2} K set \
                     point. The static null applies it until the set point; the constant-h null \
                     sizes h so it flows at the start toward the set point; the FLDT stub ramps \
                     linearly to the set point at the same rate.",
                    input_w,
                    num(&r.raw, "preheat.energy_kwh"),
                    num(&r.raw, "preheat.duration_min"),
                    num(&r.raw, "appliance.oil_capacity_lb"),
                    preset.setpoint_k
                )),
                s(
                    "elemental_residual_rel is null: the vat's hydrolysis is checked step by \
                   step (C/H/O and mass, fs-ports audit_carried_reactions), which reports \
                   pass or fail, not a residual.",
                ),
            ]),
        ),
    ]);
    (r.id.clone(), request)
}

/// The idle energy rate grade: the report's idle test against the day model's fryer holding the
/// same oil temperature in the same room air.
#[allow(clippy::too_many_lines)]
fn build_idle_request(r: &Reference, preset: &Preset) -> (String, J) {
    let p = barometric_pressure_pa(r.elevation_m).expect("ISA pressure");
    let pred = predict_idle(r, preset, p);
    let id = format!("{}-idle", r.id);
    let to_kwh = GRADER_WINDOW_S / 3.6e6;

    // The graded observable is the rate as energy over the grader's 600 s grid. One run gives no
    // replicate spread. Strict ruler: the report prints the rate to 0.01 kW, +/- half a unit.
    // Loose ruler: 10% of the measured rate, the convention the preheat grade uses.
    let rulers = o(vec![(
        "energy_kwh",
        o(vec![
            ("strict_bound", J::N(5.0 * to_kwh)),
            ("loose_bound", J::N(LOOSE_FRACTION * r.idle_w * to_kwh)),
        ]),
    )]);

    // Null baselines: a fryer held at its set point. The full input at the test voltage, at
    // efficiency 1, the whole charge at the canola card's specific heat at the idle temperature,
    // starting at and held at that temperature. Constant h and the FLDT slope follow the preheat
    // grade's rules: h carries the full input at the start of a preheat from the idle room air,
    // and the linear ramp to the set point at the same rate takes no time.
    let oil = OilCardV1::canola_refined();
    let cp_oil = oil.cp_ref_j_kg_k + oil.dcp_dt_j_kg_k2 * (r.idle_oil_k - oil.t_ref_k);
    let eta = 1.0;
    let full_w = pred.full_input_w;
    let top = r.vat_w_m * r.vat_d_m;
    let physical_inputs = o(vec![
        ("is_heating", J::B(true)),
        ("initial_temp_k", J::N(r.idle_oil_k)),
        ("ambient_or_setpoint_k", J::N(r.idle_oil_k)),
        ("rated_power_w", J::N(full_w)),
        ("static_efficiency", J::N(eta)),
        ("mass_kg", J::N(r.oil_kg)),
        ("specific_heat_j_per_kg_k", J::N(cp_oil)),
        (
            "const_h_w_per_m2_k",
            J::N(full_w * eta / (r.idle_oil_k - r.idle_room_k) / top),
        ),
        ("surface_area_m2", J::N(top)),
        ("fldt_carrier_phi", J::N(1.0)),
        ("fldt_decay_k_per_s", J::N(0.0)),
        ("fldt_base_duration_s", J::N(0.0)),
        ("fldt_slope_s_per_kg", J::N(0.0)),
        ("fldt_static_yield_loss_pct", J::N(0.0)),
        ("crew_count", J::I(0)),
        ("turns", J::I(0)),
        ("base_dock_out_min", J::N(0.0)),
    ]);
    let energy = |w: f64| o(vec![("energy_j", J::N(w * GRADER_WINDOW_S))]);

    let mut computed: Vec<(String, J)> = pred
        .computed
        .iter()
        .map(|(k, v)| (k.to_string(), J::N(*v)))
        .collect();
    computed.push(("site_pressure_pa".into(), J::N(p)));
    computed.push(("grader_window_s".into(), J::N(GRADER_WINDOW_S)));

    let request = o(vec![
        ("schema", s("frankensim-kitchen-grade-request-v1")),
        ("family", s(&r.family)),
        ("scenario_id", s(&id)),
        (
            "scenario_timestamp_utc_s",
            J::I(utc_midnight_s(&r.first_date)),
        ),
        ("qualification_tier", s("KQ1")),
        (
            "holdout_manifest",
            J::S(format!("../manifests/{}.json", r.family)),
        ),
        ("reference_path", J::S(format!("../{}", r.file))),
        ("calibration_used_ids", J::A(vec![])),
        ("physical_inputs", physical_inputs),
        ("reference", o(vec![("scalars", energy(r.idle_w))])),
        ("candidate", o(vec![("scalars", energy(pred.rate_w))])),
        (
            "conservation",
            o(vec![
                ("energy_residual_rel", J::N(pred.energy_residual_rel)),
                ("mass_residual_rel", J::N(pred.mass_residual_rel)),
                ("elemental_residual_rel", J::Null),
                ("kq0_limit", J::N(KQ0_LIMIT)),
            ]),
        ),
        ("rulers", rulers),
        (
            "render_git_sha",
            s("0000000000000000000000000000000000000000"),
        ),
        (
            "model",
            o(vec![
                (
                    "component",
                    s(
                        "fs-cli kitchen_appliance operating day: the fs-multiphase deep-fryer vat \
                         (fry-zone oil with trace moisture, hydrolysis and venting, over a stably \
                         stratified cold zone, on the janaf-298.15K-formation enthalpy datum) under \
                         an on/off thermostat with a lagged bulb",
                    ),
                ),
                (
                    "assumptions",
                    J::A(pred.assumptions.iter().map(|a| s(a)).collect()),
                ),
                ("computed", J::O(computed)),
            ]),
        ),
        (
            "notes",
            J::A(vec![
                J::S(format!(
                    "Reference: the report's idle test, the fryer holding its oil at an average \
                     {} F in {} F room air at {} V, drawing {} kW. The graded observable is that \
                     rate as energy over {GRADER_WINDOW_S} s, the grid kitchengrade runs the nulls \
                     on when the reference has no trace. The candidate is the day model's mean \
                     electric power over its whole thermostat cycles, over the same {GRADER_WINDOW_S} s.",
                    num(&r.raw, "idle.oil_f"),
                    num(&r.raw, "idle.ambient_f"),
                    num(&r.raw, "idle.test_v"),
                    num(&r.raw, "idle.energy_rate_kw"),
                )),
                s(
                    "Rulers: one run gives no replicate spread. Strict = the precision the report \
                     prints the rate to, 0.01 kW +/- half a unit; loose = 10% of the rate, the \
                     convention the preheat grade uses (the F1361 text was not at hand to check \
                     for a stated idle-rate uncertainty). Both as energy over the grid.",
                ),
                J::S(format!(
                    "Nulls: a fryer held at its set point. The full input at the test voltage, \
                     {full_w:.0} W, at efficiency {eta}, the whole {} lb charge at the canola \
                     card's specific heat at the idle temperature, {cp_oil:.1} J/(kg K), starting \
                     at and held at {:.2} K. The static null and the constant-h null draw nothing \
                     once the oil is at the set point (h is sized as in the preheat grade, so the \
                     full input would flow at the start of a preheat from the idle room air; it \
                     does not enter the energy). The FLDT stub's linear ramp to the set point at \
                     the same rate takes no time, so it charges its one-second floor at full \
                     input. None of them has a standby loss.",
                    num(&r.raw, "appliance.oil_capacity_lb"),
                    r.idle_oil_k
                )),
                s(
                    "elemental_residual_rel is null: the vat's hydrolysis is checked step by \
                     step (C/H/O and mass, fs-ports audit_carried_reactions), which reports \
                     pass or fail, not a residual.",
                ),
            ]),
        ),
    ]);
    (id, request)
}

/// The heavy-load cooking grade: the report's production capacity and cooking-energy efficiency
/// against the day model's fryer cooking the same six loads of frozen fries.
#[allow(clippy::too_many_lines)]
fn build_heavy_request(r: &Reference, preset: &Preset) -> (String, J) {
    let hl = |k: &str| num(&r.raw, &format!("heavy_load.{k}"));
    let (caps, effs) = heavy_replicates(r);
    let p = barometric_pressure_pa(r.elevation_m).expect("ISA pressure");
    let pred = predict_heavy(r, preset, p);
    let id = format!("{}-heavy-load", r.id);
    let to_kg_h = LB_KG;

    // Rulers from the report's four replicates: strict = their U95 (t-distribution), loose = 10% of
    // their mean, the F1521 ceiling the other grades use.
    let rulers = o(vec![
        (
            "production_capacity_kg_h",
            o(vec![
                ("strict_bound", J::N(u95(&caps) * to_kg_h)),
                ("loose_bound", J::N(LOOSE_FRACTION * mean(&caps) * to_kg_h)),
            ]),
        ),
        (
            "cooking_efficiency_pct",
            o(vec![
                ("strict_bound", J::N(u95(&effs))),
                ("loose_bound", J::N(LOOSE_FRACTION * mean(&effs))),
            ]),
        ),
    ]);

    // Null baselines: a cooking-test spreadsheet. One load at a time, the full input at the test
    // voltage at efficiency 1, the load at F1361's specific heat for frozen fries from its initial
    // temperature to the set point, through a constant nucleate-boiling coefficient over the load's
    // fry surface. The FLDT stub's linear duration is the load's sensible heat over the input.
    let cp = hl("fries_cp_btu_lb_f") * BTU_LB_F_J_KG_K;
    let t0 = f_to_k(hl("fries_initial_f"));
    let load_kg = hl("load_lb") * LB_KG;
    let eta = 1.0;
    let full_w = pred.full_input_w;
    let physical_inputs = o(vec![
        ("is_heating", J::B(true)),
        ("initial_temp_k", J::N(t0)),
        ("ambient_or_setpoint_k", J::N(pred.setpoint_k)),
        ("rated_power_w", J::N(full_w)),
        ("static_efficiency", J::N(eta)),
        ("mass_kg", J::N(load_kg)),
        ("specific_heat_j_per_kg_k", J::N(cp)),
        ("const_h_w_per_m2_k", J::N(FRY_H_W_M2_K)),
        ("surface_area_m2", J::N(load_kg * pred.fry_area_m2_kg)),
        ("fldt_carrier_phi", J::N(1.0)),
        ("fldt_decay_k_per_s", J::N(0.0)),
        ("fldt_base_duration_s", J::N(0.0)),
        (
            "fldt_slope_s_per_kg",
            J::N(cp * (pred.setpoint_k - t0) / (full_w * eta)),
        ),
        ("fldt_static_yield_loss_pct", J::N(0.0)),
        ("crew_count", J::I(0)),
        ("turns", J::I(0)),
        ("base_dock_out_min", J::N(0.0)),
    ]);
    let scalars = |kg_s: f64, pct: f64| {
        o(vec![
            ("production_rate_kg_s", J::N(kg_s)),
            ("cooking_efficiency_pct", J::N(pct)),
        ])
    };

    let mut computed: Vec<(String, J)> = pred
        .computed
        .iter()
        .map(|(k, v)| (k.clone(), J::N(*v)))
        .collect();
    computed.push(("site_pressure_pa".into(), J::N(p)));

    let request = o(vec![
        ("schema", s("frankensim-kitchen-grade-request-v1")),
        ("family", s(&r.family)),
        ("scenario_id", s(&id)),
        (
            "scenario_timestamp_utc_s",
            J::I(utc_midnight_s(&r.first_date)),
        ),
        ("qualification_tier", s("KQ1")),
        (
            "holdout_manifest",
            J::S(format!("../manifests/{}.json", r.family)),
        ),
        ("reference_path", J::S(format!("../{}", r.file))),
        ("calibration_used_ids", J::A(vec![])),
        ("physical_inputs", physical_inputs),
        (
            "reference",
            o(vec![(
                "scalars",
                scalars(mean(&caps) * LB_KG / 3_600.0, mean(&effs)),
            )]),
        ),
        (
            "candidate",
            o(vec![(
                "scalars",
                scalars(pred.production_kg_s, pred.efficiency_pct),
            )]),
        ),
        (
            "conservation",
            o(vec![
                ("energy_residual_rel", J::N(pred.energy_residual_rel)),
                ("mass_residual_rel", J::N(pred.mass_residual_rel)),
                ("elemental_residual_rel", J::Null),
                ("kq0_limit", J::N(KQ0_LIMIT)),
            ]),
        ),
        ("rulers", rulers),
        (
            "render_git_sha",
            s("0000000000000000000000000000000000000000"),
        ),
        (
            "model",
            o(vec![
                (
                    "component",
                    s(
                        "fs-cli kitchen_appliance fryer run: the fs-multiphase deep-fryer vat \
                         (fry-zone oil with trace moisture, hydrolysis and venting, over a stably \
                         stratified cold zone, on the janaf-298.15K-formation enthalpy datum) under \
                         an on/off thermostat with a lagged bulb, each basket of fries a \
                         kitchen_food porous body (water, ice, vapour and oil uptake in a \
                         plant-tissue matrix) exchanging heat with the fry-zone oil",
                    ),
                ),
                (
                    "assumptions",
                    J::A(pred.assumptions.iter().map(|a| s(a)).collect()),
                ),
                ("computed", J::O(computed)),
            ]),
        ),
        (
            "notes",
            J::A(vec![
                J::S(format!(
                    "Reference: means of the report's {} heavy-load replicates (pp. 6-7): \
                     production capacity {:.3} lb/h and cooking-energy efficiency {:.3} %, from \
                     {} lb of frozen fries per load cooked to {} % weight loss at a {} F average \
                     oil temperature, {} V, {} F room air. Production capacity is graded as \
                     kg/h, efficiency in percentage points.",
                    caps.len(),
                    mean(&caps),
                    mean(&effs),
                    hl("load_lb"),
                    hl("target_weight_loss_pct"),
                    hl("oil_f"),
                    hl("test_v"),
                    hl("ambient_f"),
                )),
                J::S(format!(
                    "Rulers: strict = the replicate U95 (t-distribution, {} runs), {:.3} lb/h and \
                     {:.3} percentage points, as the report prints them to 0.1; loose = 10% of the \
                     mean, the ASTM F1521 ceiling on a reported result's uncertainty that the \
                     other kitchen grades use.",
                    caps.len(),
                    u95(&caps),
                    u95(&effs)
                )),
                J::S(format!(
                    "Nulls: a cooking-test spreadsheet. The full input at the test voltage, \
                     {full_w:.0} W, at efficiency {eta}, heats one {} lb load at F1361's {} \
                     Btu/(lb F) for frozen fries ({cp:.1} J/(kg K)) from {} F to the {} F set \
                     point, with no water driven off. The static null cooks it at the full input \
                     and drops the next with no recovery; the constant-h null cooks it for one \
                     time constant through {FRY_H_W_M2_K} W/(m^2 K) over the load's {:.3} m^2 of \
                     fry surface and recovers for another; the FLDT stub takes the sensible heat \
                     over the input, plus its 10% recovery stub. Their efficiency is the static \
                     one (the FLDT stub's capped at the sensible heat over its draw).",
                    hl("load_lb"),
                    hl("fries_cp_btu_lb_f"),
                    hl("fries_initial_f"),
                    hl("oil_f"),
                    load_kg * pred.fry_area_m2_kg
                )),
                s(
                    "Conservation: the energy residual is the worst of the vat's audit over the \
                     run, its worst step defect and each basket's food-side first law over its \
                     time in the oil; the mass residual the worse of the vat's and the food \
                     solver's worst step. elemental_residual_rel is null: the vat's hydrolysis is \
                     checked step by step (C/H/O and mass, fs-ports audit_carried_reactions), \
                     which reports pass or fail, not a residual.",
                ),
            ]),
        ),
    ]);
    (id, request)
}

fn json_text(j: &J) -> String {
    let mut out = String::new();
    j.write(&mut out, 0);
    out.push('\n');
    out
}

/// Compare a generated request with the committed one, ignoring `render_git_sha`.
fn same(model: &J, committed: &JsonValue, path: &str, diffs: &mut Vec<String>) {
    match (model, committed) {
        (J::N(a), JsonValue::Number(b)) => {
            if (a - b).abs() > 1.0e-9 * a.abs().max(b.abs()).max(1.0e-300) {
                diffs.push(format!("{path}: model {a:?}, committed {b:?}"));
            }
        }
        (J::I(a), JsonValue::Number(b)) if *a as f64 == *b => {}
        (J::S(a), JsonValue::String(b)) if a == b => {}
        (J::B(a), JsonValue::Bool(b)) if a == b => {}
        (J::Null, JsonValue::Null) => {}
        (J::A(a), JsonValue::Array(b)) if a.len() == b.len() => {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                same(x, y, &format!("{path}[{i}]"), diffs);
            }
        }
        (J::O(a), JsonValue::Object(b)) => {
            let keys: Vec<&String> = a.iter().map(|(k, _)| k).collect();
            for k in b.keys() {
                if !keys.contains(&k) {
                    diffs.push(format!("{path}.{k}: only in the committed request"));
                }
            }
            for (k, v) in a {
                if k == "render_git_sha" {
                    continue;
                }
                match b.get(k) {
                    Some(c) => same(v, c, &format!("{path}.{k}"), diffs),
                    None => diffs.push(format!("{path}.{k}: missing from the committed request")),
                }
            }
        }
        _ => diffs.push(format!("{path}: differs in kind or value")),
    }
}

#[test]
fn f1361_grade_requests_match_the_vat_model() {
    let dir = repo_root().join("data/kitchens/references/astm-f1361");
    let mut refs: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("references directory")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    refs.sort();
    assert!(
        !refs.is_empty(),
        "no F1361 references under {}",
        dir.display()
    );
    let preset = load_preset();
    // Request id -> whether the committed request matches the model.
    let mut graded: BTreeMap<String, bool> = BTreeMap::new();
    let mut stale = Vec::new();
    let requests = refs.iter().flat_map(|path| {
        let r = load_reference(path);
        [
            build_request(&r, &preset),
            build_idle_request(&r, &preset),
            build_heavy_request(&r, &preset),
        ]
    });
    for (id, request) in requests {
        let rendered = json_text(&request);
        assert_wire_oem_clean(&rendered).expect("grade request must stay brand-free");
        let committed_path = dir.join("requests").join(format!("{id}.request.json"));
        let fresh = match kitchen_grade_pin::pin(&dir, &id, &rendered, |committed| {
            let mut diffs = Vec::new();
            same(&request, committed, "", &mut diffs);
            diffs
        }) {
            Ok(Some(diffs)) if diffs.is_empty() => true,
            Ok(Some(diffs)) => {
                stale.push(format!(
                    "{} no longer matches the model:\n{}",
                    committed_path.display(),
                    diffs.join("\n")
                ));
                false
            }
            Ok(None) => false,
            Err(e) => {
                stale.push(e);
                false
            }
        };
        if !fresh {
            println!("--- BEGIN {id}.request.json ---\n{rendered}--- END {id}.request.json ---");
        }
        graded.insert(id, fresh);
    }
    println!("F1361 requests: {graded:?}");
    assert!(
        stale.is_empty(),
        "make these requests and their receipts again (the model's requests are printed above):\n{}",
        stale.join("\n\n")
    );
}

// ---------------------------------------------------------------------------------------------
// Diagnostic: the bubble coefficient replayed from the heavy-load trace
// ---------------------------------------------------------------------------------------------

/// The single fry piece's fixed oil temperature [K].
const PIECE_OIL_K: f64 = 450.0;
/// The single fry piece's second coefficient [W/(m^2 K)], declared on frankensim-jm0o9.1.12.2
/// before the run: the middle of the food-area basis's 460-530.
const PIECE_SECOND_H_W_M2_K: f64 = 500.0;

/// frankensim-jm0o9.1.12.2. The vessel's bubble-agitated immersed coefficient
/// (`effective_immersed_htc_w_m2_k`) replayed from one run of the committed heavy-load procedure:
/// at each step, the fry-zone oil and the fries' in-oil steam of the step before (the one-step
/// lag), j_g = steam / (rho_v A) with rho_v as the vessel computes it, under the vat free-surface
/// area and under the load's fry area. Then one fry piece in fixed oil at two coefficients, the
/// food solver's own rate apart from the appliance. Since frankensim-jm0o9.2.8 the model itself
/// runs the vat convention (on its own oil state, which ages; the replay holds the fresh oil's).
/// The food-area convention stays a labelled sensitivity: nothing from it is adopted, and no
/// measured outcome is read.
#[test]
#[allow(clippy::too_many_lines)]
fn fry_trace_replays_the_bubble_coefficient_under_both_jg_conventions() {
    let path = repo_root()
        .join("data/kitchens/references/astm-f1361")
        .join("f1361-electric-fryer-17kw-50lb.json");
    let r = load_reference(&path);
    let preset = load_preset();
    let p = barometric_pressure_pa(r.elevation_m).expect("ISA pressure");
    let pred = predict_heavy(&r, &preset, p);
    let vat = FryerVat::new(&pred.spec, pred.spec.setpoint_k).expect("fryer vat");
    let free_surface_m2 = vat.vat().config().free_surface_area_m2;
    let food_area_m2 = pred.load_kg * pred.fry_area_m2_kg;
    let h_at = |t_k: f64, j_g: f64| {
        let mut state = vat.state.clone();
        state.t_liq_k = t_k;
        vat.vat().effective_immersed_htc_w_m2_k(&state, 0.0, j_g)
    };
    let set_k = pred.spec.setpoint_k;
    let (h_still, h_saturated) = (h_at(set_k, 0.0), h_at(set_k, 1.0e3));
    println!(
        "case=fry-trace-frame free_surface_m2={free_surface_m2:.4} food_area_m2={food_area_m2:.4} \
         h_no_steam={h_still:.1} h_saturated={h_saturated:.1} steps={}",
        pred.trace_t_s.len()
    );
    let (t, oil, steam) = (
        &pred.trace_t_s,
        &pred.trace_medium_k,
        &pred.trace_vapour_kg_s,
    );
    assert!(t.len() == oil.len() && t.len() == steam.len() && t.len() > 1);
    let mut counted_means = Vec::new();
    for (conv, area_m2) in [("vat", free_surface_m2), ("food", food_area_m2)] {
        let mut per_load = Vec::new();
        for (k, (&drop, &lift)) in pred.drops.iter().zip(&pred.lifts).enumerate() {
            let (mut h_time, mut lo_time, mut hi_time) = (0.0, 0.0, 0.0);
            let (mut time, mut steam_kg, mut peak_jg) = (0.0, 0.0, 0.0_f64);
            for i in 1..t.len() {
                if t[i] <= drop + 1.0e-9 || t[i] > lift + 1.0e-9 {
                    continue;
                }
                let dt = t[i] - t[i - 1];
                let t_oil = oil[i - 1];
                let rho_v = (pred.p_pa * MOLAR_MASS_H2O_KG_MOL
                    / (UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * t_oil))
                    .max(0.05);
                let j_g = steam[i - 1] / (rho_v * area_m2);
                h_time += h_at(t_oil, j_g) * dt;
                lo_time += h_at(t_oil, 0.0) * dt;
                hi_time += h_at(t_oil, 1.0e3) * dt;
                time += dt;
                steam_kg += steam[i] * dt;
                peak_jg = peak_jg.max(j_g);
            }
            assert!(time > 0.0, "load {} has no steps in the oil", k + 1);
            let h_avg = h_time / time;
            println!(
                "case=fry-trace conv={conv} load={} cook_s={time:.0} steam_kg={steam_kg:.4} \
                 peak_jg_m_s={peak_jg:.5} h_avg={h_avg:.1}",
                k + 1
            );
            // Between the same steps' still-oil and saturated-bubbling coefficients (that much
            // holds by construction: j_g is clamped at zero and the bubble factor saturates).
            // What the trace must show is that the load's steam engaged the bubbling: strictly
            // above the still-oil coefficient.
            assert!(
                h_avg >= lo_time / time - 1.0e-9 && h_avg <= hi_time / time + 1.0e-9,
                "{conv} load {}: {h_avg}",
                k + 1
            );
            assert!(
                steam_kg > 0.0 && h_avg > lo_time / time * (1.0 + 1.0e-6),
                "{conv} load {}: steam {steam_kg} kg left h at {h_avg}, the still-oil {}",
                k + 1,
                lo_time / time
            );
            per_load.push(h_avg);
        }
        let counted = mean(&per_load[1..]);
        println!(
            "case=fry-trace conv={conv} h_avg={counted:.1} loads=2..{} all_loads_h_avg={:.1}",
            per_load.len(),
            mean(&per_load)
        );
        counted_means.push(counted);
    }
    // The fry area is several times the vat's free surface, so the same steam bubbles slower.
    assert!(food_area_m2 > free_surface_m2 && counted_means[1] < counted_means[0]);

    let (_, card_text) = find_food_card(&repo_root(), FRY_CARD).expect("fry card");
    let card = FoodCard::parse(FRY_CARD, &card_text).expect("fry card parses");
    let rho = card.get("proximate", "rho_ref_20c").expect("fry density");
    let (radius_m, length_m) = (0.125 * INCH_M, FRY_LENGTH_IN * INCH_M);
    let piece = FoodSpec {
        card,
        family: ClosureFamily::PlantTissue,
        geometry: FoodGeometry::Cylinder { radius_m, length_m },
        n_cells: FRY_CELLS,
    };
    let piece_kg = rho * std::f64::consts::PI * radius_m * radius_m * length_m;
    let t0_k = f_to_k(num(&r.raw, "heavy_load.fries_initial_f"));
    let target = num(&r.raw, "heavy_load.target_weight_loss_pct") / 100.0;
    let mut t30 = Vec::new();
    for h in [FRY_H_W_M2_K, PIECE_SECOND_H_W_M2_K] {
        let mut body = FoodBody::new(&piece, t0_k, piece_kg).expect("fry piece");
        let mut curve = Vec::new();
        let (mut steps, mut prev, mut crossed) = (0_usize, 0.0_f64, f64::NAN);
        with_cx(|cx| {
            while crossed.is_nan() {
                let t_s = steps as f64 * STEP_S;
                assert!(
                    t_s < HEAVY_COOK_LIMIT_S,
                    "the piece at h {h} did not lose {target}"
                );
                let surface = Surface::Oil {
                    t_k: PIECE_OIL_K,
                    h_w_m2_k: h,
                };
                body.step(STEP_S, Boundary::all(surface, p), cx)
                    .expect("fry step");
                steps += 1;
                let loss = body.mass_loss_fraction();
                if loss >= target {
                    crossed = t_s + STEP_S * (target - prev) / (loss - prev);
                }
                if steps % 10 == 0 {
                    curve.push(format!("{:.0}:{loss:.3}", t_s + STEP_S));
                }
                prev = loss;
            }
        });
        println!(
            "case=fry-piece h={h:.0} oil_k={PIECE_OIL_K} t30={crossed:.1} mass_loss_at_s={}",
            curve.join(",")
        );
        t30.push(crossed);
    }
    let ratio = t30[1] / t30[0];
    let elasticity = ratio.ln() / (PIECE_SECOND_H_W_M2_K / FRY_H_W_M2_K).ln();
    println!("case=fry-piece-elasticity t30_ratio={ratio:.3} dln_t30_dln_h={elasticity:.3}");
    // Less heat in, a slower cook.
    assert!(ratio > 1.0 && elasticity < 0.0);
}

// ---------------------------------------------------------------------------------------------
// Diagnostic (frankensim-jm0o9.1.10): the idle day's cold zone, and the declared test condition
// ---------------------------------------------------------------------------------------------

/// Where the diagnostic reads the cold zone [s]: the bead's window.
const COLD_ZONE_WINDOW_S: (f64, f64) = (3_955.0, 10_688.0);

/// The fryer of [`predict_idle`], its set point at `setpoint_k`.
fn idle_spec(r: &Reference, preset: &Preset, setpoint_k: f64) -> FryerSpec {
    FryerSpec {
        rated_w: preset.rated_w,
        element_rated_v: 208.0,
        supply_v: num(&r.raw, "idle.test_v"),
        active_oil_kg: preset.active_kg,
        coldzone_oil_kg: preset.coldzone_kg,
        vat_width_m: r.vat_w_m,
        vat_depth_m: r.vat_d_m,
        vat_height_m: r.vat_h_m,
        setpoint_k,
        frypot_sheet_m: FRYPOT_SHEET_14GA_M,
        thermostat_differential_k: IDLE_DIFFERENTIAL_F / 1.8,
        sensor_tau_s: IDLE_SENSOR_TAU_S,
        oil: OilCardV1::canola_refined(),
    }
}

/// The declared test condition of the idle grade (frankensim-jm0o9.1.10): the set-point offset
/// [K] that brings the model's mean fry-zone oil over the graded whole cycles to the report's
/// average oil temperature, by bisection over +/-10 K, the thermostat otherwise unchanged. It is
/// matched to the report's oil temperature, a test condition; the measured rate is never read.
fn declared_idle_offset_k(r: &Reference, preset: &Preset, p_pa: f64) -> f64 {
    let excess = |offset: f64| {
        let spec = idle_spec(r, preset, r.idle_oil_k + offset);
        idle_day(&spec, r.idle_room_k, p_pa).3 - r.idle_oil_k
    };
    let (mut a, mut b) = (-10.0_f64, 10.0_f64);
    assert!(
        excess(a) < 0.0 && excess(b) > 0.0,
        "{}: +/-10 K does not bracket the report's oil temperature",
        r.id
    );
    for _ in 0..20 {
        let mid = 0.5 * (a + b);
        if excess(mid) > 0.0 {
            b = mid;
        } else {
            a = mid;
        }
    }
    0.5 * (a + b)
}

/// The idle day of [`predict_idle`] at `spec`: the whole-cycle window and, over it, the mean
/// electric power and the mean fry-zone oil temperature.
fn idle_day(spec: &FryerSpec, room_k: f64, p_pa: f64) -> (f64, f64, f64, f64) {
    let day = OperatingDay {
        horizon_s: IDLE_END_S,
        step_s: STEP_S,
        room_k,
        p_pa,
        on: vec![(0.0, IDLE_END_S)],
        setpoints: Vec::new(),
        settings: Vec::new(),
        loads: Vec::new(),
        door_openings: Vec::new(),
        steam: Vec::new(),
        water: Vec::new(),
    };
    let trace =
        with_cx(|cx| run_day(&DayAppliance::Fryer(spec.clone()), &day, cx)).expect("idle day");
    let (start, end, _) = trace
        .whole_cycles(&trace.electric_w, IDLE_SETTLE_S, IDLE_END_S)
        .expect("the thermostat cycles at idle");
    (
        start,
        end,
        trace.mean_over(&trace.electric_w, start, end),
        trace.mean_over(&trace.medium_k, start, end),
    )
}

/// frankensim-jm0o9.1.10: the F1361 idle day's cold zone, and the declared test condition.
///
/// The day is driven step by step through the vat itself with `FryerRun::step`'s thermostat and
/// no food, which reads the cold-zone temperature the day trace does not carry, with the set point
/// at the report's oil temperature. Planted check: its electric power and fry-zone oil equal
/// `run_day`'s, step for step. Then the declared test condition (on the bead before the run): the
/// set point is offset, by bisection, until the model's mean fry-zone oil over the graded window
/// equals the report's average oil temperature (idle.oil_f), the thermostat otherwise unchanged
/// ([`declared_idle_offset_k`]). That matches the report's condition, never the graded rate: the
/// measured rate is not read. The graded prediction runs at the declared condition, checked here.
#[test]
#[allow(clippy::too_many_lines)]
fn idle_cold_zone_and_the_declared_oil_temperature() {
    let dir = repo_root().join("data/kitchens/references/astm-f1361");
    let mut refs: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("references directory")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    refs.sort();
    assert!(!refs.is_empty(), "no F1361 references");
    let preset = load_preset();
    for path in &refs {
        let r = load_reference(path);
        let p = barometric_pressure_pa(r.elevation_m).expect("ISA pressure");
        let spec = idle_spec(&r, &preset, r.idle_oil_k);
        let graded = predict_idle(&r, &preset, p);

        // The replica: the vat stepped as FryerRun::step steps it for an idle day.
        let (mut t_s, mut electric_w, mut oil_k, mut cold_k, mut cz_w) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut ua_w_k = f64::NAN;
        with_cx(|cx| {
            let mut vat = FryerVat::new(&spec, r.idle_room_k).expect("fryer vat");
            ua_w_k = vat.cold_zone_ua_w_k;
            let (full_w, half) = (spec.full_input_w(), 0.5 * spec.thermostat_differential_k);
            let (mut sensor_k, mut heater_on, mut t) = (r.idle_room_k, false, 0.0_f64);
            while t < IDLE_END_S - 1.0e-9 {
                let dt = STEP_S.min(IDLE_END_S - t);
                if sensor_k <= spec.setpoint_k - half {
                    heater_on = true;
                } else if sensor_k >= spec.setpoint_k + half {
                    heater_on = false;
                }
                let heater_w = if heater_on { full_w } else { 0.0 };
                let st = vat
                    .step(
                        dt,
                        heater_w,
                        &[],
                        VatFoodStreams::default(),
                        r.idle_room_k,
                        p,
                        cx,
                    )
                    .expect("vat step");
                assert!(
                    (st.dt_s - dt).abs() <= 1e-12,
                    "the vat shortened an idle step"
                );
                t += dt;
                sensor_k = st.t_liq_after_k
                    + (sensor_k - st.t_liq_after_k) * (-dt / spec.sensor_tau_s).exp();
                t_s.push(t);
                electric_w.push(heater_w);
                oil_k.push(st.t_liq_after_k);
                cold_k.push(st.t_coldzone_after_k);
                cz_w.push(vat.cold_zone_ua_w_k * (st.t_liq_after_k - st.t_coldzone_after_k));
            }
        });
        let day = OperatingDay {
            horizon_s: IDLE_END_S,
            step_s: STEP_S,
            room_k: r.idle_room_k,
            p_pa: p,
            on: vec![(0.0, IDLE_END_S)],
            setpoints: Vec::new(),
            settings: Vec::new(),
            loads: Vec::new(),
            door_openings: Vec::new(),
            steam: Vec::new(),
            water: Vec::new(),
        };
        let trace =
            with_cx(|cx| run_day(&DayAppliance::Fryer(spec.clone()), &day, cx)).expect("idle day");
        assert_eq!(trace.t_s.len(), t_s.len(), "{}: step count", r.id);
        for (i, (a, b)) in trace.electric_w.iter().zip(&electric_w).enumerate() {
            assert!(a.to_bits() == b.to_bits(), "{}: power at step {i}", r.id);
        }
        for (i, (a, b)) in trace.medium_k.iter().zip(&oil_k).enumerate() {
            assert!(a.to_bits() == b.to_bits(), "{}: oil at step {i}", r.id);
        }
        let (start, end, rate_w, mean_oil_k) = idle_day(&spec, r.idle_room_k, p);

        // The cold zone over the bead's window.
        let (w0, w1) = COLD_ZONE_WINDOW_S;
        let in_window: Vec<usize> = (0..t_s.len())
            .filter(|&i| t_s[i] > w0 && t_s[i] <= w1)
            .collect();
        let pick = |v: &[f64]| in_window.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        let (cold, heat) = (pick(&cold_k), pick(&cz_w));
        let n = cold.len() as f64;
        let (lo, hi) = cold
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
                (a.min(x), b.max(x))
            });
        let samples: Vec<String> = in_window
            .iter()
            .filter(|&&i| (t_s[i] - w0).rem_euclid(900.0) < 0.5 * STEP_S)
            .map(|&i| format!("{:.0}:{:.2}", t_s[i], cold_k[i]))
            .collect();
        println!(
            "case=fryer-idle-cold-zone id={} window_s={w0}..{w1} cold_zone_k_min={lo:.2} \
             mean={:.2} max={hi:.2} first={:.2} last={:.2} heat_into_cold_zone_w_mean={:.2} \
             ua_w_k={ua_w_k} samples={}",
            r.id,
            cold.iter().sum::<f64>() / n,
            cold[0],
            cold[cold.len() - 1],
            heat.iter().sum::<f64>() / n,
            samples.join(",")
        );
        assert!(
            lo > r.idle_room_k && hi < r.idle_oil_k,
            "{}: cold zone {lo}..{hi}",
            r.id
        );

        // The declared test condition: the set point offset that brings the mean oil over the
        // graded window to the report's average oil temperature.
        println!(
            "case=fryer-idle-oil id={} setpoint_k={:.3} mean_oil_k={mean_oil_k:.3} \
             report_oil_k={:.3} excess_k={:+.3} rate_w={rate_w:.2} window_s={start:.0}..{end:.0}",
            r.id,
            spec.setpoint_k,
            r.idle_oil_k,
            mean_oil_k - r.idle_oil_k
        );
        let offset = declared_idle_offset_k(&r, &preset, p);
        let declared = idle_spec(&r, &preset, r.idle_oil_k + offset);
        let (_, _, declared_rate_w, declared_oil_k) = idle_day(&declared, r.idle_room_k, p);
        let left = declared_oil_k - r.idle_oil_k;
        println!(
            "case=fryer-idle-declared id={} offset_k={offset:+.4} \
             mean_oil_minus_report_k={left:+.5} rate_w={declared_rate_w:.2} change_w={:+.2}",
            r.id,
            declared_rate_w - rate_w
        );
        assert!(left.abs() < 0.01, "{}: the offset leaves {left} K", r.id);
        assert!(
            declared_rate_w.to_bits() == graded.rate_w.to_bits()
                && graded
                    .computed
                    .contains(&("set_point_k", declared.setpoint_k)),
            "{}: the graded idle ({} W) does not run at the declared condition ({declared_rate_w} \
             W at {} K)",
            r.id,
            graded.rate_w,
            declared.setpoint_k
        );
    }
}
