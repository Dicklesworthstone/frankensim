//! ASTM F1521 range-top heat-up grades, computed from the kitchen component models.
//!
//! The Food Service Technology Center tests a range top by heating 20.0 lb of water in a lidded
//! 20-quart pot from about 70 F to 200 F at full input (ASTM F1521 water heat-up test) and reports
//! each replicate run's time, energy and efficiency. The brand-free references under
//! `data/kitchens/references/astm-f1521/` carry those measurements. For each one, this test runs
//! the matching component model through the same test and builds the `kitchengrade` grade request:
//! the measured and predicted water temperature at the measured mean heat-up time (the one graded
//! observable), the null-baseline inputs, the repeatability ruler from the report's own
//! replicates, the model's energy audit, and the measured and predicted time, energy and
//! efficiency for the record.
//!
//! A reference with a committed request (`requests/<id>.request.json`) must match what the model
//! computes now, number for number (relative 1e-9). The committed receipts in
//! `data/kitchens/grades/<family>/receipt.jsonl` are `kitchengrade grade` runs over those request
//! files, so a model change that moves a prediction fails here until the request and its receipt
//! are made again. For every reference whose request is missing or stale the test prints the
//! request it would write, between `--- BEGIN` and `--- END` lines, and a stale one fails the test
//! once every reference has been rendered
//! (`cargo test -p fs-cli --test kitchen_f1521_grade -- --nocapture`).

mod kitchen_grade_pin;

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_cli::kitchen_appliance::{
    BTU_J, EMISSIVITY_ALUMINIUM_BRIGHT, EMISSIVITY_STAINLESS_POLISHED, GasHob, GasOperatingPoint,
    HeatUp, INCH_M, INDUCTION_FREQUENCY_HZ, INDUCTION_GAP_M, InductionHob, LB_KG, PotLoad,
    commercial_induction_config, heat_up, lid_loss_w, side_loss_w,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_material::gas::{GasSpec, GasState};
use fs_qty::Pressure;
use fs_scenario::kitchen::{
    JsonValue, assert_wire_oem_clean, barometric_pressure_pa, parse_canonical_json,
};
use fs_thermochem::water::if97::If97SaturationPair;

/// One Btu/(lb F) in J/(kg K) (exact, International Table).
const BTU_PER_LB_F_J_PER_KG_K: f64 = 4_186.8;
/// KQ0 conservation ceiling used by every kitchen grade.
const KQ0_LIMIT: f64 = 1.0e-9;
/// Heat-up integration step [s] (Heun / explicit trapezoid on the load enthalpy).
const STEP_S: f64 = fs_cli::kitchen_appliance::HEAT_UP_STEP_S;
/// Two-sided 95% Student t quantiles for 1..=5 degrees of freedom (NIST/SEMATECH e-Handbook of
/// Statistical Methods, Table 1.3.6.7.2), as F1521 uses for its replicate uncertainty.
const T95: [f64; 5] = [12.706, 4.303, 3.182, 2.776, 2.571];
/// ASTM F1521 results reporting: the uncertainty of each reported result must be within 10%.
const F1521_UNCERTAINTY_CEILING: f64 = 0.10;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn f_to_k(f: f64) -> f64 {
    (f - 32.0) / 1.8 + 273.15
}

// ---------------------------------------------------------------------------------------------
// Reading the brand-free reference files
// ---------------------------------------------------------------------------------------------

fn at<'a>(v: &'a JsonValue, path: &str) -> &'a JsonValue {
    let mut cur = v;
    for key in path.split('.') {
        cur = match cur {
            JsonValue::Object(m) => m
                .get(key)
                .unwrap_or_else(|| panic!("reference lacks {path}")),
            _ => panic!("reference {path}: {key} is not inside an object"),
        };
    }
    cur
}

fn num(v: &JsonValue, path: &str) -> f64 {
    match at(v, path) {
        JsonValue::Number(x) => *x,
        other => panic!("reference {path} is not a number: {other:?}"),
    }
}

fn text<'a>(v: &'a JsonValue, path: &str) -> &'a str {
    match at(v, path) {
        JsonValue::String(s) => s,
        other => panic!("reference {path} is not a string: {other:?}"),
    }
}

/// One replicate run of the heat-up test, in SI.
#[derive(Debug, Clone)]
struct Run {
    date: String,
    ambient_k: f64,
    time_s: f64,
    vessel_kg: f64,
    t0_k: f64,
    t1_k: f64,
    energy_j: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Appliance {
    GasOpenTop,
    Induction,
}

struct Reference {
    id: String,
    family: String,
    file: String,
    appliance: Appliance,
    raw: JsonValue,
    runs: Vec<Run>,
    water_kg: f64,
    vessel_cp: f64,
    vessel_d_m: f64,
    vessel_h_m: f64,
    elevation_m: f64,
}

fn load_reference(path: &Path) -> Reference {
    let text_raw =
        fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_wire_oem_clean(&text_raw)
        .unwrap_or_else(|e| panic!("{} must stay brand-free: {e}", path.display()));
    let raw = parse_canonical_json(&text_raw).expect("reference is valid JSON");
    assert_eq!(text(&raw, "schema"), "frankensim-kitchen-reference-v1");
    let appliance = match text(&raw, "family") {
        "gas-ranges-and-woks" => Appliance::GasOpenTop,
        "electric-and-induction-ranges" => Appliance::Induction,
        other => panic!("no F1521 model for family {other}"),
    };
    let JsonValue::Array(items) = at(&raw, "runs") else {
        panic!("runs must be an array")
    };
    let runs = items
        .iter()
        .map(|r| Run {
            date: text(r, "date").to_string(),
            ambient_k: f_to_k(num(r, "ambient_f")),
            time_s: num(r, "time_min") * 60.0,
            vessel_kg: num(r, "vessel_lb") * LB_KG,
            t0_k: f_to_k(num(r, "t_initial_f")),
            t1_k: f_to_k(num(r, "t_final_f")),
            energy_j: match appliance {
                Appliance::GasOpenTop => num(r, "equipment_energy_btu") * BTU_J,
                Appliance::Induction => num(r, "equipment_energy_wh") * 3_600.0,
            },
        })
        .collect::<Vec<_>>();
    assert!(
        (3..=T95.len() + 1).contains(&runs.len()),
        "F1521 requires at least three replicate runs (the t table here covers up to {})",
        T95.len() + 1
    );
    let water_kg = num(&raw, "load.water_lb") * LB_KG;
    let vessel_cp = num(&raw, "vessel.cp_btu_lb_f") * BTU_PER_LB_F_J_PER_KG_K;
    // Each run's F1521 efficiency, recomputed from its own numbers, must match the one the report
    // prints (to 0.1 percentage point): a check on the transcription and on the unit handling.
    for (i, (run, item)) in runs.iter().zip(items).enumerate() {
        let eff = (water_kg * BTU_PER_LB_F_J_PER_KG_K + run.vessel_kg * vessel_cp)
            * (run.t1_k - run.t0_k)
            / run.energy_j;
        let printed = num(item, "efficiency_pct");
        assert!(
            (100.0 * eff - printed).abs() <= 0.1,
            "{} run {}: recomputed F1521 efficiency {:.3}% against the report's {printed}%",
            path.display(),
            i + 1,
            100.0 * eff
        );
    }
    Reference {
        id: text(&raw, "id").to_string(),
        family: text(&raw, "family").to_string(),
        file: path.file_name().unwrap().to_string_lossy().into_owned(),
        appliance,
        water_kg,
        vessel_cp,
        vessel_d_m: num(&raw, "vessel.diameter_in") * INCH_M,
        vessel_h_m: num(&raw, "vessel.height_in") * INCH_M,
        elevation_m: num(&raw, "site.elevation_m"),
        raw,
        runs,
    }
}

/// The input rate the report measured at full input [W] (gas: at the higher heating value). The
/// model is driven at it and the null baselines get the same rate: kitchengrade grades both on
/// the same scenario inputs.
fn measured_input_w(r: &Reference) -> f64 {
    match r.appliance {
        Appliance::GasOpenTop => num(&r.raw, "appliance.measured_input_btu_h") * BTU_J / 3_600.0,
        Appliance::Induction => num(&r.raw, "appliance.measured_input_kw") * 1_000.0,
    }
}

fn mean(xs: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = xs.collect();
    v.iter().sum::<f64>() / v.len() as f64
}

/// F1521 replicate uncertainty `U95 = t(0.975, n-1) s / sqrt(n)`.
fn u95(xs: &[f64]) -> f64 {
    let n = xs.len();
    let m = xs.iter().sum::<f64>() / n as f64;
    let s = (xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1) as f64).sqrt();
    T95[n - 2] * s / (n as f64).sqrt()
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
// Appliance models
// ---------------------------------------------------------------------------------------------

/// What one model run predicts, plus the numbers that explain it.
struct Prediction {
    heat_up: HeatUp,
    energy_j: f64,
    elemental_residual_rel: Option<f64>,
    component: &'static str,
    assumptions: Vec<String>,
    computed: Vec<(&'static str, f64)>,
}

fn predict_gas(
    r: &Reference,
    load: &PotLoad,
    room_k: f64,
    target_k: f64,
    sample_s: f64,
) -> Prediction {
    let p = load.p_pa;
    // Methane's LHV from the model, and HHV = LHV + water formed x IF97 latent heat at 25 C.
    // The burner fires at the report's measured input rate (HHV) at the site's pressure; the
    // fixed-orifice law scales the sea-level rating by sqrt((p + dp_reg) / (p_sea + dp_reg)),
    // and `GasHob::open_top` inverts it.
    let measured_hhv_w = measured_input_w(r);
    let wetted_m = load
        .wetted_wall_m(r.vessel_d_m, r.vessel_h_m)
        .expect("wetted wall height");
    let hob = GasHob::open_top(r.vessel_d_m, measured_hhv_w, load.t_start_k, p)
        .expect("open-top burner")
        .with_wetted_wall(wetted_m)
        .expect("wetted side wall");
    let (hhv_over_lhv, firing_lhv_w) = (hob.hhv_over_lhv, hob.firing_lhv_w);
    let cfg = &hob.cfg;

    let (mut max_elemental, mut max_enthalpy, mut lid_below) = (0.0_f64, 0.0_f64, 0usize);
    let mut trace_ops: Vec<(f64, f64, f64, f64)> = Vec::new();
    let heat_up = heat_up(
        load,
        target_k,
        sample_s,
        |t| {
            let op = hob.operating_point(t, 1.0, p)?;
            assert!(
                (op.firing_rate_lhv_w / firing_lhv_w - 1.0).abs() < 1.0e-12,
                "burner must fire at the measured input"
            );
            max_elemental = max_elemental.max(op.elemental_residual_rel);
            max_enthalpy = max_enthalpy.max(op.enthalpy_residual_rel);
            trace_ops.push((
                op.bottom_heat_w,
                op.side_wall_heat_w,
                op.rim_exhaust_temp_k,
                op.exhaust_temp_k,
            ));
            Ok(op.pan_heat_w)
        },
        |t| {
            lid_loss_w(
                t,
                room_k,
                r.vessel_d_m,
                EMISSIVITY_ALUMINIUM_BRIGHT,
                p,
                &mut lid_below,
            )
        },
    )
    .expect("gas heat-up");
    let (first, last) = (trace_ops[0], trace_ops[trace_ops.len() - 1]);
    let lid_end = lid_loss_w(
        target_k,
        room_k,
        r.vessel_d_m,
        EMISSIVITY_ALUMINIUM_BRIGHT,
        p,
        &mut 0,
    )
    .expect("lid loss");
    let energy_j = measured_hhv_w * heat_up.time_to_target_s;
    let mut out = Prediction {
        energy_j,
        elemental_residual_rel: Some(max_elemental),
        component: "fs-gas burner: GRI-Mech 3.0 equilibrium flame, impinging-jet convection and \
                    WSGGM gas radiation into the pot bottom, plus laminar flat-plate exhaust film \
                    along the wetted pot side wall",
        assumptions: vec![
            "The fuel is pure methane (the model's natural-gas slot); HHV/LHV from methane \
             stoichiometry and the IF97 latent heat of water at 25 C."
                .into(),
            format!(
                "Burner geometry is the commercial open-top preset ({:.0} mm grate gap, {:.0} mm \
                 burner radius, {:.0} mm^2 of port area, equivalence ratio {}, {:.0}% primary air, \
                 pot-bottom emissivity {}); the report does not measure it.",
                cfg.standoff_gap_m * 1.0e3,
                cfg.burner_radius_m * 1.0e3,
                cfg.port_total_area_m2 * 1.0e6,
                cfg.design_equivalence_ratio,
                cfg.primary_air_fraction * 100.0,
                cfg.pan_emissivity
            ),
            format!(
                "The burner fires at the report's measured input rate, and the predicted energy is \
                 that rate times the predicted heat-up time; the standing pilot's {} Btu/h is \
                 neither fired nor added.",
                num(&r.raw, "appliance.standing_pilot_btu_h")
            ),
            "Water and pot share one temperature, and the pot bottom is at that temperature \
             (the lumped pot of the F1521 efficiency formula)."
                .into(),
            "Exhaust leaving the pot bottom rim sweeps the wetted pot side wall (height from IF97 \
             liquid water volume, capped at the pot height) at rim speed m / (rho pi D gap) under \
             the fs-convection flat-plate laminar average card (Z. Angew. Math. Mech. 1921) with \
             USSA 1976 dry-air film properties and single-stream NTU cooling, debiting exact JANAF \
             exhaust enthalpy (frankensim-jm0o9.2.16)."
                .into(),
            format!(
                "The lid loses heat to room air by natural convection (ASHRAE horizontal-plate \
                 cards) and radiation (bright aluminium, emissivity {EMISSIVITY_ALUMINIUM_BRIGHT})."
            ),
        ],
        computed: vec![
            ("hhv_over_lhv", hhv_over_lhv),
            ("firing_rate_lhv_w", firing_lhv_w),
            ("measured_input_hhv_w", measured_hhv_w),
            ("wetted_wall_m", wetted_m),
            ("bottom_heat_w_at_start", first.0),
            ("bottom_heat_w_at_end", last.0),
            ("side_wall_heat_w_at_start", first.1),
            ("side_wall_heat_w_at_end", last.1),
            ("rim_exhaust_temp_k_at_start", first.2),
            ("rim_exhaust_temp_k_at_end", last.2),
            ("exhaust_temp_k_at_start", first.3),
            ("exhaust_temp_k_at_end", last.3),
            ("lid_loss_w_at_target", lid_end),
            ("lid_evaluations_below_correlation_range", lid_below as f64),
            ("burner_max_relative_enthalpy_residual", max_enthalpy),
        ],
        heat_up,
    };
    out.heat_up.energy_residual_rel = out.heat_up.energy_residual_rel.max(max_enthalpy);
    out
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 1521,
            kernel_id: 1521,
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

fn predict_induction(
    r: &Reference,
    load: &PotLoad,
    room_k: f64,
    target_k: f64,
    sample_s: f64,
) -> Prediction {
    let p = load.p_pa;
    let input_w = measured_input_w(r);
    let supply_v = num(&r.raw, "appliance.supply_v");
    let config = commercial_induction_config(r.vessel_d_m);
    let coil_preset = format!(
        "The hob is the coil component's {:.1} kW commercial preset ({:.0} mm outer and {:.0} mm \
         inner winding diameter, {} turns, {} ohm AC resistance at 20 C, inverter efficiency {}), \
         commanded at the report's measured {} kW input; the report does not describe the coil. \
         The component's own tests keep its coupling efficiency inside 84-90%, the typical band \
         for induction ranges in the FSTC application guide, so this grade tests the heat-up \
         around that coupling rather than the coupling itself.",
        config.rated_power_w / 1.0e3,
        config.coil_outer_diameter_m * 1.0e3,
        config.coil_inner_diameter_m * 1.0e3,
        config.coil_turns,
        config.coil_ac_resistance_ref_ohm,
        config.inverter_efficiency,
        input_w / 1.0e3
    );
    let cookware_preset = format!(
        "The pot base is the component's tri-ply induction stainless preset, layers from the coil \
         side up {}; the report says only stainless steel.",
        config
            .cookware
            .layers
            .iter()
            .map(|l| format!(
                "{:.1} mm (mu_r {})",
                l.thickness_m * 1.0e3,
                l.mu_r_zero_field
            ))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let mut hob = InductionHob::new(config, room_k, supply_v).expect("induction coil preset");
    // Per committed step: electrical input [W], heat into the pot [W], coupling efficiency.
    let mut steps: Vec<(f64, f64, f64)> = Vec::new();
    let mut max_coil_imbalance = 0.0_f64;
    let (mut side_below, mut lid_below) = (0usize, 0usize);
    let eps = EMISSIVITY_STAINLESS_POLISHED;
    let (d, h) = (r.vessel_d_m, r.vessel_h_m);

    let heat_up = heat_up(
        load,
        target_k,
        sample_s,
        |t| {
            let st = with_cx(|cx| hob.step(STEP_S, t, input_w, room_k, cx))?;
            let scale = (STEP_S * st.elec_w).max(1.0);
            max_coil_imbalance = max_coil_imbalance.max(
                (STEP_S * st.elec_w - (STEP_S * (st.pan_w + st.ambient_w) + st.stored_change_j))
                    .abs()
                    / scale,
            );
            steps.push((st.elec_w, st.pan_w, st.coupling));
            Ok(st.pan_w)
        },
        |t| {
            Ok(side_loss_w(t, room_k, d, h, eps, p, &mut side_below)?
                + lid_loss_w(t, room_k, d, eps, p, &mut lid_below)?)
        },
    )
    .expect("induction heat-up");
    // Electrical energy up to the crossing: whole steps, then the crossing step's fraction.
    let t_cross = heat_up.time_to_target_s;
    let energy_j: f64 = steps
        .iter()
        .enumerate()
        .map(|(k, &(elec_w, _, _))| elec_w * (t_cross - k as f64 * STEP_S).clamp(0.0, STEP_S))
        .sum();
    let (first, last) = (steps[0], steps[steps.len() - 1]);
    let mut out = Prediction {
        energy_j,
        elemental_residual_rel: None,
        component: "fs-em induction coil: 2-D planar eddy-current solve with multilayer \
                    skin-depth surface impedance, temperature-dependent conductivity and \
                    permeability, and the coil's own thermal state",
        assumptions: vec![
            coil_preset,
            cookware_preset,
            format!(
                "The inverter drives at {} kHz across a {} mm glass-and-air gap; the report states \
                 neither.",
                INDUCTION_FREQUENCY_HZ / 1.0e3,
                INDUCTION_GAP_M * 1.0e3
            ),
            "Water and pot share one temperature, which is also the pot base temperature the coil \
             sees (the lumped pot of the F1521 efficiency formula)."
                .into(),
            format!(
                "The side wall and lid lose heat to room air by natural convection (Churchill-Chu \
                 vertical plate; ASHRAE horizontal-plate cards) and radiation (polished stainless, \
                 emissivity {EMISSIVITY_STAINLESS_POLISHED}); the pot base outside the coil rests \
                 on glass treated as adiabatic."
            ),
            "The coil starts at room temperature and warms by its own losses through the \
             component's forced-cooling conductance."
                .into(),
        ],
        computed: vec![
            ("electrical_input_w_at_start", first.0),
            ("pot_heat_w_at_start", first.1),
            ("pot_heat_w_at_end", last.1),
            ("coupling_efficiency_at_start", first.2),
            ("coupling_efficiency_at_end", last.2),
            ("coil_temp_k_at_end", hob.state.coil_temp_k),
            ("skin_depth_m_at_end", hob.state.last_skin_depth_m),
            (
                "reflected_resistance_ohm_at_end",
                hob.state.last_reflected_resistance_ohm,
            ),
            ("side_and_lid_loss_w_at_target", {
                let (mut a, mut b) = (0, 0);
                side_loss_w(target_k, room_k, d, h, eps, p, &mut a).expect("side loss")
                    + lid_loss_w(target_k, room_k, d, eps, p, &mut b).expect("lid loss")
            }),
            (
                "side_evaluations_below_correlation_range",
                side_below as f64,
            ),
            ("lid_evaluations_below_correlation_range", lid_below as f64),
            ("coil_max_relative_energy_imbalance", max_coil_imbalance),
        ],
        heat_up,
    };
    out.heat_up.energy_residual_rel = out.heat_up.energy_residual_rel.max(max_coil_imbalance);
    out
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

/// Rule for the three null baselines: each is the spreadsheet one would build from the test's
/// input rate (the one the model is driven at, see `measured_input_w`) and the published typical
/// F1521 efficiency of the appliance type (the band's midpoint), never this report's result. The
/// bands are the kitchen V&V registry's F1521 rows. (The electric family's status file declares
/// only the radiant-element band, which is not an induction hob's.)
fn null_efficiency(appliance: Appliance) -> (f64, String) {
    let case = match appliance {
        Appliance::GasOpenTop => "kitchen-astm-f1521-gas-open-top-eff",
        Appliance::Induction => "kitchen-astm-f1521-induction-eff",
    };
    let rel = "data/vv-corpus/kitchen/kitchen-v1.tsv";
    let tsv = fs::read_to_string(repo_root().join(rel)).expect("kitchen V&V registry");
    let mut lines = tsv.lines();
    let header: Vec<&str> = lines.next().expect("registry header").split('\t').collect();
    let col = |name: &str| {
        header
            .iter()
            .position(|h| *h == name)
            .unwrap_or_else(|| panic!("{rel} has no {name} column"))
    };
    let (c_id, c_value, c_acceptance) =
        (col("case_id"), col("reference_value_si"), col("acceptance"));
    let row: Vec<&str> = lines
        .map(|l| l.split('\t').collect::<Vec<_>>())
        .find(|row| row.get(c_id) == Some(&case))
        .unwrap_or_else(|| panic!("{rel} has no {case} row"));
    let value: f64 = row[c_value]
        .parse()
        .unwrap_or_else(|_| panic!("{rel} {case}: value {:?}", row[c_value]));
    let band = row[c_acceptance]
        .strip_prefix("interval=")
        .unwrap_or_else(|| panic!("{rel} {case}: acceptance {:?}", row[c_acceptance]));
    let (lo, hi) = band
        .split_once('-')
        .and_then(|(a, b)| Some((a.parse::<f64>().ok()?, b.parse::<f64>().ok()?)))
        .unwrap_or_else(|| panic!("{rel} {case}: band {band:?}"));
    assert!(
        (value - 0.5 * (lo + hi)).abs() < 1.0e-12,
        "{rel} {case}: value {value} is not the midpoint of {band}"
    );
    (value, format!("{rel} {case}, band {band}"))
}

fn build_request(r: &Reference) -> (String, J) {
    let n = r.runs.len();
    let t_mean = mean(r.runs.iter().map(|x| x.time_s));
    let t0 = mean(r.runs.iter().map(|x| x.t0_k));
    let t1 = mean(r.runs.iter().map(|x| x.t1_k));
    let room = mean(r.runs.iter().map(|x| x.ambient_k));
    let vessel = mean(r.runs.iter().map(|x| x.vessel_kg));
    let e_mean = mean(r.runs.iter().map(|x| x.energy_j));
    let p = barometric_pressure_pa(r.elevation_m).expect("ISA pressure");
    let load = PotLoad::new(p, r.water_kg, vessel, r.vessel_cp, t0).expect("lumped pot");

    let pred = match r.appliance {
        Appliance::GasOpenTop => predict_gas(r, &load, room, t1, t_mean),
        Appliance::Induction => predict_induction(r, &load, room, t1, t_mean),
    };

    // The one graded observable is the trace: the water temperature at the measured mean
    // heat-up time. Rulers from the report's own replicates (strict) and F1521's 10% ceiling
    // (loose) on that time, as a temperature: the two-point trace's RMSE is |dT_end| / sqrt(2),
    // and dT_end ~ heating rate x time error.
    let times: Vec<f64> = r.runs.iter().map(|x| x.time_s).collect();
    let rate_k_s = (t1 - t0) / t_mean;
    let rulers = o(vec![(
        "core_rmse_c",
        o(vec![
            ("strict_bound", J::N(rate_k_s * u95(&times) / 2f64.sqrt())),
            (
                "loose_bound",
                J::N(rate_k_s * F1521_UNCERTAINTY_CEILING * t_mean / 2f64.sqrt()),
            ),
        ]),
    )]);

    // Null-baseline inputs (see null_efficiency): the same input rate the model is driven at,
    // and F1521's own specific heats.
    let (eta, eta_source) = null_efficiency(r.appliance);
    let input_w = measured_input_w(r);
    let nameplate_w = match r.appliance {
        Appliance::GasOpenTop => num(&r.raw, "appliance.rated_input_btu_h") * BTU_J / 3_600.0,
        Appliance::Induction => num(&r.raw, "appliance.rated_input_kw") * 1_000.0,
    };
    let mass = r.water_kg + vessel;
    let cp_mix = (r.water_kg * BTU_PER_LB_F_J_PER_KG_K + vessel * r.vessel_cp) / mass;
    let boil_k = If97SaturationPair::at_pressure(Pressure::new(p))
        .expect("IF97 saturation")
        .temperature()
        .value();
    let net_w = input_w * eta;
    let bottom_area = PI * r.vessel_d_m * r.vessel_d_m / 4.0;
    let physical_inputs = o(vec![
        ("is_heating", J::B(true)),
        ("initial_temp_k", J::N(t0)),
        ("ambient_or_setpoint_k", J::N(boil_k)),
        ("rated_power_w", J::N(input_w)),
        ("static_efficiency", J::N(eta)),
        ("mass_kg", J::N(mass)),
        ("specific_heat_j_per_kg_k", J::N(cp_mix)),
        (
            "const_h_w_per_m2_k",
            J::N(net_w / (boil_k - t0) / bottom_area),
        ),
        ("surface_area_m2", J::N(bottom_area)),
        ("fldt_carrier_phi", J::N(1.0)),
        ("fldt_decay_k_per_s", J::N(0.0)),
        ("fldt_base_duration_s", J::N(0.0)),
        ("fldt_slope_s_per_kg", J::N(cp_mix * (boil_k - t0) / net_w)),
        ("fldt_static_yield_loss_pct", J::N(0.0)),
        ("crew_count", J::I(0)),
        ("turns", J::I(0)),
        ("base_dock_out_min", J::N(0.0)),
    ]);

    let trace = |label: &str, end_k: f64| {
        o(vec![
            ("label", s(label)),
            ("timestamps_s", J::A(vec![J::N(0.0), J::N(t_mean)])),
            ("values", J::A(vec![J::N(t0), J::N(end_k)])),
            ("unit", s("K")),
        ])
    };
    let f1521_eff = |energy_j: f64| {
        (r.water_kg * BTU_PER_LB_F_J_PER_KG_K + vessel * r.vessel_cp) * (t1 - t0) / energy_j
    };
    let mut computed: Vec<(String, J)> = pred
        .computed
        .iter()
        .map(|(k, v)| (k.to_string(), J::N(*v)))
        .collect();
    computed.push(("site_pressure_pa".into(), J::N(p)));
    computed.push(("measured_mean_time_s".into(), J::N(t_mean)));
    computed.push((
        "predicted_time_s".into(),
        J::N(pred.heat_up.time_to_target_s),
    ));
    computed.push(("measured_mean_energy_j".into(), J::N(e_mean)));
    computed.push(("predicted_energy_j".into(), J::N(pred.energy_j)));
    computed.push(("measured_f1521_efficiency".into(), J::N(f1521_eff(e_mean))));
    computed.push((
        "predicted_f1521_efficiency".into(),
        J::N(f1521_eff(pred.energy_j)),
    ));

    let first_date = r.runs.iter().map(|x| x.date.as_str()).min().unwrap();
    let request = o(vec![
        ("schema", s("frankensim-kitchen-grade-request-v1")),
        ("family", s(&r.family)),
        ("scenario_id", s(&r.id)),
        ("scenario_timestamp_utc_s", J::I(utc_midnight_s(first_date))),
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
                ("core_temp_k", trace("measured mean water temperature", t1)),
                ("scalars", o(vec![])),
            ]),
        ),
        (
            "candidate",
            o(vec![
                (
                    "core_temp_k",
                    trace("model water temperature", pred.heat_up.temp_at_sample_k),
                ),
                ("scalars", o(vec![])),
            ]),
        ),
        (
            "conservation",
            o(vec![
                (
                    "energy_residual_rel",
                    J::N(pred.heat_up.energy_residual_rel),
                ),
                ("mass_residual_rel", J::N(0.0)),
                (
                    "elemental_residual_rel",
                    pred.elemental_residual_rel.map_or(J::Null, J::N),
                ),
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
                ("component", s(pred.component)),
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
                    "Reference: means of the report's {n} replicate runs. The one graded \
                     observable is the trace: the measured start and end water temperature at the \
                     mean heat-up time, against the model's water temperature at that time. It \
                     carries the heat-up time error (and, at a constant input rate, the energy \
                     error, energy being input x time). Time and energy are not graded as \
                     scalars: no null baseline predicts a heat-up time (the nameplate \
                     spreadsheet's recovery time is 0 s), and the nulls run on the reference's \
                     timestamps, so their energy is input x the measured time. Either scalar \
                     would hand one side the answer. model.computed gives the measured and \
                     predicted time, energy and F1521 efficiency."
                )),
                s(
                    "Rulers: strict = the report's replicate U95 (t-distribution) on the heat-up \
                   time; loose = the F1521 10% ceiling on a reported result's uncertainty. Each \
                   is turned into a temperature by the mean heating rate, over sqrt(2) for the \
                   two-point RMSE.",
                ),
                J::S(format!(
                    "Nulls: net heat = the report's measured input rate, {:.0} W (nameplate {:.0} \
                     W; the model is driven at the same rate, so both sides run on the same \
                     scenario inputs), times {eta} ({eta_source}). The static null applies it \
                     until boiling; the constant-h null sizes h so it flows at the start toward \
                     boiling; the FLDT stub ramps linearly to boiling at the same rate. F1521 \
                     specific heats.",
                    input_w, nameplate_w
                )),
                s(
                    "mass_residual_rel is 0: the lidded load's mass is constant in this model, \
                   which does not evaporate water.",
                ),
            ]),
        ),
    ]);
    (r.id.clone(), request)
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
fn f1521_grade_requests_match_the_component_models() {
    let dir = repo_root().join("data/kitchens/references/astm-f1521");
    let mut refs: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("references directory")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    refs.sort();
    assert!(
        !refs.is_empty(),
        "no F1521 references under {}",
        dir.display()
    );
    // Request id -> whether the committed request matches the model.
    let mut graded: BTreeMap<String, bool> = BTreeMap::new();
    let mut stale = Vec::new();
    for path in refs {
        let r = load_reference(&path);
        let (id, request) = build_request(&r);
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
    println!("F1521 requests: {graded:?}");
    assert!(
        stale.is_empty(),
        "make these requests and their receipts again (the model's requests are printed above):\n{}",
        stale.join("\n\n")
    );
}

// ---------------------------------------------------------------------------------------------
// Diagnostic: the gas open top's side wall, grate and grate gap (frankensim-jm0o9.1.12.5)
// ---------------------------------------------------------------------------------------------

/// Standard gravity [m/s^2].
const G_M_S2: f64 = 9.806_65;
/// Grate gaps for the bottom-heat sensitivity [m], declared on frankensim-jm0o9.1.12.5 before
/// the run: the ends and the standard height of the 7-48 mm load-height range a gas standard
/// allowed the cooktop burner studied in Combustion Science and Technology (1994), and the
/// preset's 38 mm. That burner is a domestic one; it is the only independent range found.
const GAP_SWEEP_M: [f64; 4] = [0.007, 0.018, 0.038, 0.048];
/// Grate inputs for the conduction bound, declared before the run as generous values, not
/// measurements: fingers under the pot; each finger's length in the hot stream, width and
/// exposed perimeter [m]; its tip's contact area on the pot [m^2]; a dry metal contact
/// conductance [W/(m^2 K)]; the gas speed across a finger [m/s]; and the hottest gas a finger
/// can see [K] (methane's adiabatic flame at the preset's 0.72 equivalence ratio, rounded up).
const GRATE_FINGERS: f64 = 6.0;
const GRATE_FINGER_LENGTH_M: f64 = 0.12;
const GRATE_FINGER_WIDTH_M: f64 = 0.015;
const GRATE_FINGER_PERIMETER_M: f64 = 0.045;
const GRATE_TIP_AREA_M2: f64 = 1.5e-4;
const GRATE_CONTACT_W_M2_K: f64 = 3_000.0;
const GRATE_GAS_SPEED_M_S: f64 = 2.0;
const GRATE_GAS_MAX_K: f64 = 1_900.0;

/// Dry air (the US Standard Atmosphere 1976 card) standing in for the exhaust at `t_k`.
fn exhaust_gas(t_k: f64, p_pa: f64) -> GasState {
    GasState::try_new(&GasSpec::dry_air_ussa1976(), t_k, p_pa).expect("air properties")
}

/// Heat the burner exhaust could give a pot side wall of diameter `d_m` and height `h_m` at
/// `wall_k` [W] under four convection laws, and the exhaust's whole sensible heat above the
/// wall temperature: `[forced, natural, mixed assisting, mixed opposing, available]`.
/// - Forced: the exhaust leaves the gap at the rim at `m / (rho pi D gap)` and is taken to turn
///   up and sweep the wall at that speed; laminar flat plate, mean Nu = 0.664 Re^1/2 Pr^1/3.
/// - Natural: the vertical-plate correlation of Int. J. Heat Mass Transfer (1975) over the
///   whole Rayleigh range, on the gas-to-wall temperature difference.
/// - Mixed: Nu^3 = Nu_F^3 + Nu_N^3 (assisting) or |Nu_F^3 - Nu_N^3| (opposing; gas cooled at
///   the wall sinks against the upward stream).
///
/// Each h becomes heat through the stream's own cooling, Q = m cp (T_in - T_wall)
/// (1 - exp(-h A / (m cp))). Gas properties: dry air at the film temperature.
fn side_wall_w(
    op: &GasOperatingPoint,
    wall_k: f64,
    d_m: f64,
    h_m: f64,
    gap_m: f64,
    p_pa: f64,
) -> [f64; 5] {
    let t_in = op.exhaust_temp_k;
    if t_in <= wall_k {
        return [0.0; 5];
    }
    let film = 0.5 * (t_in + wall_k);
    let g = exhaust_gas(film, p_pa);
    let (rho, mu, k, cp, pr) = (
        g.density,
        g.dynamic_viscosity,
        g.thermal_conductivity,
        g.specific_heat_cp,
        g.prandtl,
    );
    let m = op.exhaust_kg_s;
    let u = m / (rho * PI * d_m * gap_m);
    let re = rho * u * h_m / mu;
    let nu_f = 0.664 * re.sqrt() * pr.cbrt();
    let ra = G_M_S2 / film * (t_in - wall_k) * h_m.powi(3) * rho * rho * cp / (mu * k);
    let nu_n = (0.825
        + 0.387 * ra.powf(1.0 / 6.0) / (1.0 + (0.492 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0))
    .powi(2);
    let assisting = (nu_f.powi(3) + nu_n.powi(3)).cbrt();
    let opposing = (nu_f.powi(3) - nu_n.powi(3)).abs().cbrt();
    let available = m * cp * (t_in - wall_k);
    let area = PI * d_m * h_m;
    let q = |nu: f64| available * (1.0 - (-(nu * k / h_m) * area / (m * cp)).exp());
    [q(nu_f), q(nu_n), q(assisting), q(opposing), available]
}

/// The grate's conduction into the pot bottom at `pot_k`, bounded twice from the declared grate
/// inputs: the fingers take no more heat from the gas than crossflow convection from the
/// hottest gas gives fingers held at the pot temperature (a cylinder in crossflow, the
/// correlation of J. Heat Transfer (1977), on the finger width), and pass no more through
/// their tips than the contact conductance carries across that same difference. The smaller,
/// times the share of the firing that leaves as exhaust (heat the grate takes from gas that
/// would have reached the pot bottom anyway is not new heat): `[gas side, contact, net bound]`.
fn grate_bound_w(op: &GasOperatingPoint, pot_k: f64, p_pa: f64) -> [f64; 3] {
    let dt = GRATE_GAS_MAX_K - pot_k;
    let g = exhaust_gas(0.5 * (GRATE_GAS_MAX_K + pot_k), p_pa);
    let (re, pr) = (
        g.density * GRATE_GAS_SPEED_M_S * GRATE_FINGER_WIDTH_M / g.dynamic_viscosity,
        g.prandtl,
    );
    let nu = 0.3
        + 0.62 * re.sqrt() * pr.cbrt() / (1.0 + (0.4 / pr).powf(2.0 / 3.0)).powf(0.25)
            * (1.0 + (re / 282_000.0).powf(5.0 / 8.0)).powf(0.8);
    let h = nu * g.thermal_conductivity / GRATE_FINGER_WIDTH_M;
    let gas_side = h * GRATE_FINGERS * GRATE_FINGER_LENGTH_M * GRATE_FINGER_PERIMETER_M * dt;
    let contact = GRATE_FINGERS * GRATE_TIP_AREA_M2 * GRATE_CONTACT_W_M2_K * dt;
    let exhaust_share = 1.0 - op.pan_heat_w / op.firing_rate_lhv_w;
    [gas_side, contact, gas_side.min(contact) * exhaust_share]
}

/// The time mean of `f(op, T)` over a heat-up's steps up to `end_s` [s] (the last step counted
/// for its part before `end_s`).
fn window_mean(
    steps: &[(f64, GasOperatingPoint)],
    end_s: f64,
    f: impl Fn(&GasOperatingPoint, f64) -> f64,
) -> f64 {
    steps
        .iter()
        .enumerate()
        .map(|(k, (t, op))| f(op, *t) * (end_s - k as f64 * STEP_S).clamp(0.0, STEP_S))
        .sum::<f64>()
        / end_s
}

/// frankensim-jm0o9.1.12.5, a diagnostic. Along the gas open top's own heat-up (the graded model,
/// unchanged): the heat its exhaust could give the pot's side wall under four convection laws,
/// on the wetted wall and on the whole wall; the heat-up time with the declared primary
/// estimate (forced, wetted wall) added and every other flux as the model has it; a bound on
/// the grate's conduction; and the bottom heat and heat-up time at the declared grate gaps.
/// Nothing is adopted into the graded model, and no measured time is read or printed.
#[test]
#[allow(clippy::too_many_lines)]
fn gas_open_top_side_wall_grate_and_gap_bounds() {
    let dir = repo_root().join("data/kitchens/references/astm-f1521");
    let mut refs: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("references directory")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    refs.sort();
    let r = refs
        .iter()
        .map(|path| load_reference(path))
        .find(|r| r.appliance == Appliance::GasOpenTop)
        .expect("a gas open-top reference");
    let t0 = mean(r.runs.iter().map(|x| x.t0_k));
    let t1 = mean(r.runs.iter().map(|x| x.t1_k));
    let room = mean(r.runs.iter().map(|x| x.ambient_k));
    let vessel = mean(r.runs.iter().map(|x| x.vessel_kg));
    let p = barometric_pressure_pa(r.elevation_m).expect("ISA pressure");
    let load = PotLoad::new(p, r.water_kg, vessel, r.vessel_cp, t0).expect("lumped pot");
    let input_w = measured_input_w(&r);
    let d = r.vessel_d_m;
    // Water at 1000 kg/m^3 in a straight-sided pot.
    let wetted_m = r.water_kg / 1_000.0 / (PI * d * d / 4.0);
    let lid = |t: f64| lid_loss_w(t, room, d, EMISSIVITY_ALUMINIUM_BRIGHT, p, &mut 0);
    // One heat-up at grate gap `gap_m` with `extra(op, T)` [W] added to the bottom heat, each
    // step's pot temperature and burner point recorded.
    let run = |gap_m: f64, extra: &dyn Fn(&GasOperatingPoint, f64) -> f64| {
        let mut hob = GasHob::open_top(d, input_w, t0, p).expect("open-top burner");
        hob.cfg.standoff_gap_m = gap_m;
        let mut steps: Vec<(f64, GasOperatingPoint)> = Vec::new();
        let hu = heat_up(
            &load,
            t1,
            0.0,
            |t| {
                let op = hob.operating_point(t, 1.0, p)?;
                steps.push((t, op));
                Ok(op.pan_heat_w + extra(&op, t))
            },
            &lid,
        )
        .expect("gas heat-up");
        (hu, steps)
    };
    let preset_gap = GasHob::open_top(d, input_w, t0, p)
        .expect("open-top burner")
        .cfg
        .standoff_gap_m;
    let none = |_: &GasOperatingPoint, _: f64| 0.0;
    let (base, steps) = run(preset_gap, &none);
    let end = base.time_to_target_s;
    let (first, last) = (steps[0].1, steps[steps.len() - 1].1);
    println!(
        "case=gas-side-frame d_mm={:.0} wetted_mm={:.0} wall_mm={:.0} gap_mm={:.0} \
         exhaust_kg_s={:.5} exhaust_k_start={:.0} exhaust_k_end={:.0} bottom_w_mean={:.0} \
         model_time_s={end:.1}",
        d * 1.0e3,
        wetted_m * 1.0e3,
        r.vessel_h_m * 1.0e3,
        preset_gap * 1.0e3,
        first.exhaust_kg_s,
        first.exhaust_temp_k,
        last.exhaust_temp_k,
        window_mean(&steps, end, |op, _| op.pan_heat_w)
    );
    for (wall, h_m) in [("wetted", wetted_m), ("whole", r.vessel_h_m)] {
        let q: Vec<f64> = (0..5)
            .map(|i| {
                window_mean(&steps, end, |op, t| {
                    side_wall_w(op, t, d, h_m, preset_gap, p)[i]
                })
            })
            .collect();
        println!(
            "case=gas-side-wall wall={wall} height_mm={:.0} forced_w={:.0} natural_w={:.0} \
             mixed_assisting_w={:.0} mixed_opposing_w={:.0} available_w={:.0}",
            h_m * 1.0e3,
            q[0],
            q[1],
            q[2],
            q[3],
            q[4]
        );
        assert!(q[..4].iter().all(|&x| x > 0.0 && x <= q[4]), "{q:?}");
        assert!(
            q[2] >= q[0].max(q[1]) - 1.0e-9 && q[3] <= q[2] + 1.0e-9,
            "{q:?}"
        );
    }
    let primary =
        |op: &GasOperatingPoint, t: f64| side_wall_w(op, t, d, wetted_m, preset_gap, p)[0];
    let (with_side, _) = run(preset_gap, &primary);
    println!(
        "case=gas-side-time law=forced wall=wetted model_time_s={end:.1} with_side_wall_s={:.1} \
         change_pct={:.2}",
        with_side.time_to_target_s,
        100.0 * (with_side.time_to_target_s / end - 1.0)
    );
    assert!(with_side.time_to_target_s < end);

    let grate: Vec<f64> = (0..3)
        .map(|i| window_mean(&steps, end, |op, t| grate_bound_w(op, t, p)[i]))
        .collect();
    println!(
        "case=gas-grate gas_side_w={:.0} contact_w={:.0} net_bound_w={:.0}",
        grate[0], grate[1], grate[2]
    );
    assert!(
        grate[2] > 0.0 && grate[2] <= grate[0].min(grate[1]) + 1.0e-9,
        "{grate:?}"
    );

    for gap in GAP_SWEEP_M {
        let (hu, st) = run(gap, &none);
        println!(
            "case=gas-gap gap_mm={:.0} bottom_w_start={:.0} bottom_w_mean={:.0} model_time_s={:.1} \
             change_pct={:.2}",
            gap * 1.0e3,
            st[0].1.pan_heat_w,
            window_mean(&st, hu.time_to_target_s, |op, _| op.pan_heat_w),
            hu.time_to_target_s,
            100.0 * (hu.time_to_target_s / end - 1.0)
        );
        assert!(hu.time_to_target_s.is_finite() && st[0].1.pan_heat_w > 0.0);
    }
}
