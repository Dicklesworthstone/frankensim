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

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_convection::{
    CorrelationError, CorrelationId, CorrelationInputs, evaluate as evaluate_convection,
};
use fs_em::induction_component::{
    CookwareBaseSpec, InductionCoilComponent, InductionCoilConfig, InductionCoilState,
    InductionDiagnosticStatus,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_gas::burner::{
    BurnerConfig, BurnerThermochemBank, KITCHEN_GAS_SPECIES_COUNT, SEA_LEVEL_PRESSURE_PA, SLOT_CH4,
    dry_air_mass_fractions,
};
use fs_material::gas::{GasSpec, GasState};
use fs_ports::component::{Component, Proposal};
use fs_qty::{Pressure, Temperature};
use fs_scenario::kitchen::{
    JsonValue, assert_wire_oem_clean, barometric_pressure_pa, parse_canonical_json,
};
use fs_thermochem::water::if97::{If97Region, If97SaturationPair, If97State};

/// International avoirdupois pound [kg] (exact).
const LB_KG: f64 = 0.453_592_37;
/// International Table British thermal unit [J] (exact).
const BTU_J: f64 = 1_055.055_852_62;
/// Inch [m] (exact).
const INCH_M: f64 = 0.0254;
/// One Btu/(lb F) in J/(kg K) (exact, International Table).
const BTU_PER_LB_F_J_PER_KG_K: f64 = 4_186.8;
/// Standard gravity [m/s^2] (exact, CGPM 1901).
const G0_M_S2: f64 = 9.806_65;
/// Stefan-Boltzmann constant [W/(m^2 K^4)] (CODATA 2018, exact in the 2019 SI).
const SIGMA_W_M2_K4: f64 = 5.670_374_419e-8;
/// Molar masses [kg/mol], IUPAC 2021 standard atomic weights (H 1.008, C 12.011, O 15.999).
const M_H2O_KG_MOL: f64 = 18.015e-3;
const M_CH4_KG_MOL: f64 = 16.043e-3;
/// KQ0 conservation ceiling used by every kitchen grade.
const KQ0_LIMIT: f64 = 1.0e-9;
/// Heat-up integration step [s] (Heun / explicit trapezoid on the load enthalpy).
const STEP_S: f64 = 1.0;
/// Two-sided 95% Student t quantiles for 1..=5 degrees of freedom (NIST/SEMATECH e-Handbook of
/// Statistical Methods, Table 1.3.6.7.2), as F1521 uses for its replicate uncertainty.
const T95: [f64; 5] = [12.706, 4.303, 3.182, 2.776, 2.571];
/// ASTM F1521 results reporting: the uncertainty of each reported result must be within 10%.
const F1521_UNCERTAINTY_CEILING: f64 = 0.10;
/// Total hemispherical emissivity near 300 K, Incropera et al., Fundamentals of Heat and Mass
/// Transfer, 6th ed., Table A.11: aluminium foil, bright, 0.07; stainless steel, typical polished,
/// 0.17. Bright aluminium stands for a cleaned spun-aluminium stock pot.
const EMISSIVITY_ALUMINIUM_BRIGHT: f64 = 0.07;
const EMISSIVITY_STAINLESS_POLISHED: f64 = 0.17;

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
// Water, air and the lumped load
// ---------------------------------------------------------------------------------------------

fn water_liquid(p_pa: f64, t_k: f64) -> If97State {
    If97State::at_pressure_temperature(
        Pressure::new(p_pa),
        Temperature::new(t_k),
        If97Region::Region1,
    )
    .unwrap_or_else(|e| panic!("IF97 liquid water at {t_k} K, {p_pa} Pa: {e:?}"))
}

/// Water and pot at one temperature (F1521's lumped pot). Enthalpy is measured from the start.
struct Load {
    p_pa: f64,
    water_kg: f64,
    vessel_kg: f64,
    vessel_cp: f64,
    t_start_k: f64,
    h_start_j_kg: f64,
    /// IF97 saturation temperature at the site pressure [K].
    t_boil_k: f64,
}

impl Load {
    fn new(p_pa: f64, water_kg: f64, vessel_kg: f64, vessel_cp: f64, t_start_k: f64) -> Self {
        let h_start_j_kg = water_liquid(p_pa, t_start_k).specific_enthalpy().value();
        let t_boil_k = If97SaturationPair::at_pressure(Pressure::new(p_pa))
            .expect("IF97 saturation at the site pressure")
            .temperature()
            .value();
        Self {
            p_pa,
            water_kg,
            vessel_kg,
            vessel_cp,
            t_start_k,
            h_start_j_kg,
            t_boil_k,
        }
    }

    fn enthalpy_j(&self, t_k: f64) -> f64 {
        self.water_kg
            * (water_liquid(self.p_pa, t_k).specific_enthalpy().value() - self.h_start_j_kg)
            + self.vessel_kg * self.vessel_cp * (t_k - self.t_start_k)
    }

    fn capacity_j_k(&self, t_k: f64) -> f64 {
        self.water_kg * water_liquid(self.p_pa, t_k).cp().value() + self.vessel_kg * self.vessel_cp
    }

    /// Temperature holding enthalpy `h_j` (Newton on IF97 h(T); converges to 1e-11 K).
    fn temperature_k(&self, h_j: f64, guess_k: f64) -> f64 {
        let mut t = guess_k;
        for _ in 0..60 {
            let dt = (self.enthalpy_j(t) - h_j) / self.capacity_j_k(t);
            t -= dt;
            if dt.abs() < 1.0e-11 {
                return t;
            }
        }
        panic!("load temperature inversion did not converge at h = {h_j} J");
    }
}

/// Natural-convection heat-transfer coefficient from the first correlation that admits the
/// Rayleigh number. `None` only when every card refuses it as below its range, where the
/// temperature difference is a fraction of a kelvin; any other refusal fails the test.
fn natural_h(ids: &[CorrelationId], ra: f64, pr: f64, k: f64, l: f64) -> Option<f64> {
    let on_ra = |violations: &[fs_convection::DomainViolation], below: bool| {
        violations.iter().all(|v| {
            v.axis == "Ra"
                && v.value
                    .is_some_and(|x| if below { x < v.low } else { x > v.high })
        })
    };
    let mut all_below = true;
    for &id in ids {
        match evaluate_convection(id, CorrelationInputs::natural(ra, pr)) {
            Ok(nu) => return Some(nu.evidence().value * k / l),
            Err(CorrelationError::OutOfDomain { violations, .. }) if on_ra(&violations, true) => {}
            Err(CorrelationError::OutOfDomain { violations, .. }) if on_ra(&violations, false) => {
                all_below = false;
            }
            Err(e) => panic!("{id:?} refused Ra={ra:e}, Pr={pr}: {e:?}"),
        }
    }
    assert!(
        all_below,
        "Ra={ra:e} lies above every admitted correlation {ids:?}"
    );
    None
}

/// Room-air film properties at the mean of wall and room (US Standard Atmosphere 1976 dry air).
struct AirFilm {
    k: f64,
    pr: f64,
    /// g beta / (nu alpha) [1/(K m^3)]; beta = 1/T for this ideal gas.
    buoyancy: f64,
}

fn air_film(t_wall_k: f64, t_room_k: f64, p_pa: f64) -> AirFilm {
    let t_film = 0.5 * (t_wall_k + t_room_k);
    let air =
        GasState::try_new(&GasSpec::dry_air_ussa1976(), t_film, p_pa).expect("USSA 1976 dry air");
    let nu = air.dynamic_viscosity / air.density;
    let alpha = air.thermal_conductivity / (air.density * air.specific_heat_cp);
    AirFilm {
        k: air.thermal_conductivity,
        pr: air.prandtl,
        buoyancy: G0_M_S2 / t_film / (nu * alpha),
    }
}

/// Heat lost [W] by a horizontal upward-facing disc (the lid) to room air: natural convection by
/// the ASHRAE/Lloyd-Moran plate cards (L = A/P) plus grey radiation to the room.
fn lid_loss_w(t_k: f64, room_k: f64, d_m: f64, eps: f64, p_pa: f64, below: &mut usize) -> f64 {
    let area = PI * d_m * d_m / 4.0;
    let radiation = eps * SIGMA_W_M2_K4 * (t_k.powi(4) - room_k.powi(4)) * area;
    let dt = t_k - room_k;
    if dt == 0.0 {
        return radiation;
    }
    let l = d_m / 4.0;
    let air = air_film(t_k, room_k, p_pa);
    let ra = air.buoyancy * dt.abs() * l.powi(3);
    let cards: &[CorrelationId] = if dt > 0.0 {
        &[
            CorrelationId::HorizontalPlateUnstableLaminar,
            CorrelationId::HorizontalPlateUnstableTurbulent,
        ]
    } else {
        &[CorrelationId::HorizontalPlateStable]
    };
    match natural_h(cards, ra, air.pr, air.k, l) {
        Some(h) => radiation + h * area * dt,
        None => {
            *below += 1;
            radiation
        }
    }
}

/// Heat lost [W] by the pot's vertical side wall to room air: Churchill-Chu plate (L = height,
/// valid while the diameter is large against the boundary layer) plus grey radiation.
fn side_loss_w(
    t_k: f64,
    room_k: f64,
    d_m: f64,
    h_m: f64,
    eps: f64,
    p_pa: f64,
    below: &mut usize,
) -> f64 {
    let area = PI * d_m * h_m;
    let radiation = eps * SIGMA_W_M2_K4 * (t_k.powi(4) - room_k.powi(4)) * area;
    let dt = t_k - room_k;
    if dt == 0.0 {
        return radiation;
    }
    let air = air_film(t_k, room_k, p_pa);
    let ra = air.buoyancy * dt.abs() * h_m.powi(3);
    match natural_h(
        &[CorrelationId::ChurchillChuVerticalPlate],
        ra,
        air.pr,
        air.k,
        h_m,
    ) {
        Some(h) => radiation + h * area * dt,
        None => {
            *below += 1;
            radiation
        }
    }
}

/// Result of one simulated heat-up.
struct HeatUp {
    /// Time at which the load reaches the target temperature [s].
    time_to_target_s: f64,
    /// Load temperature at the sample time [K].
    temp_at_sample_k: f64,
    /// `|H(T_end) - sum(Q dt)| / sum(Q dt)`: the load's final temperature against the heat its
    /// books received. The appliance's own books (burner enthalpy, coil energy) are folded in by
    /// the caller.
    energy_residual_rel: f64,
}

/// Heat the load from its start temperature until it has passed both `target_k` and `sample_s`.
/// Each step takes the appliance's heat into the load, `source(T)` [W], once, at the step's
/// starting temperature, so a component with state commits exactly one step per step and the
/// load receives exactly the heat its books release; the passive losses `loss(T)` [W] use
/// Heun's rule. The crossing time interpolates enthalpy linearly inside the crossing step.
///
/// A model faster than the test can reach the boil before the sample time; the water then holds
/// at the saturation temperature (the lidded pot boils at full input), and the loop stops there.
fn heat_up(
    load: &Load,
    target_k: f64,
    sample_s: f64,
    mut source: impl FnMut(f64) -> f64,
    mut loss: impl FnMut(f64) -> f64,
) -> HeatUp {
    let h_target = load.enthalpy_j(target_k);
    let h_boil = load.enthalpy_j(load.t_boil_k);
    assert!(
        h_target < h_boil,
        "target {target_k} K is not below the boil {} K",
        load.t_boil_k
    );
    let (mut t_s, mut h, mut temp) = (0.0_f64, 0.0_f64, load.t_start_k);
    let (mut crossing, mut sample) = (None, None);
    while crossing.is_none() || sample.is_none() {
        assert!(
            t_s < 6.0 * 3_600.0,
            "heat-up did not reach {target_k} K within six hours"
        );
        let s = source(temp);
        let l1 = loss(temp);
        let l2 = loss(load.temperature_k((h + STEP_S * (s - l1)).min(h_boil), temp));
        let dh = STEP_S * (s - 0.5 * (l1 + l2));
        assert!(
            dh > 0.0,
            "net heat must be positive while heating (got {dh} J at {temp} K)"
        );
        if crossing.is_none() && h + dh >= h_target {
            crossing = Some(t_s + STEP_S * (h_target - h) / dh);
        }
        if h + dh >= h_boil {
            // Crossing is already set: the target lies below the boil.
            let boil_s = t_s + STEP_S * (h_boil - h) / dh;
            let held = if sample_s <= boil_s {
                load.temperature_k(h + dh * (sample_s - t_s) / STEP_S, temp)
            } else {
                load.t_boil_k
            };
            sample.get_or_insert(held);
            break;
        }
        if sample.is_none() && t_s + STEP_S >= sample_s {
            sample = Some(load.temperature_k(h + dh * (sample_s - t_s) / STEP_S, temp));
        }
        h += dh;
        t_s += STEP_S;
        temp = load.temperature_k(h, temp);
    }
    HeatUp {
        time_to_target_s: crossing.unwrap(),
        temp_at_sample_k: sample.unwrap(),
        energy_residual_rel: (load.enthalpy_j(temp) - h).abs() / h,
    }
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
    load: &Load,
    room_k: f64,
    target_k: f64,
    sample_s: f64,
) -> Prediction {
    let p = load.p_pa;
    let bank = BurnerThermochemBank::new().expect("GRI-Mech 3.0 burner bank");
    let mut fuel_y = [0.0; KITCHEN_GAS_SPECIES_COUNT];
    fuel_y[SLOT_CH4] = 1.0;
    let air_y = dry_air_mass_fractions();
    let fuel_h = bank
        .specific_enthalpy_janaf_j_kg(300.0, &fuel_y)
        .expect("fuel enthalpy");
    let air_h = bank
        .specific_enthalpy_janaf_j_kg(300.0, &air_y)
        .expect("air enthalpy");

    // Methane's LHV from the model, and HHV = LHV + water formed x IF97 latent heat at 25 C.
    let mut cfg = BurnerConfig::commercial_open_top(r.vessel_d_m);
    let probe = bank
        .evaluate_operating_point(
            &cfg,
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            load.t_start_k,
            1.0,
            p,
            || false,
        )
        .expect("probe operating point");
    let lhv_j_kg = probe.firing_rate_lhv_w / probe.fuel_mass_rate_kg_s;
    let sat25 = If97SaturationPair::at_temperature(Temperature::new(298.15)).expect("IF97 at 25 C");
    let h_fg_25 =
        sat25.vapor().specific_enthalpy().value() - sat25.liquid().specific_enthalpy().value();
    let hhv_over_lhv = 1.0 + 2.0 * M_H2O_KG_MOL / M_CH4_KG_MOL * h_fg_25 / lhv_j_kg;

    // Fire at the report's measured input rate (HHV) at the site's pressure. The fixed-orifice
    // law scales the sea-level rating by sqrt((p + dp_reg) / (p_sea + dp_reg)); invert it.
    let measured_hhv_w = measured_input_w(r);
    let firing_lhv_w = measured_hhv_w / hhv_over_lhv;
    let dp = cfg.regulator_gauge_pressure_pa;
    cfg.rated_input_w = firing_lhv_w / ((p + dp) / (SEA_LEVEL_PRESSURE_PA + dp)).sqrt();

    let (mut max_elemental, mut max_enthalpy, mut lid_below) = (0.0_f64, 0.0_f64, 0usize);
    let mut bottom: Vec<(f64, f64)> = Vec::new();
    let heat_up = heat_up(
        load,
        target_k,
        sample_s,
        |t| {
            let op = bank
                .evaluate_operating_point(&cfg, fuel_h, &fuel_y, air_h, &air_y, t, 1.0, p, || false)
                .expect("burner operating point");
            assert!(
                (op.firing_rate_lhv_w / firing_lhv_w - 1.0).abs() < 1.0e-12,
                "burner must fire at the measured input"
            );
            max_elemental = max_elemental.max(op.max_relative_elemental_residual);
            max_enthalpy = max_enthalpy.max(op.relative_enthalpy_residual);
            bottom.push((op.pan_total_heat_w, op.exhaust_temp_k));
            op.pan_total_heat_w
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
    );
    let (first, last) = (bottom[0], bottom[bottom.len() - 1]);
    let lid_end = lid_loss_w(
        target_k,
        room_k,
        r.vessel_d_m,
        EMISSIVITY_ALUMINIUM_BRIGHT,
        p,
        &mut 0,
    );
    let energy_j = measured_hhv_w * heat_up.time_to_target_s;
    let mut out = Prediction {
        energy_j,
        elemental_residual_rel: Some(max_elemental),
        component: "fs-gas burner: GRI-Mech 3.0 equilibrium flame, Martin (1977) impinging-jet \
                    convection and Smith-Shen-Friedman WSGGM gas radiation into the pot bottom",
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
            "The burner exhaust leaves the pot bottom and rises past the pot's side wall; the \
             component does not carry it further, so the side wall exchanges no heat here."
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
            ("bottom_heat_w_at_start", first.0),
            ("bottom_heat_w_at_end", last.0),
            ("exhaust_temp_k_at_start", first.1),
            ("exhaust_temp_k_at_end", last.1),
            ("lid_loss_w_at_target", lid_end),
            ("lid_evaluations_below_correlation_range", lid_below as f64),
            ("burner_max_relative_enthalpy_residual", max_enthalpy),
        ],
        heat_up,
    };
    out.heat_up.energy_residual_rel = out.heat_up.energy_residual_rel.max(max_enthalpy);
    out
}

/// Radial rings on the coil's pan-heat port (all at the lumped pot temperature here).
const INDUCTION_RINGS: usize = 4;
/// Inverter drive frequency [Hz] and coil-to-pot gap [m] (glass top plus air) fed to the coil
/// component; the report states neither.
const INDUCTION_FREQUENCY_HZ: f64 = 25_000.0;
const INDUCTION_GAP_M: f64 = 0.004;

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
    load: &Load,
    room_k: f64,
    target_k: f64,
    sample_s: f64,
) -> Prediction {
    let p = load.p_pa;
    let input_w = measured_input_w(r);
    let supply_v = num(&r.raw, "appliance.supply_v");
    let config = InductionCoilConfig::commercial_3500w(
        CookwareBaseSpec::tri_ply_stainless(r.vessel_d_m),
        INDUCTION_RINGS,
    );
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
    let coil = InductionCoilComponent::new(config).expect("induction coil preset");
    let mut state = InductionCoilState::new(room_k);
    let mut outputs = vec![0.0; INDUCTION_RINGS + 3];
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
            let mut inputs = vec![supply_v, input_w, INDUCTION_FREQUENCY_HZ, INDUCTION_GAP_M];
            inputs.extend([t; INDUCTION_RINGS]);
            inputs.push(room_k);
            let mut next = state.clone();
            let proposal =
                with_cx(|cx| coil.propose(&state, STEP_S, &inputs, &mut next, &mut outputs, cx))
                    .expect("induction coil step");
            let Proposal::Step(receipt) = proposal else {
                panic!("the coil must take a plain step, got {proposal:?}");
            };
            assert!(
                matches!(next.status, InductionDiagnosticStatus::Nominal),
                "the coil left nominal operation ({:?}) at pot temperature {t} K",
                next.status
            );
            let elec_w = supply_v * outputs[0];
            let pan_w: f64 = outputs[1..=INDUCTION_RINGS].iter().map(|q| -q).sum();
            let ambient_w = -outputs[1 + INDUCTION_RINGS];
            let scale = (STEP_S * elec_w).max(1.0);
            max_coil_imbalance = max_coil_imbalance.max(
                (STEP_S * elec_w - (STEP_S * (pan_w + ambient_w) + receipt.stored_change_j)).abs()
                    / scale,
            );
            steps.push((elec_w, pan_w, next.last_coupling_efficiency));
            state = next;
            pan_w
        },
        |t| {
            side_loss_w(t, room_k, d, h, eps, p, &mut side_below)
                + lid_loss_w(t, room_k, d, eps, p, &mut lid_below)
        },
    );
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
            ("coil_temp_k_at_end", state.coil_temp_k),
            ("skin_depth_m_at_end", state.last_skin_depth_m),
            (
                "reflected_resistance_ohm_at_end",
                state.last_reflected_resistance_ohm,
            ),
            ("side_and_lid_loss_w_at_target", {
                let (mut a, mut b) = (0, 0);
                side_loss_w(target_k, room_k, d, h, eps, p, &mut a)
                    + lid_loss_w(target_k, room_k, d, eps, p, &mut b)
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
    let load = Load::new(p, r.water_kg, vessel, r.vessel_cp, t0);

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
        let fresh = match fs::read_to_string(&committed_path) {
            Ok(raw) => {
                let committed = parse_canonical_json(&raw).expect("committed request is JSON");
                let mut diffs = Vec::new();
                same(&request, &committed, "", &mut diffs);
                if !diffs.is_empty() {
                    stale.push(format!(
                        "{} no longer matches the model:\n{}",
                        committed_path.display(),
                        diffs.join("\n")
                    ));
                }
                diffs.is_empty()
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) => panic!("read {}: {e}", committed_path.display()),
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
