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
//! As in `kitchen_f1521_grade.rs`, a reference with a committed request
//! (`requests/<id>.request.json`) must match what the model computes now, number for number
//! (relative 1e-9), and the committed receipts in `data/kitchens/grades/<family>/receipt.jsonl` are
//! `kitchengrade grade` runs over those request files. For every reference whose request is
//! missing or stale the test prints the request it would write, between `--- BEGIN` and `--- END`
//! lines, and a stale one fails the test once every reference has been rendered
//! (`cargo test -p fs-cli --test kitchen_f1361_grade -- --nocapture`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_convection::{
    CorrelationError, CorrelationId, CorrelationInputs, evaluate as evaluate_convection,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_material::gas::{GasSpec, GasState};
use fs_multiphase::{
    LIQUID_STREAM_WIDTH, MultiphaseVesselComponent, MultiphaseVesselConfig, OilCardV1,
    OpenVentSpecV1, VAPOR_STREAM_WIDTH, VesselInitialStateV1,
};
use fs_ports::component::{
    Component, Proposal, audit_carried_reactions, audit_carried_step_with_production,
    audit_mass_step, audit_step,
};
use fs_scenario::kitchen::{
    JsonValue, assert_wire_oem_clean, barometric_pressure_pa, parse_canonical_json,
};

/// International avoirdupois pound [kg] (exact).
const LB_KG: f64 = 0.453_592_37;
/// Inch [m] (exact).
const INCH_M: f64 = 0.0254;
/// Standard gravity [m/s^2] (exact, CGPM 1901).
const G0_M_S2: f64 = 9.806_65;
/// Stefan-Boltzmann constant [W/(m^2 K^4)] (CODATA 2018, exact in the 2019 SI).
const SIGMA_W_M2_K4: f64 = 5.670_374_419e-8;
/// KQ0 conservation ceiling used by every kitchen grade.
const KQ0_LIMIT: f64 = 1.0e-9;
/// Vat step [s]; the component may ask for a shorter one.
const STEP_S: f64 = 1.0;
/// Loose ruler: the 10% ceiling ASTM F1521 puts on a reported result's uncertainty, the ruler the
/// range-top grades use. The F1361 text was not at hand to check its own clause.
const LOOSE_FRACTION: f64 = 0.10;
/// Total hemispherical emissivity near 300 K, Incropera et al., Fundamentals of Heat and Mass
/// Transfer, 6th ed., Table A.11: water, 0.96 (the table has no cooking oil; a thick layer of a
/// non-metallic liquid radiates about as water does); stainless steel, typical polished, 0.17.
const EMISSIVITY_WATER: f64 = 0.96;
const EMISSIVITY_STAINLESS_POLISHED: f64 = 0.17;
/// AISI 304 stainless: density and specific heat at 300 K and 400 K, Incropera et al., 6th ed.,
/// Table A.1.
const RHO_SS304_KG_M3: f64 = 7_900.0;
const CP_SS304_300K_J_KG_K: f64 = 477.0;
const CP_SS304_400K_J_KG_K: f64 = 515.0;
/// 14-gauge stainless sheet, 0.0781 in (manufacturers' standard gauge for stainless steel). The
/// report says only "stainless steel"; this is an assumption.
const FRYPOT_SHEET_M: f64 = 0.0781 * INCH_M;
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

/// Room-air film properties at the mean of surface and room (US Standard Atmosphere 1976 dry air).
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

/// The vat's exposed surfaces: the oil's free surface and the frypot's side walls beside the
/// active oil.
#[derive(Clone, Copy)]
struct VatGeometry {
    width_m: f64,
    depth_m: f64,
    /// Height of the active oil column, which wets the side walls the loss is counted on [m].
    wetted_h_m: f64,
}

/// Heat lost [W] at oil temperature `t_k`: the free surface by natural convection (ASHRAE
/// horizontal-plate cards, L = A/P) and radiation; the frypot side walls beside the active oil, at
/// the oil temperature, by natural convection (Churchill-Chu vertical plate, L = wetted height) and
/// radiation. `below` counts evaluations where a surface sat below every card's Rayleigh range.
fn vat_loss_w(t_k: f64, room_k: f64, g: VatGeometry, p_pa: f64, below: &mut usize) -> f64 {
    let top = g.width_m * g.depth_m;
    let perimeter = 2.0 * (g.width_m + g.depth_m);
    let walls = perimeter * g.wetted_h_m;
    let rad = |eps: f64, area: f64| eps * SIGMA_W_M2_K4 * (t_k.powi(4) - room_k.powi(4)) * area;
    let mut loss = rad(EMISSIVITY_WATER, top) + rad(EMISSIVITY_STAINLESS_POLISHED, walls);
    let dt = t_k - room_k;
    if dt <= 0.0 {
        // The oil starts at room temperature and only warms; a vat colder than the room never
        // occurs in this test.
        return loss;
    }
    let air = air_film(t_k, room_k, p_pa);
    let l_top = top / perimeter;
    let cards = [
        CorrelationId::HorizontalPlateUnstableLaminar,
        CorrelationId::HorizontalPlateUnstableTurbulent,
    ];
    match natural_h(
        &cards,
        air.buoyancy * dt * l_top.powi(3),
        air.pr,
        air.k,
        l_top,
    ) {
        Some(h) => loss += h * top * dt,
        None => *below += 1,
    }
    let l_wall = g.wetted_h_m;
    match natural_h(
        &[CorrelationId::ChurchillChuVerticalPlate],
        air.buoyancy * dt * l_wall.powi(3),
        air.pr,
        air.k,
        l_wall,
    ) {
        Some(h) => loss += h * walls * dt,
        None => *below += 1,
    }
    loss
}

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
    let oil = OilCardV1::canola_refined();
    let top = r.vat_w_m * r.vat_d_m;
    let perimeter = 2.0 * (r.vat_w_m + r.vat_d_m);
    let t0 = r.room_k;
    let rho0 = oil.rho_ref_kg_m3 + oil.drho_dt_kg_m3_k * (t0 - oil.t_ref_k);
    let geometry = VatGeometry {
        width_m: r.vat_w_m,
        depth_m: r.vat_d_m,
        wetted_h_m: preset.active_kg / (rho0 * top),
    };
    // Frypot steel beside the active oil follows the oil (thin sheet, oil-side film far stronger
    // than the air side); specific heat at the middle of the preheat's span, room to set point.
    let t_mid = 0.5 * (t0 + preset.setpoint_k);
    let cp_steel = CP_SS304_300K_J_KG_K
        + (CP_SS304_400K_J_KG_K - CP_SS304_300K_J_KG_K) * (t_mid - 300.0) / 100.0;
    let frypot_kg = RHO_SS304_KG_M3 * FRYPOT_SHEET_M * perimeter * geometry.wetted_h_m;
    let frypot_c = frypot_kg * cp_steel;

    let mut config = MultiphaseVesselConfig::deep_fryer_default(oil.clone());
    config.base_area_m2 = top;
    config.free_surface_area_m2 = top;
    config.fond_area_m2 = top;
    config.vessel_height_m = r.vat_h_m;
    config.dry_vessel_heat_capacity_j_k = frypot_c;
    let (baskets, cz_ua) = (config.immersed_batch_count, config.cold_zone_ua_w_k);
    let vat = MultiphaseVesselComponent::new(config).expect("fryer vat");
    let mut state = vat
        .initial_state(VesselInitialStateV1::oil_fryer(
            &oil,
            preset.active_kg,
            preset.coldzone_kg,
            t0,
            t0,
        ))
        .expect("cold vat at room temperature");
    let water_start = state.m_h2o_liq_kg;
    // The preheat runs with empty baskets.
    let no_food = vec![0.0; baskets];
    let mut outputs = vec![0.0; vat.layout().output_len()];
    let e_start = vat.stored_energy_j(&state).expect("stored energy");
    let m_start = vat
        .stored_mass_kg(&state)
        .expect("stored mass")
        .expect("the vat reports its mass");

    let (mut t_s, mut dt) = (0.0_f64, STEP_S);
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
            let temp = state.t_liq_k;
            let loss = vat_loss_w(temp, r.room_k, geometry, p_pa, &mut below);
            let inputs = vat
                .open_vent_inputs(
                    &state,
                    dt,
                    input_w - loss,
                    &no_food,
                    [0.0; LIQUID_STREAM_WIDTH],
                    [0.0; VAPOR_STREAM_WIDTH],
                    0.0,
                    p_pa,
                    OpenVentSpecV1::open_fryer(),
                )
                .expect("vat inputs");
            let mut next = state.clone();
            let receipt = match vat
                .propose(&state, dt, &inputs, &mut next, &mut outputs, cx)
                .expect("vat step")
            {
                Proposal::Step(receipt) => receipt,
                Proposal::Shorten { dt_s } => {
                    assert!(
                        dt_s > 0.0 && dt_s < dt,
                        "the vat asked for a step of {dt_s} s from {dt} s"
                    );
                    dt = dt_s;
                    shortened += 1;
                    continue;
                }
            };
            // First law, mass, carried species and reaction stoichiometry of the committed step.
            let (e_old, e_new) = (
                vat.stored_energy_j(&state).expect("stored energy"),
                vat.stored_energy_j(&next).expect("stored energy"),
            );
            let audit = audit_step(
                vat.ports(),
                vat.layout(),
                dt,
                &inputs,
                &outputs,
                &receipt,
                e_old,
                e_new,
            )
            .expect("vat first-law audit");
            port_energy_j += audit.port_energy_in_j;
            worst = worst.max(audit.balance_defect_j.abs() / (dt * input_w));
            let mass = audit_mass_step(
                vat.ports(),
                vat.layout(),
                dt,
                &inputs,
                &outputs,
                vat.stored_mass_kg(&state).expect("stored mass"),
                vat.stored_mass_kg(&next).expect("stored mass"),
            )
            .expect("vat mass audit")
            .expect("the vat exposes its mass");
            port_mass_kg += mass.port_mass_in_kg;
            let mut productions = Vec::with_capacity(vat.layout().carried_len());
            for carried in 0..vat.layout().carried_len() {
                let production = vat
                    .carried_production(&state, &next, dt, carried)
                    .expect("carried production");
                audit_carried_step_with_production(
                    vat.ports(),
                    vat.layout(),
                    dt,
                    &inputs,
                    &outputs,
                    carried,
                    vat.stored_carried_quantity(&state, carried)
                        .expect("carried inventory"),
                    vat.stored_carried_quantity(&next, carried)
                        .expect("carried inventory"),
                    production,
                )
                .unwrap_or_else(|e| panic!("carried slot {carried}: {e:?}"));
                productions.push(production);
            }
            audit_carried_reactions(vat.layout(), &productions, vat.reaction_basis())
                .expect("hydrolysis closes mass and C/H/O");

            let (a, b) = (state.t_liq_k, next.t_liq_k);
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
                    state.t_coldzone_k + (next.t_coldzone_k - state.t_coldzone_k) * f;
                loss_at_sample = loss;
            }
            heat_in_j += input_w * dt;
            state = next;
            t_s += dt;
            steps += 1;
            dt = STEP_S;
        }
        worst
    });
    let e_end = vat.stored_energy_j(&state).expect("stored energy");
    let m_end = vat
        .stored_mass_kg(&state)
        .expect("stored mass")
        .expect("the vat reports its mass");
    let energy_residual_rel = ((e_end - e_start) - port_energy_j).abs() / heat_in_j;
    let mass_residual_rel = ((m_end - m_start) - port_mass_kg).abs() / m_start;
    let mut idle_below = 0usize;
    let idle_loss_w = vat_loss_w(r.idle_oil_k, r.idle_room_k, geometry, p_pa, &mut idle_below);

    Prediction {
        temp_at_sample_k: sample.unwrap(),
        time_to_final_s: crossing.unwrap(),
        energy_residual_rel: energy_residual_rel.max(max_rel_step_defect),
        mass_residual_rel,
        assumptions: vec![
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
                 temperature (specific heat {cp_steel:.1} J/(kg K), Incropera Table A.1 at the \
                 preheat's mid-span {t_mid:.1} K). The sheet gauge is an assumption; the report \
                 says only stainless steel.",
                frypot_kg,
                num(&r.raw, "appliance.vat_width_in"),
                num(&r.raw, "appliance.vat_depth_in")
            ),
            format!(
                "Heat lost to room air: the oil's free surface by natural convection (ASHRAE \
                 horizontal-plate cards) and radiation (emissivity {EMISSIVITY_WATER}, water's, \
                 Incropera Table A.11); the frypot side walls beside the fry-zone oil by natural \
                 convection (Churchill-Chu vertical plate) and radiation (polished stainless, \
                 {EMISSIVITY_STAINLESS_POLISHED}). The cabinet is not modelled (the walls see room \
                 air); the cold-zone walls and the frypot above the oil line are not counted."
            ),
            "The input is held constant at the preheat's mean electrical power, the report's \
             preheat energy over its duration: the report gives no power trace, and the \
             thermostat may open shortly before the preheat ends."
                .into(),
        ],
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
    for path in refs {
        let r = load_reference(&path);
        let (id, request) = build_request(&r, &preset);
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
    println!("F1361 requests: {graded:?}");
    assert!(
        stale.is_empty(),
        "make these requests and their receipts again (the model's requests are printed above):\n{}",
        stale.join("\n\n")
    );
}
