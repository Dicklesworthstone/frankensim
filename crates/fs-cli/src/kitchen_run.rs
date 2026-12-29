//! `frankensim [--json] kitchen-run <request.json> <out_dir>` (`frankensim-2scha`).
//!
//! Screens one commercial kitchen described as data (`fs-scenario`
//! [`KitchenAssembly`]) plus an optional operating profile, and writes
//! `<out_dir>/kitchen_run.json`. Every number is computed from the request:
//!
//! - **Layout:** fixture footprints from the front-left anchor and
//!   `front_facing`; fixtures outside the room, partial overlaps, and the clear
//!   width of every aisle (300-1800 mm gaps) between fixtures or walls.
//!   A fixture lying wholly inside another's footprint is treated as resting on
//!   it (countertop unit, cookware) and is not an overlap or an aisle edge.
//! - **Electrical:** connected load per branch circuit against the NEC 210.20
//!   80 % continuous rating (`ElectricalCircuitSpec::max_continuous_watts`,
//!   3-phase aware), plus powered fixtures with no circuit.
//! - **Service** (with `operation.service`): the kitchen's demand load under the NEC 220.56
//!   kitchen-equipment demand factors (Table 220.56 by number of units, never below the sum
//!   of the two largest loads) plus the request's demand for the rest of the building, against
//!   the service rating and phases; the branch circuits and breaker poles the panel carries.
//! - **Gas:** connected firing per header against its rated capacity.
//! - **Hoods:** which appliances sit under each hood, appliances that need a
//!   Type I hood (the generic equipment table's `exhaust:TypeI` port, or id
//!   tokens for unlisted archetypes) without one, the IMC 507.4.1 6 in
//!   (152.4 mm) canopy overhang on every open
//!   side, and, when the operating profile gives each hooded appliance's heat
//!   release and the hood's cross-draft, Heskestad plume capture
//!   (`fs-airflow::hood_plume`).
//! - **Walk-ins:** Gosney-Olama door infiltration (`fs-airflow::opening`) from
//!   the profile's door openings, against evaporator capacity.
//! - **Demand:** exact 900 s rolling peak (`UtilityDemandMeterComponent`) from
//!   the profile's duty schedule, or the connected-load ceiling without one.
//! - **Ventilation** (with `operation.ventilation`): each hood's capture rate
//!   over the operating days, the appliance order, end panels and canopy that
//!   need the least exhaust above the code floor, and the year's make-up-air
//!   and fan cost with and without demand control ([`crate::kitchen_vent`]).
//! - **Cold rooms** (with `operation.cold_rooms`): each walk-in's and reach-in's
//!   outage hold time per product class with a triage order, the daily kWh and
//!   cost of its door habits, and its refrigeration and the ice machine at the
//!   climate's hottest hour ([`crate::kitchen_cold`]).
//! - **Cooling** (with `operation.cooling`): each product, pan and device
//!   (a cold-room walk-in, a blast chiller on its coil card, an ice bath)
//!   against the request's two-stage cooling rule at the core and the worst
//!   point, batches that load one device together, a procedure card per
//!   product, and hot holding in a cabinet or carrier
//!   ([`crate::kitchen_cooling`]).
//! - **Recipe** (with `operation.recipe`): the kitchen's own `batches` carried through its
//!   `gestures`, one food body from step to step, with the books of mass and energy over the chain
//!   and the temperature, weight and time it is served at ([`crate::kitchen_recipe`]).
//! - **Heat** (with `operation.heat`): each standing station's air, globe, WBGT
//!   and heat index hour by hour, against the request's indoor-heat thresholds
//!   ([`crate::kitchen_heat`]).
//! - **Oil** (with `operation.oil`): each fryer's total polar materials through
//!   the operator's week, its discard day and oil cost a month, and the oil a
//!   setback or switch-off saves ([`crate::kitchen_ops::oil_section`]).
//!
//! Every number above is also listed in the flat `metrics` array (path, value,
//! unit, which direction is better, basis, evidence color) and every finding in
//! `flags` (stable code and subject), so `kitchen-whatif` diffs any analysis
//! without knowing its layout. The registry derives both from the sections, so
//! a v1 report written before they existed still diffs the same.
//!
//! Nothing is defaulted silently: an analysis whose inputs are absent is
//! reported under `not_computed` with the missing inputs named. Staff motion,
//! the epoch conservation ledger (without a recipe), and cooking lethality are not run here; the
//! exemplar runner scripts their inputs per scenario.
//!
//! Authority: `PreOperationalDesignScreen/NoRegulatoryCertification`; every
//! quantity is an estimate (`Color::Estimated`) and no result is a commitment.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read as _;
use std::path::Path;

use crate::json_read::{SmallMap, SmallSet, bsearch_by, sort_f64_desc, sort_slice_by};

use fs_airflow::hood_plume::{
    HeskestadPlumeInputs, HoodGeometry, HoodOperatingPoint, evaluate_hood_capture,
};
use fs_airflow::opening::{DoorwaySpec, MoistAirState, solve_gosney_olama_infiltration};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::component::{Component, Proposal};
use fs_scenario::kitchen::{
    CavityClass, DiagnosticSeverity, ElectricalCircuitSpec, ElectricalPhase, ExhaustHoodSpec,
    FixtureFacing, FixtureInstance, HeatingSourceKind, HoodType, JsonValue, KitchenAssembly,
    parse_canonical_json, write_canonical_json,
};
use fs_thermal::facility::{UtilityDemandMeterComponent, UtilityDemandMeterState};

use crate::MAX_PROJECT_BYTES;
use crate::kitchen_ops::Session;

/// Request schema accepted by `kitchen-run`.
pub const KITCHEN_RUN_REQUEST_SCHEMA: &str = "frankensim.kitchen_run_request.v1";
/// Report schema written to `<out_dir>/kitchen_run.json`.
pub const KITCHEN_RUN_REPORT_SCHEMA: &str = "frankensim.kitchen_run.v1";
/// Report schema of a run its time limit stopped before the operating month was done. It is not
/// [`KITCHEN_RUN_REPORT_SCHEMA`], so nothing that reads a finished report takes it for one.
pub const KITCHEN_RUN_PARTIAL_SCHEMA: &str = "frankensim.kitchen_run.partial.v1";
/// Report file name inside the output directory.
pub const KITCHEN_RUN_REPORT_FILE: &str = "kitchen_run.json";
/// Non-waivable authority boundary on every report.
pub const KITCHEN_RUN_AUTHORITY: &str = "PreOperationalDesignScreen/NoRegulatoryCertification";
/// IMC 507.4.1 minimum canopy overhang beyond an appliance's open sides [mm].
pub const IMC_CANOPY_OVERHANG_MM: f64 = 152.4;
/// Fallback archetype tokens for ids absent from the equipment table: grease- or
/// smoke-producing appliances that need a Type I hood.
pub const TYPE1_FALLBACK_TOKENS: [&str; 11] = [
    "FRYER",
    "GRIDDLE",
    "CHARBROILER",
    "BROILER",
    "SALAMANDER",
    "RANGE",
    "WOK",
    "TILT",
    "TILTSKILLET",
    "BRAISING",
    "SUITE",
];
/// Archetype tokens marking overhead (ceiling- or wall-hung) equipment.
pub const OVERHEAD_TOKENS: [&str; 3] = ["HOOD", "HEATLAMP", "LAMP"];
/// Gaps narrower than this are not a walkable aisle [mm].
pub const AISLE_MIN_GAP_MM: f64 = 300.0;
/// Gaps wider than this are open floor rather than an aisle [mm].
pub const AISLE_MAX_GAP_MM: f64 = 1_800.0;
/// Shared span two edges need before their gap counts as an aisle [mm].
pub const AISLE_MIN_SPAN_MM: f64 = 300.0;
/// Placement tolerance for walls, adjacency and containment [mm].
pub(crate) const TOL_MM: f64 = 25.0;
/// Largest gap between two appliances that still makes them one cook line [mm].
pub const LINE_GAP_MM: f64 = 76.2;
/// Analyses this command never runs (see the module docs).
const NOT_RUN: [&str; 3] = [
    "staff_motion: needs station visit schedules; the exemplar runner scripts them per scenario",
    "epoch_conservation_ledger: needs food batch transfers; not lowered from the assembly here",
    "cooking_lethality: needs product temperature histories; the exemplar runner uses one scripted ramp",
];

pub(crate) const CFM_TO_M3_S: f64 = 0.000_471_947_443;

/// Screen one request document and return the report as canonical JSON DOM.
///
/// # Errors
/// Returns a refusal message when the request is malformed, the assembly does
/// not validate, or a fixture has no `front_facing`. Brand and model names are
/// allowed (Law V-L16 lifted by the owner, 2026-11-28).
pub fn screen_request(text: &str) -> Result<JsonValue, String> {
    screen_request_in(text, Path::new("."))
}

/// [`screen_request`] for a request read from `dir`: food cards named by an
/// `operation.schedule` are found by walking up from `dir`. With a schedule
/// the report gains a `bill` section ([`crate::kitchen_ops`]); without one it
/// is the same report byte for byte.
///
/// # Errors
/// As [`screen_request`], plus anything the bill refuses.
pub fn screen_request_in(text: &str, dir: &Path) -> Result<JsonValue, String> {
    screen_in_session(text, dir, &mut Session::default())
}

/// Read a request as [`screen_request_in`] does before it computes anything: the utility limits its
/// appliances exceed, which the screen reports.
///
/// # Errors
/// As [`screen_request`]. The bill's part of `operation` is read only when it is computed.
pub fn admit(text: &str) -> Result<Vec<String>, String> {
    let root = parse_canonical_json(text).map_err(|e| format!("request JSON: {e}"))?;
    admitted(&root).map(|(_, _, over_limit, _)| over_limit)
}

/// The request's fields, its kitchen, the utility limits its appliances exceed, and its operation.
pub(crate) type Admitted<'a> = (
    &'a BTreeMap<String, JsonValue>,
    KitchenAssembly,
    Vec<String>,
    Operation,
);

pub(crate) fn admitted(root: &JsonValue) -> Result<Admitted<'_>, String> {
    let JsonValue::Object(top) = root else {
        return Err("request must be a JSON object".to_owned());
    };
    match top.get("schema") {
        Some(JsonValue::String(s)) if s == KITCHEN_RUN_REQUEST_SCHEMA => {}
        _ => {
            return Err(format!(
                "request schema must be {KITCHEN_RUN_REQUEST_SCHEMA:?}"
            ));
        }
    }
    let assembly = kitchen_of(top)?;
    let load_findings = load_findings(&assembly)?;
    let operation = Operation::parse(top.get("operation"))?;
    let missing: Vec<&str> = assembly
        .fixtures
        .iter()
        .filter(|f| f.front_facing.is_none())
        .map(|f| f.fixture_id.as_str())
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "front_facing is required on every fixture; missing on: {}",
            missing.join(", ")
        ));
    }
    Ok((top, assembly, load_findings, operation))
}

/// [`screen_request_in`] as part of `session`, which keeps what was fitted and run for the next
/// screen and may stop this one.
///
/// # Errors
/// As [`screen_request_in`], and when the session's watch stops it.
pub fn screen_in_session(
    text: &str,
    dir: &Path,
    session: &mut Session<'_>,
) -> Result<JsonValue, String> {
    let root = parse_canonical_json(text).map_err(|e| format!("request JSON: {e}"))?;
    let (top, assembly, load_findings, operation) = admitted(&root)?;
    let digest = assembly
        .content_hash()
        .map_err(|e| format!("assembly hash: {e}"))?;
    let month = crate::kitchen_ops::operating_month(top.get("operation"), &assembly, dir, session)?;
    let site = crate::kitchen_vent::Site {
        room: [0.0, 0.0, assembly.shell.width_mm, assembly.shell.depth_mm],
        rh: assembly.ambient.rh_amb,
    };
    let vent = crate::kitchen_vent::prepare(top.get("operation"), month.as_ref(), &site, dir)?;
    let screen = Screen::new(&assembly, &operation, vent.as_ref());
    let lines = screen.hood_lines();
    let (free, overhead) = screen.unhooded();
    let doors = screen.door_fixtures();
    let mut report = screen.report(&digest.to_string(), &load_findings)?;
    let typed: SmallMap<String, (f64, f64)> = operation
        .heat_release
        .iter()
        .map(|(id, h)| (id.clone(), (h.plume_fraction, h.radiant_fraction)))
        .collect();
    let ventilation =
        crate::kitchen_vent::section(vent.as_ref(), &lines, &typed, month.as_ref(), &site)?;
    let heat = crate::kitchen_heat::section(
        top.get("operation"),
        crate::kitchen_heat::Kitchen {
            lines: &lines,
            free: &free,
            overhead: &overhead,
            doors: &doors,
            typed: &typed,
            site: &site,
        },
        month.as_ref(),
        dir,
    )?;
    let service = service_section(top.get("operation"), &assembly)?;
    let doors = walk_in_doors(&operation);
    let cold =
        crate::kitchen_cold::section(top.get("operation"), &assembly, &doors, month.as_ref(), dir)?;
    let cooling = crate::kitchen_cooling::section(
        top.get("operation"),
        &assembly,
        &doors,
        month.as_ref(),
        dir,
    )?;
    let recipe = crate::kitchen_recipe::section(top.get("operation"), &assembly, dir, session)?;
    if let JsonValue::Object(m) = &mut report {
        if let Some(s) = service {
            m.insert("service".to_owned(), s);
        }
        if let Some(month) = &month {
            let bill = crate::kitchen_ops::bill_section(top.get("operation"), month, session)?;
            m.insert("bill".to_owned(), bill);
            if let Some(oil) =
                crate::kitchen_ops::oil_section(top.get("operation"), month, session)?
            {
                m.insert("oil".to_owned(), oil);
            }
        }
        if let Some(v) = ventilation {
            m.insert("ventilation".to_owned(), v);
        }
        if let Some(c) = cold {
            m.insert("cold_rooms".to_owned(), c);
        }
        if let Some(c) = cooling {
            m.insert("cooling".to_owned(), c);
        }
        if let Some(h) = heat {
            m.insert("heat".to_owned(), h);
        }
        if let Some(r) = recipe {
            m.insert("recipe".to_owned(), r);
            if let Some(JsonValue::Array(missing)) = m.get_mut("not_computed") {
                missing.retain(|why| {
                    !matches!(why, JsonValue::String(s) if s.starts_with("epoch_conservation_ledger"))
                });
            }
        }
    }
    Ok(with_registry(report))
}

/// Tell `session`'s watch every appliance day the kitchens `requests` need. One the screen will
/// refuse is left for it to refuse.
pub(crate) fn foresee(requests: &[JsonValue], dir: &Path, session: &mut Session<'_>) {
    let mut days = Vec::new();
    for request in requests {
        let JsonValue::Object(top) = request else {
            continue;
        };
        if let Ok(assembly) = kitchen_of(top) {
            let operation = top.get("operation");
            let _ = crate::kitchen_ops::foresee(operation, &assembly, dir, session, &mut days);
        }
    }
    session.expect(&days);
}

/// The parts of `operation` whose answers need the operating month.
const NEEDS_THE_MONTH: [&str; 10] = [
    "schedule",
    "tariff",
    "startup",
    "setback",
    "ventilation",
    "oil",
    "carbon",
    "heat",
    "cold_rooms",
    "cooling",
];

/// What a kitchen's request still gives when its operating month was not finished: every screen
/// that needs no day, under [`KITCHEN_RUN_PARTIAL_SCHEMA`] with the parts of `operation` left
/// unanswered in `not_run`.
///
/// # Errors
/// As [`screen_request_in`].
pub fn screen_without_the_month(request: &str, dir: &Path) -> Result<JsonValue, String> {
    let mut root = parse_canonical_json(request).map_err(|e| format!("request JSON: {e}"))?;
    let mut not_run = Vec::new();
    if let JsonValue::Object(top) = &mut root
        && let Some(JsonValue::Object(operation)) = top.get_mut("operation")
    {
        not_run = NEEDS_THE_MONTH
            .into_iter()
            .filter(|key| operation.remove(*key).is_some())
            .collect();
    }
    let rest = write_canonical_json(&root).map_err(|e| format!("encode: {e}"))?;
    let mut report = screen_request_in(&rest, dir)?;
    if let JsonValue::Object(m) = &mut report {
        m.insert("schema".to_owned(), text(KITCHEN_RUN_PARTIAL_SCHEMA));
        m.insert("not_run".to_owned(), strings(not_run));
    }
    Ok(report)
}

/// The names at the top of a request that some command reads.
const REQUEST_FIELDS: &[&str] = &["schema", "assembly", "operation", "coldwatch"];

/// The names in a request's `operation` that some command reads.
const OPERATION_FIELDS: &[&str] = &[
    "burner_emissions",
    "models",
    "min_aisle_mm",
    "heat_release",
    "hoods",
    "walk_in_doors",
    "duty_profile",
    "schedule",
    "tariff",
    "startup",
    "setback",
    "service",
    "ventilation",
    "cold_rooms",
    "cooling",
    "heat",
    "oil",
    "carbon",
    "recipe",
    "rush",
    "crew",
];

// Without a schedule the native exhaust calculation can take its hob models
// directly from the operation. Reject two sources instead of ignoring one.
fn check_hob_models(operation: &BTreeMap<String, JsonValue>) -> Result<(), String> {
    let schedule = field(operation, "schedule");
    let (models, path) = if let Some(models) = field(operation, "models") {
        if schedule.is_some() {
            return Err("use operation.schedule.models instead of operation.models when a schedule is present".to_owned());
        }
        if !matches!(
            field(operation, "burner_emissions"),
            Some(JsonValue::Bool(true) | JsonValue::Object(_))
        ) {
            return Err("operation.models needs operation.burner_emissions".to_owned());
        }
        (models, "operation.models")
    } else if let Some(JsonValue::Object(day)) = schedule
        && let Some(models) = field(day, "models")
    {
        (models, "operation.schedule.models")
    } else {
        return Ok(());
    };
    for (id, value) in obj_of(models, path)? {
        let p = format!("{path}.{id}");
        let model = obj_of(value, &p)?;
        if crate::kitchen_ops::str_in(model, "kind", &p)? != "gas_hob" {
            if schedule.is_none() {
                return Err(format!(
                    "{p}.kind must be gas_hob for stand-alone emissions"
                ));
            }
            continue;
        }
        only_fields(
            model,
            &p,
            &[
                "kind",
                "units",
                "input_hhv_w",
                "pilot_hhv_w",
                "pot",
                "burner",
                "fuel",
            ],
        )?;
        for key in ["burner", "fuel"] {
            if field(model, key).is_some() {
                crate::kitchen_ops::str_in(model, key, &p)?;
            }
        }
        opt_num_in(model, "input_hhv_w", &p, 100.0, 1.0e6)?;
        if let Some(pot) = field(model, "pot") {
            let at = format!("{p}.pot");
            let pot = obj_of(pot, &at)?;
            only_fields(
                pot,
                &at,
                &[
                    "diameter_m",
                    "height_m",
                    "emissivity",
                    "water_kg",
                    "vessel_kg",
                    "vessel_cp_j_kg_k",
                ],
            )?;
            opt_num_in(pot, "diameter_m", &at, 0.05, 1.5)?;
        }
    }
    Ok(())
}

/// The kitchen of a request, for every command that takes one.
///
/// # Errors
/// A name that no command reads, at the top of the request, in its `operation` or in the kitchen
/// itself: a misspelt one would otherwise be left out of the answer without a word. Otherwise as
/// [`KitchenAssembly::from_json_value`].
pub(crate) fn kitchen_of(top: &BTreeMap<String, JsonValue>) -> Result<KitchenAssembly, String> {
    only_fields(top, "request", REQUEST_FIELDS)?;
    if let Some(JsonValue::Object(operation)) = top.get("operation") {
        only_fields(operation, "operation", OPERATION_FIELDS)?;
        check_hob_models(operation)?;
        // Check names before stepping the scheduled days. A misspelt fixture
        // list would otherwise select the scheduled burners or none at all.
        if let Some(JsonValue::Object(exhaust)) = operation.get("burner_emissions") {
            only_fields(
                exhaust,
                "operation.burner_emissions",
                &["fixtures", "reference_o2_dry_pct", "inlet_temp_k"],
            )?;
            if let Some(JsonValue::Object(fixtures)) = exhaust.get("fixtures") {
                for (id, entry) in fixtures {
                    if let JsonValue::Object(settings) = entry {
                        only_fields(
                            settings,
                            &format!("operation.burner_emissions.fixtures.{id}"),
                            &[
                                "burner",
                                "fuel",
                                "equivalence_ratio",
                                "inlet_temp_k",
                                "pot_diameter_m",
                                "rated_input_w",
                                "residence_time_s",
                            ],
                        )?;
                    }
                }
            }
        }
    }
    let given = top.get("assembly").ok_or("request.assembly is required")?;
    let kitchen = KitchenAssembly::from_json_value(given).map_err(|e| format!("assembly: {e}"))?;
    only_read(given, &kitchen.to_json_value(), "assembly")?;
    // A fixture has a single rating. Both utility screens sum that entire
    // rating, so assigning a burner to a circuit would count firing watts
    // as electricity, even when the burner also has a valid gas header.
    for (index, fixture) in kitchen.fixtures.iter().enumerate() {
        let gas = matches!(fixture.heating_source, HeatingSourceKind::GasBurner);
        let wrong_field = if gas && fixture.circuit_id.is_some() {
            "circuit_id"
        } else if !gas && fixture.gas_header_id.is_some() {
            "gas_header_id"
        } else {
            continue;
        };
        if fixture.rated_power_w > 0.0 {
            return Err(format!(
                "assembly.fixtures[{index}].{wrong_field} cannot carry the {} W {:?} rating of {:?}. \
                 Give any auxiliary load its own fixture and rating",
                fixture.rated_power_w, fixture.heating_source, fixture.fixture_id
            ));
        }
    }
    Ok(kitchen)
}

/// Refuses a name in `given` that its reader left out. `read` is what the reader took, written back.
fn only_read(given: &JsonValue, read: &JsonValue, path: &str) -> Result<(), String> {
    match (given, read) {
        (JsonValue::Object(given), JsonValue::Object(read)) => {
            for (key, value) in given {
                if let Some(read) = read.get(key) {
                    only_read(value, read, &format!("{path}.{key}"))?;
                } else {
                    // The fixture encoder omits an unset front_facing. Other
                    // optional fields remain present as null in the encoding.
                    let fixture = path.starts_with("assembly.fixtures[") && path.ends_with(']');
                    if fixture && key == "front_facing" && matches!(value, JsonValue::Null) {
                        continue;
                    }
                    let mut known: Vec<&str> = read.keys().map(String::as_str).collect();
                    if fixture && !read.contains_key("front_facing") {
                        known.push("front_facing");
                    }
                    return only_fields(given, path, &known);
                }
            }
            Ok(())
        }
        (JsonValue::Array(given), JsonValue::Array(read)) => given
            .iter()
            .zip(read)
            .enumerate()
            .try_for_each(|(i, (given, read))| only_read(given, read, &format!("{path}[{i}]"))),
        _ => Ok(()),
    }
}

/// The assembly's utility over-limit findings: those errors are screening findings (the
/// circuits and gas sections report them); every other validation error refuses the run.
fn load_findings(assembly: &KitchenAssembly) -> Result<Vec<String>, String> {
    match assembly.validate() {
        Ok(()) => Ok(Vec::new()),
        Err(diags) => {
            let blocking: Vec<String> = diags
                .iter()
                .filter(|d| {
                    d.severity == DiagnosticSeverity::Error
                        && !LOAD_LIMIT_CODES.contains(&d.code.as_str())
                })
                .map(|d| format!("{} at {}: {}", d.code, d.field_path, d.explanation))
                .collect();
            if !blocking.is_empty() {
                return Err(format!(
                    "assembly does not validate: {}",
                    blocking.join("; ")
                ));
            }
            Ok(diags
                .iter()
                .map(|d| format!("{} at {}", d.code, d.field_path))
                .collect())
        }
    }
}

/// The walk-in doors of `operation.walk_in_doors`, as the cold rooms take them.
pub(crate) fn walk_in_doors(operation: &Operation) -> SmallMap<String, crate::kitchen_cold::Door> {
    operation
        .walk_in_doors
        .iter()
        .map(|(id, d)| {
            (
                id.clone(),
                crate::kitchen_cold::Door {
                    width_m: d.door_width_m,
                    height_m: d.door_height_m,
                    open_seconds: d.open_seconds,
                    curtain_transmission: d.curtain_transmission,
                    cfd_duration_closure: d.cfd_duration_closure,
                    interior_rh: d.interior_rh,
                },
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Electrical service (NEC 220.56)
// ---------------------------------------------------------------------------

/// NEC 240.6(A) standard ampere ratings of inverse-time circuit breakers.
pub const NEC_STANDARD_BREAKER_A: [f64; 37] = [
    15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 125.0,
    150.0, 175.0, 200.0, 225.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0, 600.0, 700.0, 800.0,
    1_000.0, 1_200.0, 1_600.0, 2_000.0, 2_500.0, 3_000.0, 4_000.0, 5_000.0, 6_000.0,
];

/// NEC Table 220.56 demand factor for `units` pieces of kitchen equipment: one or two units
/// 100 %, three 90 %, four 80 %, five 70 %, six and over 65 %.
#[must_use]
pub const fn nec_220_56_factor(units: usize) -> f64 {
    match units {
        0..=2 => 1.0,
        3 => 0.90,
        4 => 0.80,
        5 => 0.70,
        _ => 0.65,
    }
}

/// The two largest of `loads_w`, summed.
fn two_largest_w(loads_w: &[f64]) -> f64 {
    let mut sorted = loads_w.to_vec();
    sort_f64_desc(&mut sorted);
    sorted.iter().take(2).sum()
}

/// NEC 220.56 demand load of kitchen equipment whose connected loads are `loads_w`: the Table
/// 220.56 factor for their number times their sum, never less than the two largest loads.
#[must_use]
pub fn nec_220_56_demand_w(loads_w: &[f64]) -> f64 {
    let total: f64 = loads_w.iter().sum();
    (nec_220_56_factor(loads_w.len()) * total).max(two_largest_w(loads_w))
}

/// The smallest NEC 240.6(A) standard breaker whose NEC 210.20 continuous rating (80 %, as
/// [`ElectricalCircuitSpec::max_continuous_watts`] computes it for the circuits section) carries
/// `load_w`; `None` above the largest.
#[must_use]
pub fn branch_breaker_a(load_w: f64, voltage_v: f64, phases: ElectricalPhase) -> Option<f64> {
    NEC_STANDARD_BREAKER_A
        .iter()
        .copied()
        .find(|&breaker_amps| {
            ElectricalCircuitSpec {
                circuit_id: String::new(),
                voltage_v,
                breaker_amps,
                phases,
            }
            .max_continuous_watts()
                >= load_w
        })
}

/// Breaker poles a branch circuit takes in the panel: three for three-phase, one for a
/// single-phase circuit from line to neutral (120 V or 277 V), two for one from line to line.
fn breaker_poles(c: &ElectricalCircuitSpec) -> u32 {
    match c.phases {
        ElectricalPhase::ThreePhase => 3,
        ElectricalPhase::SinglePhase
            if [120.0, 277.0]
                .iter()
                .any(|v: &f64| (c.voltage_v - v).abs() < 1.0) =>
        {
            1
        }
        ElectricalPhase::SinglePhase => 2,
    }
}

/// The `service` section (with `operation.service`: `rating_a`, `voltage_v`, `phases` and
/// `other_demand_w`, the rest of the building's calculated demand). Every powered fixture of the
/// assembly counts as a unit of kitchen equipment under NEC 220.56 (thermostatic or intermittent
/// use); the building's HVAC, lighting and make-up air are `other_demand_w`.
///
/// # Errors
/// A malformed `operation.service`.
fn service_section(
    operation: Option<&JsonValue>,
    assembly: &KitchenAssembly,
) -> Result<Option<JsonValue>, String> {
    let Some(JsonValue::Object(op)) = operation else {
        return Ok(None);
    };
    let Some(v) = field(op, "service") else {
        return Ok(None);
    };
    let p = "operation.service";
    let m = obj_of(v, p)?;
    let rating_a = num_in(m, "rating_a", p, 1.0, 10_000.0)?;
    let voltage_v = num_in(m, "voltage_v", p, 100.0, 1_000.0)?;
    let phases = match num_in(m, "phases", p, 1.0, 3.0)? {
        n if (n - 1.0).abs() < 1.0e-9 => ElectricalPhase::SinglePhase,
        n if (n - 3.0).abs() < 1.0e-9 => ElectricalPhase::ThreePhase,
        _ => return Err(format!("{p}.phases must be 1 or 3")),
    };
    let other_demand_w = num_in(m, "other_demand_w", p, 0.0, 1.0e8)?;
    let phase_factor = match phases {
        ElectricalPhase::SinglePhase => 1.0,
        ElectricalPhase::ThreePhase => 3.0_f64.sqrt(),
    };
    let capacity_w = phase_factor * voltage_v * rating_a;
    let units: Vec<&FixtureInstance> = assembly
        .fixtures
        .iter()
        .filter(|f| is_powered_electric(f))
        .collect();
    let loads: Vec<f64> = units.iter().map(|f| f.rated_power_w).collect();
    let kitchen_demand_w = nec_220_56_demand_w(&loads);
    let demand_w = kitchen_demand_w + other_demand_w;
    let poles: u32 = assembly.circuits.iter().map(breaker_poles).sum();
    Ok(Some(object(vec![
        ("basis", text(BASIS_SERVICE)),
        ("rating_a", num(rating_a)),
        ("voltage_v", num(voltage_v)),
        ("phases", num(f64::from(phases.count()))),
        ("capacity_w", num(round3(capacity_w))),
        ("kitchen_units", num(loads.len() as f64)),
        ("kitchen_connected_w", num(round3(loads.iter().sum()))),
        ("demand_factor", num(nec_220_56_factor(loads.len()))),
        ("two_largest_w", num(round3(two_largest_w(&loads)))),
        ("kitchen_demand_w", num(round3(kitchen_demand_w))),
        ("other_demand_w", num(other_demand_w)),
        ("demand_w", num(round3(demand_w))),
        ("utilization", num(round3(demand_w / capacity_w))),
        ("headroom_w", num(round3(capacity_w - demand_w))),
        ("over_capacity", JsonValue::Bool(demand_w > capacity_w)),
        ("circuits", num(assembly.circuits.len() as f64)),
        ("breaker_poles", num(f64::from(poles))),
        (
            "fixtures",
            strings(units.iter().map(|f| f.fixture_id.as_str())),
        ),
    ])))
}

/// What a cold room needs from a kitchen-run request: the assembly, the walk-in doors and the
/// operating month (when the request has a schedule).
pub(crate) type ColdParts = (
    KitchenAssembly,
    SmallMap<String, crate::kitchen_cold::Door>,
    Option<crate::kitchen_ops::OperatingMonth>,
);

/// The [`ColdParts`] of a request's `assembly` and `operation`, read as `kitchen-run` reads
/// them (food cards and climate files are found from `dir`).
///
/// # Errors
/// A malformed or invalid assembly, or a malformed operation.
pub(crate) fn cold_parts(
    top: &BTreeMap<String, JsonValue>,
    dir: &Path,
) -> Result<ColdParts, String> {
    let assembly = kitchen_of(top)?;
    load_findings(&assembly)?;
    let operation = Operation::parse(top.get("operation"))?;
    let month = crate::kitchen_ops::operating_month(
        top.get("operation"),
        &assembly,
        dir,
        &mut Session::default(),
    )?;
    Ok((assembly, walk_in_doors(&operation), month))
}

/// Validation codes reported as findings rather than refusing the run.
const LOAD_LIMIT_CODES: [&str; 2] = [
    "NEC_CONTINUOUS_LOAD_EXCEEDED",
    "GAS_HEADER_CAPACITY_EXCEEDED",
];

// ---------------------------------------------------------------------------
// Operating profile
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct HeatRelease {
    plume_fraction: f64,
    radiant_fraction: f64,
}

#[derive(Debug)]
struct HoodOp {
    crossdraft_m_s: f64,
    mua_diffuser_profile: Option<String>,
    side_panel_fraction: f64,
    envelope_leakage_area_m2: Option<f64>,
}

#[derive(Debug)]
struct WalkInDoorOp {
    openings_per_hour: f64,
    open_seconds: f64,
    door_width_m: f64,
    door_height_m: f64,
    curtain_transmission: f64,
    strip_curtain_profile: Option<String>,
    cfd_duration_closure: bool,
    interior_rh: f64,
}

#[derive(Debug)]
struct DutyProfile {
    step_s: f64,
    fixtures: SmallMap<String, Vec<f64>>,
}

#[derive(Debug, Default)]
pub(crate) struct Operation {
    min_aisle_mm: Option<f64>,
    heat_release: SmallMap<String, HeatRelease>,
    hoods: SmallMap<String, HoodOp>,
    walk_in_doors: SmallMap<String, WalkInDoorOp>,
    duty: Option<DutyProfile>,
}

#[inline(never)]
pub(crate) fn field<'a>(m: &'a BTreeMap<String, JsonValue>, key: &str) -> Option<&'a JsonValue> {
    match m.get(key) {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(v),
    }
}

#[inline(never)]
pub(crate) fn obj_of<'a>(
    v: &'a JsonValue,
    path: &str,
) -> Result<&'a BTreeMap<String, JsonValue>, String> {
    match v {
        JsonValue::Object(m) => Ok(m),
        _ => Err(format!("{path} must be an object")),
    }
}

/// Refuses a field that nothing reads. A misspelt optional one would otherwise be left out of the
/// answer without a word.
#[inline(never)]
pub(crate) fn only_fields(
    m: &BTreeMap<String, JsonValue>,
    path: &str,
    keys: &[&str],
) -> Result<(), String> {
    match m.keys().find(|k| !keys.contains(&k.as_str())) {
        Some(k) => Err(format!(
            "{path} has a field {k:?} that is not used here; the fields are {}",
            keys.join(", ")
        )),
        None => Ok(()),
    }
}

#[inline(never)]
pub(crate) fn num_in(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
    lo: f64,
    hi: f64,
) -> Result<f64, String> {
    match field(m, key) {
        Some(JsonValue::Number(n)) if (lo..=hi).contains(n) => Ok(*n),
        Some(_) => Err(format!("{path}.{key} must be a number in [{lo}, {hi}]")),
        None => Err(format!("{path}.{key} is required")),
    }
}

#[inline(never)]
pub(crate) fn opt_num_in(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
    lo: f64,
    hi: f64,
) -> Result<Option<f64>, String> {
    if field(m, key).is_none() {
        return Ok(None);
    }
    num_in(m, key, path, lo, hi).map(Some)
}

impl Operation {
    fn parse(v: Option<&JsonValue>) -> Result<Self, String> {
        let Some(v) = v.filter(|v| !matches!(v, JsonValue::Null)) else {
            return Ok(Self::default());
        };
        let m = obj_of(v, "operation")?;
        let mut op = Self {
            min_aisle_mm: opt_num_in(m, "min_aisle_mm", "operation", 1.0, 10_000.0)?,
            ..Self::default()
        };
        if let Some(hr) = field(m, "heat_release") {
            for (id, entry) in obj_of(hr, "operation.heat_release")? {
                let p = format!("operation.heat_release.{id}");
                let e = obj_of(entry, &p)?;
                let plume = num_in(e, "plume_fraction", &p, 0.0, 1.0)?;
                let radiant = num_in(e, "radiant_fraction", &p, 0.0, 1.0)?;
                if plume + radiant > 1.0 {
                    return Err(format!("{p}: plume_fraction + radiant_fraction exceeds 1"));
                }
                op.heat_release.insert(
                    id.clone(),
                    HeatRelease {
                        plume_fraction: plume,
                        radiant_fraction: radiant,
                    },
                );
            }
        }
        if let Some(hoods) = field(m, "hoods") {
            for (id, entry) in obj_of(hoods, "operation.hoods")? {
                let p = format!("operation.hoods.{id}");
                let e = obj_of(entry, &p)?;
                let mua_diffuser_profile = match field(e, "mua_diffuser_profile") {
                    None => None,
                    Some(JsonValue::String(s)) => {
                        if field(e, "crossdraft_m_s").is_some() {
                            return Err(format!(
                                "{p}: supply either crossdraft_m_s or mua_diffuser_profile, \
                                 not both"
                            ));
                        }
                        Some(s.clone())
                    }
                    Some(_) => return Err(format!("{p}.mua_diffuser_profile must be a string")),
                };
                let crossdraft_m_s = match &mua_diffuser_profile {
                    Some(profile) => crate::kitchen_cfd_tables::mua_crossdraft_speed(profile)
                        .map_err(|err| format!("{p}.mua_diffuser_profile: {err}"))?,
                    None => num_in(e, "crossdraft_m_s", &p, 0.0, 10.0)?,
                };
                op.hoods.insert(
                    id.clone(),
                    HoodOp {
                        crossdraft_m_s,
                        mua_diffuser_profile,
                        side_panel_fraction: num_in(e, "side_panel_fraction", &p, 0.0, 1.0)?,
                        envelope_leakage_area_m2: opt_num_in(
                            e,
                            "envelope_leakage_area_m2",
                            &p,
                            1.0e-6,
                            100.0,
                        )?,
                    },
                );
            }
        }
        if let Some(doors) = field(m, "walk_in_doors") {
            for (id, entry) in obj_of(doors, "operation.walk_in_doors")? {
                let p = format!("operation.walk_in_doors.{id}");
                let e = obj_of(entry, &p)?;
                let strip_curtain_profile = match field(e, "strip_curtain_profile") {
                    None => None,
                    Some(JsonValue::String(s)) => {
                        if field(e, "curtain_transmission").is_some() {
                            return Err(format!(
                                "{p}: supply either curtain_transmission or \
                                 strip_curtain_profile, not both"
                            ));
                        }
                        Some(s.clone())
                    }
                    Some(_) => return Err(format!("{p}.strip_curtain_profile must be a string")),
                };
                let curtain_transmission = match &strip_curtain_profile {
                    Some(profile) => {
                        crate::kitchen_cfd_tables::walkin_strip_curtain_transmission(profile)
                            .map_err(|err| format!("{p}.strip_curtain_profile: {err}"))?
                    }
                    None => num_in(e, "curtain_transmission", &p, 0.0, 1.0)?,
                };
                let cfd_duration_closure = match field(e, "cfd_duration_closure") {
                    None => false,
                    Some(JsonValue::Bool(b)) => *b,
                    Some(_) => return Err(format!("{p}.cfd_duration_closure must be a boolean")),
                };
                op.walk_in_doors.insert(
                    id.clone(),
                    WalkInDoorOp {
                        openings_per_hour: num_in(e, "openings_per_hour", &p, 0.0, 3_600.0)?,
                        open_seconds: num_in(e, "open_seconds", &p, 0.0, 3_600.0)?,
                        door_width_m: num_in(e, "door_width_m", &p, 0.3, 5.0)?,
                        door_height_m: num_in(e, "door_height_m", &p, 0.5, 5.0)?,
                        curtain_transmission,
                        strip_curtain_profile,
                        cfd_duration_closure,
                        interior_rh: num_in(e, "interior_rh", &p, 0.0, 1.0)?,
                    },
                );
            }
        }
        if let Some(duty) = field(m, "duty_profile") {
            let d = obj_of(duty, "operation.duty_profile")?;
            let step_s = num_in(d, "step_s", "operation.duty_profile", 1.0, 3_600.0)?;
            let mut fixtures = SmallMap::new();
            let mut len = None;
            for (id, series) in obj_of(
                field(d, "fixtures").ok_or("operation.duty_profile.fixtures is required")?,
                "operation.duty_profile.fixtures",
            )? {
                let JsonValue::Array(items) = series else {
                    return Err(format!(
                        "operation.duty_profile.fixtures.{id} must be an array"
                    ));
                };
                let mut values = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        JsonValue::Number(n) if (0.0..=1.0).contains(n) => values.push(*n),
                        _ => {
                            return Err(format!(
                                "operation.duty_profile.fixtures.{id}: duty fractions must be in [0, 1]"
                            ));
                        }
                    }
                }
                if values.is_empty() || *len.get_or_insert(values.len()) != values.len() {
                    return Err("operation.duty_profile: every series must be non-empty and the same length".to_owned());
                }
                fixtures.insert(id.clone(), values);
            }
            if fixtures.is_empty() {
                return Err(
                    "operation.duty_profile.fixtures must name at least one fixture".to_owned(),
                );
            }
            op.duty = Some(DutyProfile { step_s, fixtures });
        }
        Ok(op)
    }
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
struct Rect {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

impl Rect {
    fn from_mm(b: [f64; 4]) -> Self {
        Self {
            x0: b[0],
            y0: b[1],
            x1: b[2],
            y1: b[3],
        }
    }
    fn area(self) -> f64 {
        (self.x1 - self.x0).max(0.0) * (self.y1 - self.y0).max(0.0)
    }
    fn intersection(self, o: Self) -> Self {
        Self {
            x0: self.x0.max(o.x0),
            y0: self.y0.max(o.y0),
            x1: self.x1.min(o.x1),
            y1: self.y1.min(o.y1),
        }
    }
    fn contains(self, o: Self) -> bool {
        o.x0 >= self.x0 - TOL_MM
            && o.y0 >= self.y0 - TOL_MM
            && o.x1 <= self.x1 + TOL_MM
            && o.y1 <= self.y1 + TOL_MM
    }
    fn interiors_overlap(self, o: Self) -> bool {
        let i = self.intersection(o);
        i.x1 - i.x0 > TOL_MM && i.y1 - i.y0 > TOL_MM
    }
}

fn tokens(archetype: &str) -> impl Iterator<Item = &str> {
    archetype.split('-')
}

fn is_overhead(fx: &FixtureInstance) -> bool {
    tokens(&fx.archetype_id).any(|t| OVERHEAD_TOKENS.contains(&t))
        || fx
            .si_parameters
            .keys()
            .any(|k| k.starts_with("mount_height"))
}

// Sorted `(archetype_id, needs_type1)` extracted at build time from
// `assets/kitchens/specs/equipment_dimensions.tsv`.
include!(concat!(env!("OUT_DIR"), "/kitchen_type1_table.rs"));

/// Whether the appliance needs a Type I hood: from the equipment table when
/// the archetype is listed, else from its id tokens.
fn needs_type1(fx: &FixtureInstance) -> bool {
    if is_overhead(fx) {
        return false;
    }
    bsearch_by(KITCHEN_TYPE1_TABLE.len(), &mut |i| {
        KITCHEN_TYPE1_TABLE[i].0.cmp(fx.archetype_id.as_str())
    })
    .ok()
    .map(|i| KITCHEN_TYPE1_TABLE[i].1)
    .unwrap_or_else(|| {
        // A plain skillet is cookware; a tilt skillet is a floor appliance.
        tokens(&fx.archetype_id).any(|t| TYPE1_FALLBACK_TOKENS.contains(&t))
    })
}

fn is_powered_electric(fx: &FixtureInstance) -> bool {
    fx.rated_power_w > 0.0
        && !matches!(
            fx.heating_source,
            HeatingSourceKind::GasBurner | HeatingSourceKind::PassiveInsulated
        )
}

// ---------------------------------------------------------------------------
// Report construction
// ---------------------------------------------------------------------------

#[inline(never)]
pub(crate) fn num(v: f64) -> JsonValue {
    JsonValue::Number(if v.is_finite() { v } else { 0.0 })
}
#[inline(never)]
pub(crate) fn text(v: &str) -> JsonValue {
    JsonValue::String(v.to_owned())
}
pub(crate) fn strings<'a>(items: impl IntoIterator<Item = &'a str>) -> JsonValue {
    JsonValue::Array(items.into_iter().map(text).collect())
}
#[inline(never)]
pub(crate) fn object(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert(k.to_owned(), v);
    }
    JsonValue::Object(map)
}
#[inline(never)]
pub(crate) fn round3(v: f64) -> f64 {
    (v * 1_000.0).round() / 1_000.0
}

struct Placed<'a> {
    fx: &'a FixtureInstance,
    rect: Rect,
}

/// The fixtures that are not overhead, and which of them stand on the floor rather than on another.
fn floor_of(assembly: &KitchenAssembly) -> (Vec<Placed<'_>>, Vec<usize>) {
    let floor: Vec<Placed<'_>> = assembly
        .fixtures
        .iter()
        .filter(|fx| !is_overhead(fx))
        .filter_map(|fx| {
            fx.footprint_mm().map(|b| Placed {
                fx,
                rect: Rect::from_mm(b),
            })
        })
        .collect();
    let base = (0..floor.len())
        .filter(|&i| {
            !floor.iter().enumerate().any(|(j, other)| {
                j != i
                    && other.rect.contains(floor[i].rect)
                    && (other.rect.area() > floor[i].rect.area() + 1.0
                        || (other.rect.area() - floor[i].rect.area()).abs() <= 1.0 && j < i)
            })
        })
        .collect();
    (floor, base)
}

/// The ids of the fixtures that stand on the floor, where they are in people's way.
pub(crate) fn on_the_floor(assembly: &KitchenAssembly) -> Vec<&str> {
    let (floor, base) = floor_of(assembly);
    base.iter()
        .map(|&i| floor[i].fx.fixture_id.as_str())
        .collect()
}

struct Screen<'a> {
    assembly: &'a KitchenAssembly,
    op: &'a Operation,
    vent: Option<&'a crate::kitchen_vent::VentRequest>,
    room: Rect,
    floor: Vec<Placed<'a>>,
    /// Floor fixtures not resting on another fixture: aisle and overlap edges.
    base: Vec<usize>,
    not_computed: Vec<String>,
}

impl<'a> Screen<'a> {
    fn new(
        assembly: &'a KitchenAssembly,
        op: &'a Operation,
        vent: Option<&'a crate::kitchen_vent::VentRequest>,
    ) -> Self {
        let room = Rect {
            x0: 0.0,
            y0: 0.0,
            x1: assembly.shell.width_mm,
            y1: assembly.shell.depth_mm,
        };
        let (floor, base) = floor_of(assembly);
        let not_computed = NOT_RUN.iter().map(|s| (*s).to_owned()).collect();
        Self {
            assembly,
            op,
            vent,
            room,
            floor,
            base,
            not_computed,
        }
    }

    fn report(
        mut self,
        assembly_digest: &str,
        load_findings: &[String],
    ) -> Result<JsonValue, String> {
        let layout = self.layout();
        let circuits = self.circuits();
        let gas = self.gas();
        let hoods = self.hoods()?;
        let walk_ins = self.walk_ins()?;
        let demand = self.demand()?;
        let not_computed = strings(self.not_computed.iter().map(String::as_str));
        let mut report = object(vec![
            ("schema", text(KITCHEN_RUN_REPORT_SCHEMA)),
            ("authority", text(KITCHEN_RUN_AUTHORITY)),
            ("evidence_color", text("Estimated")),
            ("is_commitment", JsonValue::Bool(false)),
            ("assembly_id", text(&self.assembly.assembly_id)),
            ("assembly_blake3", text(assembly_digest)),
            (
                "utility_limit_findings",
                strings(load_findings.iter().map(String::as_str)),
            ),
            ("layout", layout),
            ("circuits", circuits.0),
            ("powered_fixtures_without_circuit", circuits.1),
            ("gas_headers", gas),
            ("hoods", hoods.0),
            ("type1_appliances_without_type1_hood", hoods.1),
            ("walk_ins", walk_ins),
            ("demand", demand),
            (
                "screen_rules",
                object(vec![
                    (
                        "type1_rule",
                        text(
                            "equipment_dimensions.tsv utility_ports exhaust:TypeI; id tokens for unlisted archetypes",
                        ),
                    ),
                    ("type1_fallback_tokens", strings(TYPE1_FALLBACK_TOKENS)),
                    ("overhead_tokens", strings(OVERHEAD_TOKENS)),
                    ("cook_line_gap_mm", num(LINE_GAP_MM)),
                    ("imc_canopy_overhang_mm", num(IMC_CANOPY_OVERHANG_MM)),
                    (
                        "aisle_gap_mm",
                        JsonValue::Array(vec![num(AISLE_MIN_GAP_MM), num(AISLE_MAX_GAP_MM)]),
                    ),
                    ("nec_continuous_factor", num(0.8)),
                ]),
            ),
            ("not_computed", not_computed),
        ]);
        let unfed = self.burners_without_gas();
        if let (false, JsonValue::Object(m)) = (unfed.is_empty(), &mut report) {
            m.insert("gas_fixtures_without_header".to_owned(), strings(unfed));
        }
        Ok(report)
    }

    fn layout(&self) -> JsonValue {
        let out_of_room: Vec<&str> = self
            .floor
            .iter()
            .filter(|p| !self.room.contains(p.rect))
            .map(|p| p.fx.fixture_id.as_str())
            .collect();
        let mut overlaps = Vec::new();
        for (a, &i) in self.base.iter().enumerate() {
            for &j in &self.base[a + 1..] {
                let (pi, pj) = (&self.floor[i], &self.floor[j]);
                if pi.rect.interiors_overlap(pj.rect) {
                    let ov = pi.rect.intersection(pj.rect);
                    overlaps.push(object(vec![
                        (
                            "fixtures",
                            strings([pi.fx.fixture_id.as_str(), pj.fx.fixture_id.as_str()]),
                        ),
                        (
                            "overlap_mm",
                            JsonValue::Array(vec![
                                num(round3(ov.x1 - ov.x0)),
                                num(round3(ov.y1 - ov.y0)),
                            ]),
                        ),
                    ]));
                }
            }
        }
        let mut aisles = self.aisles();
        sort_slice_by(&mut aisles, |a, b| {
            a.2.total_cmp(&b.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        let aisle_rows = aisles
            .iter()
            .map(|(a, b, clear, axis)| {
                let below = self.op.min_aisle_mm.map(|min| *clear + 1.0e-9 < min);
                object(vec![
                    ("between", strings([a.as_str(), b.as_str()])),
                    ("axis", text(axis)),
                    ("clear_mm", num(round3(*clear))),
                    (
                        "below_min_aisle",
                        below.map_or(JsonValue::Null, JsonValue::Bool),
                    ),
                ])
            })
            .collect();
        object(vec![
            (
                "room_mm",
                JsonValue::Array(vec![num(self.room.x1), num(self.room.y1)]),
            ),
            ("floor_fixture_count", num(self.floor.len() as f64)),
            (
                "resting_on_other_fixture",
                strings(
                    (0..self.floor.len())
                        .filter(|i| !self.base.contains(i))
                        .map(|i| self.floor[i].fx.fixture_id.as_str()),
                ),
            ),
            ("outside_room", strings(out_of_room)),
            ("partial_overlaps", JsonValue::Array(overlaps)),
            (
                "min_aisle_mm",
                self.op.min_aisle_mm.map_or(JsonValue::Null, num),
            ),
            ("aisles", JsonValue::Array(aisle_rows)),
        ])
    }

    /// Aisles `(a, b, clear_mm, axis)` between base fixtures and walls.
    fn aisles(&self) -> Vec<(String, String, f64, &'static str)> {
        let (w, d) = (self.room.x1, self.room.y1);
        let mut edges: Vec<(String, Rect)> = self
            .base
            .iter()
            .map(|&i| (self.floor[i].fx.fixture_id.clone(), self.floor[i].rect))
            .collect();
        let fixture_count = edges.len();
        edges.push((
            "wall-west".to_owned(),
            Rect {
                x0: -1.0,
                y0: 0.0,
                x1: 0.0,
                y1: d,
            },
        ));
        edges.push((
            "wall-east".to_owned(),
            Rect {
                x0: w,
                y0: 0.0,
                x1: w + 1.0,
                y1: d,
            },
        ));
        edges.push((
            "wall-south".to_owned(),
            Rect {
                x0: 0.0,
                y0: -1.0,
                x1: w,
                y1: 0.0,
            },
        ));
        edges.push((
            "wall-north".to_owned(),
            Rect {
                x0: 0.0,
                y0: d,
                x1: w,
                y1: d + 1.0,
            },
        ));
        let mut out = Vec::new();
        for a in 0..edges.len() {
            for b in a + 1..edges.len() {
                if a >= fixture_count && b >= fixture_count {
                    continue;
                }
                let (ra, rb) = (edges[a].1, edges[b].1);
                for axis in ["x", "y"] {
                    // `axis` is the direction the aisle is crossed in.
                    let (span, gap, corridor) = if axis == "x" {
                        let span = ra.y1.min(rb.y1) - ra.y0.max(rb.y0);
                        let (lo, hi) = if ra.x1 <= rb.x0 {
                            (ra.x1, rb.x0)
                        } else {
                            (rb.x1, ra.x0)
                        };
                        (
                            span,
                            hi - lo,
                            Rect {
                                x0: lo,
                                y0: ra.y0.max(rb.y0),
                                x1: hi,
                                y1: ra.y1.min(rb.y1),
                            },
                        )
                    } else {
                        let span = ra.x1.min(rb.x1) - ra.x0.max(rb.x0);
                        let (lo, hi) = if ra.y1 <= rb.y0 {
                            (ra.y1, rb.y0)
                        } else {
                            (rb.y1, ra.y0)
                        };
                        (
                            span,
                            hi - lo,
                            Rect {
                                x0: ra.x0.max(rb.x0),
                                y0: lo,
                                x1: ra.x1.min(rb.x1),
                                y1: hi,
                            },
                        )
                    };
                    if span < AISLE_MIN_SPAN_MM
                        || !(AISLE_MIN_GAP_MM..=AISLE_MAX_GAP_MM).contains(&gap)
                    {
                        continue;
                    }
                    let blocked = edges[..fixture_count]
                        .iter()
                        .enumerate()
                        .any(|(k, (_, rk))| k != a && k != b && rk.interiors_overlap(corridor));
                    if !blocked {
                        let (na, nb) = (edges[a].0.clone(), edges[b].0.clone());
                        let (na, nb) = if na <= nb { (na, nb) } else { (nb, na) };
                        out.push((na, nb, gap, axis));
                    }
                }
            }
        }
        out
    }

    fn circuits(&self) -> (JsonValue, JsonValue) {
        let mut rows = Vec::new();
        for c in &self.assembly.circuits {
            let on: Vec<&FixtureInstance> = self
                .assembly
                .fixtures
                .iter()
                .filter(|f| f.circuit_id.as_deref() == Some(c.circuit_id.as_str()))
                .collect();
            let connected: f64 = on.iter().map(|f| f.rated_power_w).sum();
            let limit = c.max_continuous_watts();
            rows.push(object(vec![
                ("circuit_id", text(&c.circuit_id)),
                ("phases", num(f64::from(c.phases.count()))),
                ("voltage_v", num(c.voltage_v)),
                ("breaker_amps", num(c.breaker_amps)),
                ("connected_w", num(connected)),
                ("continuous_limit_w", num(round3(limit))),
                (
                    "utilization",
                    num(round3(if limit > 0.0 { connected / limit } else { 0.0 })),
                ),
                ("over_continuous_limit", JsonValue::Bool(connected > limit)),
                (
                    "fixtures",
                    strings(on.iter().map(|f| f.fixture_id.as_str())),
                ),
            ]));
        }
        let unassigned = self
            .assembly
            .fixtures
            .iter()
            .filter(|f| is_powered_electric(f) && f.circuit_id.is_none())
            .map(|f| f.fixture_id.as_str());
        (JsonValue::Array(rows), strings(unassigned))
    }

    /// The gas burners with a rating that stand on no gas line, and so count on none.
    fn burners_without_gas(&self) -> Vec<&str> {
        self.assembly
            .fixtures
            .iter()
            .filter(|f| {
                f.rated_power_w > 0.0
                    && matches!(f.heating_source, HeatingSourceKind::GasBurner)
                    && f.gas_header_id.is_none()
            })
            .map(|f| f.fixture_id.as_str())
            .collect()
    }

    fn gas(&self) -> JsonValue {
        let rows = self
            .assembly
            .gas_headers
            .iter()
            .map(|h| {
                let on: Vec<&FixtureInstance> = self
                    .assembly
                    .fixtures
                    .iter()
                    .filter(|f| f.gas_header_id.as_deref() == Some(h.header_id.as_str()))
                    .collect();
                let connected: f64 = on.iter().map(|f| f.rated_power_w).sum();
                object(vec![
                    ("header_id", text(&h.header_id)),
                    ("connected_firing_w", num(connected)),
                    ("capacity_w", num(h.max_thermal_watts)),
                    (
                        "utilization",
                        num(round3(if h.max_thermal_watts > 0.0 {
                            connected / h.max_thermal_watts
                        } else {
                            0.0
                        })),
                    ),
                    (
                        "over_capacity",
                        JsonValue::Bool(connected > h.max_thermal_watts),
                    ),
                    (
                        "fixtures",
                        strings(on.iter().map(|f| f.fixture_id.as_str())),
                    ),
                ])
            })
            .collect();
        JsonValue::Array(rows)
    }

    /// Every hood with the floor fixtures standing under it and the powered fixtures resting on
    /// each, for the ventilation optimizer (`kitchen_vent`).
    /// A base floor fixture with the powered fixtures resting on it; `None` without a facing
    /// (screen_request_in refuses that before any analysis runs).
    fn member(&self, p: &Placed<'a>) -> Option<crate::kitchen_vent::Member> {
        use crate::kitchen_vent::{Member, Side};
        let front = match p.fx.front_facing? {
            FixtureFacing::PosX => Side::XMax,
            FixtureFacing::NegX => Side::XMin,
            FixtureFacing::PosY => Side::YMax,
            FixtureFacing::NegY => Side::YMin,
        };
        let riders = self
            .floor
            .iter()
            .enumerate()
            .filter(|(j, r)| {
                !self.base.contains(j) && r.fx.rated_power_w > 0.0 && p.rect.contains(r.rect)
            })
            .map(|(_, r)| r.fx.fixture_id.clone())
            .collect();
        Some(Member {
            fixture_id: p.fx.fixture_id.clone(),
            archetype_id: p.fx.archetype_id.clone(),
            gas_fuel: p.fx.gas_header_id.is_some(),
            rect: [p.rect.x0, p.rect.y0, p.rect.x1, p.rect.y1],
            height_mm: p.fx.height_mm,
            rated_w: p.fx.rated_power_w,
            front,
            riders,
        })
    }

    /// Powered base floor fixtures under no hood, and the powered overhead fixtures (whose height
    /// above the floor the assembly does not give).
    fn unhooded(&self) -> (Vec<crate::kitchen_vent::Member>, Vec<String>) {
        let hooded: Vec<&Placed<'a>> = self
            .assembly
            .hoods
            .iter()
            .flat_map(|h| self.under_hood(h))
            .collect();
        let free = self
            .base
            .iter()
            .map(|&i| &self.floor[i])
            .filter(|p| !hooded.iter().any(|u| std::ptr::eq(*u, *p)))
            .filter_map(|p| self.member(p))
            .filter(|m| m.rated_w > 0.0 || !m.riders.is_empty())
            .collect();
        let overhead = self
            .assembly
            .fixtures
            .iter()
            .filter(|f| is_overhead(f) && f.rated_power_w > 0.0)
            .map(|f| f.fixture_id.clone())
            .collect();
        (free, overhead)
    }

    /// Fixtures that cook behind a front door (ovens, steamers): their radiant heat leaves by
    /// the door; an open fryer vat, a skillet or an open top radiates upward.
    fn door_fixtures(&self) -> SmallSet<String> {
        self.assembly
            .fixtures
            .iter()
            .filter(|f| {
                matches!(
                    f.cavity_class,
                    Some(
                        CavityClass::CombiOven
                            | CavityClass::ConvectionOven
                            | CavityClass::DeckOven
                            | CavityClass::Steamer
                    )
                )
            })
            .map(|f| f.fixture_id.clone())
            .collect()
    }

    fn exhaust_cfm(&self, hood: &ExhaustHoodSpec) -> f64 {
        self.vent
            .and_then(|v| v.delivered_cfm(&hood.hood_id))
            .unwrap_or(hood.exhaust_cfm)
    }

    fn hood_lines(&self) -> Vec<crate::kitchen_vent::HoodLine> {
        use crate::kitchen_vent::HoodLine;
        self.assembly
            .hoods
            .iter()
            .map(|hood| {
                let under = self.under_hood(hood);
                let members = self
                    .base
                    .iter()
                    .map(|&i| &self.floor[i])
                    .filter(|p| under.iter().any(|u| std::ptr::eq(*u, *p)))
                    .filter_map(|p| self.member(p))
                    .collect();
                let island = self
                    .assembly
                    .fixtures
                    .iter()
                    .find(|f| f.fixture_id == hood.hood_id)
                    .is_some_and(|f| f.archetype_id.contains("ISLAND"));
                let op = self.op.hoods.get(&hood.hood_id);
                HoodLine {
                    hood_id: hood.hood_id.clone(),
                    type_i: hood.hood_type == HoodType::TypeI,
                    island,
                    rect: [hood.x_min_mm, hood.y_min_mm, hood.x_max_mm, hood.y_max_mm],
                    canopy_height_mm: hood.canopy_height_mm,
                    exhaust_cfm: self.exhaust_cfm(hood),
                    rated_exhaust_cfm: hood.exhaust_cfm,
                    makeup_air_fraction: hood.makeup_air_fraction,
                    members,
                    crossdraft_m_s: op.map(|o| o.crossdraft_m_s),
                    side_panel_fraction: op.map(|o| o.side_panel_fraction),
                }
            })
            .collect()
    }

    /// Floor fixtures with at least half their footprint under `hood`.
    fn under_hood(&self, hood: &ExhaustHoodSpec) -> Vec<&Placed<'a>> {
        let h = Rect {
            x0: hood.x_min_mm,
            y0: hood.y_min_mm,
            x1: hood.x_max_mm,
            y1: hood.y_max_mm,
        };
        self.floor
            .iter()
            .filter(|p| p.rect.area() > 0.0 && p.rect.intersection(h).area() >= 0.5 * p.rect.area())
            .collect()
    }

    fn hoods(&mut self) -> Result<(JsonValue, JsonValue), String> {
        let mut rows = Vec::new();
        let mut hooded_grease = SmallSet::new();
        let mut not_computed = Vec::new();
        for hood in &self.assembly.hoods {
            let h = Rect {
                x0: hood.x_min_mm,
                y0: hood.y_min_mm,
                x1: hood.x_max_mm,
                y1: hood.y_max_mm,
            };
            let under = self.under_hood(hood);
            let grease: Vec<&Placed<'a>> = under
                .iter()
                .copied()
                .filter(|p| needs_type1(p.fx))
                .collect();
            if hood.hood_type == HoodType::TypeI {
                hooded_grease.extend(grease.iter().map(|p| p.fx.fixture_id.clone()));
            }
            let shortfalls = self.overhang_shortfalls(h, &under, &grease);
            let capture = self.capture(hood, h, &under, &mut not_computed)?;
            rows.push(object(vec![
                ("hood_id", text(&hood.hood_id)),
                (
                    "hood_type",
                    text(if hood.hood_type == HoodType::TypeI {
                        "TypeI"
                    } else {
                        "TypeII"
                    }),
                ),
                ("exhaust_cfm", num(self.exhaust_cfm(hood))),
                (
                    "appliances_under",
                    strings(under.iter().map(|p| p.fx.fixture_id.as_str())),
                ),
                (
                    "type1_appliances_under",
                    strings(grease.iter().map(|p| p.fx.fixture_id.as_str())),
                ),
                (
                    "open_side_overhang_shortfalls",
                    JsonValue::Array(shortfalls),
                ),
                ("capture", capture),
            ]));
        }
        self.not_computed.extend(not_computed);
        let unhooded = self
            .floor
            .iter()
            .filter(|p| needs_type1(p.fx) && !hooded_grease.contains(&p.fx.fixture_id))
            .map(|p| p.fx.fixture_id.as_str());
        Ok((JsonValue::Array(rows), strings(unhooded)))
    }

    /// IMC 507.4.1: each grease appliance's open sides need 152.4 mm of canopy.
    /// A side is closed when it sits against a wall or against another
    /// appliance under the same hood.
    fn overhang_shortfalls(
        &self,
        h: Rect,
        under: &[&Placed<'a>],
        grease: &[&Placed<'a>],
    ) -> Vec<JsonValue> {
        let mut out = Vec::new();
        for g in grease {
            let r = g.rect;
            let neighbour = |side: &str| {
                under.iter().any(|o| {
                    if o.fx.fixture_id == g.fx.fixture_id {
                        return false;
                    }
                    let q = o.rect;
                    let y_span = r.y1.min(q.y1) - r.y0.max(q.y0) > TOL_MM;
                    let x_span = r.x1.min(q.x1) - r.x0.max(q.x0) > TOL_MM;
                    match side {
                        "x_min" => y_span && (r.x0 - q.x1).abs() <= LINE_GAP_MM,
                        "x_max" => y_span && (q.x0 - r.x1).abs() <= LINE_GAP_MM,
                        "y_min" => x_span && (r.y0 - q.y1).abs() <= LINE_GAP_MM,
                        _ => x_span && (q.y0 - r.y1).abs() <= LINE_GAP_MM,
                    }
                })
            };
            let sides = [
                ("x_min", r.x0 - h.x0, r.x0 <= self.room.x0 + TOL_MM),
                ("x_max", h.x1 - r.x1, r.x1 >= self.room.x1 - TOL_MM),
                ("y_min", r.y0 - h.y0, r.y0 <= self.room.y0 + TOL_MM),
                ("y_max", h.y1 - r.y1, r.y1 >= self.room.y1 - TOL_MM),
            ];
            for (side, overhang, against_wall) in sides {
                if against_wall || neighbour(side) {
                    continue;
                }
                if overhang + 1.0e-9 < IMC_CANOPY_OVERHANG_MM {
                    out.push(object(vec![
                        ("fixture_id", text(&g.fx.fixture_id)),
                        ("side", text(side)),
                        ("overhang_mm", num(round3(overhang))),
                    ]));
                }
            }
        }
        out
    }

    /// Hood capture for the appliances `under` the hood. A hood that cannot be
    /// computed records why in `not_computed` (the caller still borrows
    /// `self.floor` through `under`, so the note is not pushed onto `self`).
    fn capture(
        &self,
        hood: &ExhaustHoodSpec,
        h: Rect,
        under: &[&Placed<'a>],
        not_computed: &mut Vec<String>,
    ) -> Result<JsonValue, String> {
        let heated: Vec<&Placed<'a>> = under
            .iter()
            .copied()
            .filter(|p| p.fx.rated_power_w > 0.0)
            .collect();
        let mut missing: Vec<&str> = heated
            .iter()
            .filter(|p| !self.op.heat_release.contains_key(&p.fx.fixture_id))
            .map(|p| p.fx.fixture_id.as_str())
            .collect();
        let hood_op = self.op.hoods.get(&hood.hood_id);
        if hood_op.is_none() {
            missing.push("operation.hoods entry (crossdraft_m_s, side_panel_fraction)");
        }
        let Some(hood_op) = hood_op.filter(|_| missing.is_empty() && !heated.is_empty()) else {
            let reason = if heated.is_empty() {
                "no powered appliance under the hood".to_owned()
            } else {
                format!("needs operation.heat_release for: {}", missing.join(", "))
            };
            not_computed.push(format!("hood_capture[{}]: {reason}", hood.hood_id));
            return Ok(object(vec![
                ("computed", JsonValue::Bool(false)),
                ("reason", text(&reason)),
            ]));
        };
        let (mut q_conv, mut q_rad) = (0.0, 0.0);
        let mut line = heated[0].rect;
        let mut surface_mm: f64 = 0.0;
        for p in &heated {
            let hr = &self.op.heat_release[&p.fx.fixture_id];
            q_conv += p.fx.rated_power_w * hr.plume_fraction;
            q_rad += p.fx.rated_power_w * hr.radiant_fraction;
            line = Rect {
                x0: line.x0.min(p.rect.x0),
                y0: line.y0.min(p.rect.y0),
                x1: line.x1.max(p.rect.x1),
                y1: line.y1.max(p.rect.y1),
            };
            surface_mm = surface_mm.max(p.fx.height_mm);
        }
        let rise_m = (hood.canopy_height_mm - surface_mm) / 1_000.0;
        if rise_m <= 0.0 {
            return Err(format!(
                "hood {}: canopy at {} mm is not above the tallest appliance under it",
                hood.hood_id, hood.canopy_height_mm
            ));
        }
        let (lw, ld) = ((line.x1 - line.x0) / 1_000.0, (line.y1 - line.y0) / 1_000.0);
        let hydraulic_m = 4.0 * lw * ld / (2.0 * (lw + ld));
        let overhang_m = ((line.x0 - h.x0)
            .min(h.x1 - line.x1)
            .min(line.y0 - h.y0)
            .min(h.y1 - line.y1)
            / 1_000.0)
            .max(0.0);
        let (hw, hd) = ((h.x1 - h.x0) / 1_000.0, (h.y1 - h.y0) / 1_000.0);
        let (canopy_w, canopy_d) = if hw >= hd { (hw, hd) } else { (hd, hw) };
        let geometry = if hood.hood_type == HoodType::TypeI {
            HoodGeometry::standard_type_i(
                rise_m,
                canopy_w,
                canopy_d,
                overhang_m,
                hood_op.side_panel_fraction,
            )
        } else {
            HoodGeometry::standard_type_ii(
                rise_m,
                canopy_w,
                canopy_d,
                overhang_m,
                hood_op.side_panel_fraction,
            )
        };
        let exhaust = self.exhaust_cfm(hood) * CFM_TO_M3_S;
        let operating = HoodOperatingPoint {
            exhaust_volume_flow_m3_s: exhaust,
            mua_volume_flow_m3_s: exhaust * hood.makeup_air_fraction,
            crossdraft_velocity_m_s: hood_op.crossdraft_m_s,
            envelope_leakage_area_m2: hood_op.envelope_leakage_area_m2,
        };
        let plume = HeskestadPlumeInputs::cooking_surface(
            q_conv,
            q_rad,
            hydraulic_m,
            rise_m,
            self.assembly.ambient.t_amb_k,
        )
        .with_barometric_pressure_pa(self.assembly.ambient.barometric_pressure_pa);
        let s = evaluate_hood_capture(plume, geometry, operating)
            .map_err(|e| format!("hood {} capture refused: {e}", hood.hood_id))?;
        let mut fields = vec![
            ("computed", JsonValue::Bool(true)),
            ("plume_convective_w", num(round3(q_conv))),
            ("room_radiant_w", num(round3(s.room_radiant_power_w))),
            ("capture_ratio", num(s.capture_ratio)),
            ("capture_efficiency", num(s.capture_efficiency)),
            (
                "captured_convective_w",
                num(round3(s.captured_convective_power_w)),
            ),
            (
                "spilled_convective_w",
                num(round3(s.spilled_convective_power_w)),
            ),
            (
                "total_room_heat_load_w",
                num(round3(s.total_room_heat_load_w)),
            ),
            ("makeup_air_supply_ratio", num(s.mua_supply_ratio)),
            (
                "kitchen_pressure_deficit_pa",
                s.kitchen_pressure_deficit_pa.map_or(JsonValue::Null, num),
            ),
            (
                "negative_pressure_backdraft_warning",
                JsonValue::Bool(s.negative_pressure_backdraft_warning),
            ),
            ("plume_rise_m", num(round3(rise_m))),
            ("cookline_hydraulic_diameter_m", num(round3(hydraulic_m))),
        ];
        if let Some(profile) = &hood_op.mua_diffuser_profile {
            fields.push(("mua_diffuser_profile", text(profile)));
            fields.push(("crossdraft_m_s", num(hood_op.crossdraft_m_s)));
            fields.push(("basis", text(crate::kitchen_cfd_tables::CFD_TABLES_BASIS)));
        }
        Ok(object(fields))
    }

    fn walk_ins(&mut self) -> Result<JsonValue, String> {
        let mut rows = Vec::new();
        for w in &self.assembly.walk_ins {
            let Some(door) = self.op.walk_in_doors.get(&w.walkin_id) else {
                self.not_computed.push(format!(
                    "walk_in_door_infiltration[{}]: needs operation.walk_in_doors entry",
                    w.walkin_id
                ));
                rows.push(object(vec![
                    ("walkin_id", text(&w.walkin_id)),
                    ("computed", JsonValue::Bool(false)),
                ]));
                continue;
            };
            let amb = &self.assembly.ambient;
            let duration_factor = if door.cfd_duration_closure {
                Some(crate::kitchen_cfd_tables::walkin_door_duration_factor(
                    door.open_seconds,
                ))
            } else {
                None
            };
            let mut spec = DoorwaySpec::gosney_olama(door.door_width_m, door.door_height_m)
                .with_open_fraction(1.0)
                .with_curtain_transmission(door.curtain_transmission)
                .with_barometric_pressure_pa(amb.barometric_pressure_pa);
            if let Some(df) = duration_factor {
                spec = spec.with_doorway_factor(df);
            }
            let s = solve_gosney_olama_infiltration(
                spec,
                MoistAirState::new(amb.t_amb_k, amb.rh_amb),
                MoistAirState::new(w.setpoint_k, door.interior_rh),
            )
            .map_err(|e| format!("walk-in {} infiltration refused: {e}", w.walkin_id))?;
            let open_s_per_hour = door.openings_per_hour * door.open_seconds;
            if open_s_per_hour > 3_600.0 {
                return Err(format!(
                    "walk-in {}: door open more than 3600 s per hour",
                    w.walkin_id
                ));
            }
            let hourly_j = s.total_refrigeration_load_w.max(0.0) * open_s_per_hour;
            let average_w = hourly_j / 3_600.0;
            let mut fields = vec![
                ("walkin_id", text(&w.walkin_id)),
                ("computed", JsonValue::Bool(true)),
                (
                    "door_open_load_w",
                    num(round3(s.total_refrigeration_load_w)),
                ),
                (
                    "door_open_sensible_w",
                    num(round3(s.sensible_infiltration_power_w)),
                ),
                (
                    "door_open_latent_w",
                    num(round3(s.latent_infiltration_power_w)),
                ),
                ("door_open_frost_w", num(round3(s.frost_fusion_power_w))),
                ("door_open_seconds_per_hour", num(round3(open_s_per_hour))),
                ("infiltration_kwh_per_hour", num(round3(hourly_j / 3.6e6))),
                ("average_infiltration_w", num(round3(average_w))),
                ("evaporator_capacity_w", num(w.evaporator_capacity_w)),
                (
                    "share_of_evaporator_capacity",
                    num(round3(if w.evaporator_capacity_w > 0.0 {
                        average_w / w.evaporator_capacity_w
                    } else {
                        0.0
                    })),
                ),
                ("curtain_transmission", num(door.curtain_transmission)),
            ];
            if let Some(profile) = &door.strip_curtain_profile {
                fields.push(("strip_curtain_profile", text(profile)));
            }
            if let Some(df) = duration_factor {
                fields.push(("doorway_duration_factor", num(round3(df))));
            }
            if door.strip_curtain_profile.is_some() || duration_factor.is_some() {
                fields.push(("basis", text(crate::kitchen_cfd_tables::CFD_TABLES_BASIS)));
            }
            rows.push(object(fields));
        }
        Ok(JsonValue::Array(rows))
    }

    fn demand(&mut self) -> Result<JsonValue, String> {
        let electric: SmallMap<&str, f64> = self
            .assembly
            .fixtures
            .iter()
            .filter(|f| is_powered_electric(f))
            .map(|f| (f.fixture_id.as_str(), f.rated_power_w))
            .collect();
        let connected_kw = electric.values().sum::<f64>() / 1_000.0;
        let Some(duty) = &self.op.duty else {
            self.not_computed.push("peak_15min_demand: needs operation.duty_profile; reporting the connected-load ceiling".to_owned());
            return Ok(object(vec![
                ("basis", text("connected_load_ceiling")),
                ("connected_electric_kw", num(round3(connected_kw))),
                ("peak_15min_kw", JsonValue::Null),
            ]));
        };
        for id in duty.fixtures.keys() {
            if !electric.contains_key(id.as_str()) {
                return Err(format!(
                    "operation.duty_profile names {id:?}, which is not a powered electric fixture"
                ));
            }
        }
        let steps = duty.fixtures.values().next().map_or(0, Vec::len);
        let profile: Vec<f64> = (0..steps)
            .map(|k| {
                duty.fixtures
                    .iter()
                    .map(|(id, s)| electric[id.as_str()] * s[k])
                    .sum::<f64>()
                    / 1_000.0
            })
            .collect();
        let (peak, kwh) = with_cx(2_082, |cx| -> Result<(f64, f64), String> {
            let meter = UtilityDemandMeterComponent::standard_15min()
                .map_err(|e| format!("meter init: {e}"))?;
            let mut state = UtilityDemandMeterState::zero();
            let mut next = UtilityDemandMeterState::zero();
            let mut out = [0.0_f64; 5];
            for kw in &profile {
                let step = meter
                    .propose(&state, duty.step_s, &[*kw, 0.0], &mut next, &mut out, cx)
                    .map_err(|e| format!("meter step: {e}"))?;
                if !matches!(step, Proposal::Step(_)) {
                    return Err("meter rejected a step".to_owned());
                }
                state = next.clone();
            }
            Ok((state.peak_demand_kw, state.cumulative_kwh))
        })?;
        let horizon_s = duty.step_s * steps as f64;
        let unprofiled = electric
            .keys()
            .filter(|id| !duty.fixtures.contains_key(**id))
            .copied();
        Ok(object(vec![
            ("basis", text("duty_profile")),
            ("connected_electric_kw", num(round3(connected_kw))),
            ("peak_15min_kw", num(round3(peak))),
            ("energy_kwh", num(round3(kwh))),
            ("horizon_s", num(horizon_s)),
            (
                "horizon_shorter_than_window",
                JsonValue::Bool(horizon_s < 900.0),
            ),
            ("fixtures_not_in_profile_counted_off", strings(unprofiled)),
        ]))
    }
}

// ---------------------------------------------------------------------------
// Metric registry (`frankensim-hzfis.3.2`)
// ---------------------------------------------------------------------------

/// Which direction of a metric is an improvement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Better {
    /// Smaller is better (load, infiltration, utilization).
    Lower,
    /// Larger is better (capture efficiency, canopy overhang).
    Higher,
    /// A fact or an input echoed back; neither direction is better.
    None,
}

impl Better {
    /// Wire token: `lower`, `higher` or `none`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lower => "lower",
            Self::Higher => "higher",
            Self::None => "none",
        }
    }
}

/// One number the report computes, under a path that stays the same from run
/// to run, so two reports can be diffed metric by metric.
#[derive(Clone, Debug, PartialEq)]
pub struct Metric {
    /// Stable path, e.g. `circuits[ckt-hot-1ph-50a].utilization`.
    pub path: String,
    /// The value, in `unit`.
    pub value: f64,
    /// SI or trade unit (`W`, `kW`, `kWh`, `cfm`, `mm`, `1` for a ratio).
    pub unit: &'static str,
    /// Which direction is an improvement.
    pub better: Better,
    /// `ungraded; <method>` for a screen, or `graded (<metric>: <verdict>)`
    /// when a committed receipt grades the model behind it.
    pub basis: String,
    /// Evidence color; every kitchen-run number is `Estimated`.
    pub color: &'static str,
}

impl Metric {
    fn to_json(&self) -> JsonValue {
        object(vec![
            ("path", text(&self.path)),
            ("value", num(self.value)),
            ("unit", text(self.unit)),
            ("better", text(self.better.as_str())),
            ("basis", text(&self.basis)),
            ("color", text(self.color)),
        ])
    }
}

/// A finding with a stable code and the subject it is about (a fixture,
/// circuit, header or hood id; pairs and sides joined with `|`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Flag {
    /// Stable code, e.g. `TYPE1_APPLIANCE_UNHOODED`.
    pub code: &'static str,
    /// What the flag is about.
    pub subject: String,
}

impl Flag {
    fn to_json(&self) -> JsonValue {
        object(vec![
            ("code", text(self.code)),
            ("subject", text(&self.subject)),
        ])
    }
}

/// `(key, unit, better)`: one numeric field of a report row; a dotted key
/// reaches into a nested object.
type Field = (&'static str, &'static str, Better);

/// One analysis in the registry: the metrics and the flags it contributes.
/// A new analysis adds its report section and one entry to [`ANALYSES`].
struct Analysis {
    metrics: fn(&JsonValue, &mut Vec<Metric>),
    flags: fn(&JsonValue, &mut Vec<Flag>),
}

const ANALYSES: [Analysis; 15] = [
    Analysis {
        metrics: layout_metrics,
        flags: layout_flags,
    },
    Analysis {
        metrics: circuit_metrics,
        flags: circuit_flags,
    },
    Analysis {
        metrics: service_metrics,
        flags: service_flags,
    },
    Analysis {
        metrics: gas_metrics,
        flags: gas_flags,
    },
    Analysis {
        metrics: hood_metrics,
        flags: hood_flags,
    },
    Analysis {
        metrics: walk_in_metrics,
        flags: no_flags,
    },
    Analysis {
        metrics: demand_metrics,
        flags: demand_flags,
    },
    Analysis {
        metrics: bill_metrics,
        flags: bill_flags,
    },
    Analysis {
        metrics: rush_metrics,
        flags: rush_flags,
    },
    Analysis {
        metrics: vent_metrics,
        flags: vent_flags,
    },
    Analysis {
        metrics: cold_metrics,
        flags: cold_flags,
    },
    Analysis {
        metrics: heat_metrics,
        flags: heat_flags,
    },
    Analysis {
        metrics: oil_metrics,
        flags: oil_flags,
    },
    Analysis {
        metrics: cooling_metrics,
        flags: cooling_flags,
    },
    Analysis {
        metrics: recipe_metrics,
        flags: recipe_flags,
    },
];

const BASIS_LAYOUT: &str =
    "ungraded; footprints from each anchor and front_facing, aisles are 300-1800 mm clear gaps";
const BASIS_CIRCUITS: &str =
    "ungraded; NEC 210.20 continuous rating, 80 % of the breaker, 3-phase aware";
const BASIS_GAS: &str = "ungraded; connected firing against the header's rated capacity";
const BASIS_HOOD: &str = "ungraded; canopy footprint and the IMC 507.4.1 152.4 mm overhang";
const BASIS_CAPTURE: &str = "ungraded; Heskestad plume capture (fs-airflow hood_plume)";
const BASIS_WALK_IN: &str = "ungraded; Gosney-Olama door infiltration (fs-airflow opening)";
const BASIS_DEMAND_METER: &str = "ungraded; exact 900 s rolling peak of the duty schedule";
const BASIS_DEMAND_CEILING: &str = "ungraded; connected-load ceiling, no duty schedule";
const BASIS_SERVICE: &str = "ungraded; NEC 220.56 kitchen-equipment demand factors (Table 220.56, \
                             never below the two largest loads; every powered fixture is a unit) \
                             plus the request's other demand, against the full service rating";
const BASIS_CARBON: &str =
    "ungraded; the bill's metered month times the request's emission factors";

const CIRCUIT_FIELDS: [Field; 6] = [
    ("phases", "count", Better::None),
    ("voltage_v", "V", Better::None),
    ("breaker_amps", "A", Better::None),
    ("connected_w", "W", Better::None),
    ("continuous_limit_w", "W", Better::None),
    ("utilization", "1", Better::Lower),
];
const GAS_FIELDS: [Field; 3] = [
    ("connected_firing_w", "W", Better::None),
    ("capacity_w", "W", Better::None),
    ("utilization", "1", Better::Lower),
];
const HOOD_FIELDS: [Field; 1] = [("exhaust_cfm", "cfm", Better::None)];
const CAPTURE_FIELDS: [Field; 11] = [
    ("capture.plume_convective_w", "W", Better::None),
    ("capture.room_radiant_w", "W", Better::Lower),
    ("capture.capture_ratio", "1", Better::Higher),
    ("capture.capture_efficiency", "1", Better::Higher),
    ("capture.captured_convective_w", "W", Better::None),
    ("capture.spilled_convective_w", "W", Better::Lower),
    ("capture.total_room_heat_load_w", "W", Better::Lower),
    ("capture.makeup_air_supply_ratio", "1", Better::None),
    ("capture.kitchen_pressure_deficit_pa", "Pa", Better::Lower),
    ("capture.plume_rise_m", "m", Better::None),
    ("capture.cookline_hydraulic_diameter_m", "m", Better::None),
];
const WALK_IN_FIELDS: [Field; 10] = [
    ("door_open_load_w", "W", Better::Lower),
    ("door_open_sensible_w", "W", Better::Lower),
    ("door_open_latent_w", "W", Better::Lower),
    ("door_open_frost_w", "W", Better::Lower),
    ("door_open_seconds_per_hour", "s", Better::Lower),
    ("infiltration_kwh_per_hour", "kWh", Better::Lower),
    ("average_infiltration_w", "W", Better::Lower),
    ("evaporator_capacity_w", "W", Better::None),
    ("share_of_evaporator_capacity", "1", Better::Lower),
    ("curtain_transmission", "1", Better::None),
];
const DEMAND_FIELDS: [Field; 4] = [
    ("connected_electric_kw", "kW", Better::Lower),
    ("peak_15min_kw", "kW", Better::Lower),
    ("energy_kwh", "kWh", Better::Lower),
    ("horizon_s", "s", Better::None),
];
const SERVICE_FIELDS: [Field; 11] = [
    ("capacity_w", "W", Better::None),
    ("kitchen_units", "count", Better::None),
    ("kitchen_connected_w", "W", Better::None),
    ("demand_factor", "1", Better::None),
    ("two_largest_w", "W", Better::None),
    ("kitchen_demand_w", "W", Better::Lower),
    ("demand_w", "W", Better::Lower),
    ("utilization", "1", Better::Lower),
    ("headroom_w", "W", Better::Higher),
    ("circuits", "count", Better::None),
    ("breaker_poles", "count", Better::None),
];
const BASIS_BILL: &str = "sum of the bill's appliance rows, each with its own basis";
const BILL_CARBON_FIELDS: [Field; 4] = [
    ("electric_kg_per_month", "kg", Better::Lower),
    ("gas_kg_per_month", "kg", Better::Lower),
    ("total_kg_per_month", "kg", Better::Lower),
    ("total_t_per_year", "t", Better::Lower),
];
const BILL_MONTH_FIELDS: [Field; 10] = [
    ("electric_kwh", "kWh", Better::Lower),
    ("gas_therm", "therm", Better::Lower),
    ("peak_15min_kw", "kW", Better::Lower),
    ("gas_peak_therm_per_h", "therm/h", Better::Lower),
    ("energy_cost", "currency", Better::Lower),
    ("demand_cost", "currency", Better::Lower),
    ("gas_cost", "currency", Better::Lower),
    ("gas_demand_cost", "currency", Better::Lower),
    ("fixed_cost", "currency", Better::None),
    ("total_cost", "currency", Better::Lower),
];
const BILL_DAY_FIELDS: [Field; 6] = [
    ("days_per_month", "count", Better::None),
    ("electric_kwh", "kWh", Better::Lower),
    ("gas_therm", "therm", Better::Lower),
    ("peak_15min_kw", "kW", Better::Lower),
    ("energy_cost", "currency", Better::Lower),
    ("gas_cost", "currency", Better::Lower),
];
const BILL_APPLIANCE_FIELDS: [Field; 10] = [
    ("electric_kwh", "kWh", Better::Lower),
    ("gas_therm", "therm", Better::Lower),
    ("peak_share_kw", "kW", Better::Lower),
    ("energy_cost", "currency", Better::Lower),
    ("idle_hours", "h", Better::Lower),
    ("preheat_kwh", "kWh", Better::Lower),
    ("idle_kwh", "kWh", Better::Lower),
    ("cooking_kwh", "kWh", Better::None),
    ("standby_kwh", "kWh", Better::Lower),
    ("cycles", "count", Better::None),
];
/// A gas hob's burner exhaust (the main burners' and the standing pilots' carbon dioxide and
/// water), compared under the exhaust's own (ungraded) basis.
const BILL_EXHAUST_FIELDS: [Field; 2] = [
    ("co2_kg", "kg", Better::Lower),
    ("h2o_kg", "kg", Better::None),
];
/// A fryer's food streams (frankensim-jm0o9.2.8): the steam its loads gave off into the oil,
/// which leaves the open vat for the hood, and the oil they carried off; compared under the
/// streams' own (ungraded) basis.
const BILL_FRY_FIELDS: [Field; 2] = [
    ("steam_kg", "kg", Better::None),
    ("oil_taken_kg", "kg", Better::None),
];
const BILL_DRAW_FIELDS: [Field; 4] = [
    ("count", "count", Better::None),
    ("water_kg", "kg", Better::None),
    ("coldest_out_k", "K", Better::None),
    ("below_180f", "count", Better::Lower),
];
/// Only the fields the appliance actually reports become metrics. Temperature
/// and water loss have no universal better direction across foods and recipes.
const BILL_LOAD_FIELDS: &[Field] = &[
    ("kg", "kg", Better::None),
    ("filled_s", "s", Better::None),
    ("heat_up_s", "s", Better::Lower),
    ("heat_up_kwh", "kWh", Better::Lower),
    ("emptied_s", "s", Better::None),
    ("out_k", "K", Better::None),
    ("water_lost_kg", "kg", Better::None),
    ("placed_s", "s", Better::None),
    ("placed_k", "K", Better::None),
    ("taken_s", "s", Better::None),
    ("centre_k", "K", Better::None),
    ("water_lost", "1", Better::None),
    ("in_s", "s", Better::None),
    ("out_s", "s", Better::None),
    ("centre_at_bath_after_s", "s", Better::Lower),
    ("mean_k", "K", Better::None),
    ("coldest_k", "K", Better::None),
    ("hottest_k", "K", Better::None),
    ("coldest_at_165f_after_s", "s", Better::None),
    ("part_boiled_dry_after_s", "s", Better::None),
    ("absorbed_kwh", "kWh", Better::None),
];
const BILL_STARTUP_FIELDS: [Field; 8] = [
    ("all_on_at_arrival.peak_15min_kw", "kW", Better::None),
    ("card.peak_15min_kw", "kW", Better::Lower),
    ("day_peak_kw_saved", "kW", Better::Higher),
    ("month_peak_kw_all_on", "kW", Better::None),
    ("month_peak_kw_card", "kW", Better::Lower),
    ("demand_saved_per_month", "currency", Better::Higher),
    ("energy_saved_per_month", "currency", Better::Higher),
    ("saved_per_month", "currency", Better::Higher),
];
const BILL_STARTUP_ROW_FIELDS: [Field; 3] = [
    ("switch_on_s", "s", Better::None),
    ("ready_s", "s", Better::None),
    ("preheat_s", "s", Better::Lower),
];
const BILL_IDLE_FIELDS: [Field; 4] = [
    ("idle_hours_per_year", "h", Better::Lower),
    ("idle_kwh_per_year", "kWh", Better::Lower),
    ("idle_therm_per_year", "therm", Better::Lower),
    ("idle_cost_per_year", "currency", Better::Lower),
];
const BILL_SETBACK_FIELDS: [Field; 5] = [
    ("gaps_per_month", "count", Better::None),
    ("kwh_saved_per_year", "kWh", Better::Higher),
    ("therm_saved_per_year", "therm", Better::Higher),
    ("cost_saved_per_year", "currency", Better::Higher),
    ("readiness_lost_min", "min", Better::Lower),
];

/// A `kitchen-rush` replay attached as the report's `rush` section (by `kitchen-whatif --rush`).
const BASIS_RUSH: &str = "ungraded; POS tickets replayed through the stations and cooks \
                          (kitchen-rush), fryer cooks from the vat and food physics";
const RUSH_TICKET_FIELDS: [Field; 4] = [
    ("p50_min", "min", Better::Lower),
    ("p90_min", "min", Better::Lower),
    ("max_min", "min", Better::Lower),
    ("unfinished", "count", Better::Lower),
];
const RUSH_ARRIVAL_FIELDS: [Field; 2] = [
    ("tickets_per_hour", "tickets/h", Better::Higher),
    ("covers_per_hour", "covers/h", Better::Higher),
];
const RUSH_COMPLETION_FIELDS: [Field; 2] = [
    ("completed_tickets_per_hour", "tickets/h", Better::Higher),
    ("completed_covers_per_hour", "covers/h", Better::Higher),
];
const RUSH_INTERVAL_FIELDS: [Field; 2] = [
    ("p90_min", "min", Better::Lower),
    ("binding_wait_min", "min", Better::Lower),
];
const RUSH_STATION_FIELDS: [Field; 7] = [
    ("basket_utilization", "1", Better::None),
    ("slots", "count", Better::None),
    ("slot_utilization", "1", Better::None),
    ("mean_cook_s", "s", Better::Lower),
    ("max_cook_s", "s", Better::Lower),
    ("oil_low_k", "K", Better::Higher),
    ("cook_minutes", "min", Better::None),
];
const RUSH_COOK_FIELDS: [Field; 1] = [("utilization", "1", Better::None)];

fn rush_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    let Some(rush) = key(r, "rush") else {
        return;
    };
    if let Some(t) = key(rush, "tickets") {
        push_fields(out, "rush.tickets", t, &RUSH_TICKET_FIELDS, BASIS_RUSH);
        push_fields(
            out,
            "rush.tickets",
            t,
            &RUSH_COMPLETION_FIELDS,
            "ungraded, completed checks from first arrival through last finish or closing",
        );
    }
    if let Some(a) = key(rush, "achievable") {
        push_fields(
            out,
            "rush.achievable",
            a,
            &RUSH_ARRIVAL_FIELDS,
            "ungraded, arrival rate over a finite burst at the p90 target, excludes queue drain",
        );
        push_fields(
            out,
            "rush.achievable",
            a,
            &RUSH_COMPLETION_FIELDS,
            "ungraded, first arrival through last finish at the passing compression",
        );
    }
    for row in items(key(rush, "intervals")) {
        if let Some(start) = string_of(key(row, "start")) {
            let path = format!("rush.intervals[{start}]");
            push_fields(out, &path, row, &RUSH_INTERVAL_FIELDS, BASIS_RUSH);
        }
    }
    for row in items(key(rush, "stations")) {
        if let (Some(id), Some(basis)) =
            (string_of(key(row, "station")), string_of(key(row, "basis")))
        {
            let path = format!("rush.stations[{id}]");
            push_fields(out, &path, row, &RUSH_STATION_FIELDS, basis);
        }
    }
    for row in items(key(rush, "cooks")) {
        if let Some(group) = string_of(key(row, "group")) {
            let path = format!("rush.cooks[{group}]");
            push_fields(out, &path, row, &RUSH_COOK_FIELDS, BASIS_RUSH);
        }
    }
}

fn rush_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    let Some(rush) = key(r, "rush") else {
        return;
    };
    for row in items(key(rush, "unfinished")) {
        if let Some(id) = string_of(key(row, "ticket")) {
            out.push(Flag {
                code: "RUSH_TICKET_UNFINISHED",
                subject: id.to_owned(),
            });
        }
    }
    // Saved v1 reports may have only the displayed minutes. Prefer the replay's
    // decision in seconds whenever available, including a near-threshold pass.
    let target = number_of(dotted(rush, "achievable.p90_target_min"));
    for row in items(key(rush, "intervals")) {
        let over = match key(row, "p90_over_target") {
            Some(JsonValue::Bool(over)) => *over,
            _ => target.is_some_and(|limit| match number_of(key(row, "p90_min")) {
                Some(minutes) => minutes > limit,
                None => number_of(key(row, "unfinished")).is_some_and(|u| u > 0.0),
            }),
        };
        if let (true, Some(start)) = (over, string_of(key(row, "start"))) {
            out.push(Flag {
                code: "RUSH_P90_OVER_TARGET",
                subject: start.to_owned(),
            });
        }
    }
}

/// The `ventilation` section (`kitchen_vent`): each hood's installed, current and best rates,
/// demand control, and the year's make-up-air and fan cost per scenario.
const VENT_HOOD_FIELDS: [Field; 1] = [("installed_exhaust_cfm", "cfm", Better::None)];
const VENT_FAN_FIELDS: [Field; 8] = [
    ("volume_flow_m3_s", "m3/s", Better::None),
    ("mass_flow_kg_s", "kg/s", Better::None),
    ("total_pressure_pa", "Pa", Better::None),
    ("electrical_power_w", "W", Better::None),
    ("gas_heat_w", "W", Better::None),
    ("rejected_heat_w", "W", Better::None),
    ("current_shortfall_cfm", "cfm", Better::Lower),
    ("best_shortfall_cfm", "cfm", Better::Lower),
];
const VENT_ARRANGEMENT_FIELDS: [Field; 5] = [
    ("capture_cfm", "cfm", Better::Lower),
    ("idle_capture_cfm", "cfm", Better::Lower),
    ("code_floor_cfm", "cfm", Better::None),
    ("recommended_cfm", "cfm", Better::Lower),
    ("capture_efficiency_at_installed", "1", Better::Higher),
];
const VENT_DCKV_FIELDS: [Field; 3] = [
    ("floor_cfm", "cfm", Better::None),
    ("design_cfm", "cfm", Better::Lower),
    ("mean_running_cfm", "cfm", Better::Lower),
];
const VENT_COST_FIELDS: [Field; 5] = [
    ("cfm_h", "cfm-h", Better::Lower),
    ("heating", "currency", Better::Lower),
    ("cooling", "currency", Better::Lower),
    ("fans", "currency", Better::Lower),
    ("total", "currency", Better::Lower),
];

fn vent_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    let Some(vent) = key(r, "ventilation") else {
        return;
    };
    for hood in items(key(vent, "hoods")) {
        let (Some(id), Some(basis)) = (
            string_of(key(hood, "hood_id")),
            string_of(key(hood, "basis")),
        ) else {
            continue;
        };
        let path = format!("ventilation.hoods[{id}]");
        push_fields(out, &path, hood, &VENT_HOOD_FIELDS, basis);
        if let Some(fan) = key(hood, "exhaust_fan") {
            push_fields(
                out,
                &format!("{path}.exhaust_fan"),
                fan,
                &VENT_FAN_FIELDS,
                "ungraded",
            );
        }
        for part in ["current", "best"] {
            if let Some(a) = key(hood, part) {
                let p = format!("{path}.{part}");
                push_fields(out, &p, a, &VENT_ARRANGEMENT_FIELDS, basis);
            }
        }
        if let Some(d) = key(hood, "dckv")
            && !matches!(key(d, "meets_design"), Some(JsonValue::Bool(false)))
        {
            push_fields(out, &format!("{path}.dckv"), d, &VENT_DCKV_FIELDS, basis);
        }
        if let Some(a) = key(hood, "annual") {
            let cost_basis = string_of(key(a, "basis")).unwrap_or(basis);
            for row in items(key(a, "scenarios")) {
                // Keep the bill in the report, but never reward a fan for falling short.
                if matches!(key(row, "meets_design"), Some(JsonValue::Bool(false))) {
                    continue;
                }
                if let Some(name) = string_of(key(row, "scenario")) {
                    let p = format!("{path}.annual[{name}]");
                    push_fields(out, &p, row, &VENT_COST_FIELDS, cost_basis);
                }
            }
        }
    }
}

fn vent_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    let Some(vent) = key(r, "ventilation") else {
        return;
    };
    for hood in items(key(vent, "hoods")) {
        let Some(id) = string_of(key(hood, "hood_id")) else {
            continue;
        };
        for (field, code) in [
            ("capture_below_code_floor", "CODE_FLOOR_ABOVE_CAPTURE"),
            ("installed_below_capture", "INSTALLED_EXHAUST_BELOW_CAPTURE"),
            ("fan_below_requirement", "HOOD_FAN_BELOW_REQUIREMENT"),
            (
                "fan_below_dckv_requirement",
                "HOOD_FAN_BELOW_DCKV_REQUIREMENT",
            ),
        ] {
            if matches!(key(hood, field), Some(JsonValue::Bool(true))) {
                out.push(Flag {
                    code,
                    subject: id.to_owned(),
                });
            }
        }
        if !items(key(hood, "back_panel_rows")).is_empty() {
            out.push(Flag {
                code: "HOOD_BACK_PANEL_ASSUMED",
                subject: id.to_owned(),
            });
        }
    }
}

/// The `cold_rooms` section (`kitchen_cold`): each room's outage hold times, door-discipline
/// days and hottest-hour refrigeration, and the ice machine's harvest.
const COLD_SCENARIO_FIELDS: [Field; 2] = [
    ("air_min", "min", Better::Higher),
    ("energy_closure", "1", Better::Lower),
];
const COLD_PRODUCT_FIELDS: [Field; 2] = [
    ("core_min", "min", Better::Higher),
    ("warmest_min", "min", Better::Higher),
];
const COLD_DAY_FIELDS: [Field; 6] = [
    ("kwh", "kWh", Better::Lower),
    ("cost", "currency", Better::Lower),
    ("door_kwh", "kWh", Better::Lower),
    ("door_cost", "currency", Better::Lower),
    ("box_peak_k", "K", Better::Lower),
    ("runtime", "1", Better::None),
];
const COLD_DOOR_FIELDS: [Field; 4] = [
    ("curtain_kwh_saved_per_year", "kWh", Better::Higher),
    ("curtain_saved_per_year", "currency", Better::Higher),
    ("gasket_leak_kwh_per_year", "kWh", Better::Lower),
    ("gasket_leak_cost_per_year", "currency", Better::Lower),
];
const FROST_FIELDS: [Field; 7] = [
    ("clean_air_capacity_w", "W", Better::Higher),
    ("min_air_capacity_w", "W", Better::Higher),
    ("before_defrost_air_capacity_w", "W", Better::Higher),
    ("after_defrost_air_capacity_w", "W", Better::Higher),
    ("peak_frost_kg", "kg", Better::Lower),
    ("drained_kg", "kg", Better::None),
    ("coil_defrost_kwh", "kWh", Better::None),
];
const COLD_SUMMER_FIELDS: [Field; 8] = [
    ("condenser_ambient_k", "K", Better::None),
    ("capacity_w", "W", Better::Higher),
    ("compressor_w", "W", Better::Lower),
    ("cop", "1", Better::Higher),
    ("capacity_vs_rated", "1", Better::None),
    ("peak_hour_load_w", "W", Better::Lower),
    ("hours_to_carry_day", "h", Better::Lower),
    ("rejection_w", "W", Better::None),
];
const COLD_ICE_FIELDS: [Field; 7] = [
    ("rating.harvest_kg_per_day", "kg/d", Better::Higher),
    ("rating.compressor_w", "W", Better::Lower),
    ("summer.harvest_kg_per_day", "kg/d", Better::Higher),
    ("summer.compressor_w", "W", Better::Lower),
    ("summer.heat_rejected_w", "W", Better::Lower),
    ("summer.derating", "1", Better::Lower),
    ("summer.bin_fill_h", "h", Better::Lower),
];

fn cold_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    let Some(cold) = key(r, "cold_rooms") else {
        return;
    };
    for room in items(key(cold, "rooms")) {
        let (Some(id), Some(basis)) = (
            string_of(key(room, "room_id")),
            string_of(key(room, "basis")),
        ) else {
            continue;
        };
        let path = format!("cold_rooms.rooms[{id}]");
        if let Some(o) = key(room, "outage") {
            for scenario in ["door_shut", "planned_openings"] {
                let Some(s) = key(o, scenario) else {
                    continue;
                };
                let p = format!("{path}.outage.{scenario}");
                push_fields(out, &p, s, &COLD_SCENARIO_FIELDS, basis);
                for row in items(key(s, "products")) {
                    if let Some(class) = string_of(key(row, "class")) {
                        let pp = format!("{p}.products[{class}]");
                        push_fields(out, &pp, row, &COLD_PRODUCT_FIELDS, basis);
                    }
                }
            }
        }
        if let Some(d) = key(room, "door_discipline") {
            let p = format!("{path}.door_discipline");
            push_fields(out, &p, d, &COLD_DOOR_FIELDS, basis);
            for row in items(key(d, "days")) {
                if let Some(v) = string_of(key(row, "variant")) {
                    push_fields(out, &format!("{p}[{v}]"), row, &COLD_DAY_FIELDS, basis);
                    if let Some(frost) = key(row, "frost") {
                        push_fields(
                            out,
                            &format!("{p}[{v}].frost"),
                            frost,
                            &FROST_FIELDS,
                            "ungraded",
                        );
                    }
                }
            }
        }
        if let Some(s) = key(room, "summer") {
            let p = format!("{path}.summer");
            push_fields(out, &p, s, &COLD_SUMMER_FIELDS, basis);
        }
    }
    if let Some(ice) = key(cold, "ice_machine") {
        if let (Some(id), Some(basis)) = (
            string_of(key(ice, "fixture_id")),
            string_of(key(ice, "basis")),
        ) {
            let p = format!("cold_rooms.ice_machine[{id}]");
            push_fields(out, &p, ice, &COLD_ICE_FIELDS, basis);
        }
    }
}

fn cold_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    let Some(cold) = key(r, "cold_rooms") else {
        return;
    };
    for room in items(key(cold, "rooms")) {
        let Some(id) = string_of(key(room, "room_id")) else {
            continue;
        };
        for (path, code) in [
            ("summer.capacity_short", "COLD_ROOM_SHORT_AT_HOTTEST_HOUR"),
            (
                "door_discipline.above_limit_on_planned_day",
                "COLD_ROOM_ABOVE_HOLD_LIMIT_ON_PLANNED_DAY",
            ),
        ] {
            if matches!(dotted(room, path), Some(JsonValue::Bool(true))) {
                out.push(Flag {
                    code,
                    subject: id.to_owned(),
                });
            }
        }
    }
}

const HEAT_ROOM_FIELDS: [Field; 4] = [
    ("peak_air_k", "K", Better::Lower),
    ("peak_rh", "1", Better::Lower),
    ("peak_heat_w", "W", Better::Lower),
    ("supply_dry_kg_s", "kg/s", Better::None),
];

const HEAT_STATION_FIELDS: [Field; 8] = [
    ("peak.hour", "h", Better::None),
    ("peak.wbgt_k", "K", Better::Lower),
    ("peak.globe_k", "K", Better::Lower),
    ("peak.air_k", "K", Better::Lower),
    ("peak.heat_index_k", "K", Better::Lower),
    ("hours_in_scope", "h", Better::Lower),
    ("hours_high_radiant", "h", Better::Lower),
    ("hours_control", "h", Better::Lower),
];

fn heat_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    let Some(heat) = key(r, "heat") else {
        return;
    };
    let Some(basis) = string_of(key(heat, "basis")) else {
        return;
    };
    for day in items(key(heat, "day_types")) {
        let Some(d) = string_of(key(day, "day_type")) else {
            continue;
        };
        if let Some(room) = key(day, "room") {
            push_fields(
                out,
                &format!("heat[{d}].room"),
                room,
                &HEAT_ROOM_FIELDS,
                basis,
            );
        }
        for st in items(key(day, "stations")) {
            if let Some(id) = string_of(key(st, "station_id")) {
                let p = format!("heat[{d}].stations[{id}]");
                push_fields(out, &p, st, &HEAT_STATION_FIELDS, basis);
            }
        }
    }
}

fn heat_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    let Some(heat) = key(r, "heat") else {
        return;
    };
    for day in items(key(heat, "day_types")) {
        for st in items(key(day, "stations")) {
            let Some(id) = string_of(key(st, "station_id")) else {
                continue;
            };
            for (hours, code) in [
                ("hours_in_scope", "INDOOR_HEAT_RULE_APPLIES"),
                ("hours_high_radiant", "HIGH_RADIANT_HEAT_AREA"),
                ("hours_control", "INDOOR_HEAT_CONTROL_MEASURES_REQUIRED"),
            ] {
                if number_of(key(st, hours)).is_some_and(|h| h > 0.0) {
                    out.push(Flag {
                        code,
                        subject: id.to_owned(),
                    });
                }
            }
        }
    }
}

const OIL_FIELDS: [Field; 6] = [
    ("first_life_days", "d", Better::Higher),
    ("mean_life_days", "d", Better::Higher),
    ("tpm_at_change_pct", "%", Better::None),
    ("changes_per_month", "count", Better::Lower),
    ("oil_kg_per_month", "kg", Better::Lower),
    ("oil_cost_per_month", "currency", Better::Lower),
];

const OIL_DAY_FIELDS: [Field; 3] = [
    ("oil_uptake_kg", "kg", Better::None),
    ("oil_absorbed_kg", "kg", Better::None),
    ("oil_film_kg", "kg", Better::None),
];
const OIL_SAVED_FIELDS: [Field; 2] = [
    ("oil_kg_saved_per_month", "kg", Better::Higher),
    ("oil_cost_saved_per_month", "currency", Better::Higher),
];

fn oil_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    let Some(oil) = key(r, "oil") else {
        return;
    };
    let Some(basis) = string_of(key(oil, "basis")) else {
        return;
    };
    let scenario = |out: &mut Vec<Metric>, path: &str, row: &JsonValue| {
        push_fields(out, path, row, &OIL_FIELDS, basis);
        for day in items(key(row, "day_types")) {
            if let Some(name) = string_of(key(day, "day_type")) {
                let p = format!("{path}.day_types[{name}]");
                push_fields(out, &p, day, &OIL_DAY_FIELDS, basis);
            }
        }
    };
    for fryer in items(key(oil, "fryers")) {
        let Some(id) = string_of(key(fryer, "fixture_id")) else {
            continue;
        };
        let p = format!("oil.fryers[{id}]");
        scenario(out, &p, fryer);
        for alt in items(key(fryer, "alternatives")) {
            if let Some(action) = string_of(key(alt, "action")) {
                let ap = format!("{p}.alternatives[{action}]");
                scenario(out, &ap, alt);
                push_fields(out, &ap, alt, &OIL_SAVED_FIELDS, basis);
            }
        }
    }
}

const COOLING_LOAD_FIELDS: [Field; 7] = [
    ("food_kg", "kg", Better::None),
    ("core.stage1_min", "min", Better::Lower),
    ("core.total_min", "min", Better::Lower),
    ("worst.stage1_min", "min", Better::Lower),
    ("worst.total_min", "min", Better::Lower),
    ("stage1_margin_min", "min", Better::Higher),
    ("total_margin_min", "min", Better::Higher),
];
const COOLING_DEVICE_FIELDS: [Field; 3] = [
    ("air_peak_k", "K", Better::Lower),
    ("air_rise_k", "K", Better::Lower),
    ("ice_left_kg", "kg", Better::Higher),
];
const HOLD_FIELDS: [Field; 3] = [
    ("core_above_min", "min", Better::Higher),
    ("worst_above_min", "min", Better::Higher),
    ("holder_low_k", "K", Better::Higher),
];

/// The `cooling` section (`kitchen_cooling`): each product, container and device run alone,
/// each batch and its loads, and each hot-holding case.
fn cooling_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    let Some(cooling) = key(r, "cooling") else {
        return;
    };
    let ids = |row: &JsonValue, keys: &[&str]| -> Option<String> {
        keys.iter()
            .map(|k| string_of(key(row, k)))
            .collect::<Option<Vec<_>>>()
            .map(|v| v.join("|"))
    };
    for row in items(key(cooling, "runs")) {
        let (Some(id), Some(basis)) = (
            ids(row, &["product", "container", "device"]),
            string_of(key(row, "basis")),
        ) else {
            continue;
        };
        let p = format!("cooling.runs[{id}]");
        push_fields(out, &p, row, &COOLING_LOAD_FIELDS, basis);
        push_fields(out, &p, row, &COOLING_DEVICE_FIELDS, basis);
    }
    for batch in items(key(cooling, "batches")) {
        let (Some(id), Some(basis)) = (
            string_of(key(batch, "batch_id")),
            string_of(key(batch, "basis")),
        ) else {
            continue;
        };
        let p = format!("cooling.batches[{id}]");
        push_fields(out, &p, batch, &COOLING_DEVICE_FIELDS, basis);
        for row in items(key(batch, "loads")) {
            if let Some(load) = ids(row, &["product", "container"]) {
                push_fields(
                    out,
                    &format!("{p}.loads[{load}]"),
                    row,
                    &COOLING_LOAD_FIELDS,
                    basis,
                );
            }
        }
    }
    for row in items(dotted(cooling, "holding.runs")) {
        let (Some(id), Some(basis)) = (
            ids(row, &["product", "container", "holder"]),
            string_of(key(row, "basis")),
        ) else {
            continue;
        };
        push_fields(
            out,
            &format!("cooling.holding[{id}]"),
            row,
            &HOLD_FIELDS,
            basis,
        );
    }
}

fn cooling_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    let Some(cooling) = key(r, "cooling") else {
        return;
    };
    let sections: [(Option<&JsonValue>, &'static str, &[&str]); 3] = [
        (
            key(cooling, "runs"),
            "COOLING_FAILS_TWO_STAGE_RULE",
            &["product", "container", "device"],
        ),
        (
            key(cooling, "batches"),
            "COOLING_BATCH_FAILS_TWO_STAGE_RULE",
            &["batch_id"],
        ),
        (
            dotted(cooling, "holding.runs"),
            "HOT_HOLD_FALLS_BELOW_LIMIT",
            &["product", "container", "holder"],
        ),
    ];
    for (rows, code, keys) in sections {
        for row in items(rows) {
            if matches!(key(row, "passes"), Some(JsonValue::Bool(false))) {
                out.push(Flag {
                    code,
                    subject: keys
                        .iter()
                        .filter_map(|k| string_of(key(row, k)))
                        .collect::<Vec<_>>()
                        .join("|"),
                });
            }
        }
    }
    for row in items(key(cooling, "batches")) {
        if matches!(key(row, "fits"), Some(JsonValue::Bool(false))) {
            if let Some(id) = string_of(key(row, "batch_id")) {
                out.push(Flag {
                    code: "COOLING_BATCH_OVER_CAPACITY",
                    subject: id.to_owned(),
                });
            }
        }
    }
}

const RECIPE_FIELDS: [Field; 6] = [
    ("served.took_s", "s", Better::Lower),
    ("served.core_k", "K", Better::None),
    ("served.mean_k", "K", Better::None),
    ("served.weight_kg", "kg", Better::None),
    ("served.yield_fraction", "1", Better::Higher),
    ("served.crisp_margin_k", "K", Better::Higher),
];
const RECIPE_APPLIANCE_FIELDS: [Field; 1] = [("electric_kwh", "kWh", Better::Lower)];

/// The `recipe` section (`kitchen_recipe`): each batch as it is served, and the electricity each
/// appliance drew on the way.
fn recipe_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    let Some(recipe) = key(r, "recipe") else {
        return;
    };
    let Some(basis) = string_of(key(recipe, "basis")) else {
        return;
    };
    for (rows, name, id, fields) in [
        ("batches", "recipe.batches", "batch_id", &RECIPE_FIELDS[..]),
        (
            "appliances",
            "recipe.appliances",
            "fixture_id",
            &RECIPE_APPLIANCE_FIELDS[..],
        ),
    ] {
        for row in items(key(recipe, rows)) {
            if let Some(id) = string_of(key(row, id)) {
                push_fields(out, &format!("{name}[{id}]"), row, fields, basis);
            }
        }
    }
}

/// Batches whose numbers are known to miss a measurement.
fn recipe_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    for batch in items(dotted(r, "recipe.batches")) {
        if string_of(key(batch, "known_gap")).is_some()
            && let Some(id) = string_of(key(batch, "batch_id"))
        {
            out.push(Flag {
                code: "RECIPE_BREAD_BAKES_LATE_AND_DRIES_OUT",
                subject: id.to_owned(),
            });
        }
    }
}

fn oil_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    let Some(oil) = key(r, "oil") else {
        return;
    };
    for fryer in items(key(oil, "fryers")) {
        let Some(id) = string_of(key(fryer, "fixture_id")) else {
            continue;
        };
        if matches!(
            key(fryer, "passes_limit_in_one_day"),
            Some(JsonValue::Bool(true))
        ) {
            out.push(Flag {
                code: "FRYER_OIL_PASSES_DISCARD_LIMIT_IN_ONE_DAY",
                subject: id.to_owned(),
            });
        }
    }
}

/// Every number a kitchen-run report computes, in registry order. Derived
/// from the report's sections, never from its own `metrics` array, so a v1
/// report written before the array existed yields the same list.
#[must_use]
pub fn report_metrics(report: &JsonValue) -> Vec<Metric> {
    let mut out = Vec::new();
    for analysis in &ANALYSES {
        (analysis.metrics)(report, &mut out);
    }
    out
}

/// Every finding in a kitchen-run report, sorted and de-duplicated.
#[must_use]
pub fn report_flags(report: &JsonValue) -> Vec<Flag> {
    let mut out = Vec::new();
    for analysis in &ANALYSES {
        (analysis.flags)(report, &mut out);
    }
    sort_slice_by(&mut out, Ord::cmp);
    out.dedup();
    out
}

/// `report` with its `metrics` and `flags` arrays (re)computed from its sections.
pub(crate) fn with_registry(mut report: JsonValue) -> JsonValue {
    let metrics = JsonValue::Array(
        report_metrics(&report)
            .iter()
            .map(Metric::to_json)
            .collect(),
    );
    let flags = JsonValue::Array(report_flags(&report).iter().map(Flag::to_json).collect());
    if let JsonValue::Object(m) = &mut report {
        m.insert("metrics".to_owned(), metrics);
        m.insert("flags".to_owned(), flags);
    }
    report
}

fn key<'a>(v: &'a JsonValue, k: &str) -> Option<&'a JsonValue> {
    match v {
        JsonValue::Object(m) => m.get(k).filter(|x| !matches!(x, JsonValue::Null)),
        _ => None,
    }
}

fn dotted<'a>(v: &'a JsonValue, path: &str) -> Option<&'a JsonValue> {
    path.split('.').try_fold(v, |cur, k| key(cur, k))
}

fn items(v: Option<&JsonValue>) -> &[JsonValue] {
    match v {
        Some(JsonValue::Array(a)) => a,
        _ => &[],
    }
}

fn string_of(v: Option<&JsonValue>) -> Option<&str> {
    match v {
        Some(JsonValue::String(s)) => Some(s),
        _ => None,
    }
}

fn number_of(v: Option<&JsonValue>) -> Option<f64> {
    match v {
        Some(JsonValue::Number(n)) => Some(*n),
        _ => None,
    }
}

fn is_true(v: Option<&JsonValue>) -> bool {
    matches!(v, Some(JsonValue::Bool(true)))
}

/// The strings of a JSON array joined with `|`.
fn joined(v: Option<&JsonValue>) -> String {
    items(v)
        .iter()
        .filter_map(|x| string_of(Some(x)))
        .collect::<Vec<_>>()
        .join("|")
}

fn push_fields(
    out: &mut Vec<Metric>,
    prefix: &str,
    row: &JsonValue,
    fields: &[Field],
    basis: &str,
) {
    for &(k, unit, better) in fields {
        if let Some(value) = number_of(dotted(row, k)) {
            out.push(Metric {
                path: format!("{prefix}.{k}"),
                value,
                unit,
                better,
                basis: basis.to_owned(),
                color: "Estimated",
            });
        }
    }
}

/// `fields` of every row of the array `section`, under `section[<id>]`.
fn push_rows(
    out: &mut Vec<Metric>,
    report: &JsonValue,
    section: &str,
    id_key: &str,
    fields: &[Field],
    basis: &str,
) {
    for row in items(key(report, section)) {
        if let Some(id) = string_of(key(row, id_key)) {
            push_fields(out, &format!("{section}[{id}]"), row, fields, basis);
        }
    }
}

fn layout_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    let room = items(dotted(r, "layout.room_mm"));
    let layout = key(r, "layout");
    let mut push = |path: String, value: Option<f64>, unit, better| {
        if let Some(value) = value {
            out.push(Metric {
                path,
                value,
                unit,
                better,
                basis: BASIS_LAYOUT.to_owned(),
                color: "Estimated",
            });
        }
    };
    push(
        "layout.room_width_mm".to_owned(),
        number_of(room.first()),
        "mm",
        Better::None,
    );
    push(
        "layout.room_depth_mm".to_owned(),
        number_of(room.get(1)),
        "mm",
        Better::None,
    );
    push(
        "layout.floor_fixture_count".to_owned(),
        layout.and_then(|l| number_of(key(l, "floor_fixture_count"))),
        "count",
        Better::None,
    );
    for a in items(dotted(r, "layout.aisles")) {
        let id = format!(
            "{}|{}",
            joined(key(a, "between")),
            string_of(key(a, "axis")).unwrap_or("")
        );
        push(
            format!("layout.aisles[{id}].clear_mm"),
            number_of(key(a, "clear_mm")),
            "mm",
            Better::Higher,
        );
    }
    for ov in items(dotted(r, "layout.partial_overlaps")) {
        let id = joined(key(ov, "fixtures"));
        let mm = items(key(ov, "overlap_mm"));
        push(
            format!("layout.partial_overlaps[{id}].overlap_x_mm"),
            number_of(mm.first()),
            "mm",
            Better::Lower,
        );
        push(
            format!("layout.partial_overlaps[{id}].overlap_y_mm"),
            number_of(mm.get(1)),
            "mm",
            Better::Lower,
        );
    }
}

fn layout_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    for id in items(dotted(r, "layout.outside_room")) {
        if let Some(id) = string_of(Some(id)) {
            out.push(Flag {
                code: "FIXTURE_OUTSIDE_ROOM",
                subject: id.to_owned(),
            });
        }
    }
    for ov in items(dotted(r, "layout.partial_overlaps")) {
        out.push(Flag {
            code: "FIXTURES_OVERLAP",
            subject: joined(key(ov, "fixtures")),
        });
    }
    for a in items(dotted(r, "layout.aisles")) {
        if is_true(key(a, "below_min_aisle")) {
            out.push(Flag {
                code: "AISLE_BELOW_MINIMUM",
                subject: format!(
                    "{}|{}",
                    joined(key(a, "between")),
                    string_of(key(a, "axis")).unwrap_or("")
                ),
            });
        }
    }
}

fn circuit_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    push_rows(
        out,
        r,
        "circuits",
        "circuit_id",
        &CIRCUIT_FIELDS,
        BASIS_CIRCUITS,
    );
}

fn circuit_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    for c in items(key(r, "circuits")) {
        if is_true(key(c, "over_continuous_limit")) {
            out.push(Flag {
                code: "NEC_CONTINUOUS_LOAD_EXCEEDED",
                subject: string_of(key(c, "circuit_id")).unwrap_or("").to_owned(),
            });
        }
    }
    for id in items(key(r, "powered_fixtures_without_circuit")) {
        if let Some(id) = string_of(Some(id)) {
            out.push(Flag {
                code: "POWERED_FIXTURE_WITHOUT_CIRCUIT",
                subject: id.to_owned(),
            });
        }
    }
}

fn service_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    if let Some(service) = key(r, "service") {
        push_fields(out, "service", service, &SERVICE_FIELDS, BASIS_SERVICE);
    }
}

fn service_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    if is_true(dotted(r, "service.over_capacity")) {
        out.push(Flag {
            code: "SERVICE_CAPACITY_EXCEEDED",
            subject: "service".to_owned(),
        });
    }
}

fn gas_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    push_rows(out, r, "gas_headers", "header_id", &GAS_FIELDS, BASIS_GAS);
}

fn gas_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    for h in items(key(r, "gas_headers")) {
        if is_true(key(h, "over_capacity")) {
            out.push(Flag {
                code: "GAS_HEADER_CAPACITY_EXCEEDED",
                subject: string_of(key(h, "header_id")).unwrap_or("").to_owned(),
            });
        }
    }
    for id in items(key(r, "gas_fixtures_without_header")) {
        if let Some(id) = string_of(Some(id)) {
            out.push(Flag {
                code: "GAS_FIXTURE_WITHOUT_HEADER",
                subject: id.to_owned(),
            });
        }
    }
}

fn hood_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    push_rows(out, r, "hoods", "hood_id", &HOOD_FIELDS, BASIS_HOOD);
    push_rows(out, r, "hoods", "hood_id", &CAPTURE_FIELDS, BASIS_CAPTURE);
    for hood in items(key(r, "hoods")) {
        let hood_id = string_of(key(hood, "hood_id")).unwrap_or("");
        for s in items(key(hood, "open_side_overhang_shortfalls")) {
            let id = format!(
                "{}|{}",
                string_of(key(s, "fixture_id")).unwrap_or(""),
                string_of(key(s, "side")).unwrap_or("")
            );
            push_fields(
                out,
                &format!("hoods[{hood_id}].open_side_overhang_shortfalls[{id}]"),
                s,
                &[("overhang_mm", "mm", Better::Higher)],
                BASIS_HOOD,
            );
        }
    }
}

fn hood_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    for id in items(key(r, "type1_appliances_without_type1_hood")) {
        if let Some(id) = string_of(Some(id)) {
            out.push(Flag {
                code: "TYPE1_APPLIANCE_UNHOODED",
                subject: id.to_owned(),
            });
        }
    }
    for hood in items(key(r, "hoods")) {
        let hood_id = string_of(key(hood, "hood_id")).unwrap_or("");
        for s in items(key(hood, "open_side_overhang_shortfalls")) {
            out.push(Flag {
                code: "IMC_CANOPY_OVERHANG_SHORT",
                subject: format!(
                    "{hood_id}|{}|{}",
                    string_of(key(s, "fixture_id")).unwrap_or(""),
                    string_of(key(s, "side")).unwrap_or("")
                ),
            });
        }
        if is_true(dotted(hood, "capture.negative_pressure_backdraft_warning")) {
            out.push(Flag {
                code: "NEGATIVE_PRESSURE_BACKDRAFT",
                subject: hood_id.to_owned(),
            });
        }
    }
}

/// Walk-in door infiltration raises no flag of its own.
fn no_flags(_: &JsonValue, _: &mut Vec<Flag>) {}

fn walk_in_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    push_rows(
        out,
        r,
        "walk_ins",
        "walkin_id",
        &WALK_IN_FIELDS,
        BASIS_WALK_IN,
    );
}

fn demand_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    let Some(demand) = key(r, "demand") else {
        return;
    };
    let basis = if string_of(key(demand, "basis")) == Some("duty_profile") {
        BASIS_DEMAND_METER
    } else {
        BASIS_DEMAND_CEILING
    };
    push_fields(out, "demand", demand, &DEMAND_FIELDS, basis);
}

fn demand_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    if is_true(dotted(r, "demand.horizon_shorter_than_window")) {
        out.push(Flag {
            code: "DEMAND_HORIZON_UNDER_15_MIN",
            subject: "demand".to_owned(),
        });
    }
}

/// The operating month (`frankensim-hzfis.4.2`-`.4.4`): month totals and costs, each day type,
/// each appliance on it (under its own basis), the start-up card and the setback advisor.
fn bill_metrics(r: &JsonValue, out: &mut Vec<Metric>) {
    let Some(bill) = key(r, "bill") else {
        return;
    };
    if let Some(month) = key(bill, "month") {
        push_fields(out, "bill.month", month, &BILL_MONTH_FIELDS, BASIS_BILL);
    }
    if let Some(carbon) = key(bill, "carbon") {
        push_fields(
            out,
            "bill.carbon",
            carbon,
            &BILL_CARBON_FIELDS,
            BASIS_CARBON,
        );
    }
    for day in items(key(bill, "day_types")) {
        let Some(name) = string_of(key(day, "day_type")) else {
            continue;
        };
        let prefix = format!("bill.day_types[{name}]");
        push_fields(out, &prefix, day, &BILL_DAY_FIELDS, BASIS_BILL);
        for row in items(key(day, "appliances")) {
            if let (Some(id), Some(basis)) = (
                string_of(key(row, "fixture_id")),
                string_of(key(row, "basis")),
            ) {
                let path = format!("{prefix}.appliances[{id}]");
                push_fields(out, &path, row, &BILL_APPLIANCE_FIELDS, basis);
                if let Some(x) = key(row, "burner_exhaust")
                    && let Some(x_basis) = string_of(key(x, "basis"))
                {
                    let x_path = format!("{path}.burner_exhaust");
                    push_fields(out, &x_path, x, &BILL_EXHAUST_FIELDS, x_basis);
                }
                if let Some(x) = key(row, "fry_streams")
                    && let Some(x_basis) = string_of(key(x, "basis"))
                {
                    let x_path = format!("{path}.fry_streams");
                    push_fields(out, &x_path, x, &BILL_FRY_FIELDS, x_basis);
                }
                // These are per-unit readings. The meter above covers all units.
                if let Some(draws) = key(row, "draws") {
                    push_fields(
                        out,
                        &format!("{path}.draws"),
                        draws,
                        &BILL_DRAW_FIELDS,
                        &format!("{basis}, per unit"),
                    );
                }
                for section in ["batches", "held", "cooked", "reheated"] {
                    // There are no load IDs. Use the same ordinal as the operator sees.
                    for (i, load) in items(key(row, section)).iter().enumerate() {
                        let load_path = format!("{path}.{section}[{}]", i + 1);
                        let mut evidence = format!("{basis}, per unit");
                        if let Some(gap) = string_of(key(load, "known_gap")) {
                            evidence.push_str(". ");
                            evidence.push_str(gap);
                        }
                        push_fields(out, &load_path, load, BILL_LOAD_FIELDS, &evidence);
                    }
                }
            }
        }
    }
    if let Some(card) = key(bill, "startup_card") {
        let p = "bill.startup_card";
        push_fields(out, p, card, &BILL_STARTUP_FIELDS, BASIS_BILL);
        for row in items(key(card, "rows")) {
            if let Some(id) = string_of(key(row, "fixture_id")) {
                let path = format!("{p}.rows[{id}]");
                push_fields(out, &path, row, &BILL_STARTUP_ROW_FIELDS, BASIS_BILL);
            }
        }
    }
    if let Some(advisor) = key(bill, "setback_advisor") {
        let p = "bill.setback_advisor";
        for row in items(key(advisor, "idle")) {
            if let (Some(id), Some(basis)) = (
                string_of(key(row, "fixture_id")),
                string_of(key(row, "basis")),
            ) {
                push_fields(
                    out,
                    &format!("{p}.idle[{id}]"),
                    row,
                    &BILL_IDLE_FIELDS,
                    basis,
                );
            }
        }
        for row in items(key(advisor, "alternatives")) {
            if let (Some(id), Some(action), Some(basis)) = (
                string_of(key(row, "fixture_id")),
                string_of(key(row, "action")),
                string_of(key(row, "basis")),
            ) {
                let path = format!("{p}.alternatives[{id}|{action}]");
                push_fields(out, &path, row, &BILL_SETBACK_FIELDS, basis);
            }
        }
    }
}

fn bill_flags(r: &JsonValue, out: &mut Vec<Flag>) {
    for id in items(dotted(r, "bill.fixtures_not_in_bill")) {
        if let Some(id) = string_of(Some(id)) {
            out.push(Flag {
                code: "FIXTURE_NOT_IN_BILL",
                subject: id.to_owned(),
            });
        }
    }
    for day in items(dotted(r, "bill.day_types")) {
        for row in items(key(day, "appliances")) {
            if number_of(dotted(row, "draws.below_180f")).is_some_and(|n| n > 0.0)
                && let Some(id) = string_of(key(row, "fixture_id"))
            {
                out.push(Flag {
                    code: "HOT_RINSE_BELOW_180F",
                    subject: id.to_owned(),
                });
            }
        }
    }
}

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: 2_082,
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

pub(crate) fn read_bounded_utf8(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("cannot open `{}`: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_PROJECT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
    if bytes.len() as u64 > MAX_PROJECT_BYTES {
        return Err(format!(
            "`{}` exceeds the {MAX_PROJECT_BYTES}-byte CLI input cap",
            path.display()
        ));
    }
    String::from_utf8(bytes).map_err(|e| format!("`{}` is not valid UTF-8: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nec_220_56_table_and_its_two_largest_floor() {
        let factors: Vec<f64> = (1..=8).map(nec_220_56_factor).collect();
        assert_eq!(factors, [1.0, 1.0, 0.90, 0.80, 0.70, 0.65, 0.65, 0.65]);
        // Three 5 kW units: 90 %.
        assert!((nec_220_56_demand_w(&[5_000.0; 3]) - 13_500.0).abs() < 1e-9);
        // Six 10 kW units: 65 % of 60 kW.
        assert!((nec_220_56_demand_w(&[10_000.0; 6]) - 39_000.0).abs() < 1e-9);
        // A 36 kW booster heater and five 1 kW units: 65 % of 41 kW is 26.65 kW, below the two
        // largest loads, 37 kW, which is the demand.
        let loads = [1_000.0, 36_000.0, 1_000.0, 1_000.0, 1_000.0, 1_000.0];
        assert!((nec_220_56_demand_w(&loads) - 37_000.0).abs() < 1e-9);
        // Two units are always at 100 %; nothing connected draws nothing.
        assert!((nec_220_56_demand_w(&[3_000.0, 4_000.0]) - 7_000.0).abs() < 1e-9);
        assert!(nec_220_56_demand_w(&[]).abs() < 1e-12);
    }

    #[test]
    fn branch_breakers_are_the_next_standard_size_at_80_percent() {
        // 30.9 kW at 208 V three-phase: 85.8 A, 107 A at 125 %: 110 A.
        assert_eq!(
            branch_breaker_a(30_900.0, 208.0, ElectricalPhase::ThreePhase),
            Some(110.0)
        );
        // 1.4 kW at 120 V fits 15 A (1.44 kW continuous); 1.5 kW needs 20 A.
        assert_eq!(
            branch_breaker_a(1_400.0, 120.0, ElectricalPhase::SinglePhase),
            Some(15.0)
        );
        assert_eq!(
            branch_breaker_a(1_500.0, 120.0, ElectricalPhase::SinglePhase),
            Some(20.0)
        );
        assert_eq!(
            branch_breaker_a(1.0e9, 208.0, ElectricalPhase::ThreePhase),
            None
        );
        let circuit = |v: f64, phases| ElectricalCircuitSpec {
            circuit_id: String::new(),
            voltage_v: v,
            breaker_amps: 20.0,
            phases,
        };
        assert_eq!(
            breaker_poles(&circuit(120.0, ElectricalPhase::SinglePhase)),
            1
        );
        assert_eq!(
            breaker_poles(&circuit(277.0, ElectricalPhase::SinglePhase)),
            1
        );
        assert_eq!(
            breaker_poles(&circuit(208.0, ElectricalPhase::SinglePhase)),
            2
        );
        assert_eq!(
            breaker_poles(&circuit(480.0, ElectricalPhase::ThreePhase)),
            3
        );
    }
}
