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
//!
//! Nothing is defaulted silently: an analysis whose inputs are absent is
//! reported under `not_computed` with the missing inputs named. Staff motion,
//! the epoch conservation ledger, and cooking lethality are not run here; the
//! exemplar runner scripts their inputs per scenario.
//!
//! Authority: `PreOperationalDesignScreen/NoRegulatoryCertification`; every
//! quantity is an estimate (`Color::Estimated`) and no result is a commitment.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::Path;

use fs_airflow::hood_plume::{
    HeskestadPlumeInputs, HoodGeometry, HoodOperatingPoint, evaluate_hood_capture,
};
use fs_airflow::opening::{DoorwaySpec, MoistAirState, solve_gosney_olama_infiltration};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::component::{Component, Proposal};
use fs_scenario::kitchen::{
    DiagnosticSeverity, ExhaustHoodSpec, FixtureInstance, HeatingSourceKind, HoodType, JsonValue,
    KitchenAssembly, parse_canonical_json, write_canonical_json,
};
use fs_system::elements::kitchen::{UtilityDemandMeterComponent, UtilityDemandMeterState};

use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

/// Request schema accepted by `kitchen-run`.
pub const KITCHEN_RUN_REQUEST_SCHEMA: &str = "frankensim.kitchen_run_request.v1";
/// Report schema written to `<out_dir>/kitchen_run.json`.
pub const KITCHEN_RUN_REPORT_SCHEMA: &str = "frankensim.kitchen_run.v1";
/// Report file name inside the output directory.
pub const KITCHEN_RUN_REPORT_FILE: &str = "kitchen_run.json";
/// Non-waivable authority boundary on every report.
pub const KITCHEN_RUN_AUTHORITY: &str = "PreOperationalDesignScreen/NoRegulatoryCertification";
/// IMC 507.4.1 minimum canopy overhang beyond an appliance's open sides [mm].
pub const IMC_CANOPY_OVERHANG_MM: f64 = 152.4;
/// Generic equipment table whose `utility_ports` column (`exhaust:TypeI`)
/// says which archetypes need a Type I (grease) hood.
const EQUIPMENT_DIMENSIONS_TSV: &str =
    include_str!("../../../assets/kitchens/specs/equipment_dimensions.tsv");
/// Fallback archetype tokens for ids absent from that table: grease- or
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
const TOL_MM: f64 = 25.0;
/// Largest gap between two appliances that still makes them one cook line [mm].
pub const LINE_GAP_MM: f64 = 76.2;
/// Analyses this command never runs (see the module docs).
const NOT_RUN: [&str; 3] = [
    "staff_motion: needs station visit schedules; the exemplar runner scripts them per scenario",
    "epoch_conservation_ledger: needs food batch transfers; not lowered from the assembly here",
    "cooking_lethality: needs product temperature histories; the exemplar runner uses one scripted ramp",
];

const KITCHEN_RUN_USAGE: &str = "frankensim [--json] kitchen-run <request.json> <out_dir>";
const CFM_TO_M3_S: f64 = 0.000_471_947_443;

/// Run the CLI `frankensim kitchen-run ...` subcommand.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    let usage = |detail: &str| {
        let diag = Diagnostic::new(
            "kitchen-run",
            "cli-kitchen-run-usage",
            detail,
            KITCHEN_RUN_USAGE,
        );
        refusal(mode, exit::USAGE, &diag, None)
    };
    if args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: format!(
                "Usage:\n  {KITCHEN_RUN_USAGE}\n\nScreens one kitchen described as data: layout, circuits, gas, hoods, walk-in doors and peak demand.\n"
            ),
            stderr: String::new(),
        };
    }
    let [request_path, out_dir] = args else {
        return usage("arguments do not match `kitchen-run <request.json> <out_dir>`");
    };
    let text = match read_bounded_utf8(Path::new(request_path)) {
        Ok(text) => text,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-run",
                "cli-kitchen-run-input",
                e,
                "pass a readable UTF-8 JSON request",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let report = match screen_request(&text) {
        Ok(report) => report,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-run",
                "kitchen-run-refused",
                e,
                "fix the request; every fixture needs front_facing and the assembly must validate",
            );
            return refusal(
                mode,
                exit::REFUSED,
                &diag,
                Some(("kitchen-run", "refused", "request", None, 1)),
            );
        }
    };
    let payload = match write_canonical_json(&report) {
        Ok(payload) => payload,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-run",
                "kitchen-run-encode",
                e.to_string(),
                "report a bug",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let out_dir = Path::new(out_dir);
    let out_file = out_dir.join(KITCHEN_RUN_REPORT_FILE);
    let part = out_dir.join(format!("{KITCHEN_RUN_REPORT_FILE}.part"));
    let written = fs::create_dir_all(out_dir)
        .and_then(|()| fs::write(&part, payload.as_bytes()))
        .and_then(|()| fs::rename(&part, &out_file));
    if let Err(e) = written {
        let diag = Diagnostic::new(
            "kitchen-run",
            "cli-kitchen-run-io",
            format!("cannot write `{}`: {e}", out_file.display()),
            "check output directory permissions",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let digest = hash_bytes(payload.as_bytes()).to_string();
    let stdout = match mode {
        OutputMode::Json => {
            let mut s = String::with_capacity(payload.len() + 256);
            s.push_str("{\"schema\":");
            push_json_string(&mut s, RESULT_SCHEMA);
            s.push_str(",\"command\":\"kitchen-run\",\"status\":\"ok\",\"authority\":");
            push_json_string(&mut s, KITCHEN_RUN_AUTHORITY);
            s.push_str(",\"artifact_path\":");
            push_json_string(&mut s, &out_file.to_string_lossy());
            s.push_str(",\"report_blake3\":");
            push_json_string(&mut s, &digest);
            s.push_str(",\"report\":");
            s.push_str(&payload);
            s.push_str("}\n");
            s
        }
        OutputMode::Text => format!(
            "status=ok\ncommand=kitchen-run\nauthority={KITCHEN_RUN_AUTHORITY}\nartifact={}\nreport_blake3={digest}\n",
            escape_text(&out_file.to_string_lossy())
        ),
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

/// Screen one request document and return the report as canonical JSON DOM.
///
/// # Errors
/// Returns a refusal message when the request is malformed, the assembly does
/// not validate, or a fixture has no `front_facing`. Brand and model names are
/// allowed (Law V-L16 lifted by the owner, 2026-11-28).
pub fn screen_request(text: &str) -> Result<JsonValue, String> {
    let root = parse_canonical_json(text).map_err(|e| format!("request JSON: {e}"))?;
    let JsonValue::Object(top) = &root else {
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
    let assembly_value = top.get("assembly").ok_or("request.assembly is required")?;
    let assembly =
        KitchenAssembly::from_json_value(assembly_value).map_err(|e| format!("assembly: {e}"))?;
    // Utility over-limit errors are screening findings (the circuits and gas
    // sections report them); every other validation error refuses the run.
    let load_findings: Vec<String> = match assembly.validate() {
        Ok(()) => Vec::new(),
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
            diags
                .iter()
                .map(|d| format!("{} at {}", d.code, d.field_path))
                .collect()
        }
    };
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
    let digest = assembly
        .content_hash()
        .map_err(|e| format!("assembly hash: {e}"))?;
    Screen::new(&assembly, &operation).report(&digest.to_string(), &load_findings)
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
    interior_rh: f64,
}

#[derive(Debug)]
struct DutyProfile {
    step_s: f64,
    fixtures: BTreeMap<String, Vec<f64>>,
}

#[derive(Debug, Default)]
struct Operation {
    min_aisle_mm: Option<f64>,
    heat_release: BTreeMap<String, HeatRelease>,
    hoods: BTreeMap<String, HoodOp>,
    walk_in_doors: BTreeMap<String, WalkInDoorOp>,
    duty: Option<DutyProfile>,
}

fn field<'a>(m: &'a BTreeMap<String, JsonValue>, key: &str) -> Option<&'a JsonValue> {
    match m.get(key) {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(v),
    }
}

fn obj_of<'a>(v: &'a JsonValue, path: &str) -> Result<&'a BTreeMap<String, JsonValue>, String> {
    match v {
        JsonValue::Object(m) => Ok(m),
        _ => Err(format!("{path} must be an object")),
    }
}

fn num_in(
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

fn opt_num_in(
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
                op.hoods.insert(
                    id.clone(),
                    HoodOp {
                        crossdraft_m_s: num_in(e, "crossdraft_m_s", &p, 0.0, 10.0)?,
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
                op.walk_in_doors.insert(
                    id.clone(),
                    WalkInDoorOp {
                        openings_per_hour: num_in(e, "openings_per_hour", &p, 0.0, 3_600.0)?,
                        open_seconds: num_in(e, "open_seconds", &p, 0.0, 3_600.0)?,
                        door_width_m: num_in(e, "door_width_m", &p, 0.3, 5.0)?,
                        door_height_m: num_in(e, "door_height_m", &p, 0.5, 5.0)?,
                        curtain_transmission: num_in(e, "curtain_transmission", &p, 0.0, 1.0)?,
                        interior_rh: num_in(e, "interior_rh", &p, 0.0, 1.0)?,
                    },
                );
            }
        }
        if let Some(duty) = field(m, "duty_profile") {
            let d = obj_of(duty, "operation.duty_profile")?;
            let step_s = num_in(d, "step_s", "operation.duty_profile", 1.0, 3_600.0)?;
            let mut fixtures = BTreeMap::new();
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

/// Archetype id -> whether its utility ports call for a Type I hood.
fn type1_table() -> &'static BTreeMap<&'static str, bool> {
    static TABLE: std::sync::OnceLock<BTreeMap<&'static str, bool>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        EQUIPMENT_DIMENSIONS_TSV
            .lines()
            .skip(1)
            .filter_map(|line| {
                let cols: Vec<&str> = line.split('\t').collect();
                let ports = cols.get(10)?;
                let type1 = ports
                    .split(';')
                    .any(|p| p == "exhaust:TypeI" || p.starts_with("exhaust:TypeI:"));
                Some((cols[0], type1))
            })
            .collect()
    })
}

/// Whether the appliance needs a Type I hood: from the equipment table when
/// the archetype is listed, else from its id tokens.
fn needs_type1(fx: &FixtureInstance) -> bool {
    if is_overhead(fx) {
        return false;
    }
    type1_table()
        .get(fx.archetype_id.as_str())
        .copied()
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

fn num(v: f64) -> JsonValue {
    JsonValue::Number(if v.is_finite() { v } else { 0.0 })
}
fn text(v: &str) -> JsonValue {
    JsonValue::String(v.to_owned())
}
fn strings<'a>(items: impl IntoIterator<Item = &'a str>) -> JsonValue {
    JsonValue::Array(items.into_iter().map(text).collect())
}
fn object(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}
fn round3(v: f64) -> f64 {
    (v * 1_000.0).round() / 1_000.0
}

struct Placed<'a> {
    fx: &'a FixtureInstance,
    rect: Rect,
}

struct Screen<'a> {
    assembly: &'a KitchenAssembly,
    op: &'a Operation,
    room: Rect,
    floor: Vec<Placed<'a>>,
    /// Floor fixtures not resting on another fixture: aisle and overlap edges.
    base: Vec<usize>,
    not_computed: Vec<String>,
}

impl<'a> Screen<'a> {
    fn new(assembly: &'a KitchenAssembly, op: &'a Operation) -> Self {
        let room = Rect {
            x0: 0.0,
            y0: 0.0,
            x1: assembly.shell.width_mm,
            y1: assembly.shell.depth_mm,
        };
        let floor: Vec<Placed<'a>> = assembly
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
        let not_computed = NOT_RUN.iter().map(|s| (*s).to_owned()).collect();
        Self {
            assembly,
            op,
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
        let report = object(vec![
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
        aisles.sort_by(|a, b| {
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
        let mut hooded_grease = BTreeSet::new();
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
                ("exhaust_cfm", num(hood.exhaust_cfm)),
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
        let exhaust = hood.exhaust_cfm * CFM_TO_M3_S;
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
        Ok(object(vec![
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
        ]))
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
            let spec = DoorwaySpec::gosney_olama(door.door_width_m, door.door_height_m)
                .with_open_fraction(1.0)
                .with_curtain_transmission(door.curtain_transmission)
                .with_barometric_pressure_pa(amb.barometric_pressure_pa);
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
            rows.push(object(vec![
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
            ]));
        }
        Ok(JsonValue::Array(rows))
    }

    fn demand(&mut self) -> Result<JsonValue, String> {
        let electric: BTreeMap<&str, f64> = self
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

fn read_bounded_utf8(path: &Path) -> Result<String, String> {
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
