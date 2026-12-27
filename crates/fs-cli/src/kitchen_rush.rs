//! The kitchen rush (bead `frankensim-hzfis.5.2`): a service's point-of-sale tickets replayed
//! through the kitchen's stations and the cooks who run them, with fryer cook and recovery times
//! that come from the vat and food physics instead of fixed numbers.
//!
//! `frankensim [--json] kitchen-rush <request.json> <tickets.csv> <menu_routes.json> <out_dir>`
//!
//! - **Tickets** (`tickets.csv`): a generic POS export, one row per ticket line: ticket id, time
//!   of day, item, quantity and, when the export has it, covers. The routes file maps the
//!   operator's column names. Rows may come in any order; a ticket arrives at its earliest row,
//!   each line goes to the kitchen when it is rung in, and the ticket is done when its last
//!   portion is. A malformed row refuses the run with its row number.
//! - **Routes** (`menu_routes.json`, [`MENU_ROUTES_SCHEMA`]): each item's ordered steps. A step
//!   is at a station and is either a hands step, a fixed time that holds one cook of the
//!   station's group, optionally followed by a time the step goes on without the cook (a patty on
//!   the griddle), or a cook step: a food card, the portion, the temperature it goes in at, its
//!   surface heat-transfer coefficient and its end point (a weight loss, a core temperature or a
//!   time). A station works the fixture of its own id, or the `fixtures` it lists (a bank of
//!   fryers whose vats all take its baskets); a hands station may hold at most `slots` portions
//!   at once, from a step's start to the end of its unattended time (the places on a griddle).
//!   Items under `ignore` contribute the check's opening time and covers but create no work.
//!   Checks with no kitchen items stay out of service statistics. Other unrouted items refuse
//!   the run.
//! - **Request** (`operation.rush`): the room, the site elevation, when the stations switch on and
//!   when the run ends (seconds of the day), the cooks of each group, the appliance models in the
//!   `kitchen-run` schedule's model format, and optionally the p90 ticket-time target.
//! - **Fryers**: a cook step's station must have a fryer model. Each vat of the station is a
//!   [`FryerRun`]: waiting portions of the same step are batched into one basket up to the
//!   station's `basket_kg`, a vat takes at most `max_loads` loads at once and `stagger_s` between
//!   drops, and a drop needs a free cook of the station's group (the drop itself takes no hands
//!   time). A basket comes out at its end point, which depends on the oil temperature over its
//!   cook, which depends on the drops before it.
//! - **Report** ([`KITCHEN_RUSH_SCHEMA`]): ticket times (arrival to the last portion's last step)
//!   p50, p90 and max over the service and per 15 minutes of arrivals, the binding station of each
//!   interval (the most portion-minutes waiting for it), station and cook utilization, each
//!   fryer's oil trace and low points. The achievable search compresses or stretches arrivals.
//!   Its tickets_per_hour and covers_per_hour describe the offered burst. The completed_* rates
//!   include time spent clearing the queue, both for the service and for the fastest passing
//!   arrival pattern tested. Neither extrapolates to steady-state capacity.
//!
//! Time runs in 1 s steps from cold switch-on. At closing we count completions, elapsed work
//! and waits (including portions still queued), then report open tickets without dispatching
//! another load. A compressed replay can end with a fractional step.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::Path;

use crate::json_read::{SmallMap, SmallSet, sort_f64_asc, sort_slice_by, sort_usize_by};

use fs_blake3::hash_bytes;
use fs_scenario::kitchen::{
    JsonValue, barometric_pressure_pa, parse_canonical_json, write_canonical_json,
};

use crate::kitchen_appliance::{
    DayAppliance, EnvelopePoint, FoodLoad, FryerRun, FryerSpec, LoadEnd, basis_at_all, k_to_f,
    with_cx,
};
use crate::kitchen_food::{FoodCard, FoodSpec};
use crate::kitchen_ops::{
    DAY_S, Model, Session, clock, parse_food, parse_model, refuse_fry_h, req, str_in, whole_in,
};
use crate::kitchen_run::{
    KITCHEN_RUN_AUTHORITY, KITCHEN_RUN_REQUEST_SCHEMA, field, num, num_in, obj_of, object,
    only_fields, read_bounded_utf8, round3, strings, text,
};
use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, exit, push_json_string,
    refusal,
};

/// Schema of `menu_routes.json`.
pub const MENU_ROUTES_SCHEMA: &str = "frankensim-kitchen-menu-routes-v1";
/// Schema of the report.
pub const KITCHEN_RUSH_SCHEMA: &str = "frankensim-kitchen-rush-v1";
/// The report file written into the output directory.
pub const KITCHEN_RUSH_FILE: &str = "kitchen_rush.json";
const KITCHEN_RUSH_USAGE: &str =
    "frankensim [--json] kitchen-rush <request.json> <tickets.csv> <menu_routes.json> <out_dir>";
/// Time step of the rush [s].
pub const RUSH_STEP_S: f64 = 1.0;
/// Reporting interval of ticket arrivals [s].
pub const INTERVAL_S: f64 = 900.0;
/// Interval of the oil traces [s].
const TRACE_EVERY_S: f64 = 60.0;
const SEED: u64 = 5_202;
/// Arrival compression the achievable-rate search may try: from an eighth of the service's rate
/// to eight times it, then four geometric bisections (a bracket within 2^(1/16), 4.4 %).
const COMPRESS_MIN: f64 = 0.125;
const COMPRESS_MAX: f64 = 8.0;
const BISECTIONS: usize = 4;
/// Largest POS export read.
const MAX_ROWS: usize = 200_000;
const EPS_S: f64 = 1.0e-9;

// ---------------------------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------------------------

/// The POS export's column names.
#[derive(Debug, Clone, PartialEq)]
struct Columns {
    ticket: String,
    time: String,
    item: String,
    quantity: String,
    covers: Option<String>,
}

/// How a cook step ends.
#[derive(Debug, Clone, Copy, PartialEq)]
enum CookEnd {
    /// Weight lost, water out less oil taken up, as a fraction of the portion.
    MassLoss(f64),
    /// Coldest point of the food [K].
    CoreK(f64),
    /// Time in the oil [s].
    Time(f64),
}

/// A cook step: one portion of a food to an end point (the fryer computes its oil-side
/// coefficient).
#[derive(Debug, Clone, PartialEq)]
struct Cook {
    food: FoodSpec,
    portion_kg: f64,
    t0_k: f64,
    end: CookEnd,
}

#[derive(Debug, Clone, PartialEq)]
enum StepKind {
    /// A fixed time holding one cook of the station's group [s], then a time the step goes on
    /// without the cook [s].
    Hands { hands_s: f64, unattended_s: f64 },
    /// A cook in a station's fryer.
    Cook(Box<Cook>),
}

#[derive(Debug, Clone, PartialEq)]
struct Step {
    station: String,
    kind: StepKind,
}

/// A station's rules from the routes file.
#[derive(Debug, Clone, PartialEq)]
struct StationRules {
    group: String,
    /// The fixtures the station works: a bank of fryers, or one griddle, makeline or lamp
    /// (default: the fixture of the station's own id).
    fixtures: Vec<String>,
    basket_kg: Option<f64>,
    max_loads: Option<usize>,
    stagger_s: Option<f64>,
    /// Portions a hands station holds at once, from the start of a step to the end of its
    /// unattended time (patties on a griddle); absent, only its cooks limit it.
    slots: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
struct Routes {
    columns: Columns,
    stations: SmallMap<String, StationRules>,
    items: SmallMap<String, Vec<Step>>,
    ignore: SmallSet<String>,
}

fn opt<T>(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    parse: impl FnOnce() -> Result<T, String>,
) -> Result<Option<T>, String> {
    if field(m, key).is_some() {
        parse().map(Some)
    } else {
        Ok(None)
    }
}

fn parse_cook(
    s: &BTreeMap<String, JsonValue>,
    sq: &str,
    station: &str,
    rules: &StationRules,
    cards: &mut SmallMap<String, FoodCard>,
    card_dir: &Path,
) -> Result<Cook, String> {
    let food = parse_food(req(s, "food", sq)?, &format!("{sq}.food"), cards, card_dir)?;
    let ep = format!("{sq}.end");
    let e = obj_of(req(s, "end", sq)?, &ep)?;
    only_fields(e, &ep, &["mass_loss", "core_k", "time_s"])?;
    let end = match (
        field(e, "mass_loss"),
        field(e, "core_k"),
        field(e, "time_s"),
    ) {
        (Some(_), None, None) => CookEnd::MassLoss(num_in(e, "mass_loss", &ep, 0.001, 0.9)?),
        (None, Some(_), None) => CookEnd::CoreK(num_in(e, "core_k", &ep, 250.0, 600.0)?),
        (None, None, Some(_)) => CookEnd::Time(num_in(e, "time_s", &ep, 1.0, 7_200.0)?),
        _ => {
            return Err(format!(
                "{ep} must give exactly one of mass_loss, core_k or time_s"
            ));
        }
    };
    let portion_kg = num_in(s, "portion_kg", sq, 0.001, 20.0)?;
    let need =
        |what: &str| format!("menu_routes.stations.{station}.{what} is required: {sq} cooks there");
    let basket_kg = rules.basket_kg.ok_or_else(|| need("basket_kg"))?;
    rules.max_loads.ok_or_else(|| need("max_loads"))?;
    rules.stagger_s.ok_or_else(|| need("stagger_s"))?;
    if portion_kg > basket_kg {
        return Err(format!(
            "{sq}.portion_kg {portion_kg} is more than station {station}'s {basket_kg} kg basket"
        ));
    }
    refuse_fry_h(s, sq)?;
    only_fields(s, sq, &["station", "food", "portion_kg", "t0_k", "end"])?;
    Ok(Cook {
        food,
        portion_kg,
        t0_k: num_in(s, "t0_k", sq, 200.0, 400.0)?,
        end,
    })
}

fn parse_routes(text_in: &str, card_dir: &Path) -> Result<Routes, String> {
    let root = parse_canonical_json(text_in).map_err(|e| format!("menu routes JSON: {e}"))?;
    let p = "menu_routes";
    let m = obj_of(&root, p)?;
    if str_in(m, "schema", p)? != MENU_ROUTES_SCHEMA {
        return Err(format!("{p}.schema must be {MENU_ROUTES_SCHEMA:?}"));
    }
    only_fields(m, p, &["schema", "columns", "stations", "items", "ignore"])?;
    let cp = format!("{p}.columns");
    let c = obj_of(req(m, "columns", p)?, &cp)?;
    only_fields(c, &cp, &["ticket", "time", "item", "quantity", "covers"])?;
    let col = |k: &str| str_in(c, k, &cp).map(str::to_owned);
    let columns = Columns {
        ticket: col("ticket")?,
        time: col("time")?,
        item: col("item")?,
        quantity: col("quantity")?,
        covers: opt(c, "covers", || col("covers"))?,
    };
    let sp = format!("{p}.stations");
    let mut stations = SmallMap::new();
    for (id, v) in obj_of(req(m, "stations", p)?, &sp)? {
        let q = format!("{sp}.{id}");
        let s = obj_of(v, &q)?;
        only_fields(
            s,
            &q,
            &[
                "group",
                "fixtures",
                "basket_kg",
                "max_loads",
                "stagger_s",
                "slots",
            ],
        )?;
        let fixtures = match field(s, "fixtures") {
            None => vec![id.clone()],
            Some(JsonValue::Array(a)) if !a.is_empty() => {
                let mut seen = SmallSet::new();
                a.iter()
                    .map(|x| match x {
                        JsonValue::String(f) if !f.is_empty() && seen.insert(f.clone()) => {
                            Ok(f.clone())
                        }
                        _ => Err(format!(
                            "{q}.fixtures must be distinct, non-empty fixture ids"
                        )),
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            Some(_) => return Err(format!("{q}.fixtures must be a non-empty array")),
        };
        stations.insert(
            id.clone(),
            StationRules {
                group: str_in(s, "group", &q)?.to_owned(),
                fixtures,
                basket_kg: opt(s, "basket_kg", || num_in(s, "basket_kg", &q, 0.01, 20.0))?,
                max_loads: opt(s, "max_loads", || {
                    whole_in(s, "max_loads", &q, 1.0, 16.0).map(|x| x as usize)
                })?,
                stagger_s: opt(s, "stagger_s", || num_in(s, "stagger_s", &q, 0.0, 3_600.0))?,
                slots: opt(s, "slots", || {
                    whole_in(s, "slots", &q, 1.0, 1_000.0).map(|x| x as usize)
                })?,
            },
        );
    }
    let ip = format!("{p}.items");
    let mut cards = SmallMap::new();
    let mut items = SmallMap::new();
    for (name, v) in obj_of(req(m, "items", p)?, &ip)? {
        let q = format!("{ip}.{name}");
        let item = obj_of(v, &q)?;
        only_fields(item, &q, &["steps"])?;
        let JsonValue::Array(steps) = req(item, "steps", &q)? else {
            return Err(format!("{q}.steps must be an array"));
        };
        if steps.is_empty() {
            return Err(format!("{q}.steps must name at least one step"));
        }
        let mut out = Vec::with_capacity(steps.len());
        for (i, sv) in steps.iter().enumerate() {
            let sq = format!("{q}.steps[{i}]");
            let s = obj_of(sv, &sq)?;
            let station = str_in(s, "station", &sq)?.to_owned();
            let rules = stations
                .get(&station)
                .ok_or_else(|| format!("{sq}.station {station:?} is not under {sp}"))?;
            let kind = match (field(s, "hands_s"), field(s, "food")) {
                (Some(_), None) => {
                    only_fields(s, &sq, &["station", "hands_s", "unattended_s"])?;
                    StepKind::Hands {
                        hands_s: num_in(s, "hands_s", &sq, 1.0, 7_200.0)?,
                        unattended_s: opt(s, "unattended_s", || {
                            num_in(s, "unattended_s", &sq, 0.0, 14_400.0)
                        })?
                        .unwrap_or(0.0),
                    }
                }
                (None, Some(_)) => StepKind::Cook(Box::new(parse_cook(
                    s, &sq, &station, rules, &mut cards, card_dir,
                )?)),
                _ => {
                    return Err(format!(
                        "{sq} must give either hands_s or food (a cook step), not both"
                    ));
                }
            };
            out.push(Step { station, kind });
        }
        items.insert(name.clone(), out);
    }
    let mut ignore = SmallSet::new();
    match field(m, "ignore") {
        None => {}
        Some(JsonValue::Array(a)) => {
            for x in a {
                let JsonValue::String(s) = x else {
                    return Err(format!("{p}.ignore must be an array of item names"));
                };
                if items.contains_key(s) {
                    return Err(format!("{p}.ignore lists {s:?}, which has a route"));
                }
                ignore.insert(s.clone());
            }
        }
        Some(_) => return Err(format!("{p}.ignore must be an array of item names")),
    }
    Ok(Routes {
        columns,
        stations,
        items,
        ignore,
    })
}

// ---------------------------------------------------------------------------------------------
// The request's rush section
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
struct Rush {
    room_k: f64,
    p_pa: f64,
    on_s: f64,
    end_s: f64,
    p90_target_s: Option<f64>,
    models: SmallMap<String, Model>,
    cooks: SmallMap<String, usize>,
    /// Fixture ids of the assembly.
    fixtures: SmallSet<String>,
}

fn parse_rush(request: &str) -> Result<Rush, String> {
    let root = parse_canonical_json(request).map_err(|e| format!("request JSON: {e}"))?;
    let top = obj_of(&root, "request")?;
    if !matches!(top.get("schema"), Some(JsonValue::String(s)) if s == KITCHEN_RUN_REQUEST_SCHEMA) {
        return Err(format!(
            "request schema must be {KITCHEN_RUN_REQUEST_SCHEMA:?}"
        ));
    }
    let assembly = crate::kitchen_run::kitchen_of(top)?;
    let op = obj_of(req(top, "operation", "request")?, "operation")?;
    let p = "operation.rush";
    let m = obj_of(req(op, "rush", "operation")?, p)?;
    only_fields(
        m,
        p,
        &[
            "room_k",
            "site_elevation_m",
            "stations_on_s",
            "end_s",
            "p90_target_min",
            "models",
            "cooks",
        ],
    )?;
    let elevation_m = num_in(m, "site_elevation_m", p, -500.0, 9_000.0)?;
    let on_s = whole_in(m, "stations_on_s", p, 0.0, DAY_S)?;
    let end_s = whole_in(m, "end_s", p, 0.0, 2.0 * DAY_S)?;
    if end_s <= on_s {
        return Err(format!("{p}.end_s must come after stations_on_s"));
    }
    let fixtures: SmallMap<&str, _> = assembly
        .fixtures
        .iter()
        .map(|f| (f.fixture_id.as_str(), f))
        .collect();
    let mut models = SmallMap::new();
    let mut fitted = Session::default();
    if let Some(ms) = field(m, "models") {
        for (id, mv) in obj_of(ms, &format!("{p}.models"))? {
            let fx = fixtures
                .get(id.as_str())
                .ok_or_else(|| format!("{p}.models.{id}: no fixture {id} in the assembly"))?;
            models.insert(
                id.clone(),
                parse_model(&format!("{p}.models.{id}"), id, mv, fx, &mut fitted)?,
            );
        }
    }
    let cp = format!("{p}.cooks");
    let cm = obj_of(req(m, "cooks", p)?, &cp)?;
    let mut cooks = SmallMap::new();
    for group in cm.keys() {
        cooks.insert(group.clone(), whole_in(cm, group, &cp, 1.0, 64.0)? as usize);
    }
    Ok(Rush {
        room_k: num_in(m, "room_k", p, 250.0, 330.0)?,
        p_pa: barometric_pressure_pa(elevation_m)
            .map_err(|e| format!("{p}.site_elevation_m: {e}"))?,
        on_s,
        end_s,
        p90_target_s: opt(m, "p90_target_min", || {
            num_in(m, "p90_target_min", p, 0.5, 600.0).map(|x| x * 60.0)
        })?,
        models,
        cooks,
        fixtures: fixtures.keys().map(|k| (*k).to_owned()).collect(),
    })
}

// ---------------------------------------------------------------------------------------------
// Tickets
// ---------------------------------------------------------------------------------------------

/// One ticket: its id, arrival (its earliest row), covers and number of lines.
#[derive(Debug, Clone, PartialEq)]
struct Ticket {
    id: String,
    arrival_s: f64,
    covers: Option<f64>,
    lines: usize,
}

/// One ticket line: rung in at `t` [s of the day], `qty` portions of `item`.
#[derive(Debug, Clone, PartialEq)]
struct Line {
    t: f64,
    ticket: usize,
    item: String,
    qty: u32,
}

#[derive(Debug, Clone, PartialEq)]
struct Tickets {
    /// Tickets in order of arrival.
    list: Vec<Ticket>,
    /// Lines in time order (ties in row order).
    lines: Vec<Line>,
    rows: usize,
    rows_out_of_order: usize,
    ignored: SmallMap<String, u64>,
    /// Tickets whose every line is an ignored item.
    without_kitchen_items: usize,
    date: Option<String>,
}

/// Fields of one CSV line (RFC 4180 quoting; a quoted field may hold commas and `""`).
fn csv_fields(line: &str) -> Result<Vec<String>, String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let (mut quoted, mut was_quoted) = (false, false);
    let mut it = line.chars().peekable();
    while let Some(c) = it.next() {
        match (quoted, c) {
            (true, '"') if it.peek() == Some(&'"') => {
                cur.push('"');
                it.next();
            }
            (true, '"') => quoted = false,
            (true, c) => cur.push(c),
            (false, '"') if cur.trim().is_empty() && !was_quoted => {
                cur.clear();
                quoted = true;
                was_quoted = true;
            }
            (false, '"') => return Err("a quote inside an unquoted field".to_owned()),
            (false, ',') => {
                fields.push(std::mem::take(&mut cur));
                was_quoted = false;
            }
            (false, c) if was_quoted && !c.is_whitespace() => {
                return Err("text after a closing quote".to_owned());
            }
            (false, c) => cur.push(c),
        }
    }
    if quoted {
        return Err("an unclosed quote".to_owned());
    }
    fields.push(cur);
    Ok(fields)
}

/// A POS time stamp: `HH:MM[:SS]`, optionally with ` AM`/` PM` and a leading `YYYY-MM-DD` date
/// (space or `T`). Returns the date, if any, and the whole seconds of the day.
fn parse_time(raw: &str) -> Result<(Option<String>, f64), String> {
    let s = raw.trim();
    let (date, rest) = match s.find([' ', 'T']) {
        Some(i) if s[..i].contains('-') => (Some(s[..i].to_owned()), s[i + 1..].trim()),
        _ => (None, s),
    };
    if let Some(d) = &date {
        let ok = d.len() == 10
            && d.char_indices().all(|(i, c)| {
                if i == 4 || i == 7 {
                    c == '-'
                } else {
                    c.is_ascii_digit()
                }
            });
        if !ok {
            return Err(format!("time {raw:?}: the date must be YYYY-MM-DD"));
        }
    }
    let upper = rest.to_ascii_uppercase();
    let (hms, pm) = if let Some(x) = upper.strip_suffix("AM") {
        (x.trim().to_owned(), Some(false))
    } else if let Some(x) = upper.strip_suffix("PM") {
        (x.trim().to_owned(), Some(true))
    } else {
        (upper.clone(), None)
    };
    let bad = || format!("time {raw:?} is not HH:MM[:SS] (optionally AM/PM, after a date)");
    let parts: Vec<&str> = hms.split(':').collect();
    if !(2..=3).contains(&parts.len()) || parts.iter().any(|x| x.is_empty()) {
        return Err(bad());
    }
    let h: u32 = parts[0].parse().map_err(|_| bad())?;
    let m: u32 = parts[1].parse().map_err(|_| bad())?;
    let sec: f64 = if parts.len() == 3 {
        parts[2].parse().map_err(|_| bad())?
    } else {
        0.0
    };
    if m > 59 || !(0.0..60.0).contains(&sec) {
        return Err(bad());
    }
    let h = match pm {
        Some(pm) if (1..=12).contains(&h) => h % 12 + if pm { 12 } else { 0 },
        None if h <= 23 => h,
        _ => return Err(bad()),
    };
    Ok((
        date,
        f64::from(h) * 3_600.0 + f64::from(m) * 60.0 + sec.floor(),
    ))
}

struct Row {
    n: usize,
    ticket: String,
    t: f64,
    item: String,
    qty: u32,
    covers: Option<f64>,
}

#[allow(clippy::too_many_lines)]
fn parse_tickets(csv: &str, routes: &Routes) -> Result<Tickets, String> {
    let mut lines = csv
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty());
    let Some((hi, header)) = lines.next() else {
        return Err("tickets.csv is empty".to_owned());
    };
    let header: Vec<String> = csv_fields(header.trim_start_matches('\u{feff}'))
        .map_err(|e| format!("tickets.csv row {}: {e}", hi + 1))?
        .into_iter()
        .map(|h| h.trim().to_owned())
        .collect();
    let col = |name: &str, key: &str| {
        header.iter().position(|h| h == name).ok_or_else(|| {
            format!("tickets.csv has no column {name:?} (menu_routes.columns.{key})")
        })
    };
    let c = &routes.columns;
    let (ci, ct, cit, cq) = (
        col(&c.ticket, "ticket")?,
        col(&c.time, "time")?,
        col(&c.item, "item")?,
        col(&c.quantity, "quantity")?,
    );
    let cc = c.covers.as_deref().map(|x| col(x, "covers")).transpose()?;
    let mut rows = Vec::new();
    let mut date: Option<(String, usize)> = None;
    let (mut out_of_order, mut last_t, mut n_rows) = (0usize, f64::NEG_INFINITY, 0usize);
    let mut ignored: SmallMap<String, u64> = SmallMap::new();
    let mut has_kitchen_item = SmallMap::<String, bool>::new();
    for (i, line) in lines {
        let n = i + 1;
        n_rows += 1;
        if n_rows > MAX_ROWS {
            return Err(format!("tickets.csv has more than {MAX_ROWS} rows"));
        }
        let f = csv_fields(line).map_err(|e| format!("tickets.csv row {n}: {e}"))?;
        if f.len() != header.len() {
            return Err(format!(
                "tickets.csv row {n}: {} fields, the header has {}",
                f.len(),
                header.len()
            ));
        }
        let get = |k: usize| f[k].trim();
        let ticket = get(ci);
        if ticket.is_empty() {
            return Err(format!("tickets.csv row {n}: no ticket id"));
        }
        let (d, t) = parse_time(get(ct)).map_err(|e| format!("tickets.csv row {n}: {e}"))?;
        if let Some(d) = d {
            match &date {
                None => date = Some((d, n)),
                Some((d0, n0)) if *d0 != d => {
                    return Err(format!(
                        "tickets.csv row {n}: date {d} is not row {n0}'s {d0} (one service a run)"
                    ));
                }
                Some(_) => {}
            }
        }
        let item = get(cit);
        let qty = match get(cq).parse::<u32>() {
            Ok(q) if (1..=999).contains(&q) => q,
            _ => {
                return Err(format!(
                    "tickets.csv row {n}: quantity {:?} is not a whole number from 1 to 999",
                    get(cq)
                ));
            }
        };
        let covers = match cc {
            Some(k) if !get(k).is_empty() => match get(k).parse::<u32>() {
                Ok(v) if v <= 999 => Some(f64::from(v)),
                _ => {
                    return Err(format!(
                        "tickets.csv row {n}: covers {:?} is not a whole number from 0 to 999",
                        get(k)
                    ));
                }
            },
            _ => None,
        };
        let routed = has_kitchen_item.entry(ticket.to_owned()).or_default();
        if routes.ignore.contains(item) {
            *ignored.entry(item.to_owned()).or_insert(0) += u64::from(qty);
        } else if !routes.items.contains_key(item) {
            return Err(format!(
                "tickets.csv row {n}: item {item:?} has no route in menu_routes.items and is not \
                 under ignore"
            ));
        } else {
            *routed = true;
            if t < last_t {
                out_of_order += 1;
            }
            last_t = last_t.max(t);
        }
        rows.push(Row {
            n,
            ticket: ticket.to_owned(),
            t,
            item: item.to_owned(),
            qty,
            covers,
        });
    }
    sort_slice_by(&mut rows, |a, b| a.t.total_cmp(&b.t).then(a.n.cmp(&b.n)));
    let mut index: SmallMap<String, usize> = SmallMap::new();
    let mut list: Vec<Ticket> = Vec::new();
    let mut ticket_lines = Vec::with_capacity(rows.len());
    for r in &rows {
        if !has_kitchen_item[&r.ticket] {
            continue;
        }
        let k = *index.entry(r.ticket.clone()).or_insert_with(|| {
            list.push(Ticket {
                id: r.ticket.clone(),
                arrival_s: r.t,
                covers: None,
                lines: 0,
            });
            list.len() - 1
        });
        let tk = &mut list[k];
        if !routes.ignore.contains(&r.item) {
            ticket_lines.push(Line {
                t: r.t,
                ticket: k,
                item: r.item.clone(),
                qty: r.qty,
            });
            tk.lines += 1;
        }
        if let Some(cv) = r.covers {
            match tk.covers {
                None => tk.covers = Some(cv),
                Some(c0) if c0.to_bits() != cv.to_bits() => {
                    return Err(format!(
                        "tickets.csv row {}: ticket {} has covers {cv} here and {c0} on an \
                         earlier row",
                        r.n, r.ticket
                    ));
                }
                Some(_) => {}
            }
        }
    }
    if c.covers.is_some() {
        if let Some(t) = list.iter().find(|t| t.covers.is_none()) {
            return Err(format!(
                "tickets.csv: ticket {} gives no covers on any row",
                t.id
            ));
        }
    }
    let without_kitchen_items = has_kitchen_item.len() - list.len();
    Ok(Tickets {
        list,
        lines: ticket_lines,
        rows: n_rows,
        rows_out_of_order: out_of_order,
        ignored,
        without_kitchen_items,
        date: date.map(|(d, _)| d),
    })
}

// ---------------------------------------------------------------------------------------------
// The checked inputs
// ---------------------------------------------------------------------------------------------

struct Station {
    id: String,
    group: String,
    rules: StationRules,
    /// Each fryer of the station's bank and its vats; empty at a hands station.
    fryers: Vec<(FryerSpec, usize)>,
    family: Option<&'static str>,
    /// Where each of the station's modelled fixtures sits, for the grade-envelope label: a
    /// station lends a grade only when every fixture is inside its reference's envelope.
    points: Vec<EnvelopePoint>,
}

impl Station {
    fn is_fryer(&self) -> bool {
        !self.fryers.is_empty()
    }

    fn vats(&self) -> usize {
        self.fryers.iter().map(|(_, n)| n).sum()
    }
}

struct Inputs {
    rush: Rush,
    stations: Vec<Station>,
    station_ix: SmallMap<String, usize>,
    /// Each routed item's steps, by item index.
    items: Vec<(String, Vec<Step>)>,
    item_ix: SmallMap<String, usize>,
    tickets: Tickets,
    has_covers: bool,
}

fn prepare(rush: Rush, routes: Routes, tickets: Tickets) -> Result<Inputs, String> {
    let mut stations = Vec::new();
    let mut station_ix = SmallMap::new();
    let mut worked_by: SmallMap<&str, &str> = SmallMap::new();
    for (id, rules) in &routes.stations {
        let q = format!("menu_routes.stations.{id}");
        if !rush.cooks.contains_key(&rules.group) {
            return Err(format!(
                "{q}: operation.rush.cooks has no {:?} group",
                rules.group
            ));
        }
        let mut fryers = Vec::new();
        let mut family = None;
        let mut points = Vec::new();
        for f in &rules.fixtures {
            if !rush.fixtures.contains(f) {
                return Err(format!("{q}: no fixture {f} in the request's assembly"));
            }
            if let Some(other) = worked_by.insert(f.as_str(), id.as_str()) {
                return Err(format!(
                    "{q}: fixture {f} is already worked by station {other}"
                ));
            }
            let model = rush.models.get(f);
            family = family.or(model.map(Model::grade_family));
            points.extend(model.map(|m| m.appliance.envelope_point()));
            if let Some((DayAppliance::Fryer(spec), m)) = model.map(|m| (&m.appliance, m)) {
                fryers.push((spec.clone(), m.units as usize));
            }
        }
        if !fryers.is_empty() && fryers.len() != rules.fixtures.len() {
            return Err(format!(
                "{q}: every fixture of a fryer bank needs a fryer model in operation.rush.models"
            ));
        }
        if !fryers.is_empty() && rules.slots.is_some() {
            return Err(format!(
                "{q}.slots is for hands stations; a fryer bank holds what its baskets hold"
            ));
        }
        station_ix.insert(id.clone(), stations.len());
        stations.push(Station {
            id: id.clone(),
            group: rules.group.clone(),
            rules: rules.clone(),
            fryers,
            family,
            points,
        });
    }
    for (name, steps) in &routes.items {
        for (i, s) in steps.iter().enumerate() {
            let st = &stations[station_ix[&s.station]];
            if matches!(s.kind, StepKind::Cook(_)) && !st.is_fryer() {
                return Err(format!(
                    "menu_routes.items.{name}.steps[{i}] cooks at {}, which has no fryer model in \
                     operation.rush.models (cook steps run on fryers; give hands_s there instead)",
                    s.station
                ));
            }
        }
    }
    let (Some(first), Some(last)) = (tickets.list.first(), tickets.lines.last()) else {
        return Err("tickets.csv has no ticket with a kitchen item".to_owned());
    };
    if first.arrival_s < rush.on_s {
        return Err(format!(
            "the first ticket arrives at {}, before the stations switch on at {} \
             (operation.rush.stations_on_s)",
            clock(first.arrival_s),
            clock(rush.on_s)
        ));
    }
    if last.t > rush.end_s {
        return Err(format!(
            "the last ticket line is rung in at {}, after operation.rush.end_s ({})",
            clock(last.t),
            clock(rush.end_s)
        ));
    }
    let items: Vec<(String, Vec<Step>)> = routes.items.into_iter().collect();
    let item_ix = items
        .iter()
        .enumerate()
        .map(|(i, (n, _))| (n.clone(), i))
        .collect();
    Ok(Inputs {
        rush,
        stations,
        station_ix,
        items,
        item_ix,
        tickets,
        has_covers: routes.columns.covers.is_some(),
    })
}

// ---------------------------------------------------------------------------------------------
// The rush
// ---------------------------------------------------------------------------------------------

/// One portion of one ticket line on its way through its item's steps.
struct Job {
    ticket: usize,
    item: usize,
    step: usize,
    ready_s: f64,
}

/// A wait for a station: the station, when the portion was ready, how long it waited [s].
struct Wait {
    station: usize,
    ready_s: f64,
    wait_s: f64,
}

#[derive(Default)]
struct StationOut {
    /// A hands step at a fryer occupies a cook, not a basket.
    cook_busy_s: f64,
    basket_busy_s: f64,
    /// Hands: portion-seconds held, from a step's start to the end of its unattended time.
    held_s: f64,
    loads: usize,
    portions: usize,
    cook_s: Vec<f64>,
    /// Per vat, the fry-zone oil every [`TRACE_EVERY_S`] from switch-on [K].
    oil_trace_k: Vec<Vec<f64>>,
    /// Coldest fry-zone oil of the station's vats per arrival interval [K].
    oil_low_k: SmallMap<i64, f64>,
    baskets: usize,
}

/// One thing a cook's hands do in a replayed service.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HandsWork {
    /// When it starts here, where nobody has to walk [s of the day].
    pub at_s: f64,
    /// The fixture it is done at.
    pub fixture: String,
    /// The group of cooks it falls to.
    pub group: String,
    /// The item on the menu, and for a basket which way it goes.
    pub what: String,
    pub hands_s: f64,
    /// Time that then passes without a cook before the next step [s].
    pub rests_s: f64,
    /// The portions it is done for (a basket holds several) and the ticket of each.
    pub portions: Vec<(usize, usize)>,
}

/// A replayed service as `kitchen-spatial` needs it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Service {
    /// In order of start.
    pub work: Vec<HandsWork>,
    pub cooks: Vec<(String, usize)>,
    /// Arrival of each ticket, and when it was done with nobody walking [s of the day].
    pub tickets: Vec<(f64, Option<f64>)>,
    /// When the service ends [s of the day].
    pub end_s: f64,
}

/// Replay the service as [`rush_in`] does and return what its cooks' hands do. `one_more` names a
/// group that gets one cook more than the request has.
///
/// # Errors
/// As [`rush_in`], or no such group.
pub(crate) fn hands_work(
    request: &str,
    tickets_csv: &str,
    routes: &str,
    card_dir: &Path,
    one_more: Option<&str>,
) -> Result<Service, String> {
    let mut rush = parse_rush(request)?;
    if let Some(group) = one_more {
        *rush
            .cooks
            .get_mut(group)
            .ok_or_else(|| format!("operation.rush.cooks has no {group:?} group"))? += 1;
    }
    let routes = parse_routes(routes, card_dir)?;
    let tickets = parse_tickets(tickets_csv, &routes)?;
    let inp = prepare(rush, routes, tickets)?;
    let o = simulate(&inp, 1.0)?;
    Ok(Service {
        work: o.work,
        cooks: inp
            .rush
            .cooks
            .iter()
            .map(|(g, &n)| (g.clone(), n))
            .collect(),
        tickets: o.arrival_s.into_iter().zip(o.done_s).collect(),
        end_s: inp.rush.end_s,
    })
}

struct Outcome {
    work: Vec<HandsWork>,
    arrival_s: Vec<f64>,
    done_s: Vec<Option<f64>>,
    waiting_at: Vec<Option<String>>,
    waits: Vec<Wait>,
    stations: Vec<StationOut>,
    cook_busy_s: SmallMap<String, f64>,
    until_s: f64,
}

impl Outcome {
    /// Ticket times [s] of the tickets `pick` keeps, ascending, unfinished tickets as infinity.
    fn sorted_times(&self, pick: impl Fn(usize) -> bool) -> Vec<f64> {
        let mut v: Vec<f64> = (0..self.arrival_s.len())
            .filter(|&i| pick(i))
            .map(|i| self.done_s[i].map_or(f64::INFINITY, |d| d - self.arrival_s[i]))
            .collect();
        sort_f64_asc(&mut v);
        v
    }
}

/// Nearest-rank percentile of ascending `sorted`.
pub(crate) fn percentile(sorted: &[f64], q: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let rank = ((q * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    Some(sorted[rank - 1])
}

/// Arrival interval of `t` from `base` (a whole multiple of [`INTERVAL_S`]).
fn interval_of(t: f64, base: f64) -> i64 {
    ((t - base) / INTERVAL_S).floor() as i64
}

/// The service's first arrival and the start of its first 15 minutes.
fn first_and_base(inp: &Inputs) -> (f64, f64) {
    let first = inp.tickets.list[0].arrival_s;
    (first, (first / INTERVAL_S).floor() * INTERVAL_S)
}

/// Each vat of each fryer station, on from cold at switch-on.
struct Vat {
    run: FryerRun,
    fixture: String,
    station: usize,
    setpoint_k: f64,
    last_drop_s: f64,
}

/// Replay the tickets with their arrivals compressed by `compress` about the first one (2 = twice
/// the rate).
#[allow(clippy::too_many_lines)]
fn simulate(inp: &Inputs, compress: f64) -> Result<Outcome, String> {
    let rush = &inp.rush;
    let tickets = &inp.tickets.list;
    let lines = &inp.tickets.lines;
    let (first, base) = first_and_base(inp);
    let squeeze = |t: f64| first + (t - first) / compress;
    let arrival: Vec<f64> = tickets.iter().map(|t| squeeze(t.arrival_s)).collect();
    let line_t: Vec<f64> = lines.iter().map(|l| squeeze(l.t)).collect();
    let orig_last = lines.last().map_or(first, |l| l.t);
    // The run keeps the service's tail after the last line.
    let horizon = squeeze(orig_last) + (rush.end_s - orig_last);
    let (n, nl) = (tickets.len(), lines.len());
    let mut lines_left: Vec<usize> = tickets.iter().map(|t| t.lines).collect();
    let mut out = Outcome {
        work: Vec::new(),
        arrival_s: arrival,
        done_s: vec![None; n],
        waiting_at: vec![None; n],
        waits: Vec::new(),
        stations: inp.stations.iter().map(|_| StationOut::default()).collect(),
        cook_busy_s: rush.cooks.keys().map(|g| (g.clone(), 0.0)).collect(),
        until_s: rush.on_s,
    };
    let mut vats: Vec<Vat> = Vec::new();
    for (si, st) in inp.stations.iter().enumerate() {
        for ((spec, units), fixture) in st.fryers.iter().zip(&st.rules.fixtures) {
            for _ in 0..*units {
                let mut run = FryerRun::new(spec, rush.room_k, rush.p_pa)?;
                run.switch(true);
                if let Some(max) = st.rules.max_loads {
                    if max > run.baskets() {
                        return Err(format!(
                            "menu_routes.stations.{}.max_loads {max} is more than the vat's {} baskets",
                            st.id,
                            run.baskets()
                        ));
                    }
                }
                out.stations[si].baskets += run.baskets();
                out.stations[si].oil_trace_k.push(Vec::new());
                vats.push(Vat {
                    run,
                    fixture: fixture.clone(),
                    station: si,
                    setpoint_k: spec.setpoint_k,
                    last_drop_s: f64::NEG_INFINITY,
                });
            }
        }
    }
    let mut free: SmallMap<&str, usize> =
        rush.cooks.iter().map(|(g, &c)| (g.as_str(), c)).collect();
    let mut jobs: Vec<Job> = Vec::new();
    let mut open = vec![0usize; n];
    let mut last_done = vec![f64::NEG_INFINITY; n];
    let mut ready: Vec<usize> = Vec::new();
    let mut waiting: Vec<usize> = Vec::new();
    // (cook free at, job, station) of hands steps under way.
    let mut hands: Vec<(f64, usize, usize)> = Vec::new();
    // (step done at, job, station) of steps going on without their cook.
    let mut resting: Vec<(f64, usize, usize)> = Vec::new();
    // Portions each hands station holds (against its slots).
    let mut held = vec![0usize; inp.stations.len()];
    // Load id -> (station, portions, drop time, its entry in `work`).
    let mut batches: SmallMap<usize, (usize, Vec<usize>, f64, usize)> = SmallMap::new();
    let (mut next_load, mut next_line, mut done_tickets) = (0usize, 0usize, 0usize);
    let mut t = rush.on_s;
    with_cx(SEED, |cx| -> Result<(), String> {
        loop {
            // Hands steps that have ended free their cooks; their portions go on, or rest.
            let mut k = 0;
            while k < hands.len() {
                if hands[k].0 <= t + EPS_S {
                    let (end, j, si) = hands.remove(k);
                    *free
                        .get_mut(inp.stations[si].group.as_str())
                        .expect("cook group") += 1;
                    match inp.items[jobs[j].item].1[jobs[j].step].kind {
                        StepKind::Hands { unattended_s, .. } if unattended_s > 0.0 => {
                            resting.push((end + unattended_s, j, si));
                        }
                        _ => {
                            held[si] -= 1;
                            jobs[j].step += 1;
                            jobs[j].ready_s = end;
                            ready.push(j);
                        }
                    }
                } else {
                    k += 1;
                }
            }
            let mut k = 0;
            while k < resting.len() {
                if resting[k].0 <= t + EPS_S {
                    let (end, j, si) = resting.remove(k);
                    held[si] -= 1;
                    jobs[j].step += 1;
                    jobs[j].ready_s = end;
                    ready.push(j);
                } else {
                    k += 1;
                }
            }
            // Lines rung in: one job per portion.
            while next_line < nl && line_t[next_line] <= t + EPS_S {
                let l = &lines[next_line];
                for _ in 0..l.qty {
                    ready.push(jobs.len());
                    jobs.push(Job {
                        ticket: l.ticket,
                        item: inp.item_ix[&l.item],
                        step: 0,
                        ready_s: line_t[next_line],
                    });
                    open[l.ticket] += 1;
                }
                lines_left[l.ticket] -= 1;
                next_line += 1;
            }
            // Ready portions finish their ticket or wait for their next step.
            for j in ready.drain(..) {
                let job = &jobs[j];
                if job.step == inp.items[job.item].1.len() {
                    let tk = job.ticket;
                    open[tk] -= 1;
                    last_done[tk] = last_done[tk].max(job.ready_s);
                    if open[tk] == 0 && lines_left[tk] == 0 {
                        out.done_s[tk] = Some(last_done[tk]);
                        done_tickets += 1;
                    }
                } else {
                    waiting.push(j);
                }
            }
            // A step may finish exactly at closing. Its successor has no time to start.
            if (next_line == nl && done_tickets == n) || t >= horizon - EPS_S {
                return Ok(());
            }
            sort_usize_by(&mut waiting, &mut |a, b| {
                jobs[a].ready_s.total_cmp(&jobs[b].ready_s).then(a.cmp(&b))
            });
            // Dispatch, oldest first: a hands step takes a free cook of its group and a free
            // slot of its station; a cook step drops a basket of the waiting portions of the same
            // step into a vat that can take it, with a free cook of the group there to drop it.
            let mut k = 0;
            while k < waiting.len() {
                let j = waiting[k];
                let step = &inp.items[jobs[j].item].1[jobs[j].step];
                let si = inp.station_ix[&step.station];
                let st = &inp.stations[si];
                let group = st.group.as_str();
                if free[group] == 0 {
                    k += 1;
                    continue;
                }
                match &step.kind {
                    StepKind::Hands {
                        hands_s,
                        unattended_s,
                    } => {
                        if st.rules.slots.is_some_and(|s| held[si] >= s) {
                            k += 1;
                            continue;
                        }
                        held[si] += 1;
                        let remaining = horizon - t;
                        let worked = hands_s.min(remaining);
                        out.stations[si].held_s += (hands_s + unattended_s).min(remaining);
                        *free.get_mut(group).expect("cook group") -= 1;
                        *out.cook_busy_s.get_mut(group).expect("cook group") += worked;
                        out.stations[si].cook_busy_s += worked;
                        hands.push((t + hands_s, j, si));
                        out.work.push(HandsWork {
                            at_s: t,
                            fixture: st.rules.fixtures.first().unwrap_or(&st.id).clone(),
                            group: st.group.clone(),
                            what: inp.items[jobs[j].item].0.clone(),
                            hands_s: *hands_s,
                            rests_s: *unattended_s,
                            portions: vec![(j, jobs[j].ticket)],
                        });
                        out.waits.push(Wait {
                            station: si,
                            ready_s: jobs[j].ready_s,
                            wait_s: t - jobs[j].ready_s,
                        });
                        waiting.remove(k);
                    }
                    StepKind::Cook(c) => {
                        let max_loads = st.rules.max_loads.unwrap_or(0);
                        let stagger = st.rules.stagger_s.unwrap_or(0.0);
                        let vat = vats.iter().position(|v| {
                            v.station == si
                                && v.run.loads_in() < max_loads
                                && t - v.last_drop_s >= stagger - EPS_S
                                && (0..v.run.baskets()).any(|b| !v.run.basket_busy(b))
                        });
                        let Some(vi) = vat else {
                            k += 1;
                            continue;
                        };
                        let key = (jobs[j].item, jobs[j].step);
                        let basket_kg = st.rules.basket_kg.unwrap_or(c.portion_kg);
                        let (mut kg, mut batch, mut q) = (0.0, Vec::new(), k);
                        while q < waiting.len() {
                            let jj = waiting[q];
                            if (jobs[jj].item, jobs[jj].step) == key
                                && kg + c.portion_kg <= basket_kg + 1.0e-9
                            {
                                kg += c.portion_kg;
                                batch.push(jj);
                                waiting.remove(q);
                            } else {
                                q += 1;
                            }
                        }
                        let v = &mut vats[vi];
                        let basket = (0..v.run.baskets())
                            .find(|&b| !v.run.basket_busy(b))
                            .expect("a free basket");
                        let load = FoodLoad {
                            at_s: t,
                            duration_s: 0.0,
                            basket,
                            food: c.food.clone(),
                            mass_kg: kg,
                            t0_k: c.t0_k,
                        };
                        let end = match c.end {
                            CookEnd::MassLoss(f) => LoadEnd::MassLoss(f),
                            CookEnd::CoreK(x) => LoadEnd::CoreAtLeast(x),
                            CookEnd::Time(s) => LoadEnd::At(v.run.t_s() + s),
                        };
                        v.run
                            .drop_in(next_load, &load, end)
                            .map_err(|e| format!("station {}: {e}", st.id))?;
                        v.last_drop_s = t;
                        for &jj in &batch {
                            out.waits.push(Wait {
                                station: si,
                                ready_s: jobs[jj].ready_s,
                                wait_s: t - jobs[jj].ready_s,
                            });
                        }
                        out.stations[si].loads += 1;
                        out.stations[si].portions += batch.len();
                        out.work.push(HandsWork {
                            at_s: t,
                            fixture: vats[vi].fixture.clone(),
                            group: st.group.clone(),
                            what: format!("{} into the oil", inp.items[jobs[j].item].0),
                            hands_s: 0.0,
                            rests_s: 0.0,
                            portions: batch.iter().map(|&jj| (jj, jobs[jj].ticket)).collect(),
                        });
                        batches.insert(next_load, (si, batch, t, out.work.len() - 1));
                        next_load += 1;
                    }
                }
            }
            // The vats over the step; the baskets that come out go on to their next step.
            let t_end = (t + RUSH_STEP_S).min(horizon);
            let dt = t_end - t;
            let sample = ((t_end - rush.on_s) / TRACE_EVERY_S).fract().abs() < EPS_S;
            let interval = interval_of(t_end, base);
            let mut vat_no: SmallMap<usize, usize> = SmallMap::new();
            for v in &mut vats {
                let so = &mut out.stations[v.station];
                so.basket_busy_s += v.run.loads_in() as f64 * dt;
                for l in v.run.step(dt, v.setpoint_k, cx)? {
                    let (_, batch, dropped, entry) =
                        batches.remove(&l.load).expect("a dropped load");
                    so.cook_s.push(t_end - dropped);
                    let mut out_of_the_oil = out.work[entry].clone();
                    out.work[entry].rests_s = t_end - dropped;
                    out_of_the_oil.at_s = t_end;
                    out_of_the_oil.what = out_of_the_oil
                        .what
                        .replace(" into the oil", " out of the oil");
                    out.work.push(out_of_the_oil);
                    for jj in batch {
                        jobs[jj].step += 1;
                        jobs[jj].ready_s = t_end;
                        ready.push(jj);
                    }
                }
                let oil = v.run.oil_k();
                if t_end > first && interval >= 0 {
                    let low = so.oil_low_k.entry(interval).or_insert(f64::INFINITY);
                    *low = low.min(oil);
                }
                let nv = vat_no.entry(v.station).or_insert(0);
                if sample {
                    so.oil_trace_k[*nv].push(oil);
                }
                *nv += 1;
            }
            t = t_end;
        }
    })?;
    out.until_s = t;
    // Where each open ticket is.
    let mut at = |tk: usize, what: String| {
        if out.waiting_at[tk].is_none() {
            out.waiting_at[tk] = Some(what);
        }
    };
    for &j in &waiting {
        let job = &jobs[j];
        let step = &inp.items[job.item].1[job.step];
        // Binding uses portion-seconds, even when several portions belong to one open ticket.
        out.waits.push(Wait {
            station: inp.station_ix[&step.station],
            ready_s: job.ready_s,
            wait_s: (t - job.ready_s).max(0.0),
        });
        at(
            job.ticket,
            format!("{} (waiting for {})", inp.items[job.item].0, step.station),
        );
    }
    for (si, batch, ..) in batches.values() {
        for &j in batch {
            at(
                jobs[j].ticket,
                format!(
                    "{} (in the oil at {})",
                    inp.items[jobs[j].item].0, inp.stations[*si].id
                ),
            );
        }
    }
    for &(_, j, si) in hands.iter().chain(&resting) {
        at(
            jobs[j].ticket,
            format!("{} (at {})", inp.items[jobs[j].item].0, inp.stations[si].id),
        );
    }
    for (tk, &left) in lines_left.iter().enumerate() {
        if left > 0 {
            at(tk, "a line not yet rung in".to_owned());
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------------------------

fn minutes(x: Option<f64>) -> JsonValue {
    match x {
        Some(v) if v.is_finite() => num(round3(v / 60.0)),
        _ => JsonValue::Null,
    }
}

fn opt_num(x: Option<f64>) -> JsonValue {
    x.map_or(JsonValue::Null, |v| num(round3(v)))
}

fn times_json(sorted: &[f64]) -> Vec<(&'static str, JsonValue)> {
    vec![
        ("p50_min", minutes(percentile(sorted, 0.5))),
        ("p90_min", minutes(percentile(sorted, 0.9))),
        ("max_min", minutes(sorted.last().copied())),
    ]
}

/// The binding station of each arrival interval: the most portion-seconds waiting for it, by the
/// interval in which the portions became ready.
fn binding(o: &Outcome, base: f64) -> SmallMap<i64, (usize, f64)> {
    let mut sums: SmallMap<(i64, usize), f64> = SmallMap::new();
    for w in &o.waits {
        *sums
            .entry((interval_of(w.ready_s, base), w.station))
            .or_insert(0.0) += w.wait_s;
    }
    let mut best: SmallMap<i64, (usize, f64)> = SmallMap::new();
    for ((i, si), s) in sums {
        if s <= 0.0 {
            continue;
        }
        let e = best.entry(i).or_insert((si, s));
        if s > e.1 {
            *e = (si, s);
        }
    }
    best
}

/// Tickets (and covers) per hour of the arrival window at compression `c`.
fn arrival_rates(inp: &Inputs, c: f64) -> (Option<f64>, Option<f64>) {
    let t = &inp.tickets.list;
    let span = t.last().map_or(0.0, |l| l.arrival_s) - t[0].arrival_s;
    if t.len() < 2 || span <= 0.0 {
        return (None, None);
    }
    let per_h = 3_600.0 * c / span;
    let covers = inp
        .has_covers
        .then(|| t.iter().filter_map(|x| x.covers).sum::<f64>() * per_h);
    (Some(t.len() as f64 * per_h), covers)
}

fn p90_all(o: &Outcome) -> f64 {
    percentile(&o.sorted_times(|_| true), 0.9).unwrap_or(f64::INFINITY)
}

/// Count guests once per finished check. Use the precise last finish (hands steps can end
/// between ticks), or closing if there is still work. Cold switch-on precedes this window.
fn completion_fields(inp: &Inputs, run: Option<&Outcome>) -> [(&'static str, JsonValue); 3] {
    let mut completed = 0;
    let mut covers = 0.0;
    let elapsed = run.map(|o| {
        let first = o.arrival_s[0];
        let mut end = first;
        for (ticket, done) in inp.tickets.list.iter().zip(&o.done_s) {
            end = end.max(done.unwrap_or(o.until_s));
            if done.is_some() {
                completed += 1;
                covers += ticket.covers.unwrap_or(0.0);
            }
        }
        end - first
    });
    let per_hour = elapsed.filter(|&s| s > 0.0).map(|s| 3_600.0 / s);
    [
        ("elapsed_s", opt_num(elapsed)),
        (
            "completed_tickets_per_hour",
            opt_num(per_hour.map(|h| completed as f64 * h)),
        ),
        (
            "completed_covers_per_hour",
            opt_num(per_hour.filter(|_| inp.has_covers).map(|h| covers * h)),
        ),
    ]
}

/// A finite p90 can hide up to 10% unfinished tickets. Only a cleared queue qualifies.
fn achievable(inp: &Inputs, base_run: &Outcome, target_s: f64) -> Result<JsonValue, String> {
    // Each passing trial replaces the lower bound. Keep its rates without replaying it.
    let mut passing = completion_fields(inp, None);
    let mut ok = |o: &Outcome| {
        if o.done_s.iter().any(Option::is_none) || p90_all(o) > target_s {
            return false;
        }
        passing = completion_fields(inp, Some(o));
        true
    };
    let mut runs = 1usize;
    let (mut lo, mut hi) = if ok(base_run) {
        (Some(1.0), None)
    } else {
        (None, Some(1.0))
    };
    if lo.is_some() {
        let mut c = 2.0;
        while c <= COMPRESS_MAX && hi.is_none() {
            runs += 1;
            if ok(&simulate(inp, c)?) {
                lo = Some(c);
                c *= 2.0;
            } else {
                hi = Some(c);
            }
        }
    } else {
        let mut c = 0.5;
        while c >= COMPRESS_MIN && lo.is_none() {
            runs += 1;
            if ok(&simulate(inp, c)?) {
                lo = Some(c);
            } else {
                hi = Some(c);
                c *= 0.5;
            }
        }
    }
    let status = match (lo, hi) {
        (Some(mut l), Some(mut h)) => {
            for _ in 0..BISECTIONS {
                let mid = (l * h).sqrt();
                runs += 1;
                if ok(&simulate(inp, mid)?) {
                    l = mid;
                } else {
                    h = mid;
                }
            }
            lo = Some(l);
            hi = Some(h);
            "bracketed"
        }
        (Some(_), None) => "met_at_eight_times_the_rate",
        (None, _) => "missed_at_an_eighth_of_the_rate",
    };
    let (base_tickets, base_covers) = arrival_rates(inp, 1.0);
    let at = |c: Option<f64>| c.map_or((None, None), |c| arrival_rates(inp, c));
    let (lo_t, lo_c) = at(lo);
    let (hi_t, hi_c) = at(hi);
    let mut fields = vec![
        ("p90_target_min", num(round3(target_s / 60.0))),
        ("status", text(status)),
        ("service_tickets_per_hour", opt_num(base_tickets)),
        ("service_covers_per_hour", opt_num(base_covers)),
        ("service_p90_min", minutes(Some(p90_all(base_run)))),
        ("tickets_per_hour", opt_num(lo_t)),
        ("covers_per_hour", opt_num(lo_c)),
        ("tickets_per_hour_missed", opt_num(hi_t)),
        ("covers_per_hour_missed", opt_num(hi_c)),
        ("compression", opt_num(lo)),
        ("runs", num(runs as f64)),
        (
            "method",
            text(
                "tickets_per_hour and covers_per_hour measure arrivals from first to last check. \
                 Double or halve the arrival rate, then bisect a bracket four times. Passing \
                 requires all checks finished by closing and p90 within target. completed_* \
                 rates include the time through the last finish at the passing compression. \
                 This finite replay does not establish sustained capacity.",
            ),
        ),
        ("basis", text("ungraded")),
    ];
    fields.extend(passing);
    Ok(object(fields))
}

fn interval_rows(inp: &Inputs, o: &Outcome, base: f64) -> Vec<JsonValue> {
    let n = inp.tickets.list.len();
    let last = interval_of(*o.arrival_s.last().expect("tickets"), base);
    let bind = binding(o, base);
    let mut rows = Vec::new();
    for i in 0..=last {
        let in_i = |k: usize| interval_of(o.arrival_s[k], base) == i;
        let times = o.sorted_times(in_i);
        let unfinished = (0..n).filter(|&k| in_i(k) && o.done_s[k].is_none()).count();
        let mut fields = vec![
            ("start", text(&clock(base + i as f64 * INTERVAL_S))),
            ("tickets", num(times.len() as f64)),
            ("unfinished", num(unfinished as f64)),
        ];
        fields.extend(times_json(&times));
        // Decide on seconds, before rounding to display minutes. Even a single arrival has
        // a target, though it cannot define an arrival rate.
        if let (Some(target), Some(p90)) = (inp.rush.p90_target_s, percentile(&times, 0.9)) {
            fields.push(("p90_over_target", JsonValue::Bool(p90 > target)));
        }
        let (station, wait) = bind.get(&i).map_or((JsonValue::Null, 0.0), |&(si, w)| {
            (text(&inp.stations[si].id), w)
        });
        fields.push(("binding_station", station));
        fields.push(("binding_wait_min", num(round3(wait / 60.0))));
        let mut lows: BTreeMap<String, JsonValue> = BTreeMap::new();
        for (st, so) in inp.stations.iter().zip(&o.stations) {
            if let Some(&k) = so.oil_low_k.get(&i) {
                lows.insert(
                    st.id.clone(),
                    object(vec![("k", num(round3(k))), ("f", num(round3(k_to_f(k))))]),
                );
            }
        }
        fields.push(("oil_low", JsonValue::Object(lows)));
        rows.push(object(fields));
    }
    rows
}

fn station_rows(inp: &Inputs, o: &Outcome, window_s: f64) -> Vec<JsonValue> {
    let mut rows = Vec::new();
    for (st, so) in inp.stations.iter().zip(&o.stations) {
        let mut f = vec![
            ("station", text(&st.id)),
            ("group", text(&st.group)),
            (
                "fixtures",
                strings(st.rules.fixtures.iter().map(String::as_str)),
            ),
            ("kind", text(if st.is_fryer() { "fryer" } else { "hands" })),
        ];
        if st.is_fryer() {
            let cap = so.baskets as f64 * window_s;
            let low = so.oil_low_k.values().copied().fold(f64::INFINITY, f64::min);
            let mean = (!so.cook_s.is_empty())
                .then(|| so.cook_s.iter().sum::<f64>() / so.cook_s.len() as f64);
            let max = so.cook_s.iter().copied().reduce(f64::max);
            let trace = so
                .oil_trace_k
                .iter()
                .map(|v| JsonValue::Array(v.iter().map(|k| num(round3(*k))).collect()))
                .collect();
            f.extend([
                (
                    "basket_utilization",
                    num(round3(if cap > 0.0 {
                        so.basket_busy_s / cap
                    } else {
                        0.0
                    })),
                ),
                ("vats", num(st.vats() as f64)),
                ("baskets", num(so.baskets as f64)),
                ("loads", num(so.loads as f64)),
                ("portions", num(so.portions as f64)),
                ("mean_cook_s", opt_num(mean)),
                ("max_cook_s", opt_num(max)),
                ("oil_low_k", opt_num(low.is_finite().then_some(low))),
                (
                    "oil_trace",
                    object(vec![
                        ("first_at", text(&clock(inp.rush.on_s + TRACE_EVERY_S))),
                        ("every_s", num(TRACE_EVERY_S)),
                        ("vats_k", JsonValue::Array(trace)),
                    ]),
                ),
                (
                    "basis",
                    text(&basis_at_all(
                        "rush-station",
                        st.family.unwrap_or(""),
                        &st.points,
                    )),
                ),
            ]);
        } else {
            f.push(("cook_minutes", num(round3(so.cook_busy_s / 60.0))));
            if let Some(slots) = st.rules.slots {
                let cap = slots as f64 * window_s;
                f.push(("slots", num(slots as f64)));
                f.push((
                    "slot_utilization",
                    num(round3(if cap > 0.0 { so.held_s / cap } else { 0.0 })),
                ));
            }
            f.push(("basis", text("ungraded")));
        }
        rows.push(object(f));
    }
    rows
}

fn report(inp: &Inputs, o: &Outcome, digests: [String; 3]) -> Result<JsonValue, String> {
    let (first, base) = first_and_base(inp);
    let n = inp.tickets.list.len();
    let completed = o.done_s.iter().filter(|d| d.is_some()).count();
    let window = o.until_s - first;
    let cooks: Vec<JsonValue> = inp
        .rush
        .cooks
        .iter()
        .map(|(g, &c)| {
            let busy = o.cook_busy_s.get(g).copied().unwrap_or(0.0);
            let cap = c as f64 * window;
            object(vec![
                ("group", text(g)),
                ("cooks", num(c as f64)),
                (
                    "utilization",
                    num(round3(if cap > 0.0 { busy / cap } else { 0.0 })),
                ),
            ])
        })
        .collect();
    let unfinished: Vec<JsonValue> = (0..n)
        .filter(|&k| o.done_s[k].is_none())
        .map(|k| {
            object(vec![
                ("ticket", text(&inp.tickets.list[k].id)),
                (
                    "where",
                    text(o.waiting_at[k].as_deref().unwrap_or("unknown")),
                ),
            ])
        })
        .collect();
    let mut not_computed = Vec::new();
    let achievable = match inp.rush.p90_target_s {
        Some(target) if arrival_rates(inp, 1.0).0.is_some() => Some(achievable(inp, o, target)?),
        Some(_) => {
            not_computed.push("achievable rate: needs two tickets at different times");
            None
        }
        None => {
            not_computed.push("achievable rate: needs operation.rush.p90_target_min");
            None
        }
    };
    if !inp.has_covers {
        not_computed.push("covers per hour: needs a covers column (menu_routes.columns.covers)");
    }
    let mut ticket_fields = vec![
        ("count", num(n as f64)),
        ("completed", num(completed as f64)),
        ("unfinished", num((n - completed) as f64)),
    ];
    ticket_fields.extend(times_json(&o.sorted_times(|_| true)));
    ticket_fields.extend(completion_fields(inp, Some(o)));
    if window <= 0.0 {
        not_computed.push("completed rates: no service time between first arrival and closing");
    }
    if let Some(target) = inp.rush.p90_target_s {
        ticket_fields.push(("p90_target_min", num(round3(target / 60.0))));
    }
    ticket_fields.push(("basis", text("ungraded")));
    let t = &inp.tickets;
    let [request_b3, tickets_b3, routes_b3] = digests;
    let mut fields = vec![
        ("schema", text(KITCHEN_RUSH_SCHEMA)),
        ("authority", text(KITCHEN_RUN_AUTHORITY)),
        ("evidence_color", text("Estimated")),
        (
            "inputs",
            object(vec![
                ("request_blake3", text(&request_b3)),
                ("tickets_blake3", text(&tickets_b3)),
                ("routes_blake3", text(&routes_b3)),
            ]),
        ),
        (
            "service",
            object(vec![
                ("date", t.date.as_deref().map_or(JsonValue::Null, text)),
                ("stations_on", text(&clock(inp.rush.on_s))),
                ("first_ticket", text(&clock(first))),
                (
                    "last_ticket",
                    text(&clock(t.list.last().expect("tickets").arrival_s)),
                ),
                ("end", text(&clock(inp.rush.end_s))),
                ("simulated_until", text(&clock(o.until_s))),
                ("rows", num(t.rows as f64)),
                ("rows_out_of_order", num(t.rows_out_of_order as f64)),
                (
                    "ignored_items",
                    {
                        let mut ignored_obj = BTreeMap::new();
                        for (k, &v) in &t.ignored {
                            ignored_obj.insert(k.clone(), num(v as f64));
                        }
                        JsonValue::Object(ignored_obj)
                    },
                ),
                (
                    "tickets_without_kitchen_items",
                    num(t.without_kitchen_items as f64),
                ),
            ]),
        ),
        ("tickets", object(ticket_fields)),
        ("intervals", JsonValue::Array(interval_rows(inp, o, base))),
        ("stations", JsonValue::Array(station_rows(inp, o, window))),
        ("cooks", JsonValue::Array(cooks)),
        ("unfinished", JsonValue::Array(unfinished)),
    ];
    if let Some(a) = achievable {
        fields.push(("achievable", a));
    }
    fields.push(("not_computed", strings(not_computed)));
    Ok(object(fields))
}

/// Replay `tickets_csv` through the kitchen of `request` along `routes`; food cards are found by
/// walking up from `card_dir`. Returns the report.
///
/// # Errors
/// A refusal naming the field, row or step at fault.
pub fn rush_in(
    request: &str,
    tickets_csv: &str,
    routes: &str,
    card_dir: &Path,
) -> Result<JsonValue, String> {
    let digests = [request, tickets_csv, routes].map(|s| hash_bytes(s.as_bytes()).to_string());
    let rush = parse_rush(request)?;
    let routes = parse_routes(routes, card_dir)?;
    let tickets = parse_tickets(tickets_csv, &routes)?;
    let inp = prepare(rush, routes, tickets)?;
    let o = simulate(&inp, 1.0)?;
    report(&inp, &o, digests)
}

/// Run the CLI `frankensim kitchen-rush ...` subcommand.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    if args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: format!(
                "Usage:\n  {KITCHEN_RUSH_USAGE}\n\nReplays a service's POS tickets through the kitchen's stations and cooks, with fryer cook and recovery times from the vat physics, and writes {KITCHEN_RUSH_FILE}.\n"
            ),
            stderr: String::new(),
        };
    }
    let [request_path, tickets_path, routes_path, out_dir] = args else {
        let diag = Diagnostic::new(
            "kitchen-rush",
            "cli-kitchen-rush-usage",
            "arguments do not match `kitchen-rush <request.json> <tickets.csv> <menu_routes.json> <out_dir>`",
            KITCHEN_RUSH_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };
    let read = |p: &OsString| read_bounded_utf8(Path::new(p));
    let (request, tickets, routes) =
        match (read(request_path), read(tickets_path), read(routes_path)) {
            (Ok(r), Ok(t), Ok(m)) => (r, t, m),
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                let diag = Diagnostic::new(
                    "kitchen-rush",
                    "cli-kitchen-rush-input",
                    e,
                    "pass readable UTF-8 files",
                );
                return refusal(mode, exit::INPUT, &diag, None);
            }
        };
    let card_dir = Path::new(routes_path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let report = match rush_in(&request, &tickets, &routes, card_dir) {
        Ok(r) => r,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-rush",
                "kitchen-rush-refused",
                e,
                "fix the named row, route or request field",
            );
            return refusal(
                mode,
                exit::REFUSED,
                &diag,
                Some(("kitchen-rush", "refused", "inputs", None, 1)),
            );
        }
    };
    let payload = match write_canonical_json(&report) {
        Ok(p) => p,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-rush",
                "kitchen-rush-encode",
                e.to_string(),
                "report a bug",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let out_dir = Path::new(out_dir);
    let out_file = out_dir.join(KITCHEN_RUSH_FILE);
    let part = out_dir.join(format!("{KITCHEN_RUSH_FILE}.part"));
    let written = fs::create_dir_all(out_dir)
        .and_then(|()| fs::write(&part, payload.as_bytes()))
        .and_then(|()| fs::rename(&part, &out_file));
    if let Err(e) = written {
        let diag = Diagnostic::new(
            "kitchen-rush",
            "cli-kitchen-rush-io",
            format!("cannot write `{}`: {e}", out_file.display()),
            "check output directory permissions",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let digest = hash_bytes(payload.as_bytes()).to_string();
    let p90 = match &report {
        JsonValue::Object(m) => match m.get("tickets") {
            Some(JsonValue::Object(t)) => match t.get("p90_min") {
                Some(JsonValue::Number(x)) => format!("{x}"),
                _ => "unfinished".to_owned(),
            },
            _ => "unfinished".to_owned(),
        },
        _ => "unfinished".to_owned(),
    };
    let stdout = match mode {
        OutputMode::Json => {
            let mut s = String::with_capacity(payload.len() + 256);
            s.push_str("{\"schema\":");
            push_json_string(&mut s, RESULT_SCHEMA);
            s.push_str(",\"command\":\"kitchen-rush\",\"status\":\"ok\",\"authority\":");
            push_json_string(&mut s, KITCHEN_RUN_AUTHORITY);
            s.push_str(",\"artifact_path\":");
            push_json_string(&mut s, &out_file.to_string_lossy());
            s.push_str(",\"rush_blake3\":");
            push_json_string(&mut s, &digest);
            s.push_str(",\"rush\":");
            s.push_str(&payload);
            s.push_str("}\n");
            s
        }
        OutputMode::Text => format!(
            "status=ok\ncommand=kitchen-rush\nauthority={KITCHEN_RUN_AUTHORITY}\nartifact={}\nrush_blake3={digest}\np90_min={p90}\n",
            escape_text(&out_file.to_string_lossy())
        ),
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kitchen_appliance::{FRYPOT_SHEET_14GA_M, INCH_M, f_to_k};
    use fs_multiphase::OilCardV1;

    const ON_S: f64 = 11.0 * 3_600.0 - 900.0;

    fn routes_json(basket_kg: f64) -> String {
        format!(
            r#"{{"schema":"{MENU_ROUTES_SCHEMA}",
            "columns":{{"ticket":"Check","time":"Opened","item":"Menu Item","quantity":"Qty"}},
            "stations":{{"fryer-1":{{"group":"fry","basket_kg":{basket_kg},"max_loads":2,"stagger_s":15}},
                         "pass-1":{{"group":"expo"}}}},
            "items":{{"Fries":{{"steps":[
                {{"station":"fryer-1","portion_kg":0.2,"t0_k":{t0},
                  "food":{{"card":"potato-fry-shoestring-frozen","family":"plant-tissue",
                           "geometry":{{"shape":"cylinder","radius_m":0.003175,"length_m":0.0762}},
                           "n_cells":6}},
                  "end":{{"mass_loss":0.3}}}},
                {{"station":"pass-1","hands_s":20}}]}},
              "Shake":{{"steps":[{{"station":"pass-1","hands_s":60}}]}}}},
            "ignore":["Soda"]}}"#,
            t0 = f_to_k(0.0)
        )
    }

    fn routes(basket_kg: f64) -> Routes {
        parse_routes(
            &routes_json(basket_kg),
            Path::new(env!("CARGO_MANIFEST_DIR")),
        )
        .expect("routes")
    }

    /// A 17 kW electric 50-lb vat (14 x 18 in, 7.5 in deep), as in the appliance tests.
    fn fryer(rated_w: f64) -> FryerSpec {
        FryerSpec {
            rated_w,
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
        }
    }

    /// One vat, one fry cook and one expo cook, without a request file.
    fn inputs(rated_w: f64, end_s: f64, csv: &str) -> Inputs {
        let r = routes(0.7);
        let tickets = parse_tickets(csv, &r).expect("tickets");
        let rush = Rush {
            room_k: 297.0,
            p_pa: 101_325.0,
            on_s: ON_S,
            end_s,
            p90_target_s: None,
            models: [(
                "fryer-1".to_owned(),
                Model {
                    appliance: DayAppliance::Fryer(fryer(rated_w)),
                    units: 1.0,
                },
            )]
            .into_iter()
            .collect(),
            cooks: [("fry".to_owned(), 1), ("expo".to_owned(), 1)]
                .into_iter()
                .collect(),
            fixtures: ["fryer-1", "pass-1"]
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        };
        prepare(rush, r, tickets).expect("inputs")
    }

    /// `count` tickets from 11:00, one every `every_s`, each with `fries(i)` fries and a shake
    /// on every third.
    fn csv(count: u32, every_s: u32, fries: impl Fn(u32) -> u32) -> String {
        let mut csv = String::from("Check,Opened,Menu Item,Qty\n");
        for i in 0..count {
            let s = 11 * 3_600 + i * every_s;
            let (h, m, sec) = (s / 3_600, s / 60 % 60, s % 60);
            let at = format!("{h:02}:{m:02}:{sec:02}");
            csv.push_str(&format!("{},{at},Fries,{}\n", 100 + i, fries(i)));
            if i % 3 == 0 {
                csv.push_str(&format!("{},{at},Shake,1\n", 100 + i));
            }
        }
        csv
    }

    fn digests() -> [String; 3] {
        ["r", "t", "m"].map(str::to_owned)
    }

    #[test]
    fn time_stamps_parse_in_the_usual_pos_forms() {
        assert_eq!(parse_time("11:05").unwrap(), (None, 39_900.0));
        assert_eq!(parse_time("11:05:30").unwrap(), (None, 39_930.0));
        assert_eq!(parse_time("12:05 PM").unwrap(), (None, 43_500.0));
        assert_eq!(parse_time("12:05 am").unwrap(), (None, 300.0));
        let date = Some("2026-11-20".to_owned());
        assert_eq!(
            parse_time("2026-11-20T13:00:00").unwrap(),
            (date.clone(), 46_800.0)
        );
        assert_eq!(parse_time("2026-11-20 1:00 PM").unwrap(), (date, 46_800.0));
        for bad in [
            "25:00",
            "11:60",
            "13:00 PM",
            "noon",
            "2026-1-20 11:00",
            "11",
        ] {
            assert!(parse_time(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn csv_fields_follow_rfc_4180_quoting() {
        assert_eq!(
            csv_fields(r#"7,"Fries, large",2"#).unwrap(),
            vec!["7", "Fries, large", "2"]
        );
        assert_eq!(
            csv_fields(r#""say ""hi""",x"#).unwrap(),
            vec![r#"say "hi""#, "x"]
        );
        assert!(csv_fields(r#""open,1"#).is_err());
        assert!(csv_fields(r#"a"b,1"#).is_err());
    }

    #[test]
    fn out_of_order_tickets_are_sorted_and_malformed_rows_refused_by_row_number() {
        let r = routes(0.7);
        let csv = "Check,Opened,Menu Item,Qty\n2,11:10,Fries,1\n1,11:00,Fries,2\n1,11:01,Soda,1\n\
                   3,11:05,Soda,2\n2,11:00:30,Shake,1\n";
        let t = parse_tickets(csv, &r).expect("tickets");
        let ids: Vec<&str> = t.list.iter().map(|x| x.id.as_str()).collect();
        assert_eq!(ids, ["1", "2"], "ticket 3 has only an ignored item");
        assert_eq!(
            t.list[1].arrival_s.to_bits(),
            (11.0f64 * 3_600.0 + 30.0).to_bits(),
            "a ticket arrives at its earliest row"
        );
        let order: Vec<(usize, &str)> = t
            .lines
            .iter()
            .map(|l| (l.ticket, l.item.as_str()))
            .collect();
        assert_eq!(
            order,
            [(0, "Fries"), (1, "Shake"), (1, "Fries")],
            "lines run in time order"
        );
        assert_eq!(t.list[1].lines, 2);
        assert_eq!(t.rows, 5);
        assert_eq!(t.rows_out_of_order, 2);
        assert_eq!(t.ignored["Soda"], 3);
        assert_eq!(t.without_kitchen_items, 1);
        for (csv, row) in [
            (
                "Check,Opened,Menu Item,Qty\n1,11:00,Fries,1\n1,11:00,Burger,1\n",
                "row 3",
            ),
            ("Check,Opened,Menu Item,Qty\n1,11:00,Fries,0\n", "row 2"),
            (
                "Check,Opened,Menu Item,Qty\n\n1,11:00,Fries,1\n2,11:00,Fries\n",
                "row 4",
            ),
            (
                "Check,Opened,Menu Item,Qty\n1,11:00,Fries,1\n2,lunch,Fries,1\n",
                "row 3",
            ),
            ("Check,Opened,Menu Item,Qty\n,11:00,Fries,1\n", "row 2"),
            ("Check,Opened,Menu Item,Qty\n1,\"11:00,Fries,1\n", "row 2"),
        ] {
            let e = parse_tickets(csv, &r).unwrap_err();
            assert!(e.contains(row), "{row}: {e}");
        }
        let e = parse_tickets("Ticket,Opened,Menu Item,Qty\n", &r).unwrap_err();
        assert!(e.contains("\"Check\""), "{e}");
    }

    #[test]
    fn ignored_items_keep_their_checks_opening_time_and_guest_count() {
        let mut r = routes(0.7);
        r.columns.covers = Some("Guests".to_owned());
        let csv = "Check,Opened,Menu Item,Qty,Guests\n1,11:02,Fries,1,\n2,11:01,Shake,1,1\n\
                   3,10:59,Soda,1,\n1,11:00,Soda,3,3\n";
        let t = parse_tickets(csv, &r).expect("covers can appear on a counter item");
        assert_eq!(t.without_kitchen_items, 1);
        assert_eq!(t.list.len(), 2);
        assert_eq!(t.list[0].id, "1");
        assert_eq!(t.list[0].arrival_s, 11.0 * 3_600.0);
        assert_eq!(t.list[0].covers, Some(3.0));
        assert_eq!(t.list[0].lines, 1);
        assert_eq!(t.lines.len(), 2);
        assert_eq!((t.lines[0].ticket, t.lines[1].ticket), (1, 0));
        assert_eq!(t.lines[1].t, 11.0 * 3_600.0 + 120.0);
        let conflict = format!("{csv}1,11:03,Soda,1,2\n");
        assert!(parse_tickets(&conflict, &r).unwrap_err().contains("row 6"));
    }

    #[test]
    fn routes_refuse_what_cannot_run() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let e = parse_routes(&routes_json(0.1), dir).unwrap_err();
        assert!(
            e.contains("more than station fryer-1's 0.1 kg basket"),
            "{e}"
        );
        let both = routes_json(0.7).replace(r#""hands_s":60"#, r#""hands_s":60,"food":{}"#);
        assert!(parse_routes(&both, dir).unwrap_err().contains("not both"));
        let ignored = routes_json(0.7).replace(r#"["Soda"]"#, r#"["Shake"]"#);
        assert!(
            parse_routes(&ignored, dir)
                .unwrap_err()
                .contains("has a route")
        );
    }

    /// A burger whose griddle time is misspelt would be done as soon as the cook lets go of it.
    #[test]
    fn a_name_the_routes_do_not_read_is_refused() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let text = bank_routes(1, 4);
        parse_routes(&text, dir).expect("every name is read");
        for (name, misspelt) in [
            ("unattended_s", "unattended"),
            ("slots", "slot"),
            ("fixtures", "fixture"),
        ] {
            let e = parse_routes(
                &text.replace(&format!("\"{name}\""), &format!("\"{misspelt}\"")),
                dir,
            )
            .expect_err(misspelt);
            assert!(e.contains(misspelt) && e.contains(name), "{e}");
        }
        let covers = text.replace(
            r#""quantity":"Qty""#,
            r#""quantity":"Qty","cover":"Guests""#,
        );
        let e = parse_routes(&covers, dir).expect_err("cover");
        assert!(
            e.contains("menu_routes.columns has a field \"cover\""),
            "{e}"
        );
    }

    #[test]
    fn every_ticket_completes_or_is_reported_open_and_reruns_are_identical() {
        let lunch = csv(24, 75, |i| 1 + i % 2);
        let inp = inputs(17_000.0, 11.0 * 3_600.0 + 2_400.0, &lunch);
        let o = simulate(&inp, 1.0).expect("rush");
        let n = inp.tickets.list.len();
        for (k, d) in o.done_s.iter().enumerate() {
            let d = d.unwrap_or_else(|| panic!("ticket {k} finishes in a 40-minute run"));
            assert!(
                d >= o.arrival_s[k] + 20.0,
                "ticket {k} ends after its pass step"
            );
        }
        let fry = &o.stations[inp.station_ix["fryer-1"]];
        let portions: u32 = inp
            .tickets
            .lines
            .iter()
            .filter(|l| l.item == "Fries")
            .map(|l| l.qty)
            .sum();
        assert_eq!(
            fry.portions, portions as usize,
            "every portion was fried once"
        );
        assert!(fry.loads < fry.portions, "portions were batched");
        let a = write_canonical_json(&report(&inp, &o, digests()).expect("report")).expect("json");
        let again = simulate(&inp, 1.0).expect("rush");
        let b =
            write_canonical_json(&report(&inp, &again, digests()).expect("report")).expect("json");
        assert_eq!(a, b, "the rush is deterministic");
        // Cut the run short: every ticket is completed or listed as open, with where it is.
        let short = inputs(17_000.0, 11.0 * 3_600.0 + 1_740.0, &lunch);
        let o = simulate(&short, 1.0).expect("short rush");
        let open: Vec<usize> = (0..n).filter(|&k| o.done_s[k].is_none()).collect();
        assert!(!open.is_empty(), "the last tickets are still open");
        for k in &open {
            assert!(
                o.waiting_at[*k].is_some(),
                "open ticket {k} says where it is"
            );
        }
        assert_eq!(
            o.done_s.iter().filter(|d| d.is_some()).count() + open.len(),
            n
        );
    }

    #[test]
    fn doubling_the_fryer_input_shortens_the_fry_waits() {
        // Forty tickets of three portions in 20 minutes: more than one vat fries in that time.
        let rush = csv(40, 30, |_| 3);
        let run = |rated_w: f64| {
            let inp = inputs(rated_w, 12.0 * 3_600.0 + 1_800.0, &rush);
            let o = simulate(&inp, 1.0).expect("rush");
            assert!(
                o.done_s.iter().all(Option::is_some),
                "every ticket finishes"
            );
            let si = inp.station_ix["fryer-1"];
            let waits: f64 = o
                .waits
                .iter()
                .filter(|w| w.station == si)
                .map(|w| w.wait_s)
                .sum();
            let st = &o.stations[si];
            (
                waits,
                st.cook_s.iter().sum::<f64>() / st.cook_s.len() as f64,
            )
        };
        let (w17, c17) = run(17_000.0);
        let (w34, c34) = run(34_000.0);
        assert!(
            c34 < c17,
            "mean cook {c34} s at 34 kW against {c17} s at 17 kW"
        );
        assert!(
            w34 < w17,
            "fry waits {w34} s at 34 kW against {w17} s at 17 kW"
        );
    }

    /// Routes of a kitchen where no cook works two stations: fries in a bank of `bank` fryers
    /// (its own fry cook), burgers on a griddle of `slots` places (its own grill cooks), both
    /// handed out at the pass (its own expo cook).
    fn bank_routes(bank: usize, slots: usize) -> String {
        let fixtures: Vec<String> = (1..=bank).map(|i| format!("\"fryer-{i}\"")).collect();
        format!(
            r#"{{"schema":"{MENU_ROUTES_SCHEMA}",
            "columns":{{"ticket":"Check","time":"Opened","item":"Menu Item","quantity":"Qty"}},
            "stations":{{"fryer-1":{{"group":"fry","fixtures":[{bank}],"basket_kg":0.7,
                                     "max_loads":2,"stagger_s":15}},
                         "griddle-1":{{"group":"grill","slots":{slots}}},
                         "pass-1":{{"group":"expo"}}}},
            "items":{{"Fries":{{"steps":[
                {{"station":"fryer-1","portion_kg":0.2,"t0_k":{t0},
                  "food":{{"card":"potato-fry-shoestring-frozen","family":"plant-tissue",
                           "geometry":{{"shape":"cylinder","radius_m":0.003175,"length_m":0.0762}},
                           "n_cells":6}},
                  "end":{{"mass_loss":0.3}}}},
                {{"station":"pass-1","hands_s":10}}]}},
              "Burger":{{"steps":[{{"station":"griddle-1","hands_s":20,"unattended_s":150}},
                                  {{"station":"pass-1","hands_s":10}}]}}}}}}"#,
            bank = fixtures.join(","),
            t0 = f_to_k(0.0)
        )
    }

    fn bank_kitchen(routes_text: &str, grill_cooks: usize, csv: &str) -> Result<Inputs, String> {
        let r = parse_routes(routes_text, Path::new(env!("CARGO_MANIFEST_DIR")))?;
        let tickets = parse_tickets(csv, &r)?;
        let fryer_model = || Model {
            appliance: DayAppliance::Fryer(fryer(17_000.0)),
            units: 1.0,
        };
        let rush = Rush {
            room_k: 297.0,
            p_pa: 101_325.0,
            on_s: ON_S,
            end_s: 12.0 * 3_600.0 + 1_800.0,
            p90_target_s: None,
            models: [
                ("fryer-1".to_owned(), fryer_model()),
                ("fryer-2".to_owned(), fryer_model()),
            ]
            .into_iter()
            .collect(),
            cooks: [
                ("fry".to_owned(), 1),
                ("grill".to_owned(), grill_cooks),
                ("expo".to_owned(), 1),
            ]
            .into_iter()
            .collect(),
            fixtures: ["fryer-1", "fryer-2", "griddle-1", "pass-1"]
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        };
        prepare(rush, r, tickets)
    }

    /// G0. One griddle place, three portions. Only the first occupies a slot, and its cook
    /// leaves after 20 s. The other two accrue wait even though neither starts.
    #[test]
    fn closing_counts_elapsed_work_and_every_pending_portion() {
        let csv = "Check,Opened,Menu Item,Qty\n1,10:45:00,Burger,3\n";
        let mut inp = bank_kitchen(&bank_routes(1, 1), 1, csv).expect("inputs");
        let si = inp.station_ix["griddle-1"];
        for (elapsed, worked) in [(10.0, 10.0), (30.0, 20.0)] {
            inp.rush.end_s = ON_S + elapsed;
            let o = simulate(&inp, 1.0).expect("short service");
            assert_eq!(o.done_s, [None]);
            assert_eq!(o.stations[si].held_s, elapsed);
            assert_eq!(o.stations[si].cook_busy_s, worked);
            assert_eq!(o.cook_busy_s["grill"], worked);
            assert_eq!(binding(&o, ON_S)[&0], (si, 2.0 * elapsed));
            let rush = report(&inp, &o, digests()).expect("report");
            let metrics = crate::kitchen_run::report_metrics(&object(vec![("rush", rush)]));
            for field in ["slots", "slot_utilization"] {
                let path = format!("rush.stations[griddle-1].{field}");
                let metric = metrics
                    .iter()
                    .find(|m| m.path == path)
                    .expect("what-if metric");
                assert_eq!(metric.value, 1.0);
            }
        }
    }

    #[test]
    fn closing_finishes_due_work_without_starting_a_new_basket() {
        let csv = "Check,Opened,Menu Item,Qty\n1,10:45:00,Shake,1\n2,10:46:00,Fries,1\n";
        let inp = inputs(17_000.0, ON_S + 60.0, csv);
        let o = simulate(&inp, 1.0).expect("short service");
        assert_eq!(o.done_s, [Some(ON_S + 60.0), None]);
        assert_eq!(o.stations[inp.station_ix["fryer-1"]].loads, 0);
        assert_eq!(
            o.waiting_at[1].as_deref(),
            Some("Fries (waiting for fryer-1)")
        );
    }

    #[test]
    fn compressed_replay_stops_at_fractional_closing_time() {
        let csv = "Check,Opened,Menu Item,Qty\n1,10:45:00,Shake,1\n2,10:45:01,Shake,1\n";
        let mut inp = inputs(17_000.0, ON_S + 60.0, csv);
        // A hands step at the fry station uses its cook but leaves every basket free.
        inp.items[inp.item_ix["Shake"]].1[0].station = "fryer-1".to_owned();
        let o = simulate(&inp, 2.0).expect("compressed service");
        assert_eq!(o.until_s, ON_S + 59.5);
        assert_eq!(o.done_s, [None, None]);
        assert_eq!(o.cook_busy_s["fry"], 59.5);
        assert_eq!(o.stations[inp.station_ix["fryer-1"]].basket_busy_s, 0.0);
    }

    /// G0. A single arrival instant has no arrival rate, but both the target and elapsed
    /// service still apply. Count the guests only when their whole check finishes.
    #[test]
    fn simultaneous_checks_keep_their_target_and_only_finished_covers() {
        let csv = "Check,Opened,Menu Item,Qty,Guests\n1,10:45,Shake,1,2\n2,10:45,Shake,1,3\n";
        let mut inp = inputs(17_000.0, ON_S + 150.0, csv);
        inp.rush.on_s = ON_S - 60.0;
        let mut r = routes(0.7);
        r.columns.covers = Some("Guests".to_owned());
        inp.tickets = parse_tickets(csv, &r).unwrap();
        inp.has_covers = true;
        for (end, target, rate, over) in [
            (150.0, 120.0, Some(150.0), false),
            (150.0, 119.99, Some(150.0), true), // both display as 2.000 minutes
            (90.0, 120.0, Some(80.0), true),
            (0.0, 120.0, None, true),
        ] {
            inp.rush.end_s = ON_S + end;
            inp.rush.p90_target_s = Some(target);
            let o = simulate(&inp, 1.0).unwrap();
            let doc = object(vec![("rush", report(&inp, &o, digests()).unwrap())]);
            let metrics = crate::kitchen_run::report_metrics(&doc);
            assert_eq!(
                metrics
                    .iter()
                    .find(|m| m.path == "rush.tickets.completed_covers_per_hour")
                    .map(|m| m.value),
                rate
            );
            assert_eq!(
                crate::kitchen_run::report_flags(&doc)
                    .iter()
                    .any(|f| f.code == "RUSH_P90_OVER_TARGET"),
                over
            );
        }
    }

    #[test]
    fn saved_rush_intervals_keep_their_target_warnings() {
        let doc = parse_canonical_json(
            r#"{"rush":{"achievable":{"p90_target_min":6},
            "intervals":[{"start":"11:00","p90_min":6.5},
                         {"start":"11:15","p90_min":null,"unfinished":1},
                         {"start":"11:30","p90_min":null,"unfinished":0}]}}"#,
        )
        .unwrap();
        let flags = crate::kitchen_run::report_flags(&doc);
        let warnings: Vec<_> = flags
            .iter()
            .filter(|f| f.code == "RUSH_P90_OVER_TARGET")
            .map(|f| f.subject.as_str())
            .collect();
        assert_eq!(warnings, ["11:00", "11:15"]);
    }

    #[test]
    fn a_passing_p90_cannot_hide_an_unfinished_last_check() {
        let mut csv = String::from("Check,Opened,Menu Item,Qty\n");
        for i in 1..=9 {
            csv.push_str(&format!("{i},10:45,Shake,1\n"));
        }
        // Last check arrives exactly at closing under every compression.
        csv.push_str("10,10:54,Shake,1\n");
        let inp = inputs(17_000.0, ON_S + 540.0, &csv);
        let o = simulate(&inp, 1.0).unwrap();
        assert_eq!(p90_all(&o), 540.0);
        let JsonValue::Object(a) = achievable(&inp, &o, 600.0).unwrap() else {
            panic!()
        };
        assert_eq!(a["compression"], JsonValue::Null);
        assert_eq!(a["completed_tickets_per_hour"], JsonValue::Null);
        assert_eq!(a["service_covers_per_hour"], JsonValue::Null);
    }

    /// Forty checks 45 s apart: fries on each, two burgers on every other.
    fn burger_csv() -> String {
        let mut csv = String::from("Check,Opened,Menu Item,Qty\n");
        for i in 0..40u32 {
            let s = 11 * 3_600 + i * 45;
            let at = format!("{:02}:{:02}:{:02}", s / 3_600, s / 60 % 60, s % 60);
            csv.push_str(&format!("{},{at},Fries,1\n", 100 + i));
            if i % 2 == 0 {
                csv.push_str(&format!("{},{at},Burger,2\n", 100 + i));
            }
        }
        csv
    }

    #[test]
    fn more_station_capacity_never_lengthens_the_p90_without_shared_hands() {
        let csv = burger_csv();
        let run = |bank: usize, slots: usize, grill_cooks: usize| {
            let inp = bank_kitchen(&bank_routes(bank, slots), grill_cooks, &csv).expect("inputs");
            let o = simulate(&inp, 1.0).expect("rush");
            assert!(
                o.done_s.iter().all(Option::is_some),
                "every ticket finishes"
            );
            (inp, o)
        };
        let p90 = |bank, slots, grill| p90_all(&run(bank, slots, grill).1);
        let base = p90(1, 2, 1);
        eprintln!("bank 1, slots 2, 1 grill cook: p90 {base} s");
        let mut last = base;
        for slots in [3, 4, 8] {
            let p = p90(1, slots, 1);
            eprintln!("bank 1, slots {slots}, 1 grill cook: p90 {p} s");
            assert!(
                p <= last,
                "{slots} griddle places: p90 {p} s after {last} s"
            );
            last = p;
        }
        assert!(
            last < base,
            "eight griddle places {last} s against two {base} s"
        );
        let fryers = p90(2, 2, 1);
        eprintln!("bank 2, slots 2, 1 grill cook: p90 {fryers} s");
        assert!(
            fryers <= base,
            "a second fryer: {fryers} s against {base} s"
        );
        let cooks = p90(1, 2, 2);
        eprintln!("bank 1, slots 2, 2 grill cooks: p90 {cooks} s");
        assert!(
            cooks <= base,
            "a second grill cook: {cooks} s against {base} s"
        );
        // The report shows the bank's vats and the griddle's places.
        let (inp, o) = run(2, 4, 1);
        let rows = station_rows(&inp, &o, o.until_s - first_and_base(&inp).0);
        let row = |id: &str| {
            rows.iter()
                .find_map(|r| match r {
                    JsonValue::Object(m) if m.get("station") == Some(&text(id)) => Some(m.clone()),
                    _ => None,
                })
                .expect("station row")
        };
        let number = |m: &BTreeMap<String, JsonValue>, k: &str| match m.get(k) {
            Some(JsonValue::Number(x)) => *x,
            other => panic!("{k}: {other:?}"),
        };
        let (fry, grill) = (row("fryer-1"), row("griddle-1"));
        assert_eq!(number(&fry, "vats").to_bits(), 2.0_f64.to_bits());
        assert_eq!(number(&grill, "slots").to_bits(), 4.0_f64.to_bits());
        let used = number(&grill, "slot_utilization");
        assert!(used > 0.0 && used <= 1.0, "slot utilization {used}");
    }

    #[test]
    fn station_banks_and_slots_refuse_what_cannot_run() {
        let csv = burger_csv();
        let refusal = |routes: String| match bank_kitchen(&routes, 1, &csv) {
            Ok(_) => panic!("ran: {routes}"),
            Err(e) => e,
        };
        let e =
            refusal(bank_routes(1, 2).replace(r#""group":"fry","#, r#""group":"fry","slots":3,"#));
        assert!(e.contains("fryer-1.slots is for hands stations"), "{e}");
        let e = refusal(bank_routes(1, 2).replace(
            r#""pass-1":{"group":"expo"}"#,
            r#""pass-1":{"group":"expo","fixtures":["pass-1","griddle-1"]}"#,
        ));
        assert!(
            e.contains("griddle-1 is already worked by station griddle-1"),
            "{e}"
        );
        let e = refusal(bank_routes(1, 2).replace(r#"["fryer-1"]"#, r#"["fryer-1","pass-1"]"#));
        assert!(
            e.contains("every fixture of a fryer bank needs a fryer model"),
            "{e}"
        );
        let e = refusal(bank_routes(1, 2).replace(r#"["fryer-1"]"#, r#"["fryer-1","fryer-1"]"#));
        assert!(e.contains("fixtures must be distinct"), "{e}");
        let e = refusal(bank_routes(1, 2).replace(r#"["fryer-1"]"#, r#"["fryer-9"]"#));
        assert!(e.contains("no fixture fryer-9"), "{e}");
    }
}
