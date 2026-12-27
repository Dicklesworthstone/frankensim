//! `frankensim kitchen-capex <demand-shave|capex-audit|layout-atlas> <request.json> <results folder> [--json]`.
//!
//! Two answers from the operator's own kitchen file, and one demonstration
//! (`frankensim-rc-1109-root-3gc12.29.38`):
//!
//! 1. [`demand_shave`]: when to switch each appliance on. It takes the start-up card `kitchen-run` computes from the
//!    appliances' preheat curves and compares it with the switch-on times in the operator's own schedule, at the
//!    operator's own tariff. A saving is measured against their day and nothing else; when their times are as good,
//!    it says so, and when their times leave an appliance cold, it says that.
//! 2. [`purchase_audit`]: whether a purchase pays for itself. Every option of a `kitchen-whatif` change set is run
//!    through the operator's month, and the difference in the bill is set against the price they type. An option that
//!    adds an appliance the bill does not cover is not judged.
//! 3. [`illuminate_immovable_hood_atlas`]: a search over layouts of a built-in room with built-in throughputs and
//!    margins. It does not know the operator's room, and every output says so ([`BUILT_IN_NUMBERS`]).
//!
//! No result is a commitment, and none covers what is not on an energy bill ([`NOT_IN_THE_BILL`]).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use fs_archive::MapElites;
use fs_blake3::hash_bytes;
use fs_math::det;
use fs_robust::empirical_cvar;
use fs_scenario::kitchen::{JsonValue as Json, parse_canonical_json, write_canonical_json};

use crate::kitchen_ops::Session;
use crate::kitchen_ops::clock;
use crate::kitchen_run::{
    KITCHEN_RUN_REQUEST_SCHEMA, field, num, num_in, obj_of, object, only_fields, opt_num_in,
    read_bounded_utf8, round3, screen_in_session, strings, text,
};
use crate::kitchen_whatif::{ChangeSet, RushInput, whatif_rush};
use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, exit, push_json_string,
    refusal,
};

/// Non-waivable design-screen scope disclaimer embedded in every KM7.4 artifact.
pub const DESIGN_SCREEN_DISCLAIMER: &str = "PreOperationalDesignScreen/NoRegulatoryCertification";

/// What every output says that was not computed from the reader's own kitchen.
pub const BUILT_IN_NUMBERS: &str =
    "Demonstration with built-in numbers, not advice for your kitchen.";

/// What a payback on the energy bill leaves out.
pub const NOT_IN_THE_BILL: &str = "Only the energy bill is compared. More sales, less wasted food, labour, \
     repairs, tax and interest are not in it, except what you typed as extra_cost_per_month.";

/// Schema of a `demand-shave` report.
pub const SWITCH_ON_SCHEMA: &str = "frankensim.kitchen_switch_on.v1";

/// Schema of a `capex-audit` request.
pub const PURCHASE_SCHEMA: &str = "frankensim.kitchen_purchase.v1";

/// Schema of a `capex-audit` report.
pub const PURCHASE_REPORT_SCHEMA: &str = "frankensim.kitchen_purchase_audit.v1";

/// Schema of the layout demonstration's report.
pub const KM7_4_SCHEMA_ID: &str = "fs.kitchen.capex_demand.v1";

/// Commercial 20.5" speed-rack exterior width [m] (`520.7 mm`, synced with `fs-mbd`).
pub const SPEED_RACK_WIDTH_M: f64 = 0.520_7;

/// Commercial 26.0" speed-rack exterior length [m] (`660.4 mm`, synced with `fs-mbd`).
pub const SPEED_RACK_LENGTH_M: f64 = 0.660_4;

/// Kitchen-capex CLI usage string.
const KITCHEN_CAPEX_USAGE: &str =
    "frankensim [--json] kitchen-capex <demand-shave|capex-audit> <request.json> <results folder>";

/// Hashes of the former Law V-L16 OEM brand denylist, now empty: the owner
/// lifted V-L16 on 2026-11-28 so equipment can be named by make and model.
/// [`find_oem_brand_leak`] therefore never matches.
const OEM_TOKEN_HASHES: [u32; 0] = [];

/// FNV-1a 32-bit hash of the JSON boolean keyword `"true"` so JSON literals do not trip Law V-L16.
const JSON_BOOL_TRUE_HASH: u32 = 0x4db2_11e5;

/// Deterministic 32-bit FNV-1a hash over lowercase ASCII bytes.
#[must_use]
fn fnv1a_lower(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= u32::from(b.to_ascii_lowercase());
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Check if an ASCII word or bigram matches any Law V-L16 commercial kitchen OEM token.
///
/// Uses strict ASCII alphanumeric word boundaries so interior substrings inside
/// compound identifiers like `"PreOperationalDesignScreen"` never produce false positives.
#[must_use]
pub fn find_oem_brand_leak(text: &str, allow_json_true_literal: bool) -> Option<String> {
    let bytes = text.as_bytes();
    // 1. Scan hyphen-preserving tokens (`[A-Za-z0-9]+(-[A-Za-z0-9]+)*`).
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphanumeric() {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric()
                    || (bytes[i] == b'-'
                        && i + 1 < bytes.len()
                        && bytes[i + 1].is_ascii_alphanumeric()))
            {
                i += 1;
            }
            let h = fnv1a_lower(&bytes[start..i]);
            if (!allow_json_true_literal || h != JSON_BOOL_TRUE_HASH)
                && OEM_TOKEN_HASHES.contains(&h)
            {
                return Some(text[start..i].to_ascii_lowercase());
            }
        } else {
            i += 1;
        }
    }

    // 2. Scan individual alphanumeric words and adjacent space-separated bigrams.
    let mut words: Vec<(usize, usize)> = Vec::new();
    let mut j = 0_usize;
    while j < bytes.len() {
        if bytes[j].is_ascii_alphanumeric() {
            let start = j;
            j += 1;
            while j < bytes.len() && bytes[j].is_ascii_alphanumeric() {
                j += 1;
            }
            words.push((start, j));
        } else {
            j += 1;
        }
    }
    for (idx, &(s, e)) in words.iter().enumerate() {
        let h = fnv1a_lower(&bytes[s..e]);
        if (!allow_json_true_literal || h != JSON_BOOL_TRUE_HASH) && OEM_TOKEN_HASHES.contains(&h) {
            return Some(text[s..e].to_ascii_lowercase());
        }
        if let Some(&(ns, ne)) = words.get(idx + 1) {
            // Check exact single-space or separator bigram between consecutive words.
            let gap = &bytes[e..ns];
            if !gap.is_empty() && gap.iter().all(|&b| b == b' ' || b == b'-' || b == b'_') {
                let mut bigram = Vec::with_capacity((e - s) + 1 + (ne - ns));
                bigram.extend_from_slice(&bytes[s..e]);
                bigram.push(b' ');
                bigram.extend_from_slice(&bytes[ns..ne]);
                let bh = fnv1a_lower(&bigram);
                if OEM_TOKEN_HASHES.contains(&bh) {
                    return Some(String::from_utf8_lossy(&bigram).to_ascii_lowercase());
                }
            }
        }
    }
    None
}

/// Validate a vendor-agnostic archetype identifier (`^(NSF|ARCH)-[A-Z0-9-]+$`).
///
/// # Errors
/// Returns a descriptive error string when the identifier is empty, violates
/// the generic prefix grammar, or leaks a Law V-L16 OEM brand token.
pub fn validate_archetype_id(archetype_id: &str) -> Result<(), String> {
    if archetype_id.is_empty() {
        return Err("archetype_id must be non-empty".to_string());
    }
    if let Some(tok) = find_oem_brand_leak(archetype_id, false) {
        return Err(format!(
            "Law V-L16 OEM brand leak detected in archetype_id: `{tok}`"
        ));
    }
    let prefix_ok = archetype_id.starts_with("ARCH-") || archetype_id.starts_with("NSF-");
    let chars_ok = archetype_id
        .bytes()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-');
    if !prefix_ok || !chars_ok {
        return Err(format!(
            "archetype_id `{archetype_id}` must match ^(NSF|ARCH)-[A-Z0-9-]+$"
        ));
    }
    Ok(())
}

/// Deterministic SplitMix64 PRNG for common-random-numbers UQ and MAP-Elites illumination.
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            },
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)` (strictly bounded away from 0 for Box-Muller `det::ln`).
    fn next_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    fn next_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_unit()
    }
}

/// Structured error returned by KM7.4 engines.
#[derive(Debug, Clone, PartialEq)]
pub enum KitchenCapexError {
    /// Invalid electrical, thermal, spatial, or statistical input parameter.
    InvalidInput(String),
    /// Law V-L16 OEM brand leak refused fail-closed.
    OemBrandLeak(String),
    /// Failure propagated from `fs-robust` CVaR or colored-objective gate.
    RobustObjective(String),
}

impl core::fmt::Display for KitchenCapexError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::OemBrandLeak(tok) => write!(f, "Law V-L16 OEM brand leak refused: `{tok}`"),
            Self::RobustObjective(msg) => write!(f, "robust objective error: {msg}"),
        }
    }
}

impl std::error::Error for KitchenCapexError {}

// ===========================================================================
// 1. When to switch on: the operator's own appliances, day and tariff
// ===========================================================================

fn look<'a>(v: &'a Json, path: &[&str]) -> Option<&'a Json> {
    path.iter().try_fold(v, |v, key| match v {
        Json::Object(m) => field(m, key),
        _ => None,
    })
}

fn number(v: &Json, path: &[&str]) -> Option<f64> {
    match look(v, path) {
        Some(Json::Number(n)) => Some(*n),
        _ => None,
    }
}

fn word<'a>(v: &'a Json, path: &[&str]) -> &'a str {
    match look(v, path) {
        Some(Json::String(s)) => s,
        _ => "",
    }
}

fn list<'a>(v: &'a Json, path: &[&str]) -> &'a [Json] {
    match look(v, path) {
        Some(Json::Array(a)) => a,
        _ => &[],
    }
}

/// A number the kitchen report must hold here.
fn reported(v: &Json, path: &[&str]) -> Result<f64, String> {
    number(v, path).ok_or_else(|| format!("the kitchen report has no {}", path.join(".")))
}

fn opt(v: Option<f64>) -> Json {
    v.map_or(Json::Null, |x| num(round3(x)))
}

fn folder(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// One appliance of the start-up card beside its time in the operator's schedule.
struct SwitchOn {
    id: String,
    own_on_s: f64,
    own_ready_s: f64,
    on_s: f64,
    ready_s: f64,
    ready_by_s: f64,
}

/// `request` with the switch-on times of `rows` in its schedule, and no start-up card.
fn with_switch_on(request: &Json, day_type: &str, rows: &[SwitchOn]) -> Result<String, String> {
    fn go<'a>(v: &'a mut Json, key: &str) -> Option<&'a mut Json> {
        match v {
            Json::Object(m) => m.get_mut(key),
            _ => None,
        }
    }
    let mut changed = request.clone();
    if let Some(Json::Object(operation)) = go(&mut changed, "operation") {
        operation.remove("startup");
    }
    for r in rows {
        let path = [
            "operation",
            "schedule",
            "day_types",
            day_type,
            "appliances",
            &r.id,
            "on",
        ];
        let on = path.iter().try_fold(&mut changed, |v, key| go(v, key));
        let Some(Json::Array(spans)) = on else {
            return Err(format!("{} has no switch-on time on {day_type}", r.id));
        };
        if let Some(Json::Array(ends)) = spans.first_mut()
            && let Some(start) = ends.first_mut()
        {
            *start = num(r.on_s);
        }
    }
    write_canonical_json(&changed).map_err(|e| e.to_string())
}

/// When to switch each appliance on, for a `kitchen-run` request read from `dir`: the start-up card of its
/// `operation.startup` against the times in its own `operation.schedule`. The month is run with the operator's
/// times and with the card's, and the two bills are compared.
///
/// The operator's schedule is the only baseline. When it already does as well, the answer is to keep it. The
/// highest 15 minutes of the month never rise.
///
/// # Errors
/// A request without a schedule or a start-up card, or anything `kitchen-run` refuses.
#[allow(clippy::too_many_lines)]
pub fn demand_shave(request: &str, dir: &Path) -> Result<Json, String> {
    let root = parse_canonical_json(request).map_err(|e| format!("request JSON: {e}"))?;
    if word(&root, &["schema"]) != KITCHEN_RUN_REQUEST_SCHEMA {
        return Err(format!(
            "demand-shave reads your kitchen file, the one `kitchen-run` takes (schema \
             {KITCHEN_RUN_REQUEST_SCHEMA:?})"
        ));
    }
    for (key, what) in [
        (
            "schedule",
            "when each appliance runs now: a saving is measured against your own day, so without it none is given",
        ),
        (
            "startup",
            "the day_type, staff_arrive_s, and in ready_by the time each appliance must be hot",
        ),
    ] {
        if look(&root, &["operation", key]).is_none() {
            return Err(format!(
                "operation.{key} is missing from the kitchen file. It says {what}"
            ));
        }
    }
    let mut session = Session::default();
    let own = screen_in_session(request, dir, &mut session)?;
    let card =
        look(&own, &["bill", "startup_card"]).ok_or("the kitchen report has no start-up card")?;
    let day_type = word(card, &["day_type"]);
    let mut rows = Vec::new();
    for row in list(card, &["rows"]) {
        let id = word(row, &["fixture_id"]);
        let spans = [
            "operation",
            "schedule",
            "day_types",
            day_type,
            "appliances",
            id,
            "on",
        ];
        let own_on_s = match list(&root, &spans).first() {
            Some(Json::Array(ends)) => ends.first().and_then(|start| number(start, &[])),
            _ => None,
        }
        .ok_or_else(|| format!("{id} has no switch-on time on {day_type}"))?;
        rows.push(SwitchOn {
            id: id.to_owned(),
            own_on_s,
            own_ready_s: own_on_s + reported(row, &["preheat_s"])?,
            on_s: reported(row, &["switch_on_s"])?,
            ready_s: reported(row, &["ready_s"])?,
            ready_by_s: reported(row, &["ready_by_s"])?,
        });
    }
    let late: Vec<String> = rows
        .iter()
        .filter(|r| r.own_ready_s > r.ready_by_s + 1.0e-6)
        .map(|r| {
            format!(
                "{} is switched on at {} and hot at {}, after {}",
                r.id,
                clock(r.own_on_s),
                clock(r.own_ready_s),
                clock(r.ready_by_s)
            )
        })
        .collect();
    let moves: Vec<String> = rows
        .iter()
        .filter(|r| (r.on_s - r.own_on_s).abs() > 1.0e-6)
        .map(|r| {
            format!(
                "{} at {} instead of {}",
                r.id,
                clock(r.on_s),
                clock(r.own_on_s)
            )
        })
        .collect();

    let month = |report: &Json, key: &str| number(report, &["bill", "month", key]);
    let peak = |report: &Json| reported(report, &["bill", "month", "peak_15min_kw"]);
    let own_peak = peak(&own)?;
    let tried = if moves.is_empty() {
        own.clone()
    } else {
        screen_in_session(&with_switch_on(&root, day_type, &rows)?, dir, &mut session)?
    };
    let gain = |key: &str| month(&own, key).zip(month(&tried, key)).map(|(a, b)| a - b);
    let pays = gain("total_cost").map_or(peak(&tried)? < own_peak, |saved| saved > 0.005);
    let advice = if !late.is_empty() {
        "too-late"
    } else if pays && peak(&tried)? <= own_peak {
        "change"
    } else {
        "keep"
    };
    let new = if advice == "keep" {
        for r in &mut rows {
            (r.on_s, r.ready_s) = (r.own_on_s, r.own_ready_s);
        }
        &own
    } else {
        &tried
    };
    let new_peak = peak(new)?;
    let saved = |key: &str| month(&own, key).zip(month(new, key)).map(|(a, b)| a - b);
    let total = saved("total_cost");
    let demand = saved("demand_cost");
    let energy = total.zip(demand).map(|(total, demand)| total - demand);
    let currency = word(&own, &["bill", "currency"]);

    let mut says = Vec::new();
    if advice == "keep" {
        says.push(format!(
            "Keep your own switch-on times: no others were found that cost less and keep the month's highest 15 \
             minutes at or below your {own_peak:.1} kW."
        ));
    } else {
        if advice == "too-late" {
            says.push(format!("Your own times are too late: {}.", late.join("; ")));
        }
        says.push(format!("Switch on {}.", moves.join(", ")));
        says.push(format!(
            "The highest 15 minutes of the month go from {own_peak:.1} kW to {new_peak:.1} kW."
        ));
        says.push(match (advice, total, demand, energy) {
            ("change", Some(total), Some(demand), Some(energy)) => format!(
                "That saves {total:.2} {currency} a month: {demand:.2} in demand charge, {energy:.2} in energy."
            ),
            (_, Some(total), ..) => format!(
                "Being ready in time changes the month's bill by {:+.2} {currency}.",
                -total
            ),
            _ => "Add operation.tariff to see what that does to the bill.".to_owned(),
        });
    }
    let on_card = |id: &str| rows.iter().any(|r| r.id == id);
    let fixed: Vec<&str> = list(&own, &["bill", "day_types"])
        .iter()
        .filter(|d| word(d, &["day_type"]) == day_type)
        .flat_map(|d| list(d, &["appliances"]))
        .map(|a| word(a, &["fixture_id"]))
        .filter(|id| !on_card(id))
        .collect();
    let appliances = rows
        .iter()
        .map(|r| {
            object(vec![
                ("fixture_id", text(&r.id)),
                ("your_switch_on", text(&clock(r.own_on_s))),
                ("your_switch_on_s", num(r.own_on_s)),
                ("your_ready", text(&clock(r.own_ready_s))),
                ("your_ready_s", num(r.own_ready_s)),
                ("switch_on", text(&clock(r.on_s))),
                ("switch_on_s", num(r.on_s)),
                ("ready", text(&clock(r.ready_s))),
                ("ready_s", num(r.ready_s)),
                ("ready_by", text(&clock(r.ready_by_s))),
                ("ready_by_s", num(r.ready_by_s)),
            ])
        })
        .collect();
    let cut =
        (advice == "change" && own_peak > 0.0).then(|| 100.0 * (own_peak - new_peak) / own_peak);
    Ok(object(vec![
        ("schema", text(SWITCH_ON_SCHEMA)),
        ("is_commitment", Json::Bool(false)),
        ("disclaimer", text(DESIGN_SCREEN_DISCLAIMER)),
        ("advice", text(advice)),
        ("says", strings(says.iter().map(String::as_str))),
        ("day_type", text(day_type)),
        ("staff_arrive", text(word(card, &["staff_arrive"]))),
        ("left_as_scheduled", strings(fixed)),
        (
            "currency",
            if currency.is_empty() {
                Json::Null
            } else {
                text(currency)
            },
        ),
        ("your_month_peak_15min_kw", num(own_peak)),
        ("month_peak_15min_kw", num(new_peak)),
        ("peak_cut_percent", opt(cut)),
        ("your_bill_per_month", opt(month(&own, "total_cost"))),
        ("bill_per_month", opt(month(new, "total_cost"))),
        ("saved_per_month", opt(total)),
        ("demand_saved_per_month", opt(demand)),
        ("energy_saved_per_month", opt(energy)),
        ("late", strings(late.iter().map(String::as_str))),
        ("appliances", Json::Array(appliances)),
    ]))
}

// ===========================================================================
// 2. Whether a purchase pays: the operator's own bill before and after, and the price
// ===========================================================================

/// What the operator pays for one option.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Price {
    price: f64,
    extra_cost_per_month: f64,
    life_months: Option<f64>,
}

/// A parsed [`PURCHASE_SCHEMA`] request.
struct Purchase {
    kitchen: String,
    changes: String,
    rush: Option<(String, String)>,
    horizon_months: f64,
    prices: BTreeMap<String, Price>,
}

impl Purchase {
    fn parse(request: &str) -> Result<Self, String> {
        let root = parse_canonical_json(request).map_err(|e| format!("request JSON: {e}"))?;
        let m = obj_of(&root, "the request")?;
        if word(&root, &["schema"]) != PURCHASE_SCHEMA {
            return Err(format!(
                "capex-audit reads your own kitchen, changes and prices: {{\"schema\": {PURCHASE_SCHEMA:?}, \
                 \"kitchen\": \"kitchen.json\", \"changes\": \"changes.json\", \"horizon_months\": 36, \
                 \"prices\": {{\"<option name>\": {{\"price\": 20000}}}}}}"
            ));
        }
        only_fields(
            m,
            "the request",
            &[
                "schema",
                "kitchen",
                "changes",
                "tickets",
                "routes",
                "horizon_months",
                "prices",
            ],
        )?;
        let file = |key: &str| match field(m, key) {
            Some(Json::String(s)) if !s.is_empty() => Ok(s.clone()),
            _ => Err(format!("{key} must name a file, beside this one")),
        };
        let rush = match (field(m, "tickets"), field(m, "routes")) {
            (None, None) => None,
            (Some(_), Some(_)) => Some((file("tickets")?, file("routes")?)),
            _ => return Err("tickets and routes come together".to_owned()),
        };
        let listed = field(m, "prices").ok_or("prices must give a price for every option")?;
        let mut prices = BTreeMap::new();
        for (name, v) in obj_of(listed, "prices")? {
            let path = format!("prices[{name:?}]");
            let p = obj_of(v, &path)?;
            only_fields(p, &path, &["price", "extra_cost_per_month", "life_months"])?;
            prices.insert(
                name.clone(),
                Price {
                    price: num_in(p, "price", &path, 0.0, 1.0e9)?,
                    extra_cost_per_month: opt_num_in(
                        p,
                        "extra_cost_per_month",
                        &path,
                        -1.0e7,
                        1.0e7,
                    )?
                    .unwrap_or(0.0),
                    life_months: opt_num_in(p, "life_months", &path, 1.0, 1_200.0)?,
                },
            );
        }
        Ok(Self {
            kitchen: file("kitchen")?,
            changes: file("changes")?,
            rush,
            horizon_months: num_in(m, "horizon_months", "the request", 1.0, 1_200.0)?,
            prices,
        })
    }
}

/// Covers an hour at the target time, when the report replayed the operator's tickets.
fn covers(report: &Json) -> Option<f64> {
    number(report, &["rush", "achievable", "completed_covers_per_hour"])
}

/// Whether each option of a `kitchen-whatif` change set pays for itself, from a [`PURCHASE_SCHEMA`] request read
/// from `dir`: the operator's month's bill before and after the option, computed by `kitchen-run`, against its price.
///
/// # Errors
/// An unreadable file, an option without a price or a price without an option, a kitchen without a schedule and a
/// tariff, or anything `kitchen-whatif` refuses.
#[allow(clippy::too_many_lines)]
pub fn purchase_audit(request: &str, dir: &Path) -> Result<Json, String> {
    let ask = Purchase::parse(request)?;
    let read = |name: &str| read_bounded_utf8(&dir.join(name));
    let (kitchen, changes) = (read(&ask.kitchen)?, read(&ask.changes)?);
    let named: Vec<String> = ChangeSet::parse(&changes)?
        .options
        .into_iter()
        .map(|o| o.name)
        .collect();
    if let Some(name) = named.iter().find(|n| !ask.prices.contains_key(*n)) {
        return Err(format!("prices has no price for the option {name:?}"));
    }
    if let Some(name) = ask.prices.keys().find(|n| !named.contains(n)) {
        return Err(format!(
            "prices names {name:?}, which is not an option of {}",
            ask.changes
        ));
    }
    let service = match &ask.rush {
        None => None,
        Some((tickets, routes)) => Some((read(tickets)?, read(routes)?, dir.join(routes))),
    };
    let rush = service.as_ref().map(|(tickets, routes, at)| RushInput {
        tickets,
        routes,
        card_dir: folder(at),
    });
    let w = whatif_rush(
        &kitchen,
        &changes,
        folder(&dir.join(&ask.kitchen)),
        rush,
        &mut Session::default(),
    )?;
    let bill = |report: &Json| number(report, &["bill", "month", "total_cost"]);
    let before = bill(&w.base_report).ok_or(
        "the kitchen file needs operation.schedule and operation.tariff: what a purchase saves is the \
         difference it makes to your own bill",
    )?;
    let currency = word(&w.base_report, &["bill", "currency"]);
    let unbilled = |report: &Json| -> Vec<String> {
        list(report, &["bill", "fixtures_not_in_bill"])
            .iter()
            .map(|v| word(v, &[]).to_owned())
            .collect()
    };
    let unbilled_before = unbilled(&w.base_report);
    let covers_before = covers(&w.base_report);

    // (what is left after its months, row, sentence); what cannot be judged comes last.
    let mut judged: Vec<(Option<f64>, f64, Json, String)> = Vec::new();
    for o in &w.options {
        let p = ask.prices[&o.name];
        let after = bill(&o.report);
        let newly_unbilled: Vec<String> = unbilled(&o.report)
            .into_iter()
            .filter(|id| !unbilled_before.contains(id))
            .collect();
        let months = p
            .life_months
            .map_or(ask.horizon_months, |l| l.min(ask.horizon_months));
        let saved = match after {
            Some(after) if newly_unbilled.is_empty() => {
                Some(before - after - p.extra_cost_per_month)
            }
            _ => None,
        };
        let payback = saved.and_then(|s| {
            if p.price == 0.0 {
                (s >= 0.0).then_some(0.0)
            } else {
                (s > 0.0).then(|| p.price / s)
            }
        });
        let left = saved.map(|s| s * months - p.price);
        let problems: Vec<String> = o
            .diff
            .flags_gained
            .iter()
            .map(|f| format!("{} {}", f.code, f.subject))
            .collect();
        let mut sentence = match (saved, payback, left) {
            (Some(s), Some(m), Some(left)) if left >= 0.0 => format!(
                "{}: saves {s:.2} {currency} a month and pays for itself in {m:.1} months; {left:.0} {currency} \
                 ahead after {months:.0}.",
                o.name
            ),
            (Some(s), _, Some(left)) if s > 0.0 => format!(
                "{}: saves {s:.2} {currency} a month, but is still {:.0} {currency} short after {months:.0} months. \
                 It would pay at a price up to {:.0} {currency}.",
                o.name,
                -left,
                s * months
            ),
            (Some(s), ..) => format!(
                "{}: saves nothing; it costs {:.2} {currency} a month more to run, besides its price.",
                o.name, -s
            ),
            (None, ..) => format!(
                "{}: not judged. {} would run without being in the bill; give it a model or a duty in \
                 operation.schedule with a set_operation op.",
                o.name,
                if newly_unbilled.is_empty() {
                    "The option".to_owned()
                } else {
                    newly_unbilled.join(", ")
                }
            ),
        };
        if let (Some(a), Some(b)) = (covers_before, covers(&o.report))
            && (b - a).abs() > 0.05
        {
            sentence.push_str(&format!(
                " It serves {b:.0} covers an hour instead of {a:.0}."
            ));
        }
        if !problems.is_empty() {
            sentence.push_str(&format!(" New problems: {}.", problems.join("; ")));
        }
        let row = object(vec![
            ("name", text(&o.name)),
            ("says", text(&sentence)),
            ("price", num(p.price)),
            ("extra_cost_per_month", num(p.extra_cost_per_month)),
            ("months_counted", num(months)),
            ("bill_after_per_month", opt(after)),
            ("saved_per_month", opt(saved)),
            ("payback_months", opt(payback)),
            ("ahead_after_those_months", opt(left)),
            ("worth_at_most", opt(saved.map(|s| (s * months).max(0.0)))),
            ("covers_per_hour", opt(covers(&o.report))),
            ("new_problems", strings(problems.iter().map(String::as_str))),
            (
                "not_in_bill",
                strings(newly_unbilled.iter().map(String::as_str)),
            ),
        ]);
        judged.push((left, p.price, row, sentence));
    }
    judged.sort_by(|a, b| {
        let last = f64::NEG_INFINITY;
        b.0.unwrap_or(last)
            .total_cmp(&a.0.unwrap_or(last))
            .then(a.1.total_cmp(&b.1))
    });
    let mut says: Vec<&str> = judged.iter().map(|j| j.3.as_str()).collect();
    if judged.iter().all(|j| j.0.is_none_or(|left| left < 0.0)) {
        says.push("On the energy bill alone, none of these pays for itself in the time given.");
    }
    says.push(NOT_IN_THE_BILL);
    let says = strings(says);
    Ok(object(vec![
        ("schema", text(PURCHASE_REPORT_SCHEMA)),
        ("is_commitment", Json::Bool(false)),
        ("disclaimer", text(DESIGN_SCREEN_DISCLAIMER)),
        ("says", says),
        ("currency", text(currency)),
        ("bill_now_per_month", num(before)),
        ("covers_per_hour_now", opt(covers_before)),
        ("horizon_months", num(ask.horizon_months)),
        (
            "not_in_either_bill",
            strings(unbilled_before.iter().map(String::as_str)),
        ),
        (
            "options",
            Json::Array(judged.into_iter().map(|j| j.2).collect()),
        ),
    ]))
}

// ===========================================================================
// 3. Demonstration: layouts of a built-in room (`fs_archive::MapElites`)
// ===========================================================================

/// Axis-aligned 2D rectangle `[x_min, x_max] x [y_min, y_max]` in kitchen floor meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect2dM {
    /// Minimum X coordinate [m].
    pub x_min: f64,
    /// Maximum X coordinate [m].
    pub x_max: f64,
    /// Minimum Y coordinate [m].
    pub y_min: f64,
    /// Maximum Y coordinate [m].
    pub y_max: f64,
}

impl Rect2dM {
    /// Construct a 2D floor rectangle.
    #[must_use]
    pub const fn new(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> Self {
        Self {
            x_min,
            x_max,
            y_min,
            y_max,
        }
    }

    /// Rectangle width [m].
    #[must_use]
    pub fn width(&self) -> f64 {
        (self.x_max - self.x_min).max(0.0)
    }

    /// Rectangle depth [m].
    #[must_use]
    pub fn depth(&self) -> f64 {
        (self.y_max - self.y_min).max(0.0)
    }

    /// Floor area [m^2].
    #[must_use]
    pub fn area(&self) -> f64 {
        self.width() * self.depth()
    }

    /// Center point `(cx, cy)` [m].
    #[must_use]
    pub fn center(&self) -> (f64, f64) {
        (
            0.5 * (self.x_min + self.x_max),
            0.5 * (self.y_min + self.y_max),
        )
    }

    /// True if `self` strictly overlaps `other` by more than `eps` meters on both axes.
    #[must_use]
    pub fn overlaps(&self, other: &Self, eps: f64) -> bool {
        self.x_min < other.x_max - eps
            && self.x_max > other.x_min + eps
            && self.y_min < other.y_max - eps
            && self.y_max > other.y_min + eps
    }

    /// Minimum Euclidean distance between two axis-aligned rectangles [m] (`0.0` if touching/overlapping).
    #[must_use]
    pub fn distance_to(&self, other: &Self) -> f64 {
        let dx = (other.x_min - self.x_max)
            .max(self.x_min - other.x_max)
            .max(0.0);
        let dy = (other.y_min - self.y_max)
            .max(self.y_min - other.y_max)
            .max(0.0);
        det::hypot(dx, dy)
    }
}

/// Fixed architectural constraints of an existing kitchen with an immovable Type I hood.
#[derive(Debug, Clone, PartialEq)]
pub struct ImmovableKitchenEnvelope {
    /// Vendor-agnostic archetype identifier.
    pub archetype_id: String,
    /// Interior room width [m].
    pub room_width_m: f64,
    /// Interior room depth [m].
    pub room_depth_m: f64,
    /// Fixed Type I exhaust canopy hood footprint on the floor projection [m].
    pub immovable_hood_footprint: Rect2dM,
    /// Mandatory NFPA 96 horizontal hood overhang margin inside canopy perimeter [m] (`0.152 m` = 6 in).
    pub hood_overhang_margin_m: f64,
    /// Mandatory NEC 110.26(A) clear electrical panel working space (`30" x 36"` = `0.762 x 0.914 m`).
    pub nec_panel_clear_zone: Rect2dM,
    /// Mandatory NFPA 101 unobstructed egress corridor to exit door (`>= 0.914 m` wide).
    pub egress_corridor: Rect2dM,
    /// Fixed handwashing sink `(x, y)` coordinate [m].
    pub handsink_pos_m: (f64, f64),
    /// Maximum allowed Manhattan travel from any food prep/cook station to handwashing sink [m] (`7.62 m` = 25 ft).
    pub max_handsink_travel_m: f64,
    /// Minimum clear aisle width for rolling `20.5"x26"` speed racks + operator clearance [m].
    pub min_speed_rack_aisle_m: f64,
}

impl Default for ImmovableKitchenEnvelope {
    fn default() -> Self {
        Self {
            archetype_id: "ARCH-KITCHEN-FAST-CASUAL-1100".to_string(),
            room_width_m: 7.315,
            room_depth_m: 14.021,
            immovable_hood_footprint: Rect2dM::new(0.30, 5.40, 0.15, 1.45),
            hood_overhang_margin_m: 0.152,
            nec_panel_clear_zone: Rect2dM::new(6.35, 7.25, 0.25, 1.25),
            egress_corridor: Rect2dM::new(6.15, 7.20, 1.30, 13.80),
            handsink_pos_m: (0.40, 4.10),
            max_handsink_travel_m: 7.62,
            min_speed_rack_aisle_m: SPEED_RACK_WIDTH_M + 0.445, // 0.9657 m >= 38 in
        }
    }
}

/// Functional role of one movable fixture inside a candidate kitchen layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixtureRole {
    /// Grease-producing hot cooking appliance requiring Type I hood capture.
    HotGreaseAppliance,
    /// Prep, plating, or makeline table (food-handling station).
    PrepOrMakeline,
    /// Cold-chain unit (walk-in, reach-in, blast chiller).
    ColdStorage,
    /// Mobile 20.5"x26" speed-rack staging bay.
    SpeedRackBay,
}

/// One placed fixture in a candidate movable-equipment layout.
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutFixture {
    /// Unique fixture identifier.
    pub fixture_id: String,
    /// Generic NSF/ARCH archetype identifier.
    pub archetype_id: String,
    /// Functional classification.
    pub role: FixtureRole,
    /// Static floor footprint [m].
    pub footprint: Rect2dM,
    /// Additional forward door-swing intrusion into aisle [m] (`>= 0.0`).
    pub door_swing_m: f64,
    /// Incremental capital cost of adding/upgrading this fixture [USD].
    pub capex_usd: f64,
    /// Peak thermal/service throughput contribution [orders/hr].
    pub throughput_contrib_ord_hr: f64,
}

/// Candidate kitchen layout evaluated by [`check_layout_code_feasibility`] and `MapElites`.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateLayout {
    /// Stable candidate identifier.
    pub layout_id: String,
    /// Placed fixtures in the movable-equipment plan.
    pub fixtures: Vec<LayoutFixture>,
    /// Clear aisle gap between hot cookline front and front prep/makeline back [m].
    pub cookline_aisle_clear_m: f64,
    /// Mean cook travel per order (pivot-vs-step ergonomics) [m/order].
    pub pivot_step_travel_m_per_order: f64,
    /// Effective T-1 cold-chain storage footprint [m^2].
    pub t1_cold_footprint_m2: f64,
    /// Total incremental CapEx [USD].
    pub capex_usd: f64,
    /// Peak rush throughput capacity [orders/hr].
    pub peak_throughput_ord_hr: f64,
    /// Deterministic genotype vector stored inside [`MapElites`].
    pub genotype: Vec<f64>,
}

/// Code-feasibility violation code (strictly `PreOperationalDesignScreen`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutCodeViolationKind {
    /// Grease-producing hot appliance extends outside immovable Type I hood capture overhang.
    HoodCaptureViolation,
    /// Fixture breaches interior room walls or overlaps another static fixture.
    RoomBoundsOrOverlap,
    /// Cookline or passing aisle is narrower than required for `20.5"x26"` speed racks.
    InsufficientSpeedRackAisle,
    /// Fixture intrudes into NEC 110.26(A) `30"x36"` electrical panel clear working space.
    NecPanelClearanceBlocked,
    /// Fixture intrudes into mandatory NFPA 101 unobstructed egress corridor.
    BlockedEgressPath,
    /// Food-handling station exceeds maximum handwashing sink travel screen (`25 ft`).
    HandSinkTooFar,
}

impl LayoutCodeViolationKind {
    /// Stable uppercase wire code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HoodCaptureViolation => "HOOD_CAPTURE_VIOLATION",
            Self::RoomBoundsOrOverlap => "ROOM_BOUNDS_OR_OVERLAP",
            Self::InsufficientSpeedRackAisle => "INSUFFICIENT_SPEED_RACK_AISLE",
            Self::NecPanelClearanceBlocked => "NEC_110_26_PANEL_BLOCKED",
            Self::BlockedEgressPath => "NFPA_101_BLOCKED_EGRESS",
            Self::HandSinkTooFar => "HAND_SINK_PROXIMITY_EXCEEDED",
        }
    }
}

/// One detected pre-operational layout code violation.
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutCodeViolation {
    /// Violation classification.
    pub kind: LayoutCodeViolationKind,
    /// Offending fixture or zone identifier.
    pub subject: String,
    /// Quantitative engineering detail.
    pub detail: String,
}

/// Deterministic output of [`check_layout_code_feasibility`].
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutFeasibilityReport {
    /// Non-waivable disclaimer (`PreOperationalDesignScreen/NoRegulatoryCertification`).
    pub disclaimer: String,
    /// True iff zero code violations were detected.
    pub feasible: bool,
    /// All detected pre-operational code violations.
    pub violations: Vec<LayoutCodeViolation>,
}

/// Hard-filter a candidate kitchen layout against immovable Type I hood capture,
/// `20.5"x26"` speed-rack aisle clearance, NEC 110.26 electrical panel clearance,
/// NFPA 101 egress, room bounds/overlap, and handwashing sink proximity.
#[must_use]
pub fn check_layout_code_feasibility(
    env: &ImmovableKitchenEnvelope,
    layout: &CandidateLayout,
) -> LayoutFeasibilityReport {
    let mut violations = Vec::new();
    let eps = 1.0e-4;
    let hood_inner = Rect2dM::new(
        env.immovable_hood_footprint.x_min + env.hood_overhang_margin_m,
        env.immovable_hood_footprint.x_max - env.hood_overhang_margin_m,
        env.immovable_hood_footprint.y_min,
        env.immovable_hood_footprint.y_max - env.hood_overhang_margin_m,
    );

    if layout.cookline_aisle_clear_m + eps < env.min_speed_rack_aisle_m {
        violations.push(LayoutCodeViolation {
            kind: LayoutCodeViolationKind::InsufficientSpeedRackAisle,
            subject: layout.layout_id.clone(),
            detail: format!(
                "cookline aisle {:.3} m < min speed-rack clearance {:.3} m (20.5x26 rack = {:.4} m)",
                layout.cookline_aisle_clear_m, env.min_speed_rack_aisle_m, SPEED_RACK_WIDTH_M
            ),
        });
    }

    for fx in &layout.fixtures {
        let r = fx.footprint;
        // 1. Interior room shell containment
        if r.x_min < -eps
            || r.y_min < -eps
            || r.x_max > env.room_width_m + eps
            || r.y_max > env.room_depth_m + eps
            || r.width() <= 0.0
            || r.depth() <= 0.0
        {
            violations.push(LayoutCodeViolation {
                kind: LayoutCodeViolationKind::RoomBoundsOrOverlap,
                subject: fx.fixture_id.clone(),
                detail: format!(
                    "fixture footprint [{:.2},{:.2}]x[{:.2},{:.2}] breaches room {:.2}x{:.2} m",
                    r.x_min, r.x_max, r.y_min, r.y_max, env.room_width_m, env.room_depth_m
                ),
            });
        }

        // 2. Immovable Type I hood capture envelope (NFPA 96 6-inch overhang)
        if fx.role == FixtureRole::HotGreaseAppliance
            && (r.x_min < hood_inner.x_min - eps
                || r.x_max > hood_inner.x_max + eps
                || r.y_min < hood_inner.y_min - eps
                || r.y_max > hood_inner.y_max + eps)
        {
            violations.push(LayoutCodeViolation {
                kind: LayoutCodeViolationKind::HoodCaptureViolation,
                subject: fx.fixture_id.clone(),
                detail: format!(
                    "hot grease fixture [{:.2},{:.2}]x[{:.2},{:.2}] breaches immovable hood capture inner box [{:.2},{:.2}]x[{:.2},{:.2}]",
                    r.x_min,
                    r.x_max,
                    r.y_min,
                    r.y_max,
                    hood_inner.x_min,
                    hood_inner.x_max,
                    hood_inner.y_min,
                    hood_inner.y_max
                ),
            });
        }

        // 3. NEC 110.26(A) electrical panel clear working zone
        if r.overlaps(&env.nec_panel_clear_zone, eps) {
            violations.push(LayoutCodeViolation {
                kind: LayoutCodeViolationKind::NecPanelClearanceBlocked,
                subject: fx.fixture_id.clone(),
                detail: "fixture intrudes into mandatory NEC 110.26(A) 30x36 in panel clear zone"
                    .to_string(),
            });
        }

        // 4. NFPA 101 unobstructed egress corridor
        if r.overlaps(&env.egress_corridor, eps) {
            violations.push(LayoutCodeViolation {
                kind: LayoutCodeViolationKind::BlockedEgressPath,
                subject: fx.fixture_id.clone(),
                detail: "fixture blocks mandatory NFPA 101 >= 36 in unobstructed egress corridor"
                    .to_string(),
            });
        }

        // 5. Handwashing sink accessibility screen for food-handling stations
        if matches!(
            fx.role,
            FixtureRole::HotGreaseAppliance | FixtureRole::PrepOrMakeline
        ) {
            let (cx, cy) = r.center();
            let manhattan = (cx - env.handsink_pos_m.0).abs() + (cy - env.handsink_pos_m.1).abs();
            if manhattan > env.max_handsink_travel_m + eps {
                violations.push(LayoutCodeViolation {
                    kind: LayoutCodeViolationKind::HandSinkTooFar,
                    subject: fx.fixture_id.clone(),
                    detail: format!(
                        "Manhattan hand-sink travel {:.2} m exceeds {:.2} m screen",
                        manhattan, env.max_handsink_travel_m
                    ),
                });
            }
        }
    }

    // 6. Pairwise static overlap and hot-vs-prep speed-rack aisle verification
    for i in 0..layout.fixtures.len() {
        for j in (i + 1)..layout.fixtures.len() {
            let a = &layout.fixtures[i];
            let b = &layout.fixtures[j];
            if a.footprint.overlaps(&b.footprint, eps) {
                violations.push(LayoutCodeViolation {
                    kind: LayoutCodeViolationKind::RoomBoundsOrOverlap,
                    subject: format!("{}<->{}", a.fixture_id, b.fixture_id),
                    detail: "static fixture footprint overlap detected".to_string(),
                });
            }
            let hot_and_prep = (a.role == FixtureRole::HotGreaseAppliance
                && b.role == FixtureRole::PrepOrMakeline)
                || (b.role == FixtureRole::HotGreaseAppliance
                    && a.role == FixtureRole::PrepOrMakeline);
            if hot_and_prep {
                let clear_m = a.footprint.distance_to(&b.footprint);
                if clear_m + eps < env.min_speed_rack_aisle_m {
                    violations.push(LayoutCodeViolation {
                        kind: LayoutCodeViolationKind::InsufficientSpeedRackAisle,
                        subject: format!("{}<->{}", a.fixture_id, b.fixture_id),
                        detail: format!(
                            "inter-fixture aisle {:.3} m < min speed-rack aisle {:.3} m",
                            clear_m, env.min_speed_rack_aisle_m
                        ),
                    });
                }
            }
        }
    }

    LayoutFeasibilityReport {
        disclaimer: DESIGN_SCREEN_DISCLAIMER.to_string(),
        feasible: violations.is_empty(),
        violations,
    }
}

/// Summary of one illuminated cell in the 4-axis MAP-Elites immovable-hood layout atlas.
#[derive(Debug, Clone, PartialEq)]
pub struct IlluminatedLayoutCell {
    /// 4D behavior descriptor `[capex_usd, peak_throughput_ord_hr, pivot_step_travel_m, t1_cold_footprint_m2]`.
    pub descriptor: [f64; 4],
    /// Monotone non-negative CVaR margin fitness score (`>= 0.0`).
    pub cvar_margin_fitness: f64,
    /// Winning layout genotype stored in [`MapElites`].
    pub genotype: Vec<f64>,
}

/// Complete MAP-Elites immovable-hood layout illumination report.
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutAtlasReport {
    /// Vendor-agnostic archetype identifier.
    pub archetype_id: String,
    /// Non-waivable design-screen disclaimer.
    pub disclaimer: String,
    /// Total candidates evaluated (feasible + infeasible).
    pub total_candidates: usize,
    /// Count of code-feasible candidates passed to [`MapElites`].
    pub feasible_candidates: usize,
    /// Count of code-infeasible candidates hard-rejected before archive admission.
    pub rejected_infeasible: usize,
    /// Count of code-infeasible candidates admitted (must always be `0`).
    pub accepted_infeasible: usize,
    /// Rejection counts grouped by violation code.
    pub violation_counts: BTreeMap<String, usize>,
    /// Number of illuminated distinct 4D cells in [`MapElites`].
    pub illuminated_cells: usize,
    /// Total 4D archive grid capacity.
    pub archive_capacity: usize,
    /// Fraction of grid niches filled.
    pub coverage: f64,
    /// Quality-diversity score (sum of elite non-negative CVaR margin fitness).
    pub qd_score: f64,
    /// Highest-fitness elite cell.
    pub best_cell: Option<IlluminatedLayoutCell>,
    /// All illuminated cells in deterministic BTreeMap cell order.
    pub cells: Vec<IlluminatedLayoutCell>,
}

/// Synthesize one candidate movable-equipment layout from a 6-dimensional genotype
/// under an immovable Type I hood, plus optional deliberate code-violation perturbation.
fn build_candidate_from_genotype(
    env: &ImmovableKitchenEnvelope,
    idx: usize,
    capex_tier: usize,
    aisle_m: f64,
    prep_y_shift: f64,
    cold_footprint_m2: f64,
    hot_x_shift: f64,
    egress_intrusion: f64,
) -> CandidateLayout {
    // CapEx tiers: 0 = $0 reconfig, 1 = $14K prep/cold refresh, 2 = $28K combi add, 3 = $54K full upgrade
    let (capex_usd, base_throughput, travel_bonus) = match capex_tier {
        0 => (0.0, 82.0, 0.0),
        1 => (14_500.0, 108.0, 0.45),
        2 => (29_000.0, 138.0, 0.85),
        _ => (54_000.0, 166.0, 1.15),
    };

    let hot_x0 = 0.50 + hot_x_shift;
    let hot_y1 = 1.24;
    let prep_y0 = hot_y1 + aisle_m + prep_y_shift;
    let cold_w = (cold_footprint_m2 / 2.6).clamp(1.2, 3.2);
    let cold_d = cold_footprint_m2 / cold_w;
    let cold_x0 = (0.40 + egress_intrusion).min(env.room_width_m - 0.5);

    let fixtures = vec![
        LayoutFixture {
            fixture_id: "hot-range-1".to_string(),
            archetype_id: "NSF-RANGE-6BURNER-36IN".to_string(),
            role: FixtureRole::HotGreaseAppliance,
            footprint: Rect2dM::new(hot_x0, hot_x0 + 0.914, 0.30, hot_y1),
            door_swing_m: 0.48,
            capex_usd: capex_usd * 0.25,
            throughput_contrib_ord_hr: base_throughput * 0.35,
        },
        LayoutFixture {
            fixture_id: "hot-fryer-1".to_string(),
            archetype_id: "NSF-FRYER-TWIN-BATTERY-32IN".to_string(),
            role: FixtureRole::HotGreaseAppliance,
            footprint: Rect2dM::new(hot_x0 + 1.00, hot_x0 + 1.788, 0.30, 1.15),
            door_swing_m: 0.35,
            capex_usd: capex_usd * 0.25,
            throughput_contrib_ord_hr: base_throughput * 0.35,
        },
        LayoutFixture {
            fixture_id: "hot-combi-1".to_string(),
            archetype_id: "NSF-COMBI-OVEN-10PAN-ELEC".to_string(),
            role: FixtureRole::HotGreaseAppliance,
            footprint: Rect2dM::new(hot_x0 + 1.90, hot_x0 + 2.747, 0.30, 1.18),
            door_swing_m: 0.55,
            capex_usd: capex_usd * 0.30,
            throughput_contrib_ord_hr: base_throughput * 0.30,
        },
        LayoutFixture {
            fixture_id: "prep-makeline-1".to_string(),
            archetype_id: "NSF-SANDWICH-PREP-TABLE-60IN".to_string(),
            role: FixtureRole::PrepOrMakeline,
            footprint: Rect2dM::new(0.45, 2.25, prep_y0, prep_y0 + 0.864),
            door_swing_m: 0.42,
            capex_usd: capex_usd * 0.10,
            throughput_contrib_ord_hr: 18.0,
        },
        LayoutFixture {
            fixture_id: "cold-walkin-1".to_string(),
            archetype_id: "NSF-WALKIN-COOLER-8X10".to_string(),
            role: FixtureRole::ColdStorage,
            footprint: Rect2dM::new(cold_x0, cold_x0 + cold_w, 5.20, 5.20 + cold_d),
            door_swing_m: 0.72,
            capex_usd: capex_usd * 0.10,
            throughput_contrib_ord_hr: 0.0,
        },
    ];

    // Pivot-vs-step travel grows with aisle widening + prep offset + cold distance
    let pivot_step_travel_m = (1.35
        + 1.45 * (aisle_m - 0.95).max(0.0)
        + 0.95 * prep_y_shift.abs()
        + 0.12 * (11.0 - cold_footprint_m2).max(0.0)
        - travel_bonus * 0.35)
        .clamp(1.25, 6.40);

    // Throughput scales with equipment tier, cold buffer capacity, and compact travel
    let throughput = (base_throughput + 1.9 * cold_footprint_m2
        - 3.8 * (pivot_step_travel_m - 1.5))
        .clamp(62.0, 178.0);

    CandidateLayout {
        layout_id: format!("layout-cand-{idx:04}"),
        fixtures,
        cookline_aisle_clear_m: aisle_m + prep_y_shift.max(0.0),
        pivot_step_travel_m_per_order: pivot_step_travel_m,
        t1_cold_footprint_m2: cold_footprint_m2,
        capex_usd,
        peak_throughput_ord_hr: throughput,
        genotype: vec![
            capex_tier as f64,
            aisle_m,
            prep_y_shift,
            cold_footprint_m2,
            hot_x_shift,
        ],
    }
}

/// Evaluate monotone non-negative CVaR operating-margin fitness for a feasible layout
/// using [`fs_robust::empirical_cvar`] over a 24-draw surge-demand ensemble.
fn evaluate_layout_cvar_fitness(
    layout: &CandidateLayout,
    seed: u64,
) -> Result<f64, KitchenCapexError> {
    let mut rng = SplitMix64::new(seed);
    let mut loss_samples = Vec::with_capacity(24);
    for _ in 0..24 {
        let demand_ord_hr = 95.0 + 38.0 * rng.next_unit();
        let served = demand_ord_hr.min(layout.peak_throughput_ord_hr);
        let unserved = (demand_ord_hr - served).max(0.0);
        let gross_margin_usd = served * 14.5 * 3.0 * 26.0; // 3 rush hrs/day * 26 days
        let travel_labor_usd = served * layout.pivot_step_travel_m_per_order * 0.18 * 26.0;
        let spoilage_usd = (8.5 - layout.t1_cold_footprint_m2).max(0.0) * 145.0;
        let amortized_capex_usd = layout.capex_usd / 36.0;
        let stockout_penalty_usd = unserved * 22.0 * 26.0;
        let net_loss = travel_labor_usd + spoilage_usd + amortized_capex_usd + stockout_penalty_usd
            - gross_margin_usd;
        loss_samples.push(net_loss);
    }
    let cvar_loss = empirical_cvar(&loss_samples, 0.90)
        .map_err(|e| KitchenCapexError::RobustObjective(format!("{e:?}")))?
        .cvar();
    // Convert loss CVaR into strictly non-negative monotone fitness (higher margin = higher fitness).
    let fitness = (120_000.0 - cvar_loss).max(1.0);
    Ok(fitness)
}

/// Illuminate a 4-axis [`MapElites`] archive of code-feasible movable-equipment layouts
/// under an immovable Type I hood footprint, hard-rejecting 100% of infeasible layouts.
///
/// # Errors
/// Returns [`KitchenCapexError`] on invalid envelope parameters or Law V-L16 leak.
pub fn illuminate_immovable_hood_atlas(
    env: &ImmovableKitchenEnvelope,
    n_candidates: usize,
    seed: u64,
) -> Result<LayoutAtlasReport, KitchenCapexError> {
    validate_archetype_id(&env.archetype_id).map_err(KitchenCapexError::OemBrandLeak)?;
    if !(40..=10_000).contains(&n_candidates) {
        return Err(KitchenCapexError::InvalidInput(
            "n_candidates must be in 40..=10000".to_string(),
        ));
    }

    // 4 behavior axes: [CapEx USD, Peak Throughput ord/hr, Pivot-vs-Step Travel m/ord, T-1 Cold m^2]
    let mut archive = MapElites::new(
        vec![0.0, 60.0, 1.2, 3.0],
        vec![65_000.0, 180.0, 6.5, 12.0],
        vec![4, 3, 3, 3],
    );
    let mut rng = SplitMix64::new(seed);
    let mut feasible_candidates = 0_usize;
    let mut rejected_infeasible = 0_usize;
    let accepted_infeasible = 0_usize;
    let mut violation_counts: BTreeMap<String, usize> = BTreeMap::new();

    for idx in 0..n_candidates {
        let capex_tier = idx % 4;
        // Inject deterministic ~22% infeasible mutations (hood breach, narrow aisle, egress block)
        // alongside broad feasible exploration spanning all 4 behavior dimensions.
        let (aisle_m, prep_shift, cold_m2, hot_x_shift, egress_intrusion) = match idx % 13 {
            0 => (0.72, 0.0, 6.0, 0.20, 0.0),  // Planted narrow aisle violation
            4 => (1.15, 0.2, 6.5, 2.75, 0.0),  // Planted hood capture violation
            9 => (1.18, 0.1, 7.0, 0.25, 4.40), // Planted NFPA 101 egress violation
            _ => {
                let aisle = rng.next_range(1.00, 2.55);
                let prep_s = rng.next_range(0.0, 1.85);
                let cold = rng.next_range(3.4, 11.4);
                let h_shift = rng.next_range(0.0, 1.65);
                (aisle, prep_s, cold, h_shift, 0.0)
            }
        };

        let cand = build_candidate_from_genotype(
            env,
            idx,
            capex_tier,
            aisle_m,
            prep_shift,
            cold_m2,
            hot_x_shift,
            egress_intrusion,
        );
        let check = check_layout_code_feasibility(env, &cand);
        if !check.feasible {
            rejected_infeasible += 1;
            for v in &check.violations {
                *violation_counts
                    .entry(v.kind.as_str().to_string())
                    .or_insert(0) += 1;
            }
            continue;
        }

        feasible_candidates += 1;
        let fitness =
            evaluate_layout_cvar_fitness(&cand, seed.wrapping_add((idx as u64) * 31 + 7))?;
        let descriptor = vec![
            cand.capex_usd,
            cand.peak_throughput_ord_hr,
            cand.pivot_step_travel_m_per_order,
            cand.t1_cold_footprint_m2,
        ];
        let _ = archive.add(cand.genotype, descriptor, fitness);
    }

    let mut cells: Vec<IlluminatedLayoutCell> = Vec::with_capacity(archive.num_elites());
    for elite in archive.elites() {
        cells.push(IlluminatedLayoutCell {
            descriptor: [
                elite.descriptor[0],
                elite.descriptor[1],
                elite.descriptor[2],
                elite.descriptor[3],
            ],
            cvar_margin_fitness: elite.fitness,
            genotype: elite.solution.clone(),
        });
    }
    let best_cell = archive.best().map(|e| IlluminatedLayoutCell {
        descriptor: [
            e.descriptor[0],
            e.descriptor[1],
            e.descriptor[2],
            e.descriptor[3],
        ],
        cvar_margin_fitness: e.fitness,
        genotype: e.solution.clone(),
    });

    Ok(LayoutAtlasReport {
        archetype_id: env.archetype_id.clone(),
        disclaimer: DESIGN_SCREEN_DISCLAIMER.to_string(),
        total_candidates: n_candidates,
        feasible_candidates,
        rejected_infeasible,
        accepted_infeasible,
        violation_counts,
        illuminated_cells: archive.num_elites(),
        archive_capacity: archive.capacity(),
        coverage: archive.coverage(),
        qd_score: archive.qd_score(),
        best_cell,
        cells,
    })
}

fn push_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let clean = if v.to_bits() == (-0.0_f64).to_bits() {
            0.0
        } else {
            v
        };
        let _ = write!(out, "{clean:.6}");
    } else {
        out.push_str("null");
    }
}

/// Serialize a [`LayoutAtlasReport`] to canonical Law V-L16 clean JSON (zero `serde`).
///
/// # Errors
/// Refuses serialization if any OEM brand token is detected in the output JSON.
pub fn layout_atlas_to_canonical_json(
    report: &LayoutAtlasReport,
) -> Result<String, KitchenCapexError> {
    let mut out = String::with_capacity(2048);
    out.push_str("{\"schema_id\":");
    push_json_string(&mut out, KM7_4_SCHEMA_ID);
    out.push_str(",\"engine\":\"layout_atlas\",\"is_commitment\":false,\"disclaimer\":");
    push_json_string(&mut out, &report.disclaimer);
    out.push_str(",\"demonstration\":");
    push_json_string(&mut out, BUILT_IN_NUMBERS);
    out.push_str(",\"archetype_id\":");
    push_json_string(&mut out, &report.archetype_id);
    let _ = write!(
        out,
        ",\"total_candidates\":{},\"feasible_candidates\":{},\"rejected_infeasible\":{},\"accepted_infeasible\":{},\"illuminated_cells\":{},\"archive_capacity\":{},\"coverage\":",
        report.total_candidates,
        report.feasible_candidates,
        report.rejected_infeasible,
        report.accepted_infeasible,
        report.illuminated_cells,
        report.archive_capacity
    );
    push_f64(&mut out, report.coverage);
    out.push_str(",\"qd_score\":");
    push_f64(&mut out, report.qd_score);
    out.push_str(",\"violation_counts\":{");
    for (idx, (k, v)) in report.violation_counts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_string(&mut out, k);
        let _ = write!(out, ":{v}");
    }
    out.push_str("},\"cells\":[");
    for (idx, cell) in report.cells.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"capex_usd\":");
        push_f64(&mut out, cell.descriptor[0]);
        out.push_str(",\"peak_throughput_ord_hr\":");
        push_f64(&mut out, cell.descriptor[1]);
        out.push_str(",\"pivot_step_travel_m\":");
        push_f64(&mut out, cell.descriptor[2]);
        out.push_str(",\"t1_cold_footprint_m2\":");
        push_f64(&mut out, cell.descriptor[3]);
        out.push_str(",\"cvar_margin_fitness\":");
        push_f64(&mut out, cell.cvar_margin_fitness);
        out.push('}');
    }
    out.push_str("]}");

    if let Some(tok) = find_oem_brand_leak(&out, true) {
        return Err(KitchenCapexError::OemBrandLeak(tok));
    }
    Ok(out)
}

// ===========================================================================
// `frankensim kitchen-capex ...`
// ===========================================================================

fn refused(
    mode: OutputMode,
    exit_code: u8,
    code: &'static str,
    why: String,
    fix: &str,
) -> CommandOutput {
    let diag = Diagnostic::new("kitchen-capex", code, why, fix);
    refusal(mode, exit_code, &diag, None)
}

/// Dispatch `frankensim kitchen-capex <demand-shave|capex-audit|layout-atlas> <request.json> <results folder>`.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    let utf8_args: Result<Vec<String>, _> =
        args.iter().map(|arg| arg.clone().into_string()).collect();
    let Ok(argv) = utf8_args else {
        return refused(
            mode,
            exit::USAGE,
            "cli-argument-encoding",
            "kitchen-capex arguments must be valid UTF-8".to_owned(),
            KITCHEN_CAPEX_USAGE,
        );
    };

    if argv.is_empty()
        || argv
            .iter()
            .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        let help_text = format!(
            "Usage:\n  {KITCHEN_CAPEX_USAGE}\n\nSubcommands:\n  \
             demand-shave  when to switch each appliance on, against your own schedule and tariff; reads the kitchen \
             file `kitchen-run` takes, with operation.startup\n  \
             capex-audit   whether a purchase pays for itself on your own bill; reads a {PURCHASE_SCHEMA} file: your \
             kitchen, the changes `kitchen-whatif` takes, and a price for each\n  \
             layout-atlas  {BUILT_IN_NUMBERS}\n"
        );
        return CommandOutput {
            exit_code: if argv.is_empty() {
                exit::USAGE
            } else {
                exit::SUCCESS
            },
            stdout: help_text,
            stderr: String::new(),
        };
    }

    match argv.as_slice() {
        [sub, request, out_dir]
            if ["demand-shave", "capex-audit", "layout-atlas"].contains(&sub.as_str()) =>
        {
            run_subcommand(sub, Path::new(request), Path::new(out_dir), mode)
        }
        _ => refused(
            mode,
            exit::USAGE,
            "cli-kitchen-capex-usage",
            "arguments do not match `kitchen-capex <demand-shave|capex-audit|layout-atlas> <request.json> <results folder>`"
                .to_owned(),
            KITCHEN_CAPEX_USAGE,
        ),
    }
}

/// The demonstration's report. It has its own room and equipment, and refuses fields that suggest it reads yours.
fn layout_demonstration(request: &str) -> Result<String, String> {
    let root = parse_canonical_json(request).map_err(|e| format!("request JSON: {e}"))?;
    let m = obj_of(&root, "the request")?;
    only_fields(m, "the request", &["archetype_id", "n_candidates", "seed"])
        .map_err(|e| format!("{e}. {BUILT_IN_NUMBERS}"))?;
    let mut env = ImmovableKitchenEnvelope::default();
    if let Some(Json::String(id)) = field(m, "archetype_id") {
        env.archetype_id.clone_from(id);
    }
    let whole = |key: &str, default: f64| -> Result<u64, String> {
        let v = opt_num_in(m, key, "the request", 0.0, 9.0e15)?.unwrap_or(default);
        if v.fract() == 0.0 {
            Ok(v as u64)
        } else {
            Err(format!("{key} must be a whole number"))
        }
    };
    let n = usize::try_from(whole("n_candidates", 220.0)?).unwrap_or(usize::MAX);
    illuminate_immovable_hood_atlas(&env, n, whole("seed", 74_202_611.0)?)
        .and_then(|report| layout_atlas_to_canonical_json(&report))
        .map_err(|e| e.to_string())
}

fn run_subcommand(sub: &str, request: &Path, out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let raw = match read_bounded_utf8(request) {
        Ok(s) => s,
        Err(why) => {
            return refused(
                mode,
                exit::INPUT,
                "cli-kitchen-capex-read",
                why,
                KITCHEN_CAPEX_USAGE,
            );
        }
    };
    let encode = |v: &Json| write_canonical_json(v).map_err(|e| e.to_string());
    let from_own_kitchen = |report: Result<Json, String>| {
        let report = report?;
        let says: String = list(&report, &["says"])
            .iter()
            .map(|line| format!("{}\n", escape_text(word(line, &[]))))
            .collect();
        Ok((encode(&report)?, says))
    };
    let made: Result<(String, String), String> = match sub {
        "demand-shave" => from_own_kitchen(demand_shave(&raw, folder(request))),
        "capex-audit" => from_own_kitchen(purchase_audit(&raw, folder(request))),
        _ => layout_demonstration(&raw).map(|body| (body, format!("{BUILT_IN_NUMBERS}\n"))),
    };
    let (body, says) = match made {
        Ok(made) => made,
        Err(why) => {
            return refused(
                mode,
                exit::REFUSED,
                "cli-kitchen-capex-refused",
                why,
                "change the named field or file and run it again",
            );
        }
    };
    let out_file = out_dir.join(match sub {
        "demand-shave" => "demand_shaver_report.json",
        "capex-audit" => "capex_audit_report.json",
        _ => "layout_atlas_report.json",
    });
    if let Err(e) = fs::create_dir_all(out_dir).and_then(|()| fs::write(&out_file, body.as_bytes()))
    {
        return refused(
            mode,
            exit::INPUT,
            "cli-kitchen-capex-io",
            format!("cannot write `{}`: {e}", out_file.display()),
            "check the results folder's permissions",
        );
    }
    let digest = hash_bytes(body.as_bytes()).to_string();
    let stdout = match mode {
        OutputMode::Json => {
            let mut s = String::with_capacity(body.len() + 256);
            s.push_str("{\"schema\":");
            push_json_string(&mut s, RESULT_SCHEMA);
            s.push_str(",\"command\":\"kitchen-capex\",\"subcommand\":");
            push_json_string(&mut s, sub);
            s.push_str(",\"status\":\"ok\",\"is_commitment\":false,\"disclaimer\":");
            push_json_string(&mut s, DESIGN_SCREEN_DISCLAIMER);
            s.push_str(",\"artifact_path\":");
            push_json_string(&mut s, &out_file.to_string_lossy());
            s.push_str(",\"report_blake3\":");
            push_json_string(&mut s, &digest);
            s.push_str(",\"report\":");
            s.push_str(&body);
            s.push_str("}\n");
            s
        }
        OutputMode::Text => format!(
            "{says}status=ok\ncommand=kitchen-capex {sub}\ndisclaimer={DESIGN_SCREEN_DISCLAIMER}\nartifact={}\nreport_blake3={digest}\n",
            escape_text(&out_file.to_string_lossy())
        ),
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}
