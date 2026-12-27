//! Cold-room watch (bead `frankensim-hzfis.10`): `frankensim kitchen-coldwatch` reads the
//! temperature log an operator already keeps for a walk-in or reach-in (for a HACCP plan, an
//! inspection, or a wireless logger) and tracks, day by day, two numbers of the room's model
//! (`kitchen_cold`): how much heat leaks in per kelvin while the compressor is off (the
//! envelope: panels, gaskets, a door that does not close) and how much of its model capacity the
//! refrigeration still delivers. A torn gasket raises the first; an iced coil, a failed fan, a
//! dirty condenser or a low charge lower the second, days before the room loses temperature.
//!
//! **What a log shows.** A walk-in's air crosses its thermostat band in minutes, about as fast
//! as a five-minute logger samples, and every door opening between two readings adds heat the
//! log cannot see. So the watch reads two clean signatures, and only in the hours the request
//! plans no openings (`openings_by_hour` of 0):
//! - **Envelope:** every rising interval between two readings, outside a defrost and the
//!   recovery after it, with the door closed at both readings (and the compressor off at both,
//!   when the log has its current). While the air warms across the band it swings about the
//!   product's temperature, so the product gives and takes about as much heat, and the rise is
//!   the envelope's heat over the room's heat capacity:
//!   `UA = (C dT/dt - fans - UA_slab (T_slab - T)) / (T_kitchen - T)`.
//! - **Capacity:** the first interval that starts within a sampling step after a scheduled
//!   defrost ends, when the defrost shows in the log (three or more readings over its window,
//!   never falling) and the room starts above the thermostat's cut-in and falls: the
//!   refrigeration is pulling the room down flat out, so
//!   `phi = (UA (T_kitchen - T) + UA_slab (T_slab - T) + fans - C dT/dt) / Q(T_condenser)`, with
//!   `Q` the refrigeration's capacity at the condenser's ambient (the kitchen; for a condenser
//!   outdoors, the log's outdoor column, else the climate file's hour).
//!
//! **Tracking.** A day's value of each is the median of its intervals. The first `learn_days`
//! days with both learn the room as it is: the baseline is their median, and the noise is the
//! largest of their spread (1.4826 MAD), the median within-day standard error, and what the
//! log's resolution allows (one reading step at each end of an interval). Each day then gives
//! one observation of each to the robust Kalman filter of `fs-assimilate`
//! (`run_nightly_kitchen_assimilation`; parameters `walkin_ua_w_per_k` and
//! `evaporator_capacity_fraction`; process noise one learned variance a day), which raises an
//! alarm when the mean standardized residual over `alarm_days` observations passes
//! `alarm_sigma`. A rise in the envelope or a fall in capacity is a fault, reported with its
//! likely causes and what to check; the other directions are reported as shifts.
//!
//! **What it costs.** `kitchen_cold`'s planned day runs with the panels' conductance and the
//! evaporator's capacity scaled by today's estimates over the learned ones (the compressor draws
//! what it did): the extra kWh and, on a tariff, money a week, the warmest room air, and the
//! gasket gap that would let the extra envelope heat in.
//!
//! The defrost schedule is read on the log's clock. Readings that go back in time, gaps longer
//! than one and a half sampling steps, unreadable rows and door-open readings are skipped and
//! counted. Every number is ungraded.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use fs_assimilate::kitchen::{
    EquipmentParameterKind, KitchenAssimilationConfig, KitchenObservationRecord,
    PhysicalSensorKind, TrustTier, run_nightly_kitchen_assimilation,
};
use fs_blake3::hash_bytes;
use fs_exec::Cx;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

use crate::kitchen_cold::{RoomModel, RoomPhysics};
use crate::kitchen_ops::{req, str_in};
use crate::kitchen_run::{
    KITCHEN_RUN_AUTHORITY, field, num, num_in, obj_of, object, only_fields, read_bounded_utf8,
    round3, strings, text,
};
use crate::kitchen_whatif::{CSS, html_escape};
use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, exit, push_json_string,
    refusal,
};

/// Schema of the request.
pub const KITCHEN_COLDWATCH_REQUEST_SCHEMA: &str = "frankensim-kitchen-coldwatch-request-v1";
/// Schema of the report.
pub const KITCHEN_COLDWATCH_SCHEMA: &str = "frankensim-kitchen-coldwatch-v1";
/// The report written into the output directory.
pub const KITCHEN_COLDWATCH_FILE: &str = "kitchen_coldwatch.json";
/// The plain-language card written into the output directory.
pub const KITCHEN_COLDWATCH_HTML: &str = "report.html";
/// Basis of every number the watch reports.
pub const BASIS: &str = "ungraded; cold-room model (kitchen_cold) read against the operator's \
                         temperature log, robust Kalman tracking (fs-assimilate)";
const USAGE: &str = "frankensim [--json] kitchen-coldwatch <request.json> <log.csv> <out_dir>";
const DAY_S: i64 = 86_400;
const HOUR_S: f64 = 3_600.0;
/// Two-sided 95 % normal quantile.
const Z95: f64 = 1.959_963_984_540_054;
/// Seed of the context the tracking runs in.
const SEED: u64 = 10;
const ENVELOPE: EquipmentParameterKind = EquipmentParameterKind::WalkInUaWPerK;
const CAPACITY: EquipmentParameterKind = EquipmentParameterKind::EvaporatorCapacityFraction;

// ---------------------------------------------------------------------------------------------
// Clock
// ---------------------------------------------------------------------------------------------

/// Days since 1970-01-01 of a proleptic Gregorian date.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let yy = if m <= 2 { y - 1 } else { y };
    let era = yy.div_euclid(400);
    let yoe = yy - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The date of a day number: year, month, day.
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m as u32, d as u32)
}

fn digits(s: &str) -> Option<i64> {
    (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .then(|| s.parse().ok())
        .flatten()
}

/// Seconds since 1970-01-01 of a `YYYY-MM-DDTHH:MM[:SS][Z]` or `YYYY-MM-DD HH:MM[:SS]` time,
/// read on the log's own clock.
pub(crate) fn clock_s(s: &str) -> Option<i64> {
    let s = s.trim().trim_matches('"');
    let s = s.strip_suffix('Z').unwrap_or(s);
    let (date, time) = s.split_once(['T', ' '])?;
    let d: Vec<&str> = date.split('-').collect();
    let t: Vec<&str> = time.split(':').collect();
    let ([y, mo, dd], 2 | 3) = (d.as_slice(), t.len()) else {
        return None;
    };
    let (y, mo, dd) = (digits(y)?, digits(mo)?, digits(dd)?);
    if !((1..=12).contains(&mo) && (1..=31).contains(&dd)) {
        return None;
    }
    let (h, mi) = (digits(t[0])?, digits(t[1])?);
    let sec = t.get(2).map_or(Some(0), |x| digits(x))?;
    let day = days_from_civil(y, mo, dd);
    let real = y >= 1970 && civil(day) == (y, mo as u32, dd as u32);
    (real && h < 24 && mi < 60 && sec < 60).then_some(day * DAY_S + h * 3_600 + mi * 60 + sec)
}

/// `YYYY-MM-DD` of a day number.
fn date_text(day: i64) -> String {
    let (y, m, d) = civil(day);
    format!("{y:04}-{m:02}-{d:02}")
}

/// `YYYY-MM-DDTHH:MM:SSZ` of a time.
pub(crate) fn utc_text(s: i64) -> String {
    let r = s.rem_euclid(DAY_S);
    format!(
        "{}T{:02}:{:02}:{:02}Z",
        date_text(s.div_euclid(DAY_S)),
        r / 3_600,
        r % 3_600 / 60,
        r % 60
    )
}

// ---------------------------------------------------------------------------------------------
// Request and log
// ---------------------------------------------------------------------------------------------

/// The log's temperature unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unit {
    F,
    C,
    K,
}

impl Unit {
    fn to_k(self, x: f64) -> f64 {
        match self {
            Self::F => (x - 32.0) / 1.8 + 273.15,
            Self::C => x + 273.15,
            Self::K => x,
        }
    }

    fn from_k(self, k: f64) -> f64 {
        match self {
            Self::F => (k - 273.15) * 1.8 + 32.0,
            Self::C => k - 273.15,
            Self::K => k,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::F => "F",
            Self::C => "C",
            Self::K => "K",
        }
    }
}

#[derive(Clone, Debug)]
struct LogSpec {
    time: String,
    temp: String,
    unit: Unit,
    door: Option<String>,
    amps: Option<(String, f64)>,
    outdoor: Option<String>,
}

#[derive(Clone, Debug)]
struct Watch {
    room: String,
    log: LogSpec,
    learn_days: usize,
    alarm_sigma: f64,
    alarm_days: usize,
    min_intervals: usize,
}

fn whole_in(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    p: &str,
    lo: f64,
    hi: f64,
) -> Result<usize, String> {
    let x = num_in(m, key, p, lo, hi)?;
    if x.fract() == 0.0 {
        Ok(x as usize)
    } else {
        Err(format!("{p}.{key} must be a whole number"))
    }
}

fn opt_str(m: &BTreeMap<String, JsonValue>, key: &str, p: &str) -> Result<Option<String>, String> {
    match field(m, key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(_) => str_in(m, key, p).map(|s| Some(s.to_owned())),
    }
}

fn parse_watch(v: &JsonValue) -> Result<Watch, String> {
    let p = "coldwatch";
    let m = obj_of(v, p)?;
    only_fields(
        m,
        p,
        &[
            "room",
            "log",
            "learn_days",
            "alarm_sigma",
            "alarm_days",
            "min_intervals_per_day",
        ],
    )?;
    let lp = "coldwatch.log";
    let l = obj_of(req(m, "log", p)?, lp)?;
    only_fields(
        l,
        lp,
        &[
            "timestamp_column",
            "temperature_column",
            "unit",
            "door_column",
            "compressor_amps_column",
            "compressor_on_amps",
            "outdoor_column",
        ],
    )?;
    let unit = match str_in(l, "unit", lp)? {
        "F" => Unit::F,
        "C" => Unit::C,
        "K" => Unit::K,
        other => return Err(format!("{lp}.unit must be F, C or K, not {other:?}")),
    };
    let amps = match opt_str(l, "compressor_amps_column", lp)? {
        Some(c) => Some((c, num_in(l, "compressor_on_amps", lp, 0.0, 1e4)?)),
        None if field(l, "compressor_on_amps").is_some() => {
            return Err(format!(
                "{lp}.compressor_on_amps needs {lp}.compressor_amps_column"
            ));
        }
        None => None,
    };
    Ok(Watch {
        room: str_in(m, "room", p)?.to_owned(),
        log: LogSpec {
            time: str_in(l, "timestamp_column", lp)?.to_owned(),
            temp: str_in(l, "temperature_column", lp)?.to_owned(),
            unit,
            door: opt_str(l, "door_column", lp)?,
            amps,
            outdoor: opt_str(l, "outdoor_column", lp)?,
        },
        learn_days: whole_in(m, "learn_days", p, 3.0, 60.0)?,
        alarm_sigma: num_in(m, "alarm_sigma", p, 1.0, 20.0)?,
        alarm_days: whole_in(m, "alarm_days", p, 1.0, 14.0)?,
        min_intervals: whole_in(m, "min_intervals_per_day", p, 1.0, 288.0)?,
    })
}

/// One reading of the log.
#[derive(Clone, Copy, Debug)]
struct Reading {
    t: i64,
    temp_k: f64,
    door_open: bool,
    on: Option<bool>,
    outdoor_k: Option<f64>,
}

#[derive(Debug)]
struct Log {
    readings: Vec<Reading>,
    rows: usize,
    unreadable: usize,
    step_s: f64,
    quantum_k: f64,
}

fn door_state(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "open" | "yes" => Some(true),
        "0" | "false" | "closed" | "no" => Some(false),
        _ => None,
    }
}

fn median(xs: &[f64]) -> f64 {
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// 1.4826 times the median absolute deviation: a standard deviation robust to outliers.
fn spread(xs: &[f64]) -> f64 {
    let m = median(xs);
    let dev: Vec<f64> = xs.iter().map(|x| (x - m).abs()).collect();
    1.4826 * median(&dev)
}

/// Where the log's columns are.
#[derive(Clone, Copy, Debug)]
struct Columns {
    time: usize,
    temp: usize,
    door: Option<usize>,
    amps: Option<usize>,
    outdoor: Option<usize>,
}

/// One row's reading, or `None` when a cell it needs is blank or unreadable.
fn row(cells: &[&str], spec: &LogSpec, cols: Columns) -> Option<Reading> {
    let number = |i: usize| {
        cells
            .get(i)
            .and_then(|c| c.parse::<f64>().ok())
            .filter(|x| x.is_finite())
    };
    let temp_k =
        Some(spec.unit.to_k(number(cols.temp)?)).filter(|k| (150.0..=400.0).contains(k))?;
    Some(Reading {
        t: clock_s(cells.get(cols.time)?)?,
        temp_k,
        door_open: match cols.door {
            Some(i) => door_state(cells.get(i)?)?,
            None => false,
        },
        on: match (cols.amps, &spec.amps) {
            (Some(i), Some((_, on_amps))) => Some(number(i)? >= *on_amps),
            _ => None,
        },
        outdoor_k: match cols.outdoor {
            Some(i) => Some(spec.unit.to_k(number(i)?)),
            None => None,
        },
    })
}

fn parse_log(text: &str, spec: &LogSpec) -> Result<Log, String> {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let header: Vec<String> = lines
        .next()
        .ok_or("the log is empty")?
        .split(',')
        .map(|h| h.trim().trim_matches('"').to_owned())
        .collect();
    let col = |name: &str| {
        header.iter().position(|h| h == name).ok_or_else(|| {
            format!(
                "the log has no column {name:?} (columns: {})",
                header.join(", ")
            )
        })
    };
    let cols = Columns {
        time: col(&spec.time)?,
        temp: col(&spec.temp)?,
        door: spec.door.as_deref().map(col).transpose()?,
        amps: spec.amps.as_ref().map(|(c, _)| col(c)).transpose()?,
        outdoor: spec.outdoor.as_deref().map(col).transpose()?,
    };
    let (mut readings, mut rows, mut unreadable) = (Vec::new(), 0, 0);
    for line in lines {
        rows += 1;
        let cells: Vec<&str> = line
            .split(',')
            .map(|c| c.trim().trim_matches('"'))
            .collect();
        match row(&cells, spec, cols) {
            Some(r) => readings.push(r),
            None => unreadable += 1,
        }
    }
    if readings.len() < 2 {
        return Err(format!(
            "the log has {} readable rows; it needs at least two",
            readings.len()
        ));
    }
    let steps: Vec<f64> = readings
        .windows(2)
        .map(|w| (w[1].t - w[0].t) as f64)
        .filter(|d| *d > 0.0)
        .collect();
    if steps.is_empty() {
        return Err("the log's clock never moves forward".to_owned());
    }
    let quantum_k = readings
        .windows(2)
        .map(|w| (w[1].temp_k - w[0].temp_k).abs())
        .filter(|d| *d > 1e-9)
        .fold(f64::INFINITY, f64::min);
    if !quantum_k.is_finite() {
        return Err("the log's temperature never changes".to_owned());
    }
    Ok(Log {
        step_s: median(&steps),
        readings,
        rows,
        unreadable,
        quantum_k,
    })
}

// ---------------------------------------------------------------------------------------------
// The scan: envelope intervals and capacity events
// ---------------------------------------------------------------------------------------------

/// A capacity event: the room air's mean [K] and rate [K/s] over the interval, and the model's
/// capacity at its condenser ambient [W].
#[derive(Clone, Copy, Debug)]
struct Event {
    t_k: f64,
    rate: f64,
    q_w: f64,
}

#[derive(Debug, Default)]
struct DaySamples {
    envelope: Vec<f64>,
    events: Vec<Event>,
    readings: usize,
    on: usize,
    last_s: i64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    gaps: usize,
    clock_back: usize,
    door_open: usize,
    envelope: usize,
    events: usize,
    events_without_ambient: usize,
}

fn tod(t: i64) -> f64 {
    t.rem_euclid(DAY_S) as f64
}

fn in_defrost(ph: &RoomPhysics, tod_s: f64) -> bool {
    let len = ph.defrost_minutes * 60.0;
    ph.defrost_starts_h
        .iter()
        .any(|h| (tod_s - h * HOUR_S).rem_euclid(86_400.0) < len)
}

/// True within one defrost length after a defrost ends (the recovery).
fn recovering(ph: &RoomPhysics, tod_s: f64) -> bool {
    let len = ph.defrost_minutes * 60.0;
    ph.defrost_starts_h
        .iter()
        .any(|h| (tod_s - h * HOUR_S - len).rem_euclid(86_400.0) < len)
}

/// The end of the defrost a reading at `tod_s` follows within `step_s`, as seconds before it.
fn after_window(ph: &RoomPhysics, tod_s: f64, step_s: f64) -> Option<f64> {
    let len = ph.defrost_minutes * 60.0;
    ph.defrost_starts_h
        .iter()
        .map(|h| (tod_s - h * HOUR_S - len).rem_euclid(86_400.0))
        .find(|x| *x < step_s)
}

fn quiet(ph: &RoomPhysics, tod_s: f64) -> bool {
    ph.quiet_hours[((tod_s / HOUR_S) as usize).min(23)]
}

/// True when the readings before index `i` over the defrost window ending `ago_s` before
/// reading `i` show a defrost: three or more, door closed, never falling.
fn defrost_shows(log: &Log, ph: &RoomPhysics, i: usize, ago_s: f64) -> bool {
    let end = log.readings[i].t as f64 - ago_s;
    let start = end - ph.defrost_minutes * 60.0;
    let mut window = Vec::new();
    let mut j = i;
    loop {
        let r = log.readings[j];
        let t = r.t as f64;
        if t < start - 1e-9 {
            break;
        }
        if t <= end + 1e-9 {
            window.push(r);
        }
        if j == 0 || log.readings[j - 1].t >= r.t {
            break;
        }
        j -= 1;
    }
    window.len() >= 3
        && window.iter().all(|r| !r.door_open)
        && window.windows(2).all(|w| w[0].temp_k >= w[1].temp_k)
}

/// The model capacity [W] at an interval's condenser ambient, when the ambient is known.
type CapacityAt<'a> = dyn FnMut(&Reading, &Reading) -> Result<Option<f64>, String> + 'a;

fn scan(
    log: &Log,
    ph: &RoomPhysics,
    capacity_at: &mut CapacityAt<'_>,
) -> Result<(BTreeMap<i64, DaySamples>, Counts), String> {
    let mut days: BTreeMap<i64, DaySamples> = BTreeMap::new();
    let mut c = Counts::default();
    for r in &log.readings {
        let d = days.entry(r.t.div_euclid(DAY_S)).or_default();
        d.readings += 1;
        d.on += usize::from(r.on == Some(true));
    }
    let cut_in = ph.setpoint_k + 0.5 * ph.band_k;
    for (i, w) in log.readings.windows(2).enumerate() {
        let (r0, r1) = (w[0], w[1]);
        let dt = (r1.t - r0.t) as f64;
        if dt <= 0.0 {
            c.clock_back += 1;
            continue;
        }
        if dt > 1.5 * log.step_s {
            c.gaps += 1;
            continue;
        }
        if r0.door_open || r1.door_open {
            c.door_open += 1;
            continue;
        }
        let (tod0, tod1) = (tod(r0.t), tod(r1.t - 1));
        if !(quiet(ph, tod0) && quiet(ph, tod1)) || in_defrost(ph, tod0) || in_defrost(ph, tod1) {
            continue;
        }
        let t_mid = 0.5 * (r0.temp_k + r1.temp_k);
        let rate = (r1.temp_k - r0.temp_k) / dt;
        let day = days.entry(r0.t.div_euclid(DAY_S)).or_default();
        day.last_s = day.last_s.max(r1.t);
        if let Some(ago) = after_window(ph, tod0, log.step_s) {
            // The compressor may still be off at the window's end (the coil drips first), so
            // the current column does not gate the event; the falling air does.
            if rate < 0.0 && r0.temp_k > cut_in && defrost_shows(log, ph, i, ago) {
                match capacity_at(&r0, &r1)? {
                    Some(q_w) if q_w > 0.0 => {
                        c.events += 1;
                        day.events.push(Event {
                            t_k: t_mid,
                            rate,
                            q_w,
                        });
                    }
                    _ => c.events_without_ambient += 1,
                }
            }
            continue;
        }
        if recovering(ph, tod0) || rate <= 0.0 || r0.on == Some(true) || r1.on == Some(true) {
            continue;
        }
        let dk = ph.kitchen_k - t_mid;
        if dk > 1.0 {
            c.envelope += 1;
            day.envelope
                .push((ph.c_j_k * rate - ph.fans_w - ph.ua_slab_w_k * (ph.slab_k - t_mid)) / dk);
        }
    }
    Ok((days, c))
}

// ---------------------------------------------------------------------------------------------
// Days, learning, tracking
// ---------------------------------------------------------------------------------------------

/// A day's median, its standard error and its count.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Value {
    v: f64,
    se: f64,
    n: usize,
    q_w: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct DayValue {
    day: i64,
    envelope: Option<Value>,
    capacity: Option<Value>,
    readings: usize,
    runtime: Option<f64>,
    last_s: i64,
}

fn value_of(xs: &[f64], q_w: f64) -> Value {
    Value {
        v: median(xs),
        se: if xs.len() > 1 {
            spread(xs) / (xs.len() as f64).sqrt()
        } else {
            0.0
        },
        n: xs.len(),
        q_w,
    }
}

fn day_values(
    days: &BTreeMap<i64, DaySamples>,
    ph: &RoomPhysics,
    min_intervals: usize,
    with_current: bool,
) -> Vec<DayValue> {
    let mut last_ua = None;
    let mut out = Vec::new();
    for (&day, s) in days {
        let envelope = (s.envelope.len() >= min_intervals).then(|| value_of(&s.envelope, 0.0));
        if let Some(e) = envelope {
            last_ua = Some(e.v);
        }
        let capacity = match (last_ua, s.events.is_empty()) {
            (Some(ua), false) => {
                let phis: Vec<f64> = s
                    .events
                    .iter()
                    .map(|e| {
                        (ua * (ph.kitchen_k - e.t_k)
                            + ph.ua_slab_w_k * (ph.slab_k - e.t_k)
                            + ph.fans_w
                            - ph.c_j_k * e.rate)
                            / e.q_w
                    })
                    .collect();
                let q: Vec<f64> = s.events.iter().map(|e| e.q_w).collect();
                Some(value_of(&phis, median(&q)))
            }
            _ => None,
        };
        out.push(DayValue {
            day,
            envelope,
            capacity,
            readings: s.readings,
            runtime: (with_current && s.readings > 0).then_some(s.on as f64 / s.readings as f64),
            last_s: s.last_s.max(day * DAY_S),
        });
    }
    out
}

/// A learned baseline and its noise.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Base {
    mean: f64,
    sigma: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct Learned {
    days: Vec<i64>,
    envelope: Base,
    capacity: Base,
}

fn learn(values: &[DayValue], n: usize, ph: &RoomPhysics, log: &Log) -> Option<Learned> {
    let days: Vec<&DayValue> = values
        .iter()
        .filter(|d| d.envelope.is_some() && d.capacity.is_some())
        .take(n)
        .collect();
    if days.len() < n {
        return None;
    }
    let env: Vec<Value> = days.iter().filter_map(|d| d.envelope).collect();
    let cap: Vec<Value> = days.iter().filter_map(|d| d.capacity).collect();
    // One reading step at each end of an interval, over the interval.
    let res_rate = std::f64::consts::SQRT_2 * log.quantum_k / log.step_s;
    let n_env = median(&env.iter().map(|v| v.n as f64).collect::<Vec<_>>());
    let env_res = ph.c_j_k * res_rate / (ph.kitchen_k - ph.setpoint_k) / n_env.max(1.0).sqrt();
    let q_ref = median(&cap.iter().map(|v| v.q_w).collect::<Vec<_>>());
    let cap_res = ph.c_j_k * res_rate / q_ref;
    let base = |xs: &[Value], res: f64| {
        let v: Vec<f64> = xs.iter().map(|x| x.v).collect();
        let se: Vec<f64> = xs.iter().map(|x| x.se).collect();
        Base {
            mean: median(&v),
            sigma: spread(&v).max(median(&se)).max(res),
        }
    };
    Some(Learned {
        days: days.iter().map(|d| d.day).collect(),
        envelope: base(&env, env_res),
        capacity: base(&cap, cap_res),
    })
}

/// A posterior: mean and standard deviation.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Post {
    mean: f64,
    sd: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct Track {
    day: i64,
    envelope: Post,
    capacity: Post,
    /// The parameters in alarm, with the day each alarm first rose.
    alarms: Vec<(EquipmentParameterKind, i64)>,
}

fn record(
    date: &str,
    t: u64,
    target: EquipmentParameterKind,
    v: f64,
    b: Base,
) -> KitchenObservationRecord {
    KitchenObservationRecord {
        observation_id: format!(
            "{date}-{}",
            if target == ENVELOPE {
                "envelope"
            } else {
                "capacity"
            }
        ),
        timestamp_epoch_s: t,
        trust_tier: TrustTier::Authoritative,
        sensor_kind: PhysicalSensorKind::WalkInTempProbe,
        parameter_target: target,
        measured_value: v,
        predicted_baseline_value: b.mean,
        sensitivity_dh_dtheta: 1.0,
        measurement_noise_std: b.sigma,
        dish_family: None,
        dish_id: None,
        dish_residual: None,
    }
}

/// Track both parameters day by day: each day runs the filter over every observation so far.
fn track(
    values: &[DayValue],
    learned: &Learned,
    w: &Watch,
    ids: (&str, &str),
    span: (i64, i64),
    cx: &Cx<'_>,
) -> Result<Vec<Track>, String> {
    let mut records = Vec::new();
    let mut tracks = Vec::new();
    for d in values {
        let end = (d.day + 1) * DAY_S - 1;
        let t = d.last_s.min(end) as u64;
        let date = date_text(d.day);
        if let Some(e) = d.envelope {
            records.push(record(&date, t, ENVELOPE, e.v, learned.envelope));
        }
        if let Some(c) = d.capacity {
            records.push(record(&date, t, CAPACITY, c.v, learned.capacity));
        }
        if records.is_empty() {
            continue;
        }
        let mut cfg = KitchenAssimilationConfig::standard_kitchen(
            ids.0,
            ids.1,
            utc_text(span.0),
            utc_text(span.1 + DAY_S),
            end as u64,
        );
        for (k, b) in [(ENVELOPE, learned.envelope), (CAPACITY, learned.capacity)] {
            cfg.baseline_mean[k.index()] = b.mean;
            cfg.prior_variance[k.index()] = b.sigma * b.sigma;
            cfg.process_noise_floor.q_per_hour[k.index()] = b.sigma * b.sigma / 24.0;
        }
        cfg.innovation_sigma_threshold = w.alarm_sigma;
        cfg.innovation_rolling_window = w.alarm_days;
        let res = run_nightly_kitchen_assimilation(&cfg, &records, cx)
            .map_err(|e| format!("tracking on {date}: {e}"))?;
        let t0 = records
            .iter()
            .map(|r| r.timestamp_epoch_s)
            .min()
            .unwrap_or(0) as i64;
        let post = |k: EquipmentParameterKind| {
            let s = res.parameters[k.index()];
            Post {
                mean: s.posterior_mean,
                sd: s.posterior_std,
            }
        };
        let alarms = [ENVELOPE, CAPACITY]
            .into_iter()
            .filter_map(|k| {
                res.parameters[k.index()]
                    .first_alert_elapsed_hours
                    .map(|h| (k, (t0 + (h * HOUR_S).round() as i64).div_euclid(DAY_S)))
            })
            .collect();
        tracks.push(Track {
            day: d.day,
            envelope: post(ENVELOPE),
            capacity: post(CAPACITY),
            alarms,
        });
    }
    Ok(tracks)
}

/// Everything the watch reads from a log before the money.
#[derive(Debug, PartialEq)]
struct Watched {
    values: Vec<DayValue>,
    counts: Counts,
    learned: Option<Learned>,
    tracks: Vec<Track>,
}

fn watch(
    log: &Log,
    w: &Watch,
    ph: &RoomPhysics,
    ids: (&str, &str),
    capacity_at: &mut CapacityAt<'_>,
    cx: &Cx<'_>,
) -> Result<Watched, String> {
    if !ph.quiet_hours.iter().any(|q| *q) {
        return Err(format!(
            "operation.cold_rooms.rooms.{}.openings_by_hour has no hour without openings: the \
             watch reads the room only in quiet hours",
            w.room
        ));
    }
    let (days, counts) = scan(log, ph, capacity_at)?;
    let values = day_values(&days, ph, w.min_intervals, w.log.amps.is_some());
    let learned = learn(&values, w.learn_days, ph, log);
    let tracks = match &learned {
        Some(l) => {
            let span = (
                log.readings.iter().map(|r| r.t).min().unwrap_or(0),
                log.readings.iter().map(|r| r.t).max().unwrap_or(0),
            );
            track(&values, l, w, ids, span, cx)?
        }
        None => Vec::new(),
    };
    Ok(Watched {
        values,
        counts,
        learned,
        tracks,
    })
}

// ---------------------------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------------------------

/// A fault or shift of one parameter.
struct Alarm {
    what: &'static str,
    parameter: EquipmentParameterKind,
    since: i64,
    change: f64,
    fault: bool,
    cause: &'static str,
    check: &'static str,
}

const ENVELOPE_CAUSE: &str = "more heat leaks in while the compressor is off: a torn or flattened \
                              door gasket, a door that no longer closes on its own, a strip \
                              curtain taken down, or wet or damaged panels";
const ENVELOPE_CHECK: &str = "close the door on a strip of paper all round the frame (it should \
                              hold), check the door closer and the frame heater, and look for \
                              frost or water at the panel joints";
const CAPACITY_CAUSE: &str = "the refrigeration removes less heat than it did: an iced evaporator \
                              coil (a defrost that does not finish), a dirty condenser coil, a \
                              failed evaporator or condenser fan, or a refrigerant leak";
const CAPACITY_CHECK: &str = "look at the evaporator coil for ice after a defrost, clean the \
                              condenser coil, confirm every fan turns, and have a technician \
                              check the charge";
const SHIFT_CAUSE: &str = "a shift in the safe direction: fewer door openings, a cooler kitchen \
                           or recent service; if it holds, re-learn the room";

fn alarms(learned: &Learned, last: &Track) -> Vec<Alarm> {
    last.alarms
        .iter()
        .map(|&(parameter, since)| {
            let envelope = parameter == ENVELOPE;
            let (post, base) = if envelope {
                (last.envelope, learned.envelope)
            } else {
                (last.capacity, learned.capacity)
            };
            let change = post.mean / base.mean - 1.0;
            let fault = if envelope { change > 0.0 } else { change < 0.0 };
            Alarm {
                what: if envelope { "envelope" } else { "capacity" },
                parameter,
                since,
                change,
                fault,
                cause: match (fault, envelope) {
                    (false, _) => SHIFT_CAUSE,
                    (true, true) => ENVELOPE_CAUSE,
                    (true, false) => CAPACITY_CAUSE,
                },
                check: match (fault, envelope) {
                    (false, _) => "",
                    (true, true) => ENVELOPE_CHECK,
                    (true, false) => CAPACITY_CHECK,
                },
            }
        })
        .collect()
}

/// What the drift costs on the planned day.
struct Drift {
    envelope_ratio: f64,
    capacity_ratio: f64,
    kwh_per_week: f64,
    cost_per_week: Option<f64>,
    peak_k: f64,
    learned_peak_k: f64,
    gap_cm2: f64,
}

/// The condenser ambient of the planned day: the kitchen; outdoors, the log's outdoor column by
/// hour of day, else the climate file's average day.
fn planned_ambient(model: &RoomModel<'_>, ph: &RoomPhysics, log: &Log) -> Option<[f64; 24]> {
    if !ph.outdoor_condenser {
        return Some([ph.kitchen_k; 24]);
    }
    let mut sum = [0.0; 24];
    let mut n = [0usize; 24];
    for r in &log.readings {
        if let Some(t) = r.outdoor_k {
            let h = ((tod(r.t) / HOUR_S) as usize).min(23);
            sum[h] += t;
            n[h] += 1;
        }
    }
    if n.iter().all(|c| *c > 0) {
        return Some(std::array::from_fn(|h| sum[h] / n[h] as f64));
    }
    model.climate_average_k()
}

fn drift(
    model: &RoomModel<'_>,
    ph: &RoomPhysics,
    ambient: &[f64; 24],
    learned: &Learned,
    last: &Track,
) -> Result<Drift, String> {
    let envelope_ratio = last.envelope.mean / learned.envelope.mean;
    let capacity_ratio = last.capacity.mean / learned.capacity.mean;
    let then = model.planned_day(ambient, 1.0, 1.0)?;
    let now = model.planned_day(ambient, envelope_ratio, capacity_ratio)?;
    let extra_w = (envelope_ratio - 1.0) * ph.ua_kitchen_w_k * (ph.kitchen_k - ph.setpoint_k);
    Ok(Drift {
        envelope_ratio,
        capacity_ratio,
        kwh_per_week: 7.0 * (now.0 - then.0),
        cost_per_week: now.1.zip(then.1).map(|(a, b)| 7.0 * (a - b)),
        peak_k: now.2,
        learned_peak_k: then.2,
        gap_cm2: if extra_w > 0.0 {
            1e4 * model.gap_area_m2(extra_w)?
        } else {
            0.0
        },
    })
}

fn opt_num(x: Option<f64>) -> JsonValue {
    x.map_or(JsonValue::Null, |v| num(round3(v)))
}

fn post_json(p: Post, base: Base) -> JsonValue {
    object(vec![
        ("mean", num(round3(p.mean))),
        ("lo95", num(round3(p.mean - Z95 * p.sd))),
        ("hi95", num(round3(p.mean + Z95 * p.sd))),
        ("vs_learned", num(round3(p.mean / base.mean))),
    ])
}

fn days_json(watched: &Watched) -> JsonValue {
    let learned = watched.learned.as_ref();
    let tracks: BTreeMap<i64, &Track> = watched.tracks.iter().map(|t| (t.day, t)).collect();
    JsonValue::Array(
        watched
            .values
            .iter()
            .map(|d| {
                let mut f = vec![
                    ("date", text(&date_text(d.day))),
                    ("readings", num(d.readings as f64)),
                    ("envelope_ua_w_k", opt_num(d.envelope.map(|v| v.v))),
                    (
                        "envelope_intervals",
                        num(d.envelope.map_or(0, |v| v.n) as f64),
                    ),
                    ("capacity_fraction", opt_num(d.capacity.map(|v| v.v))),
                    ("capacity_events", num(d.capacity.map_or(0, |v| v.n) as f64)),
                    (
                        "learning",
                        JsonValue::Bool(learned.is_some_and(|l| l.days.contains(&d.day))),
                    ),
                ];
                if let Some(r) = d.runtime {
                    f.push(("runtime", num(round3(r))));
                }
                if let (Some(t), Some(l)) = (tracks.get(&d.day), learned) {
                    f.push(("envelope", post_json(t.envelope, l.envelope)));
                    f.push(("capacity", post_json(t.capacity, l.capacity)));
                    f.push((
                        "alarms",
                        JsonValue::Array(t.alarms.iter().map(|(k, _)| text(k.as_str())).collect()),
                    ));
                }
                object(f)
            })
            .collect(),
    )
}

/// What every watch result takes as given.
const ASSUMPTIONS: [&str; 6] = [
    "The defrost schedule of operation.cold_rooms runs on the log's clock.",
    "In the hours with no planned openings the door stays shut between readings; a door column \
     drops the intervals it shows open.",
    "While the air warms across the thermostat band the product gives and takes about as much \
     heat, so the warming rate is the envelope's heat over the room air and structure.",
    "Right after a defrost that shows in the log the refrigeration runs flat out until the room \
     reaches its cut-out.",
    "The learning days are the room as it should be; the alarms measure change from them.",
    "A capacity loss leaves the compressor's draw as it was, so the room runs longer for the \
     same heat.",
];

#[allow(clippy::too_many_lines)]
fn report(
    model: &RoomModel<'_>,
    w: &Watch,
    log: &Log,
    watched: &Watched,
    digests: &[String; 2],
) -> Result<(JsonValue, String), String> {
    let ph = model.physics();
    let (id, kind, fixture) = model.ids();
    let unit = w.log.unit;
    let mut not_computed = Vec::new();
    if watched.counts.events_without_ambient > 0 {
        not_computed.push(format!(
            "capacity on {} events: an outdoor condenser needs coldwatch.log.outdoor_column or \
             operation.cold_rooms.climate covering the log's dates",
            watched.counts.events_without_ambient
        ));
    }
    let last = watched.tracks.last();
    let found = match (&watched.learned, last) {
        (Some(l), Some(t)) => alarms(l, t),
        _ => Vec::new(),
    };
    if watched.learned.is_none() {
        let have = watched
            .values
            .iter()
            .filter(|d| d.envelope.is_some() && d.capacity.is_some())
            .count();
        not_computed.push(format!(
            "tracking: needs {} days with both an envelope and a capacity value to learn the \
             room; the log has {have}",
            w.learn_days
        ));
    }
    let ambient = planned_ambient(model, &ph, log);
    let drift = match (&watched.learned, last, ambient) {
        (Some(l), Some(t), Some(a)) => Some(drift(model, &ph, &a, l, t)?),
        (Some(_), Some(_), None) => {
            not_computed.push(
                "drift cost: an outdoor condenser needs coldwatch.log.outdoor_column or \
                 operation.cold_rooms.climate"
                    .to_owned(),
            );
            None
        }
        _ => None,
    };
    if drift.is_some() && model.currency().is_none() {
        not_computed.push("drift cost in money: needs operation.tariff".to_owned());
    }
    let c = watched.counts;
    let first = log.readings.iter().map(|r| r.t).min().unwrap_or(0);
    let lastt = log.readings.iter().map(|r| r.t).max().unwrap_or(0);
    let mut fields = vec![
        ("schema", text(KITCHEN_COLDWATCH_SCHEMA)),
        ("authority", text(KITCHEN_RUN_AUTHORITY)),
        ("color", text("Estimated")),
        ("basis", text(BASIS)),
        ("model_basis", text(model.basis())),
        ("room_id", text(id)),
        ("kind", text(kind)),
        ("fixture_id", text(fixture)),
        (
            "inputs",
            object(vec![
                ("request_blake3", text(&digests[0])),
                ("log_blake3", text(&digests[1])),
            ]),
        ),
        (
            "log",
            object(vec![
                ("rows", num(log.rows as f64)),
                ("readings", num(log.readings.len() as f64)),
                ("unreadable_rows", num(log.unreadable as f64)),
                ("step_s", num(round3(log.step_s))),
                ("resolution", num(round3(log.quantum_k * unit_per_k(unit)))),
                ("unit", text(unit.label())),
                ("first", text(&utc_text(first))),
                ("last", text(&utc_text(lastt))),
                ("gaps", num(c.gaps as f64)),
                ("clock_went_back", num(c.clock_back as f64)),
                ("door_open_intervals", num(c.door_open as f64)),
                ("envelope_intervals", num(c.envelope as f64)),
                ("capacity_events", num(c.events as f64)),
            ]),
        ),
        (
            "model",
            object(vec![
                ("envelope_ua_w_k", num(round3(ph.ua_kitchen_w_k))),
                ("slab_ua_w_k", num(round3(ph.ua_slab_w_k))),
                ("heat_capacity_kj_k", num(round3(ph.c_j_k / 1e3))),
                ("setpoint_k", num(ph.setpoint_k)),
                ("hold_limit_k", num(ph.hold_limit_k)),
            ]),
        ),
    ];
    fields.push((
        "learned",
        watched.learned.as_ref().map_or(JsonValue::Null, |l| {
            object(vec![
                (
                    "days",
                    JsonValue::Array(l.days.iter().map(|d| text(&date_text(*d))).collect()),
                ),
                ("envelope_ua_w_k", num(round3(l.envelope.mean))),
                ("envelope_sigma", num(round3(l.envelope.sigma))),
                ("capacity_fraction", num(round3(l.capacity.mean))),
                ("capacity_sigma", num(round3(l.capacity.sigma))),
            ])
        }),
    ));
    fields.push(("days", days_json(watched)));
    fields.push((
        "alarms",
        JsonValue::Array(
            found
                .iter()
                .map(|a| {
                    object(vec![
                        ("parameter", text(a.what)),
                        ("tracked_as", text(a.parameter.as_str())),
                        ("since", text(&date_text(a.since))),
                        ("change", num(round3(a.change))),
                        ("fault", JsonValue::Bool(a.fault)),
                        ("likely_cause", text(a.cause)),
                        ("check", text(a.check)),
                    ])
                })
                .collect(),
        ),
    ));
    if let Some(d) = &drift {
        let mut f = vec![
            ("envelope_vs_learned", num(round3(d.envelope_ratio))),
            ("capacity_vs_learned", num(round3(d.capacity_ratio))),
            ("extra_kwh_per_week", num(round3(d.kwh_per_week))),
            ("gasket_gap_equivalent_cm2", num(round3(d.gap_cm2))),
            ("planned_day_peak_k", num(round3(d.peak_k))),
            ("learned_planned_day_peak_k", num(round3(d.learned_peak_k))),
            (
                "above_hold_limit",
                JsonValue::Bool(d.peak_k > ph.hold_limit_k),
            ),
        ];
        if let (Some(cost), Some(cur)) = (d.cost_per_week, model.currency()) {
            f.push(("extra_cost_per_week", num(round3(cost))));
            f.push(("currency", text(cur)));
        }
        fields.push(("drift", object(f)));
    }
    fields.push(("assumptions", strings(ASSUMPTIONS)));
    fields.push((
        "not_computed",
        strings(not_computed.iter().map(String::as_str)),
    ));
    let html = card(
        id,
        unit,
        &ph,
        watched,
        &found,
        drift.as_ref(),
        model.currency(),
        &not_computed,
    );
    Ok((object(fields), html))
}

fn unit_per_k(u: Unit) -> f64 {
    if u == Unit::F { 1.8 } else { 1.0 }
}

#[allow(clippy::too_many_lines)]
fn card(
    id: &str,
    unit: Unit,
    ph: &RoomPhysics,
    watched: &Watched,
    found: &[Alarm],
    drift: Option<&Drift>,
    currency: Option<&str>,
    not_computed: &[String],
) -> String {
    let mut h = String::with_capacity(8 * 1024);
    let id = html_escape(id);
    let deg = |k: f64| format!("{:.1} &deg;{}", unit.from_k(k), unit.label());
    h.push_str("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    h.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    let _ = writeln!(h, "<title>Cold-room watch: {id}</title>");
    let _ = writeln!(h, "<style>{CSS}</style>\n</head>\n<body>\n<main>");
    let _ = writeln!(h, "<header>\n<h1>Cold-room watch: {id}</h1>");
    let _ = writeln!(
        h,
        "<p class=\"authority\">{} &middot; Estimated &middot; {}</p>\n</header>\n<section>",
        html_escape(KITCHEN_RUN_AUTHORITY),
        html_escape(BASIS)
    );
    let Some(learned) = &watched.learned else {
        let _ = writeln!(
            h,
            "<h2>Still learning the room</h2>\n<p>There can be no alarm yet. What is missing:</p>\n<ul>"
        );
        for what in not_computed {
            let _ = writeln!(h, "<li>{}</li>", html_escape(what));
        }
        h.push_str("</ul>\n");
        h.push_str("</section>\n</main>\n</body>\n</html>\n");
        return h;
    };
    let faults: Vec<&Alarm> = found.iter().filter(|a| a.fault).collect();
    if faults.is_empty() {
        let _ = writeln!(
            h,
            "<h2>No drift</h2>\n<p>The room holds what it did over its {} learning days, from {} \
             to {}.</p>",
            learned.days.len(),
            learned
                .days
                .first()
                .map(|d| date_text(*d))
                .unwrap_or_default(),
            learned
                .days
                .last()
                .map(|d| date_text(*d))
                .unwrap_or_default()
        );
    }
    for a in &faults {
        let headline = if a.what == "envelope" {
            format!("Heat leak up {:.0} %", 100.0 * a.change)
        } else {
            format!("Capacity down {:.0} %", -100.0 * a.change)
        };
        let _ = writeln!(
            h,
            "<h2>{headline} since {}</h2>\n<p>Most likely {}.</p>\n<p>Check: {}.</p>",
            date_text(a.since),
            html_escape(a.cause),
            html_escape(a.check)
        );
    }
    for a in found.iter().filter(|a| !a.fault) {
        let _ = writeln!(
            h,
            "<p>The {} moved {:+.0} % since {}: {}.</p>",
            a.what,
            100.0 * a.change,
            date_text(a.since),
            html_escape(a.cause)
        );
    }
    if let Some(d) = drift {
        h.push_str("<h3>What it costs</h3>\n<ul>\n");
        let _ = writeln!(h, "<li>{:+.1} kWh a week.</li>", d.kwh_per_week);
        if let (Some(c), Some(cur)) = (d.cost_per_week, currency) {
            let _ = writeln!(h, "<li>{c:+.2} {} a week.</li>", html_escape(cur));
        }
        if d.gap_cm2 > 0.0 {
            let _ = writeln!(
                h,
                "<li>The extra heat is what a {:.0} cm&sup2; gap at the door would let in.</li>",
                d.gap_cm2
            );
        }
        let _ = writeln!(
            h,
            "<li>On a planned day the room air now peaks at {} ({} when learned; hold limit \
             {}).</li>",
            deg(d.peak_k),
            deg(d.learned_peak_k),
            deg(ph.hold_limit_k)
        );
        h.push_str("</ul>\n");
    }
    let c = watched.counts;
    let _ = writeln!(
        h,
        "<h3>The log</h3>\n<p>{} envelope intervals and {} defrost recoveries read; {} gaps, the \
         clock went back {} times, {} intervals with the door open.</p>",
        c.envelope, c.events, c.gaps, c.clock_back, c.door_open
    );
    h.push_str("<h3>Day by day</h3>\n<div class=\"scroll\"><table>\n");
    h.push_str(
        "<thead><tr><th>day</th><th>envelope vs learned</th><th>capacity vs learned</th>\
         <th>alarm</th></tr></thead>\n<tbody>\n",
    );
    for t in &watched.tracks {
        let alarm: Vec<&str> = t
            .alarms
            .iter()
            .map(|(k, _)| {
                if *k == ENVELOPE {
                    "envelope"
                } else {
                    "capacity"
                }
            })
            .collect();
        let _ = writeln!(
            h,
            "<tr><td>{}</td><td class=\"n\">{:.0} % &plusmn; {:.0}</td><td class=\"n\">{:.0} % \
             &plusmn; {:.0}</td><td>{}</td></tr>",
            date_text(t.day),
            100.0 * t.envelope.mean / learned.envelope.mean,
            100.0 * Z95 * t.envelope.sd / learned.envelope.mean,
            100.0 * t.capacity.mean / learned.capacity.mean,
            100.0 * Z95 * t.capacity.sd / learned.capacity.mean,
            alarm.join(", ")
        );
    }
    h.push_str("</tbody>\n</table></div>\n</section>\n</main>\n</body>\n</html>\n");
    h
}

// ---------------------------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------------------------

/// The model capacity at an interval's condenser ambient, each ambient solved once.
fn capacity_lookup<'m>(
    model: &'m RoomModel<'_>,
    ph: &'m RoomPhysics,
) -> impl FnMut(&Reading, &Reading) -> Result<Option<f64>, String> + 'm {
    let mut solved: BTreeMap<u64, f64> = BTreeMap::new();
    move |r0: &Reading, r1: &Reading| {
        let t_cond = if ph.outdoor_condenser {
            match (r0.outdoor_k, r1.outdoor_k) {
                (Some(a), Some(b)) => Some(0.5 * (a + b)),
                _ => {
                    let day = r0.t.div_euclid(DAY_S);
                    let (_, m, d) = civil(day);
                    model.climate_k(m, d, (tod(r0.t) / HOUR_S) as usize)
                }
            }
        } else {
            Some(ph.kitchen_k)
        };
        let Some(t) = t_cond else {
            return Ok(None);
        };
        if let Some(q) = solved.get(&t.to_bits()) {
            return Ok(Some(*q));
        }
        let q = model.capacity_w(t)?;
        solved.insert(t.to_bits(), q);
        Ok(Some(q))
    }
}

/// Watch the log `log_text` against the request `request_text`; climate files and food cards
/// are found from `dir`. Returns the report and the card.
///
/// # Errors
/// A refusal naming the field or the reason.
pub fn coldwatch_in(
    request_text: &str,
    log_text: &str,
    dir: &Path,
) -> Result<(JsonValue, String), String> {
    let digests = [request_text, log_text].map(|s| hash_bytes(s.as_bytes()).to_string());
    let root = parse_canonical_json(request_text).map_err(|e| format!("request JSON: {e}"))?;
    let JsonValue::Object(top) = &root else {
        return Err("request must be a JSON object".to_owned());
    };
    match top.get("schema") {
        Some(JsonValue::String(s)) if s == KITCHEN_COLDWATCH_REQUEST_SCHEMA => {}
        _ => {
            return Err(format!(
                "request schema must be {KITCHEN_COLDWATCH_REQUEST_SCHEMA:?}"
            ));
        }
    }
    let w = parse_watch(
        top.get("coldwatch")
            .ok_or("request.coldwatch is required")?,
    )?;
    let (assembly, doors, month) = crate::kitchen_run::cold_parts(top, dir)?;
    let model = crate::kitchen_cold::room_model(
        top.get("operation"),
        &assembly,
        &doors,
        month.as_ref(),
        dir,
        &w.room,
    )?;
    let log = parse_log(log_text, &w.log)?;
    let ph = model.physics();
    let (id, kind, _) = model.ids();
    let watched = crate::kitchen_appliance::with_cx(SEED, |cx| {
        let mut capacity_at = capacity_lookup(&model, &ph);
        watch(&log, &w, &ph, (id, kind), &mut capacity_at, cx)
    })?;
    report(&model, &w, &log, &watched, &digests)
}

fn array<'a>(m: &'a BTreeMap<String, JsonValue>, key: &str) -> &'a [JsonValue] {
    match m.get(key) {
        Some(JsonValue::Array(a)) => a,
        _ => &[],
    }
}

/// What the command line says under its first line: each alarm with its likely cause and what to
/// check, then what the log could not give. "0 alarms" alone would read as a healthy room where
/// the watch has not even learned it.
fn findings(report: &BTreeMap<String, JsonValue>) -> String {
    let mut out = String::new();
    for alarm in array(report, "alarms") {
        let JsonValue::Object(a) = alarm else {
            continue;
        };
        let word = |key: &str| str_in(a, key, "alarm").unwrap_or_default();
        let change = match a.get("change") {
            Some(JsonValue::Number(x)) => 100.0 * x,
            _ => continue,
        };
        let _ = writeln!(
            out,
            "alarm: {} {} {:.1} % since {}: {}\n  check: {}",
            word("parameter"),
            if change < 0.0 { "down" } else { "up" },
            change.abs(),
            word("since"),
            escape_text(word("likely_cause")),
            escape_text(word("check"))
        );
    }
    for what in array(report, "not_computed") {
        if let JsonValue::String(what) = what {
            let _ = writeln!(out, "not computed: {}", escape_text(what));
        }
    }
    out
}

/// Run the CLI `frankensim kitchen-coldwatch ...` subcommand.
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
                "Usage:\n  {USAGE}\n\nReads a cold room's temperature log against its model, \
                 tracks its envelope and refrigeration capacity day by day, names the likely \
                 cause of a drift and what it costs, and writes {KITCHEN_COLDWATCH_FILE} and \
                 {KITCHEN_COLDWATCH_HTML}.\n"
            ),
            stderr: String::new(),
        };
    }
    let [request_path, log_path, out_dir] = args else {
        let diag = Diagnostic::new(
            "kitchen-coldwatch",
            "cli-kitchen-coldwatch-usage",
            "arguments do not match `kitchen-coldwatch <request.json> <log.csv> <out_dir>`",
            USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };
    let read = |p: &OsString| read_bounded_utf8(Path::new(p));
    let (request, log) = match (read(request_path), read(log_path)) {
        (Ok(r), Ok(l)) => (r, l),
        (Err(e), _) | (_, Err(e)) => {
            let diag = Diagnostic::new(
                "kitchen-coldwatch",
                "cli-kitchen-coldwatch-input",
                e,
                "pass readable UTF-8 files",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let dir = Path::new(request_path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let (report, html) = match coldwatch_in(&request, &log, dir) {
        Ok(x) => x,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-coldwatch",
                "kitchen-coldwatch-refused",
                e,
                "fix the named field or log column",
            );
            return refusal(
                mode,
                exit::REFUSED,
                &diag,
                Some(("kitchen-coldwatch", "refused", "inputs", None, 1)),
            );
        }
    };
    let payload = match write_canonical_json(&report) {
        Ok(p) => p,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-coldwatch",
                "kitchen-coldwatch-encode",
                e.to_string(),
                "report a bug",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let out_dir = Path::new(out_dir);
    let out_file = out_dir.join(KITCHEN_COLDWATCH_FILE);
    let write = |name: &str, bytes: &[u8]| {
        let part = out_dir.join(format!("{name}.part"));
        fs::write(&part, bytes).and_then(|()| fs::rename(&part, out_dir.join(name)))
    };
    let written = fs::create_dir_all(out_dir)
        .and_then(|()| write(KITCHEN_COLDWATCH_HTML, html.as_bytes()))
        .and_then(|()| write(KITCHEN_COLDWATCH_FILE, payload.as_bytes()));
    if let Err(e) = written {
        let diag = Diagnostic::new(
            "kitchen-coldwatch",
            "cli-kitchen-coldwatch-io",
            format!("cannot write into `{}`: {e}", out_dir.display()),
            "check output directory permissions",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let digest = hash_bytes(payload.as_bytes()).to_string();
    let (n_alarms, found) = match &report {
        JsonValue::Object(m) => (array(m, "alarms").len(), findings(m)),
        _ => (0, String::new()),
    };
    let stdout = match mode {
        OutputMode::Json => {
            let mut s = String::with_capacity(payload.len() + 256);
            s.push_str("{\"schema\":");
            push_json_string(&mut s, RESULT_SCHEMA);
            s.push_str(",\"command\":\"kitchen-coldwatch\",\"status\":\"ok\",\"authority\":");
            push_json_string(&mut s, KITCHEN_RUN_AUTHORITY);
            s.push_str(",\"artifact_path\":");
            push_json_string(&mut s, &out_file.to_string_lossy());
            s.push_str(",\"coldwatch_blake3\":");
            push_json_string(&mut s, &digest);
            s.push_str(",\"coldwatch\":");
            s.push_str(&payload);
            s.push_str("}\n");
            s
        }
        OutputMode::Text => format!(
            "kitchen-coldwatch: {} alarm(s); wrote {} and {} (blake3 {digest})\n{found}",
            n_alarms,
            escape_text(&out_file.to_string_lossy()),
            escape_text(&out_dir.join(KITCHEN_COLDWATCH_HTML).to_string_lossy())
        ),
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

// ---------------------------------------------------------------------------------------------
// Synthetic logs
// ---------------------------------------------------------------------------------------------

/// A room to simulate a temperature log of (see [`synthetic_log`]), on a different model from
/// the watch's: the product is its own thermal mass, the thermostat switches on and off at the
/// band's edges, the evaporator drips before it restarts after a defrost, doors open at random
/// each minute, the outdoor air changes day to day, and the logger adds noise and reads to
/// 0.1 F.
#[derive(Clone, Debug)]
pub struct SyntheticRoom {
    /// The first reading's time, `YYYY-MM-DDTHH:MM:SSZ`.
    pub start_utc: String,
    /// Days logged (after one unlogged day to settle).
    pub days: u32,
    /// Seconds between readings (a multiple of 10).
    pub sample_s: u32,
    /// Room air and structure heat capacity [J/K].
    pub air_c_j_k: f64,
    /// Envelope conductance to the kitchen [W/K].
    pub envelope_ua_w_k: f64,
    /// Conductance to the slab [W/K].
    pub slab_ua_w_k: f64,
    /// Kitchen air [K].
    pub kitchen_k: f64,
    /// Slab [K].
    pub slab_k: f64,
    /// Product heat capacity [J/K].
    pub product_c_j_k: f64,
    /// Product-to-air conductance [W/K].
    pub product_ua_w_k: f64,
    /// Set point [K].
    pub setpoint_k: f64,
    /// Thermostat band [K], centred on the set point.
    pub band_k: f64,
    /// Evaporator fans [W].
    pub fans_w: f64,
    /// Refrigeration capacity at 35 C outdoor [W].
    pub capacity_w_at_35c: f64,
    /// Fraction of capacity lost per kelvin of outdoor air above 35 C.
    pub capacity_loss_per_k: f64,
    /// Defrost start hours.
    pub defrost_starts_h: Vec<f64>,
    /// Defrost length [min].
    pub defrost_minutes: f64,
    /// Defrost heater's heat to the room [W] (0 for an off-cycle defrost).
    pub defrost_heater_w: f64,
    /// Seconds the evaporator drips after a defrost before it restarts.
    pub drip_s: f64,
    /// Door openings in each hour of the day.
    pub openings_by_hour: [f64; 24],
    /// Seconds one opening lasts.
    pub open_s: f64,
    /// Heat through the open door per kelvin [W/K].
    pub door_w_k: f64,
    /// Mean outdoor air [K].
    pub outdoor_mean_k: f64,
    /// Day-to-day range of the outdoor daily mean [K].
    pub outdoor_spread_k: f64,
}

impl SyntheticRoom {
    /// A 14 x 16 ft walk-in cooler (46.85 m^3, R 4.93 panels, 250 kJ/K of structure) held at
    /// 37 F with 450 kg of product, four 30-minute off-cycle defrosts a day, a roof condenser
    /// of 4.2 kW at 35 C, and doors opened from 05:00 to 22:00 (24 an hour at the morning
    /// delivery); the outdoor air averages 25 C, logged every five minutes for `days`.
    #[must_use]
    pub fn walk_in_cooler(start_utc: &str, days: u32) -> Self {
        let mut openings = [0.0; 24];
        for (a, b, n) in [
            (5, 6, 6.0),
            (6, 11, 24.0),
            (11, 14, 14.0),
            (14, 17, 18.0),
            (17, 20, 10.0),
            (20, 22, 4.0),
        ] {
            for slot in &mut openings[a..b] {
                *slot = n;
            }
        }
        Self {
            start_utc: start_utc.to_owned(),
            days,
            sample_s: 300,
            air_c_j_k: 310e3,
            envelope_ua_w_k: 13.27,
            slab_ua_w_k: 4.22,
            kitchen_k: 295.15,
            slab_k: 291.15,
            product_c_j_k: 450.0 * 3_500.0,
            product_ua_w_k: 90.0,
            setpoint_k: 276.15,
            band_k: 1.5,
            fans_w: 150.0,
            capacity_w_at_35c: 4_200.0,
            capacity_loss_per_k: 0.012,
            defrost_starts_h: vec![2.0, 8.0, 14.0, 20.0],
            defrost_minutes: 30.0,
            defrost_heater_w: 0.0,
            drip_s: 120.0,
            openings_by_hour: openings,
            open_s: 12.0,
            door_w_k: 300.0,
            outdoor_mean_k: 298.15,
            outdoor_spread_k: 8.0,
        }
    }
}

/// Faults planted in a synthetic log.
#[derive(Clone, Copy, Debug, Default)]
pub struct Faults {
    /// From this day, capacity times this factor.
    pub capacity: Option<(u32, f64)>,
    /// From this day, envelope conductance times this factor.
    pub envelope: Option<(u32, f64)>,
    /// Drop one reading in this many, at random.
    pub drop_one_in: Option<u32>,
    /// Blank one temperature in this many, at random.
    pub blank_one_in: Option<u32>,
    /// On this day at 03:00 the logger's clock goes back an hour.
    pub clock_back_day: Option<u32>,
}

/// A deterministic generator (`SplitMix64`).
struct Mix(u64);

impl Mix {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Outdoor air over the day about its daily mean [K], hour by hour (coolest before dawn,
/// warmest mid-afternoon).
const DIURNAL_K: [f64; 25] = [
    -4.6, -5.3, -5.8, -6.0, -5.8, -5.3, -4.4, -3.2, -1.8, -0.3, 1.2, 2.6, 3.9, 4.9, 5.6, 6.0, 5.8,
    5.1, 4.0, 2.6, 1.1, -0.5, -1.9, -3.4, -4.6,
];

/// A temperature log of `room` with `faults`, as CSV with columns `time`, `box_f`, `door`,
/// `amps` and `outdoor_f`.
///
/// # Errors
/// A malformed start time or a sampling step that is not a positive multiple of 10 s.
#[allow(clippy::too_many_lines)]
pub fn synthetic_log(room: &SyntheticRoom, faults: &Faults, seed: u64) -> Result<String, String> {
    const DT: f64 = 10.0;
    let start = clock_s(&room.start_utc).ok_or("start_utc must read YYYY-MM-DDTHH:MM:SSZ")?;
    if room.sample_s == 0 || room.sample_s % 10 != 0 {
        return Err("sample_s must be a positive multiple of 10".to_owned());
    }
    let mut rng = Mix(seed);
    let means: Vec<f64> = (0..=room.days)
        .map(|_| room.outdoor_mean_k + room.outdoor_spread_k * (rng.uniform() - 0.5))
        .collect();
    let (mut t_air, mut t_prod) = (room.setpoint_k, room.setpoint_k);
    let (mut on, mut was_defrost) = (false, false);
    let (mut drip_left, mut door_left) = (0.0_f64, 0.0_f64);
    let steps = (86_400.0 / DT) as u64;
    let every = u64::from(room.sample_s) / 10;
    let mut out = String::from("time,box_f,door,amps,outdoor_f\n");
    let f = |k: f64| (k - 273.15) * 1.8 + 32.0;
    for day in 0..=room.days {
        let logged = day >= 1;
        let d = day.saturating_sub(1);
        let cap_f = match faults.capacity {
            Some((from, x)) if logged && d >= from => x,
            _ => 1.0,
        };
        let env_f = match faults.envelope {
            Some((from, x)) if logged && d >= from => x,
            _ => 1.0,
        };
        for n in 0..steps {
            let tod_s = n as f64 * DT;
            let hour = (tod_s / HOUR_S) as usize;
            let frac = tod_s / HOUR_S - hour as f64;
            let t_out =
                means[day as usize] + DIURNAL_K[hour] * (1.0 - frac) + DIURNAL_K[hour + 1] * frac;
            let defrost = room
                .defrost_starts_h
                .iter()
                .any(|h| (tod_s - h * HOUR_S).rem_euclid(86_400.0) < room.defrost_minutes * 60.0);
            if was_defrost && !defrost {
                drip_left = room.drip_s;
            }
            was_defrost = defrost;
            let (fans, heater) = if defrost {
                on = false;
                (
                    if room.defrost_heater_w > 0.0 {
                        0.0
                    } else {
                        room.fans_w
                    },
                    room.defrost_heater_w,
                )
            } else if drip_left > 0.0 {
                on = false;
                drip_left -= DT;
                (0.0, 0.0)
            } else {
                if t_air >= room.setpoint_k + 0.5 * room.band_k {
                    on = true;
                } else if t_air <= room.setpoint_k - 0.5 * room.band_k {
                    on = false;
                }
                (room.fans_w, 0.0)
            };
            if n % 6 == 0 && door_left <= 0.0 && rng.uniform() < room.openings_by_hour[hour] / 60.0
            {
                door_left = room.open_s;
            }
            if logged && n % every == 0 {
                let t = start + i64::from(d) * DAY_S + tod_s as i64;
                let back = faults
                    .clock_back_day
                    .is_some_and(|b| t >= start + i64::from(b) * DAY_S + 3 * 3_600);
                let dropped = faults
                    .drop_one_in
                    .is_some_and(|k| rng.uniform() < 1.0 / f64::from(k));
                let blank = faults
                    .blank_one_in
                    .is_some_and(|k| rng.uniform() < 1.0 / f64::from(k));
                let noise = (rng.uniform() + rng.uniform() + rng.uniform() - 1.5) * 0.2;
                let amps = if on {
                    6.5 + 0.4 * (rng.uniform() - 0.5)
                } else {
                    0.2
                };
                if !dropped {
                    let temp = if blank {
                        String::new()
                    } else {
                        format!("{:.1}", ((f(t_air) + noise) * 10.0).round() / 10.0)
                    };
                    let _ = writeln!(
                        out,
                        "{},{temp},{},{amps:.2},{:.1}",
                        utc_text(if back { t - 3_600 } else { t }),
                        u8::from(door_left > 0.0),
                        f(t_out)
                    );
                }
            }
            let door_w = if door_left > 0.0 {
                room.door_w_k * (room.kitchen_k - t_air)
            } else {
                0.0
            };
            door_left -= DT;
            let q = if on {
                room.capacity_w_at_35c * (1.0 - room.capacity_loss_per_k * (t_out - 308.15)) * cap_f
            } else {
                0.0
            };
            let to_prod = room.product_ua_w_k * (t_air - t_prod);
            let gain = room.envelope_ua_w_k * env_f * (room.kitchen_k - t_air)
                + room.slab_ua_w_k * (room.slab_k - t_air)
                + fans
                + heater
                + door_w
                - q
                - to_prod;
            t_air += gain * DT / room.air_c_j_k;
            t_prod += to_prod * DT / room.product_c_j_k;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Thirty days of the walk-in cooler, its quiet hours 22:00 to 05:00.
    fn cooler() -> SyntheticRoom {
        SyntheticRoom::walk_in_cooler("2026-06-01T00:00:00Z", 30)
    }

    /// The watch's view of the same room: air and structure only, the panels' conductance.
    fn physics(room: &SyntheticRoom) -> RoomPhysics {
        let mut quiet_hours = [false; 24];
        for (q, n) in quiet_hours.iter_mut().zip(&room.openings_by_hour) {
            *q = *n == 0.0;
        }
        RoomPhysics {
            c_j_k: room.air_c_j_k,
            ua_kitchen_w_k: 13.27,
            ua_slab_w_k: room.slab_ua_w_k,
            kitchen_k: room.kitchen_k,
            slab_k: room.slab_k,
            setpoint_k: room.setpoint_k,
            band_k: room.band_k,
            hold_limit_k: 278.15,
            fans_w: room.fans_w,
            defrost_starts_h: room.defrost_starts_h.clone(),
            defrost_minutes: room.defrost_minutes,
            quiet_hours,
            outdoor_condenser: true,
        }
    }

    fn spec(current: bool) -> Watch {
        Watch {
            room: "wi-cooler".to_owned(),
            log: LogSpec {
                time: "time".to_owned(),
                temp: "box_f".to_owned(),
                unit: Unit::F,
                door: Some("door".to_owned()),
                amps: current.then(|| ("amps".to_owned(), 2.0)),
                outdoor: Some("outdoor_f".to_owned()),
            },
            learn_days: 7,
            alarm_sigma: 4.0,
            alarm_days: 3,
            min_intervals: 10,
        }
    }

    /// Watch a synthetic log with a capacity model that is not the truth's (4000 W at 35 C,
    /// 1 % a kelvin).
    fn watched(room: &SyntheticRoom, faults: &Faults, seed: u64, current: bool) -> (Log, Watched) {
        let text = synthetic_log(room, faults, seed).expect("synthetic log");
        let w = spec(current);
        let log = parse_log(&text, &w.log).expect("log");
        let ph = physics(room);
        let out = crate::kitchen_appliance::with_cx(SEED, |cx| {
            let mut capacity_at = |r0: &Reading, r1: &Reading| -> Result<Option<f64>, String> {
                Ok(r0
                    .outdoor_k
                    .zip(r1.outdoor_k)
                    .map(|(a, b)| 4_000.0 * (1.0 - 0.01 * (0.5 * (a + b) - 308.15))))
            };
            watch(
                &log,
                &w,
                &ph,
                ("wi-cooler", "walk-in"),
                &mut capacity_at,
                cx,
            )
        })
        .expect("watch");
        (log, out)
    }

    /// The day each parameter's alarm rose, counted from the log's first day.
    fn raised(w: &Watched) -> (Option<i64>, Option<i64>) {
        let first = w.values.first().map_or(0, |d| d.day);
        let last = w.tracks.last().expect("tracks");
        let at = |k| {
            last.alarms
                .iter()
                .find(|(p, _)| *p == k)
                .map(|(_, d)| d - first)
        };
        (at(ENVELOPE), at(CAPACITY))
    }

    #[test]
    fn clock_times_read_both_ways_and_refuse_nonsense() {
        let t = clock_s("2026-03-01T02:05:00Z").expect("iso");
        assert_eq!(clock_s("2026-03-01 02:05"), Some(t));
        assert_eq!(clock_s("\"2026-03-01 02:05:00\""), Some(t));
        assert_eq!(utc_text(t), "2026-03-01T02:05:00Z");
        assert_eq!(date_text(t.div_euclid(DAY_S)), "2026-03-01");
        for bad in [
            "2026-02-29T00:00:00Z",
            "2026-13-01 00:00",
            "1969-12-31 23:59",
            "2026-03-01T24:00",
            "2026-03-01",
            "yesterday",
            "2026-03-01T-1:00",
        ] {
            assert_eq!(clock_s(bad), None, "{bad}");
        }
        assert_eq!(
            clock_s("2028-02-29 12:00").map(utc_text).as_deref(),
            Some("2028-02-29T12:00:00Z")
        );
    }

    #[test]
    fn a_planted_capacity_drop_is_caught_within_three_days_and_named() {
        let faults = Faults {
            capacity: Some((10, 0.6)),
            ..Faults::default()
        };
        for current in [false, true] {
            let (_, w) = watched(&cooler(), &faults, 7, current);
            let (env, cap) = raised(&w);
            let cap = cap.expect("capacity alarm");
            assert!((10..=12).contains(&cap), "capacity alarm on day {cap}");
            assert_eq!(env, None, "no envelope alarm");
            let (l, last) = (
                w.learned.as_ref().expect("learned"),
                w.tracks.last().expect("t"),
            );
            let found = alarms(l, last);
            assert_eq!(found.len(), 1);
            assert!(found[0].fault && found[0].what == "capacity" && found[0].change < -0.2);
            assert!(found[0].cause.contains("iced evaporator coil"));
        }
    }

    /// Without its outdoor column a log can lose the alarm that a failing compressor raises, so a
    /// misspelt one is refused and never taken for an absent one.
    #[test]
    fn a_name_the_watch_does_not_read_is_refused() {
        let text = r#"{"alarm_days":3,"alarm_sigma":4,"learn_days":7,
            "log":{"compressor_amps_column":"amps","compressor_on_amps":2,"door_column":"door",
                   "outdoor_column":"outdoor_f","temperature_column":"box_f",
                   "timestamp_column":"time","unit":"F"},
            "min_intervals_per_day":10,"room":"wi-cooler"}"#;
        let read = |text: &str| parse_watch(&parse_canonical_json(text).expect("JSON"));
        let watch = read(text).expect("every name is read");
        assert_eq!(watch.log.outdoor.as_deref(), Some("outdoor_f"));
        for (name, misspelt) in [
            ("outdoor_column", "outdoor_columns"),
            ("door_column", "doors_column"),
            ("alarm_days", "alarm_day"),
        ] {
            let e = read(&text.replace(&format!("\"{name}\""), &format!("\"{misspelt}\"")))
                .err()
                .expect(misspelt);
            assert!(e.contains(misspelt) && e.contains(name), "{e}");
        }
    }

    #[test]
    fn thirty_clean_days_raise_no_alarm() {
        for seed in [3, 7, 11, 19, 23] {
            let (_, w) = watched(&cooler(), &Faults::default(), seed, false);
            assert_eq!(raised(&w), (None, None), "seed {seed}");
            let l = w.learned.as_ref().expect("learned");
            // The envelope the log learns is the truth's to within a fifth.
            assert!((l.envelope.mean / 13.27 - 1.0).abs() < 0.2, "{l:?}");
        }
    }

    #[test]
    fn a_leaking_gasket_shows_in_the_envelope_not_the_capacity() {
        let faults = Faults {
            envelope: Some((10, 1.5)),
            ..Faults::default()
        };
        let (_, w) = watched(&cooler(), &faults, 7, false);
        let (env, cap) = raised(&w);
        assert!(env.is_some_and(|d| (10..=12).contains(&d)), "{env:?}");
        assert_eq!(cap, None);
        let found = alarms(w.learned.as_ref().expect("l"), w.tracks.last().expect("t"));
        assert!(found[0].fault && found[0].what == "envelope" && found[0].change > 0.2);
    }

    #[test]
    fn missing_readings_and_a_clock_jump_are_counted_and_raise_nothing() {
        let faults = Faults {
            drop_one_in: Some(10),
            blank_one_in: Some(50),
            clock_back_day: Some(15),
            ..Faults::default()
        };
        let (log, w) = watched(&cooler(), &faults, 7, false);
        assert!(log.unreadable > 0 && w.counts.gaps > 0 && w.counts.clock_back == 1);
        assert_eq!(raised(&w), (None, None));
        let planted = Faults {
            capacity: Some((10, 0.6)),
            ..faults
        };
        let (_, w) = watched(&cooler(), &planted, 7, false);
        assert!(raised(&w).1.is_some_and(|d| d <= 14));
    }

    #[test]
    fn runs_are_deterministic() {
        let faults = Faults {
            capacity: Some((10, 0.7)),
            ..Faults::default()
        };
        let a = watched(&cooler(), &faults, 5, true).1;
        let b = watched(&cooler(), &faults, 5, true).1;
        assert_eq!(a, b);
        assert_eq!(
            synthetic_log(&cooler(), &faults, 5),
            synthetic_log(&cooler(), &faults, 5)
        );
    }

    #[test]
    fn a_log_missing_its_columns_or_its_quiet_hours_is_refused() {
        let w = spec(false);
        let e = parse_log("time,temp\n2026-06-01 00:00,37.0\n", &w.log).expect_err("column");
        assert!(e.contains("\"box_f\""), "{e}");
        let text = synthetic_log(
            &SyntheticRoom {
                days: 2,
                ..cooler()
            },
            &Faults::default(),
            1,
        )
        .expect("log");
        let log = parse_log(&text, &w.log).expect("log");
        let mut ph = physics(&cooler());
        ph.quiet_hours = [false; 24];
        let e = crate::kitchen_appliance::with_cx(SEED, |cx| {
            watch(
                &log,
                &w,
                &ph,
                ("wi-cooler", "walk-in"),
                &mut |_: &Reading, _: &Reading| -> Result<Option<f64>, String> { Ok(None) },
                cx,
            )
        })
        .expect_err("no quiet hours");
        assert!(e.contains("no hour without openings"), "{e}");
    }
}
