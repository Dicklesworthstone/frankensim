//! Pan-cooling grades against a published school-kitchen study, computed from the kitchen
//! cooling model (`operation.cooling`, `fs_cli::kitchen_cooling`).
//!
//! The study (Food Protection Trends 33(1):27-31, 2013) cooled a meatless tomato sauce in
//! uncovered 12 x 20 in stainless pans, 2 in (5.1 cm) and 3 in (7.6 cm) deep, three ways: in a
//! walk-in freezer at -17.8 C, in a walk-in refrigerator at 3.9 C, and in an ice-water bath (7.6 L
//! of ice and 3.8 L of water in an insert pan under the hot pan, never topped up) set in the
//! refrigerator. A thermistor at mid-depth in the pan's centre logged every minute, and the
//! paper's Table 2 gives the mean and standard deviation, over three replicates, of the times from
//! its crossing of 57.2 C to 21.1 C and to 5 C. The brand-free reference is
//! `data/kitchens/references/fpt-2013-pan-cooling/fpt2013-tomato-sauce-pans.json`.
//!
//! Each case runs the model's pan alone in its medium: the card `sauce-marinara-tomato` as a
//! one-sided slab through the sauce's depth, its floor cooled through the pan by the room's air (or
//! the bath's water) and its top by the room's air, with evaporation. The freezer and refrigerator
//! are `held_air` devices at the paper's room temperatures (doors shut, at most four pans in a
//! large room); the bath is an `ice_bath` in the paper's insert pan, in the refrigerator's air. The
//! paper does not say how hot the sauce went into the pans, so it goes in at 85 C, and each case's
//! clock starts, as the study's did, when the model's probe crosses 57.2 C.
//!
//! Nothing in the paper gives the air speed past the pans (the walk-ins' fans, shelving and stock
//! set it). It is calibrated on the 2 in cases only (golden-section search for the least squared
//! probe error at their measured times), and the three 3 in cases are locked holdouts: a different
//! load, deeper sauce in deeper inserts, the same rooms. The holdout manifest marks them
//! `unseen_menu` because the paper has one publication date. The study has two rooms: the ice bath
//! is an insert pan in the walk-in refrigerator. One speed is fitted on all three 2 in cases and
//! the freezer keeps it; the refrigerator room's own speed, fitted on its bare 2 in pan and its 2
//! in ice bath, is adopted only under a residual rule on those 2 in cases (frankensim-jm0o9.2.12).
//!
//! The graded observable is the probe's temperature at the measured crossing times. Rulers:
//! strict, each time's replicate standard deviation turned into kelvin by the cooling rate there;
//! loose, that standard deviation and 10% of the time in quadrature (another day's walk-in). The
//! rate at a crossing is Newton's law through the paper's own times: each stage's time constant
//! from its two temperatures' excess over the room air, times the crossing temperature's excess.
//! Both rulers are over sqrt(3) for the three-point RMSE.
//!
//! As in the other grade tests, a committed request (`requests/<id>.request.json`) must match what
//! the model computes now, number for number (relative 1e-9), and the committed receipts in
//! `data/kitchens/grades/<family>/receipt.jsonl` are `kitchengrade grade` runs over those files.
//! For every holdout request missing or stale the test prints the request it would write, between
//! `--- BEGIN` and `--- END` lines, and a stale one fails the test once all have been rendered
//! (`cargo test -p fs-cli --test kitchen_cooling_grade -- --nocapture`).

mod kitchen_grade_pin;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use fs_cli::kitchen_cooling::{ASSUMPTIONS, Ambient, PanTrace, pan_trace};
use fs_scenario::kitchen::{JsonValue, assert_wire_oem_clean, parse_canonical_json};

/// KQ0 conservation ceiling used by every kitchen grade.
const KQ0_LIMIT: f64 = 1.0e-9;
const FAMILY: &str = "cold-chain-walkins-blast-chillers-and-ice-machines";
const REFERENCE_DIR: &str = "data/kitchens/references/fpt-2013-pan-cooling";
const REFERENCE_FILE: &str = "fpt2013-tomato-sauce-pans.json";
const ZERO_C_K: f64 = 273.15;
/// The Food Code's cooling temperatures [C].
const START_C: f64 = 57.2;
const STAGE1_C: f64 = 21.1;
const END_C: f64 = 5.0;
/// The sauce's temperature going into its pan [C]: a kettle's simmer less the portioning
/// (assumed; the paper does not give it).
const KETTLE_C: f64 = 85.0;
/// The rooms' relative humidity (assumed; at these air temperatures the sauce's evaporation
/// hardly depends on it).
const ROOM_RH: f64 = 0.8;
/// Cubed ice heaped in a measure [kg/L] (assumed: about 60% ice by volume).
const ICE_BULK_KG_L: f64 = 0.55;
/// Tap water [kg/L].
const WATER_KG_L: f64 = 1.0;
/// Polished stainless pans and inserts, and the sauce's top.
const PAN_EMISSIVITY: f64 = 0.17;
const FOOD_EMISSIVITY: f64 = 0.95;
const N_CELLS: f64 = 16.0;
/// The logger's interval and the model's step [s].
const STEP_S: f64 = 60.0;
const LOOSE_FRACTION: f64 = 0.10;
/// The kitchen outside the rooms (no device here sees it) [C], and the air pressure (the site is
/// not given: standard sea level) [Pa].
const KITCHEN_C: f64 = 22.0;
const P_PA: f64 = 101_325.0;
/// The calibration's air-speed bracket and tolerance [m/s]; the result is kept to 1 mm/s.
const SPEED_LO: f64 = 0.02;
const SPEED_HI: f64 = 3.0;
const SPEED_TOL: f64 = 0.002;
/// The nulls' film coefficient over the sauce's top and floor [W/(m^2 K)]: the handbook still-air
/// film with radiation.
const NULL_H_W_M2_K: f64 = 10.0;
const INCH_M: f64 = 0.0254;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn c_to_k(c: f64) -> f64 {
    c + ZERO_C_K
}

// ---------------------------------------------------------------------------------------------
// Reading the brand-free reference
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

fn numbers<const N: usize>(v: &JsonValue) -> [f64; N] {
    match v {
        JsonValue::Array(xs) if xs.len() == N => {
            let mut out = [0.0; N];
            for (slot, x) in out.iter_mut().zip(xs) {
                let JsonValue::Number(x) = x else {
                    panic!("reference holds a non-number in {v:?}")
                };
                *slot = *x;
            }
            out
        }
        other => panic!("reference: not {N} numbers: {other:?}"),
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

#[derive(Clone, Copy, Debug, PartialEq)]
enum Method {
    Freezer,
    IceBath,
    Refrigerator,
}

/// One row of the paper's Table 2: times from 57.2 C [s] and their replicate SDs.
#[derive(Clone, Debug)]
struct Case {
    id: String,
    depth_cm: f64,
    method: Method,
    t1_s: f64,
    sd1_s: f64,
    t2_s: f64,
    sd2_s: f64,
}

impl Case {
    fn depth_m(&self) -> f64 {
        0.01 * self.depth_cm
    }

    /// A 2 in cut is a 2 in case; the calibration set.
    fn calibration(&self) -> bool {
        self.depth_cm < 6.0
    }

    /// The room whose air the case's pan sits in: the ice bath is an insert pan inside the walk-in
    /// refrigerator, so the study has two rooms, not three.
    fn room(&self) -> Room {
        match self.method {
            Method::Freezer => Room::Freezer,
            Method::Refrigerator | Method::IceBath => Room::Refrigerator,
        }
    }
}

/// The study's two walk-in rooms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Room {
    Freezer,
    Refrigerator,
}

impl Room {
    fn id(self) -> &'static str {
        match self {
            Room::Freezer => "freezer",
            Room::Refrigerator => "refrigerator",
        }
    }
}

struct Study {
    raw: JsonValue,
    issued: String,
    product: String,
    card: String,
    fridge_k: f64,
    freezer_k: f64,
    footprint_m: [f64; 2],
    ice_kg: f64,
    water_kg: f64,
    cases: Vec<Case>,
}

impl Study {
    /// The insert pan under `case`'s sauce [m].
    fn insert_m(&self, case: &Case) -> [f64; 3] {
        let JsonValue::Object(m) = at(&self.raw, "ice_bath.insert_cm") else {
            panic!("reference ice_bath.insert_cm is not an object")
        };
        let cm: [f64; 3] = numbers(
            m.get(&format!("{}", case.depth_cm))
                .unwrap_or_else(|| panic!("no insert for {} cm", case.depth_cm)),
        );
        cm.map(|x| 0.01 * x)
    }

    /// The air (or water) the sauce first sheds its heat to [K].
    fn medium_k(&self, case: &Case) -> f64 {
        match case.method {
            Method::Freezer => self.freezer_k,
            Method::Refrigerator => self.fridge_k,
            Method::IceBath => ZERO_C_K,
        }
    }

    /// The room the case cools in [K].
    fn room_k(&self, case: &Case) -> f64 {
        match case.method {
            Method::Freezer => self.freezer_k,
            Method::Refrigerator | Method::IceBath => self.fridge_k,
        }
    }
}

fn load_study() -> Study {
    let path = repo_root().join(REFERENCE_DIR).join(REFERENCE_FILE);
    let raw = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let raw = parse_canonical_json(&raw).expect("reference is JSON");
    assert_eq!(text(&raw, "schema"), "frankensim-kitchen-reference-v1");
    assert_eq!(text(&raw, "family"), FAMILY);
    let JsonValue::Array(rows) = at(&raw, "cases") else {
        panic!("reference cases is not an array")
    };
    let cases = rows
        .iter()
        .map(|c| Case {
            id: text(c, "id").to_owned(),
            depth_cm: num(c, "depth_cm"),
            method: match text(c, "method") {
                "walk-in freezer" => Method::Freezer,
                "walk-in refrigerator" => Method::Refrigerator,
                "ice bath, walk-in refrigerator" => Method::IceBath,
                other => panic!("unknown method {other:?}"),
            },
            t1_s: 60.0 * num(c, "stage1_min"),
            sd1_s: 60.0 * num(c, "stage1_sd_min"),
            t2_s: 60.0 * num(c, "total_min"),
            sd2_s: 60.0 * num(c, "total_sd_min"),
        })
        .collect();
    let footprint_cm: [f64; 2] = numbers(at(&raw, "pan.footprint_cm"));
    Study {
        issued: text(&raw, "source.issued").to_owned(),
        product: text(&raw, "product.name").to_owned(),
        card: text(&raw, "product.card").to_owned(),
        fridge_k: c_to_k(num(&raw, "rooms.walkin_refrigerator_c")),
        freezer_k: c_to_k(num(&raw, "rooms.walkin_freezer_c")),
        footprint_m: footprint_cm.map(|x| 0.01 * x),
        ice_kg: ICE_BULK_KG_L * num(&raw, "ice_bath.ice_l"),
        water_kg: WATER_KG_L * num(&raw, "ice_bath.water_l"),
        cases,
        raw,
    }
}

// ---------------------------------------------------------------------------------------------
// Running the model
// ---------------------------------------------------------------------------------------------

fn n(x: f64) -> JsonValue {
    JsonValue::Number(x)
}

fn st(x: &str) -> JsonValue {
    JsonValue::String(x.to_owned())
}

fn obj(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

fn list(xs: &[f64]) -> JsonValue {
    JsonValue::Array(xs.iter().map(|x| n(*x)).collect())
}

/// The counter pan that holds the sauce and nests in the paper's insert (assumed; uncovered, its
/// height above the sauce changes nothing): 2.5 in for 2 in of sauce, 4 in for 3 in.
fn pan_depth_m(case: &Case) -> f64 {
    if case.calibration() {
        2.5 * INCH_M
    } else {
        4.0 * INCH_M
    }
}

/// The `operation.cooling` object of one case: one product, one pan, one device.
fn cooling(study: &Study, case: &Case, speed_m_s: f64, kettle_c: f64) -> JsonValue {
    let device = match case.method {
        Method::Freezer | Method::Refrigerator => obj(vec![
            ("id", st("room")),
            ("kind", st("held_air")),
            ("air_k", n(study.room_k(case))),
            ("air_rh", n(ROOM_RH)),
            ("air_speed_m_s", n(speed_m_s)),
        ]),
        Method::IceBath => obj(vec![
            ("id", st("room")),
            ("kind", st("ice_bath")),
            ("ice_kg", n(study.ice_kg)),
            ("water_kg", n(study.water_kg)),
            ("insert_m", list(&study.insert_m(case))),
            ("insert_emissivity", n(PAN_EMISSIVITY)),
            ("around_k", n(study.fridge_k)),
            ("around_rh", n(ROOM_RH)),
            ("air_speed_m_s", n(speed_m_s)),
        ]),
    };
    obj(vec![
        ("step_s", n(STEP_S)),
        ("horizon_h", n((case.t2_s / 3_600.0 + 4.0).ceil())),
        ("start_h", n(0.0)),
        ("food_emissivity", n(FOOD_EMISSIVITY)),
        (
            "rule",
            obj(vec![
                ("start_k", n(c_to_k(START_C))),
                ("stage1_k", n(c_to_k(STAGE1_C))),
                ("stage1_h", n(2.0)),
                ("end_k", n(c_to_k(END_C))),
                ("total_h", n(6.0)),
            ]),
        ),
        (
            "products",
            JsonValue::Array(vec![obj(vec![
                ("id", st("sauce")),
                ("card", st(&study.card)),
                ("family", st("plant-tissue")),
                ("n_cells", n(N_CELLS)),
                ("t0_k", n(c_to_k(kettle_c))),
            ])]),
        ),
        (
            "containers",
            JsonValue::Array(vec![obj(vec![
                ("id", st("pan")),
                ("footprint_m", list(&study.footprint_m)),
                ("pan_depth_m", n(pan_depth_m(case))),
                ("food_depth_m", n(case.depth_m())),
                ("emissivity", n(PAN_EMISSIVITY)),
            ])]),
        ),
        ("devices", JsonValue::Array(vec![device])),
    ])
}

/// The first time at or after `from_s` the probe falls to `k`, by linear interpolation.
fn crossing(tr: &PanTrace, k: f64, from_s: f64) -> Option<f64> {
    tr.t_s
        .windows(2)
        .zip(tr.core_k.windows(2))
        .find_map(|(t, c)| {
            if t[1] >= from_s && c[0] > k && c[1] <= k {
                Some(t[0] + (t[1] - t[0]) * (c[0] - k) / (c[0] - c[1]))
            } else {
                None
            }
        })
}

/// The probe at time `t_s`, by linear interpolation; `None` past the trace.
fn probe_at(tr: &PanTrace, t_s: f64) -> Option<f64> {
    let i = tr.t_s.partition_point(|&x| x < t_s);
    if i == 0 {
        return tr.core_k.first().copied();
    }
    if i >= tr.t_s.len() {
        return None;
    }
    let (t0, t1) = (tr.t_s[i - 1], tr.t_s[i]);
    Some(tr.core_k[i - 1] + (tr.core_k[i] - tr.core_k[i - 1]) * (t_s - t0) / (t1 - t0))
}

/// One case run: the trace, its clock's zero (the probe at 57.2 C) and the probe at zero and at
/// the measured times; the model's own crossing times from zero.
struct Run {
    trace: PanTrace,
    zero_s: f64,
    at_k: [f64; 3],
    cross_s: [Option<f64>; 2],
}

fn run(study: &Study, case: &Case, speed_m_s: f64, kettle_c: f64) -> Run {
    let dir = repo_root().join(REFERENCE_DIR);
    let ambient = Ambient {
        t_k: c_to_k(KITCHEN_C),
        rh: 0.5,
        p_pa: P_PA,
    };
    let trace = pan_trace(
        &cooling(study, case, speed_m_s, kettle_c),
        "sauce",
        "pan",
        "room",
        ambient,
        &dir,
    )
    .unwrap_or_else(|e| panic!("{}: {e}", case.id));
    let zero_s = crossing(&trace, c_to_k(START_C), 0.0)
        .unwrap_or_else(|| panic!("{}: the probe never reached {START_C} C", case.id));
    let at = |t: f64| {
        probe_at(&trace, zero_s + t)
            .unwrap_or_else(|| panic!("{}: the run ends before {t} s", case.id))
    };
    let since = |k: f64| crossing(&trace, k, zero_s).map(|t| t - zero_s);
    Run {
        at_k: [at(0.0), at(case.t1_s), at(case.t2_s)],
        cross_s: [since(c_to_k(STAGE1_C)), since(c_to_k(END_C))],
        zero_s,
        trace,
    }
}

fn squared_error(run: &Run) -> f64 {
    (run.at_k[1] - c_to_k(STAGE1_C)).powi(2) + (run.at_k[2] - c_to_k(END_C)).powi(2)
}

/// The air speed past the pans [m/s] that gives `cases` the least squared probe error at their
/// measured times, by golden-section search over the bracket, kept to 1 mm/s. Only 2 in
/// calibration cases may reach it: a 3 in holdout panics, naming its id.
fn fit_speed(study: &Study, cases: &[&Case]) -> f64 {
    for c in cases {
        assert!(
            c.calibration(),
            "{} is not a 2 in calibration case: the 3 in cases are holdouts",
            c.id
        );
    }
    let cost = |u: f64| -> f64 {
        cases
            .iter()
            .map(|c| squared_error(&run(study, c, u, KETTLE_C)))
            .sum()
    };
    let g = 0.5 * (5f64.sqrt() - 1.0);
    let (mut a, mut b) = (SPEED_LO, SPEED_HI);
    let (mut x1, mut x2) = (b - g * (b - a), a + g * (b - a));
    let (mut f1, mut f2) = (cost(x1), cost(x2));
    while b - a > SPEED_TOL {
        if f1 <= f2 {
            b = x2;
            (x2, f2) = (x1, f1);
            x1 = b - g * (b - a);
            f1 = cost(x1);
        } else {
            a = x1;
            (x1, f1) = (x2, f2);
            x2 = a + g * (b - a);
            f2 = cost(x2);
        }
    }
    (500.0 * (a + b)).round() / 1_000.0
}

/// A fitted speed inside the bracket rather than pinned to an end of it.
fn inside_bracket(u: f64) -> bool {
    u > SPEED_LO + SPEED_TOL && u < SPEED_HI - SPEED_TOL
}

/// The 2 in cases of `room`.
fn room_calibration(study: &Study, room: Room) -> Vec<&Case> {
    study
        .cases
        .iter()
        .filter(|c| c.calibration() && c.room() == room)
        .collect()
}

/// RMS probe error [K] over `cases` at their two measured times, each at `speed(case)`.
fn rmse(study: &Study, cases: &[&Case], speed: impl Fn(&Case) -> f64) -> f64 {
    let sum: f64 = cases
        .iter()
        .map(|c| squared_error(&run(study, c, speed(c), KETTLE_C)))
        .sum();
    (sum / (2.0 * cases.len() as f64)).sqrt()
}

/// The refrigerator room adopts its own speed only if the fit is inside the bracket, lowers the
/// room's 2 in RMS probe error to at most this fraction of the shared speed's, and every 2 in run's
/// books close (frankensim-jm0o9.2.12, declared before any 3 in regrade).
const ROOM_RMSE_RATIO: f64 = 0.8;

/// The calibration (frankensim-jm0o9.2.12): one speed fitted on all three 2 in cases, and the
/// refrigerator room's own speed fitted on its two 2 in cases (the bare pan and the ice bath),
/// adopted under the residual rule. The freezer keeps the shared speed.
#[derive(Debug)]
struct Speeds {
    shared: f64,
    /// The refrigerator room's own fit, adopted or not.
    room_fit: f64,
    /// The refrigerator room's 2 in RMS probe error [K] at the shared speed and at its own fit.
    room_rmse_shared: f64,
    room_rmse_fit: f64,
    books_close: bool,
    adopted: bool,
}

impl Speeds {
    /// The speed past `case`'s pan, with the refrigerator room at `refrigerator`.
    fn routed(&self, case: &Case, refrigerator: f64) -> f64 {
        match case.room() {
            Room::Freezer => self.shared,
            Room::Refrigerator => refrigerator,
        }
    }

    /// The speed past `case`'s pan.
    fn for_case(&self, case: &Case) -> f64 {
        self.routed(case, self.refrigerator())
    }

    fn refrigerator(&self) -> f64 {
        if self.adopted {
            self.room_fit
        } else {
            self.shared
        }
    }

    /// The 2 in case ids the speed past `case`'s pan was fitted on.
    fn fitted_on(&self, study: &Study, case: &Case) -> Vec<String> {
        let cases = if self.adopted && case.room() == Room::Refrigerator {
            room_calibration(study, Room::Refrigerator)
        } else {
            study.cases.iter().filter(|c| c.calibration()).collect()
        };
        cases.iter().map(|c| c.id.clone()).collect()
    }
}

fn calibrate(study: &Study) -> Speeds {
    let all: Vec<&Case> = study.cases.iter().filter(|c| c.calibration()).collect();
    let shared = fit_speed(study, &all);
    let room = room_calibration(study, Room::Refrigerator);
    let room_fit = fit_speed(study, &room);
    let room_rmse_shared = rmse(study, &room, |_| shared);
    let room_rmse_fit = rmse(study, &room, |_| room_fit);
    let books_close = room.iter().all(|c| {
        let t = run(study, c, room_fit, KETTLE_C).trace;
        t.max_enthalpy_defect < KQ0_LIMIT && t.max_mass_defect < KQ0_LIMIT
    });
    let adopted = inside_bracket(room_fit)
        && room_rmse_fit <= ROOM_RMSE_RATIO * room_rmse_shared
        && books_close;
    Speeds {
        shared,
        room_fit,
        room_rmse_shared,
        room_rmse_fit,
        books_close,
        adopted,
    }
}

fn calibrated(study: &Study) -> &'static Speeds {
    static SPEEDS: OnceLock<Speeds> = OnceLock::new();
    SPEEDS.get_or_init(|| calibrate(study))
}

fn minutes(s: Option<f64>) -> String {
    s.map_or_else(|| "never".to_owned(), |s| format!("{:.0}", s / 60.0))
}

// ---------------------------------------------------------------------------------------------
// Grade requests
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum J {
    N(f64),
    S(String),
    I(i64),
    B(bool),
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

fn json_text(j: &J) -> String {
    let mut out = String::new();
    j.write(&mut out, 0);
    out.push('\n');
    out
}

/// The cooling rate [K/s] at each measured crossing: Newton's law through the paper's times, each
/// stage's time constant from its two temperatures' excess over the room air.
fn crossing_rates(study: &Study, case: &Case) -> [f64; 2] {
    let room = study.room_k(case);
    let (t0, t1, t2) = (c_to_k(START_C), c_to_k(STAGE1_C), c_to_k(END_C));
    let tau1 = case.t1_s / ((t0 - room) / (t1 - room)).ln();
    let tau2 = (case.t2_s - case.t1_s) / ((t1 - room) / (t2 - room)).ln();
    [(t1 - room) / tau1, (t2 - room) / tau2]
}

/// The lumped nulls' inputs: the sauce as one lump of the card's mean heat capacity from 57.2 C to
/// 5 C, shedding heat through its top and floor at the handbook still-air film to the medium it
/// first sees (the room's air, or the bath's ice point).
fn physical_inputs(study: &Study, case: &Case, trace: &PanTrace) -> J {
    let area_m2 = 2.0 * study.footprint_m[0] * study.footprint_m[1];
    let medium = study.medium_k(case);
    let (t0, cap) = (c_to_k(START_C), trace.food_kg * trace.cp_j_kg_k);
    o(vec![
        ("is_heating", J::B(false)),
        ("initial_temp_k", J::N(t0)),
        ("ambient_or_setpoint_k", J::N(medium)),
        (
            "rated_power_w",
            J::N(NULL_H_W_M2_K * area_m2 * (t0 - medium)),
        ),
        ("static_efficiency", J::N(1.0)),
        ("mass_kg", J::N(trace.food_kg)),
        ("specific_heat_j_per_kg_k", J::N(trace.cp_j_kg_k)),
        ("const_h_w_per_m2_k", J::N(NULL_H_W_M2_K)),
        ("surface_area_m2", J::N(area_m2)),
        ("fldt_carrier_phi", J::N(1.0)),
        ("fldt_decay_k_per_s", J::N(NULL_H_W_M2_K * area_m2 / cap)),
        ("fldt_base_duration_s", J::N(0.0)),
        ("fldt_slope_s_per_kg", J::N(0.0)),
        ("fldt_static_yield_loss_pct", J::N(0.0)),
        ("crew_count", J::I(0)),
        ("turns", J::I(0)),
        ("base_dock_out_min", J::N(0.0)),
    ])
}

fn grade_assumptions(speeds: &Speeds) -> Vec<String> {
    let air = if speeds.adopted {
        format!(
            "The freezer and refrigerator hold their air at the paper's mean room temperatures \
             (doors shut, at most four pans in a room 80% full) at {ROOM_RH} relative humidity. \
             The air speed past the pans: in the refrigerator room, whose air also surrounds the \
             bath, {:.3} m/s, the room's own speed fitted on its bare 2 in pan and its 2 in ice \
             bath; in the freezer {:.3} m/s, the speed fitted on all three 2 in cases. The \
             refrigerator room's own speed was adopted because it lowered that room's 2 in \
             RMS probe error from {:.3} K to {:.3} K, under a rule (at most {ROOM_RMSE_RATIO} of \
             the shared speed's, inside the search bracket, books closed) fixed before the 3 in \
             cases were regraded with it.",
            speeds.room_fit, speeds.shared, speeds.room_rmse_shared, speeds.room_rmse_fit
        )
    } else {
        format!(
            "The freezer and refrigerator hold their air at the paper's mean room temperatures \
             (doors shut, at most four pans in a room 80% full) at {ROOM_RH} relative humidity; \
             one air speed past the pans, calibrated on the 2 in cases, serves both rooms and the \
             air around the bath."
        )
    };
    vec![
        format!(
            "The sauce goes into its pan uniform at {KETTLE_C} C (the paper does not give it) and \
             the clock starts when the model's probe, mid-depth in the pan's centre, crosses \
             {START_C} C, as the study's did."
        ),
        air,
        format!(
            "The bath is the paper's 7.6 L of cubed ice at {ICE_BULK_KG_L} kg/L and 3.8 L of water \
             at the ice point, in the paper's insert pan under the sauce pan's floor, in the \
             refrigerator's air."
        ),
        format!(
            "Pans and inserts are polished stainless (emissivity {PAN_EMISSIVITY}); the sauce's top \
             radiates at {FOOD_EMISSIVITY}; the sauce pan is the counter pan that holds the depth \
             and nests in the insert (2.5 in, 4 in); standard sea-level pressure."
        ),
    ]
}

#[allow(clippy::too_many_lines)]
fn request(study: &Study, case: &Case, speeds: &Speeds, r: &Run) -> J {
    let speed_m_s = speeds.for_case(case);
    let cal_ids = speeds.fitted_on(study, case);
    let rates = crossing_rates(study, case);
    let strict = (((case.sd1_s * rates[0]).powi(2) + (case.sd2_s * rates[1]).powi(2)) / 3.0).sqrt();
    let loose_point =
        |sd: f64, t: f64, rate: f64| (sd.powi(2) + (LOOSE_FRACTION * t).powi(2)) * rate.powi(2);
    let loose = ((loose_point(case.sd1_s, case.t1_s, rates[0])
        + loose_point(case.sd2_s, case.t2_s, rates[1]))
        / 3.0)
        .sqrt();
    let times = vec![J::N(0.0), J::N(case.t1_s), J::N(case.t2_s)];
    let trace = |label: &str, values: [f64; 3]| {
        o(vec![
            (
                "core_temp_k",
                o(vec![
                    ("label", s(label)),
                    ("timestamps_s", J::A(times.clone())),
                    ("values", J::A(values.iter().map(|v| J::N(*v)).collect())),
                    ("unit", s("K")),
                ]),
            ),
            ("scalars", o(vec![])),
        ])
    };
    let measured = [c_to_k(START_C), c_to_k(STAGE1_C), c_to_k(END_C)];
    let mut computed = vec![
        ("calibrated_air_speed_m_s", J::N(speed_m_s)),
        ("kettle_temp_k", J::N(c_to_k(KETTLE_C))),
        ("model_time_to_start_s", J::N(r.zero_s)),
        ("measured_stage1_s", J::N(case.t1_s)),
        ("measured_total_s", J::N(case.t2_s)),
        ("food_kg", J::N(r.trace.food_kg)),
        ("food_cp_j_kg_k", J::N(r.trace.cp_j_kg_k)),
        ("medium_start_k", J::N(r.trace.air_start_k)),
        ("medium_peak_k", J::N(r.trace.air_peak_k)),
        ("stage1_rate_k_s", J::N(rates[0])),
        ("total_rate_k_s", J::N(rates[1])),
        (
            "max_food_enthalpy_defect",
            J::N(r.trace.max_enthalpy_defect),
        ),
        ("max_food_mass_defect", J::N(r.trace.max_mass_defect)),
    ];
    for (key, x) in [
        ("predicted_stage1_s", r.cross_s[0]),
        ("predicted_total_s", r.cross_s[1]),
        ("ice_left_kg", r.trace.ice_left_kg),
    ] {
        computed.push((key, x.map_or(J::Null, J::N)));
    }
    let assumptions = ASSUMPTIONS
        .iter()
        .map(|a| (*a).to_owned())
        .chain(grade_assumptions(speeds))
        .map(J::S)
        .collect();
    let notes = vec![
        format!(
            "Reference: Food Protection Trends 33(1):27-31 (2013), Table 2: {} at {} cm in an \
             uncovered 30.5 x 50.8 cm stainless pan, {}; from 57.2 C to 21.1 C in {:.0} +/- {:.0} \
             min and to 5 C in {:.0} +/- {:.0} min (three replicates). The graded observable is \
             the probe's temperature at those two times.",
            study.product,
            case.depth_cm,
            match case.method {
                Method::Freezer => "walk-in freezer",
                Method::Refrigerator => "walk-in refrigerator",
                Method::IceBath => "ice bath in the walk-in refrigerator",
            },
            case.t1_s / 60.0,
            case.sd1_s / 60.0,
            case.t2_s / 60.0,
            case.sd2_s / 60.0,
        ),
        format!(
            "Nulls: the sauce as one lump of the card's heat capacity, cooling through its top and \
             floor at a constant {NULL_H_W_M2_K} W/(m^2 K) toward the medium it first sees."
        ),
        if speeds.adopted {
            "The paper was read in full before this grade was written; the first calibration (one \
             air speed past the pans, shared by both rooms and the bath's surroundings, fitted on \
             the three 2 in cases) was fixed before the 3 in cases were run through the model. \
             The refrigerator room's own speed and its adoption rule were declared after those \
             3 in results had been graded and before they were regraded with it; the rule reads \
             the 2 in cases only (frankensim-jm0o9.2.12)."
                .to_owned()
        } else {
            "The paper was read in full before this grade was written; the calibration (one air \
             speed past the pans, shared by both rooms and the bath's surroundings, fitted on the \
             three 2 in cases) was fixed before the 3 in cases were run through the model."
                .to_owned()
        },
    ];
    o(vec![
        ("schema", s("frankensim-kitchen-grade-request-v1")),
        ("family", s(FAMILY)),
        ("scenario_id", s(&case.id)),
        (
            "scenario_timestamp_utc_s",
            J::I(utc_midnight_s(&study.issued)),
        ),
        ("qualification_tier", s("KQ1")),
        (
            "holdout_manifest",
            J::S(format!("../manifests/{FAMILY}.json")),
        ),
        ("reference_path", J::S(format!("../{REFERENCE_FILE}"))),
        (
            "calibration_used_ids",
            J::A(cal_ids.iter().map(|c| s(c)).collect()),
        ),
        ("physical_inputs", physical_inputs(study, case, &r.trace)),
        (
            "reference",
            trace(
                "measured probe temperature (the paper's mean crossing times)",
                measured,
            ),
        ),
        (
            "candidate",
            trace(
                "model probe temperature, mid-depth in the pan's centre",
                r.at_k,
            ),
        ),
        (
            "conservation",
            o(vec![
                ("energy_residual_rel", J::N(r.trace.max_enthalpy_defect)),
                ("mass_residual_rel", J::N(r.trace.max_mass_defect)),
                ("elemental_residual_rel", J::Null),
                ("kq0_limit", J::N(KQ0_LIMIT)),
            ]),
        ),
        (
            "rulers",
            o(vec![(
                "core_rmse_c",
                o(vec![
                    ("strict_bound", J::N(strict)),
                    ("loose_bound", J::N(loose)),
                ]),
            )]),
        ),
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
                        "fs-cli kitchen_cooling: one pan alone in its medium, the sauce an F1 \
                         one-sided slab through its depth (16 cells) with evaporation from its \
                         top, its floor in the room's air or the bath's water, 60 s steps",
                    ),
                ),
                ("assumptions", J::A(assumptions)),
                (
                    "computed",
                    J::O(
                        computed
                            .into_iter()
                            .map(|(k, v)| (k.to_owned(), v))
                            .collect(),
                    ),
                ),
            ]),
        ),
        ("notes", J::A(notes.into_iter().map(J::S).collect())),
    ])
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

fn print_case(tag: &str, case: &Case, r: &Run) {
    println!(
        "case=cooling-{tag} id={} zero_min={:.1} stage1_min={} (measured {:.0} +/- {:.0}) \
         total_min={} (measured {:.0} +/- {:.0}) probe_c=[{:.2}, {:.2}, {:.2}] (measured [{START_C}, \
         {STAGE1_C}, {END_C}]) medium_peak_c={:.2} ice_left_kg={:?} cp={:.1} food_kg={:.3} \
         defects={:.2e}/{:.2e}",
        case.id,
        r.zero_s / 60.0,
        minutes(r.cross_s[0]),
        case.t1_s / 60.0,
        case.sd1_s / 60.0,
        minutes(r.cross_s[1]),
        case.t2_s / 60.0,
        case.sd2_s / 60.0,
        r.at_k[0] - ZERO_C_K,
        r.at_k[1] - ZERO_C_K,
        r.at_k[2] - ZERO_C_K,
        r.trace.air_peak_k - ZERO_C_K,
        r.trace.ice_left_kg,
        r.trace.cp_j_kg_k,
        r.trace.food_kg,
        r.trace.max_enthalpy_defect,
        r.trace.max_mass_defect,
    );
}

#[test]
fn the_calibration_fits_the_two_inch_cases_inside_its_bracket() {
    let study = load_study();
    let speeds = calibrated(&study);
    let u = speeds.shared;
    println!("case=cooling-calibration air_speed_m_s={u:.3}");
    println!(
        "case=cooling-room-fit room={} fit_m_s={:.3} rmse_2in_shared_k={:.4} rmse_2in_fit_k={:.4} \
         ratio={:.4} rule={ROOM_RMSE_RATIO} inside_bracket={} books_close={} adopted={}",
        Room::Refrigerator.id(),
        speeds.room_fit,
        speeds.room_rmse_shared,
        speeds.room_rmse_fit,
        speeds.room_rmse_fit / speeds.room_rmse_shared,
        inside_bracket(speeds.room_fit),
        speeds.books_close,
        speeds.adopted
    );
    for room in [Room::Freezer, Room::Refrigerator] {
        let cases = room_calibration(&study, room);
        let speed = if room == Room::Freezer {
            u
        } else {
            speeds.refrigerator()
        };
        println!(
            "case=cooling-room-2in room={} v_air={speed:.3} rmse_2in={:.4} cases={}",
            room.id(),
            rmse(&study, &cases, |c| speeds.for_case(c)),
            cases.len()
        );
    }
    for case in study.cases.iter().filter(|c| c.calibration()) {
        let r = run(&study, case, speeds.for_case(case), KETTLE_C);
        print_case("calibration", case, &r);
        for kettle in [KETTLE_C - 10.0, KETTLE_C + 10.0] {
            let k = run(&study, case, speeds.for_case(case), kettle);
            println!(
                "case=cooling-kettle id={} kettle_c={kettle} stage1_min={} total_min={} \
                 probe_c=[{:.2}, {:.2}]",
                case.id,
                minutes(k.cross_s[0]),
                minutes(k.cross_s[1]),
                k.at_k[1] - ZERO_C_K,
                k.at_k[2] - ZERO_C_K
            );
        }
        assert!(
            (r.at_k[0] - c_to_k(START_C)).abs() < 1.0e-6,
            "{}",
            r.at_k[0]
        );
        assert!(
            r.trace.max_enthalpy_defect < KQ0_LIMIT && r.trace.max_mass_defect < KQ0_LIMIT,
            "{}: defects {:e} {:e}",
            case.id,
            r.trace.max_enthalpy_defect,
            r.trace.max_mass_defect
        );
    }
    // A physical air speed, found inside the bracket rather than pinned to an end of it.
    assert!(inside_bracket(u), "{u}");
}

/// frankensim-jm0o9.2.12: the fit reads calibration rows only.
#[test]
#[should_panic(expected = "is not a 2 in calibration case")]
fn fit_speed_refuses_a_holdout_case() {
    let study = load_study();
    let holdout = study
        .cases
        .iter()
        .find(|c| !c.calibration())
        .expect("a 3 in case");
    fit_speed(&study, &[holdout]);
}

/// frankensim-jm0o9.2.12, room isolation: the refrigerator room's speed reaches the refrigerator
/// and the bath inside it, at both depths, and never the freezer.
#[test]
fn the_refrigerator_rooms_speed_moves_only_its_room() {
    let study = load_study();
    let speeds = calibrated(&study);
    // The routing the requests use: the adoption follows the declared rule, the ice bath stands
    // in the refrigerator room, and each room's cases get that room's speed.
    let rule = inside_bracket(speeds.room_fit)
        && speeds.room_rmse_fit <= ROOM_RMSE_RATIO * speeds.room_rmse_shared
        && speeds.books_close;
    assert_eq!(speeds.adopted, rule, "{speeds:?}");
    let refrigerator = if rule { speeds.room_fit } else { speeds.shared };
    assert_eq!(speeds.refrigerator().to_bits(), refrigerator.to_bits());
    for case in &study.cases {
        let room = if case.id.contains("freezer") {
            Room::Freezer
        } else {
            Room::Refrigerator
        };
        assert!(case.room() == room, "{} is in the wrong room", case.id);
        let want = if room == Room::Freezer {
            speeds.shared
        } else {
            refrigerator
        };
        assert_eq!(
            speeds.for_case(case).to_bits(),
            want.to_bits(),
            "{}",
            case.id
        );
    }
    let other = if (speeds.room_fit - 1.0).abs() < 0.1 {
        2.0
    } else {
        1.0
    };
    for case in &study.cases {
        let at = |refrigerator: f64| run(&study, case, speeds.routed(case, refrigerator), KETTLE_C);
        let (fit, slow) = (at(speeds.room_fit), at(other));
        let bits = |r: &Run| r.at_k.map(f64::to_bits);
        match case.room() {
            Room::Freezer => {
                let shared = run(&study, case, speeds.shared, KETTLE_C);
                assert!(
                    bits(&fit) == bits(&shared) && bits(&slow) == bits(&shared),
                    "{}: the freezer moved with the refrigerator room's speed",
                    case.id
                );
            }
            Room::Refrigerator => assert!(
                bits(&fit) != bits(&slow),
                "{}: the refrigerator room's speed did not reach it",
                case.id
            ),
        }
    }
}

#[test]
fn cooling_grade_requests_match_the_model() {
    let study = load_study();
    let speeds = calibrated(&study);
    assert_eq!(
        study.cases.iter().filter(|c| c.calibration()).count(),
        3,
        "three 2 in calibration cases"
    );
    let dir = repo_root().join(REFERENCE_DIR);
    let mut graded: BTreeMap<String, bool> = BTreeMap::new();
    let mut stale = Vec::new();
    let mut squared_3in: BTreeMap<&'static str, (f64, usize)> = BTreeMap::new();
    for case in study.cases.iter().filter(|c| !c.calibration()) {
        let r = run(&study, case, speeds.for_case(case), KETTLE_C);
        print_case("holdout", case, &r);
        let entry = squared_3in.entry(case.room().id()).or_insert((0.0, 0));
        *entry = (entry.0 + squared_error(&r), entry.1 + 2);
        let req = request(&study, case, speeds, &r);
        let rendered = json_text(&req);
        assert_wire_oem_clean(&rendered).expect("grade request must stay brand-free");
        let committed_path = dir
            .join("requests")
            .join(format!("{}.request.json", case.id));
        let fresh = match kitchen_grade_pin::pin(&dir, &case.id, &rendered, |committed| {
            let mut diffs = Vec::new();
            same(&req, committed, "", &mut diffs);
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
            println!(
                "--- BEGIN {id}.request.json ---\n{rendered}--- END {id}.request.json ---",
                id = case.id
            );
        }
        graded.insert(case.id.clone(), fresh);
    }
    // After the fit and the holdout runs: each room's speed, its 2 in RMS probe error (the
    // calibration rows) and its 3 in one (the holdouts, which nothing in the fit reads).
    for room in [Room::Freezer, Room::Refrigerator] {
        let cases = room_calibration(&study, room);
        let (sum, n) = squared_3in[room.id()];
        println!(
            "room={} v_air={:.3} rmse_2in={:.4} rmse_3in={:.4}",
            room.id(),
            match room {
                Room::Freezer => speeds.shared,
                Room::Refrigerator => speeds.refrigerator(),
            },
            rmse(&study, &cases, |c| speeds.for_case(c)),
            (sum / n as f64).sqrt()
        );
    }
    println!("cooling requests: {graded:?}");
    assert!(
        stale.is_empty(),
        "make these requests and their receipts again (the model's requests are printed above):\n{}",
        stale.join("\n\n")
    );
}
