//! Station heat-stress map (bead `frankensim-hzfis.11`): air temperature, globe temperature,
//! relative humidity, air speed, WBGT and heat index at every named standing position in the
//! kitchen, hour by hour over each day type, and the staffed hours at which the request's indoor
//! heat thresholds are crossed.
//!
//! The room air is one well-mixed zone in steady state each hour. The supply (the make-up air the
//! plant delivers, plus transfer air from the building for the exhaust the make-up air units do
//! not replace) takes the place of the hoods' installed exhaust and carries out:
//! - the plume heat the hoods miss (the fs-airflow capture model at the installed exhaust and the
//!   present end panels, the exhaust shared among a hood's appliances by their capture flows,
//!   the plume-heat capture points, as `kitchen_vent` does);
//! - every radiant watt (absorbed by the room's surfaces and given back to the air);
//! - the crew's and the lighting's heat over the shift.
//!
//! The vapour the hoods miss and the crew's moisture set its humidity. The mean radiant
//! temperature at a point is the room's surfaces at the air temperature plus each appliance
//! face's excess exitance (its radiant heat over the face it leaves by: the door of an oven or
//! steamer, the top of anything else) weighted by the face's view factor from a small sphere
//! there (its solid angle over 4 pi). WBGT is fs-airflow's steady globe and natural-wet-bulb
//! balance (`solve_indoor_wbgt`, the ISO 7243 150 mm globe) at ankle, abdomen and head height of
//! a standing worker (0.1, 1.1 and 1.7 m), weighted 1:2:1 as ISO 7243 does for a space that is
//! not uniform. The heat index is the National Weather Service's.
//!
//! Request block `operation.heat`:
//! - `stations`: `{id: {x_m, y_m, air_speed_m_s?}}`, standing positions in the room frame.
//! - `room_air_speed_m_s`: the air speed at a station that does not give its own.
//! - `shift`: `{from_h, to_h, people_sensible_w, people_latent_w, lighting_w}`, the staffed hours
//!   and the crew's and the lights' heat over them.
//! - `makeup_air`: `{air_k, rh}`, the make-up air's delivered state. Without it,
//!   `operation.ventilation`'s plant on its climate file's hottest day.
//! - `transfer_air`: `{air_k, rh}`, the building air that replaces the exhaust the make-up air
//!   units do not (needed when a hood's make-up-air fraction is below one).
//! - `shields`: `{fixture_id: {front_transmittance?, top_transmittance?}}`, radiant shields: the
//!   fraction of a face's radiation that passes.
//! - `thresholds` (optional): `{scope_k, control_k, radiant_control_k, radiant_excess_k, basis}`.
//!   California's indoor heat rule (Title 8 section 3396) covers work areas at 82 F (300.928 K)
//!   or more, and calls for control measures at 87 F (303.706 K) temperature or heat index,
//!   whichever is greater, or at 82 F (300.928 K) in a high radiant heat area, where the globe
//!   temperature is at least 5 F (2.778 K) above the air. Other jurisdictions differ, so these
//!   are inputs; the flags are a screen, never a certification.

use std::collections::BTreeMap;
use std::path::Path;

use crate::json_read::{SmallMap, SmallSet};

use fs_airflow::wbgt::{STEFAN_BOLTZMANN_W_M2_K4, WbgtInputs, solve_indoor_wbgt};
use fs_math::det;
use fs_scenario::kitchen::JsonValue;

use crate::kitchen_appliance::{basis_for, f_to_k, k_to_f};
use crate::kitchen_ops::{OperatingMonth, req, str_in};
use crate::kitchen_run::{field, num, num_in, obj_of, object, opt_num_in, round3, strings, text};
use crate::kitchen_vent::{
    ApplianceHeat, CP_VAPOUR_J_KG_K, HoodLine, M_AIR_KG_MOL, M_WATER_KG_MOL, Member, RoomHeat,
    Side, Site, makeup_day, psat_pa, room_heat,
};

/// Grade family of the heat map.
const FAMILY: &str = "station-heat-stress";
/// Ankle, abdomen and head height of a standing worker [m] and their ISO 7243 weights.
const HEIGHTS_M: [f64; 3] = [0.1, 1.1, 1.7];
const WEIGHTS: [f64; 3] = [0.25, 0.5, 0.25];
/// Latent heat of the crew's moisture, evaporated at 34 C skin temperature [J/kg] (the NIST fit
/// fs-airflow's WBGT solver uses).
const SKIN_LATENT_J_KG: f64 = 2_420_800.0;
/// Water per dry air in moles: the humidity ratio is this times `pv / (p - pv)`.
const WATER_PER_AIR: f64 = M_WATER_KG_MOL / M_AIR_KG_MOL;
const HOURS: usize = 24;

const ASSUMPTIONS: [&str; 7] = [
    "room air is one well-mixed zone in steady state each hour: the supply replaces the hoods' \
     installed exhaust and carries out the plume heat they miss, all radiant heat (absorbed by \
     the room's surfaces and given back to the air) and the crew's and lights' heat; a stratified \
     kitchen's occupied zone runs cooler, so this errs hot",
    "air temperature and humidity are the same at every station; stations differ by the radiant \
     heat they see and their air speed",
    "the room's surfaces sit at the air temperature; the canopy, walls and ceiling add no radiant \
     heat of their own",
    "an oven or steamer radiates through its door, every other appliance from its top, uniformly \
     over that face; appliances do not shade one another or the worker",
    "plume capture at each hood's installed exhaust, present end panels and the request's \
     cross-draft; powered fixtures without an appliance model or a typed duty add no heat (listed \
     under not_computed)",
    "WBGT from the ISO 7243 150 mm globe and natural wet bulb in steady state at 0.1, 1.1 and \
     1.7 m, weighted 1:2:1; heat index from the National Weather Service (Rothfusz regression \
     with its humidity adjustments)",
    "the make-up air is the plant's delivered state each hour of the climate file's hottest day, \
     or the request's fixed state; transfer air is the request's building air",
];

/// What kitchen-run hands the heat map.
pub(crate) struct Kitchen<'a> {
    pub(crate) lines: &'a [HoodLine],
    /// Powered floor fixtures under no hood.
    pub(crate) free: &'a [Member],
    /// Powered overhead fixtures (not placed: their height above the floor is not given).
    pub(crate) overhead: &'a [String],
    /// Fixtures that cook behind a front door.
    pub(crate) doors: &'a SmallSet<String>,
    pub(crate) typed: &'a SmallMap<String, (f64, f64)>,
    pub(crate) site: &'a Site,
}

// ---------------------------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------------------------

/// Air by its temperature [K] and vapour pressure [Pa].
#[derive(Clone, Copy, Debug, PartialEq)]
struct AirState {
    t_k: f64,
    pv_pa: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct Station {
    id: String,
    x_m: f64,
    y_m: f64,
    air_speed_m_s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Shift {
    from_h: f64,
    to_h: f64,
    sensible_w: f64,
    latent_w: f64,
    lighting_w: f64,
}

impl Shift {
    /// The part of hour `h` the crew is on.
    fn share(&self, h: usize) -> f64 {
        let h = h as f64;
        (self.to_h.min(h + 1.0) - self.from_h.max(h)).clamp(0.0, 1.0)
    }
}

/// Fraction of a face's radiation a shield lets through.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shield {
    front: f64,
    top: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct Thresholds {
    scope_k: f64,
    control_k: f64,
    radiant_control_k: f64,
    radiant_excess_k: f64,
    basis: String,
}

impl Thresholds {
    /// In scope, a high radiant heat area, control measures called for.
    fn crossed(&self, air_k: f64, globe_k: f64, heat_index_k: f64) -> [bool; 3] {
        let radiant = globe_k - air_k >= self.radiant_excess_k;
        [
            air_k >= self.scope_k,
            radiant,
            air_k.max(heat_index_k) >= self.control_k
                || (radiant && air_k >= self.radiant_control_k),
        ]
    }
}

#[derive(Clone, Debug, PartialEq)]
struct HeatRequest {
    stations: Vec<Station>,
    shift: Shift,
    makeup: Option<AirState>,
    transfer: Option<AirState>,
    shields: SmallMap<String, Shield>,
    thresholds: Option<Thresholds>,
}

fn air_state(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    p: &str,
) -> Result<Option<AirState>, String> {
    let Some(v) = field(m, key) else {
        return Ok(None);
    };
    let kp = format!("{p}.{key}");
    let km = obj_of(v, &kp)?;
    let t_k = num_in(km, "air_k", &kp, 250.0, 330.0)?;
    let rh = num_in(km, "rh", &kp, 0.0, 1.0)?;
    Ok(Some(AirState {
        t_k,
        pv_pa: rh * psat_pa(t_k)?,
    }))
}

#[allow(clippy::too_many_lines)]
fn parse(v: &JsonValue, site: &Site) -> Result<HeatRequest, String> {
    let p = "operation.heat";
    let m = obj_of(v, p)?;
    let room_speed = num_in(m, "room_air_speed_m_s", p, 0.0, 10.0)?;
    let sp = format!("{p}.stations");
    let [x0, y0, x1, y1] = site.room.map(|mm| mm / 1_000.0);
    let mut stations = Vec::new();
    for (id, e) in obj_of(req(m, "stations", p)?, &sp)? {
        let ep = format!("{sp}.{id}");
        let em = obj_of(e, &ep)?;
        stations.push(Station {
            id: id.clone(),
            x_m: num_in(em, "x_m", &ep, x0, x1)?,
            y_m: num_in(em, "y_m", &ep, y0, y1)?,
            air_speed_m_s: opt_num_in(em, "air_speed_m_s", &ep, 0.0, 10.0)?.unwrap_or(room_speed),
        });
    }
    if stations.is_empty() {
        return Err(format!("{sp} must name at least one station"));
    }
    let hp = format!("{p}.shift");
    let hm = obj_of(req(m, "shift", p)?, &hp)?;
    let shift = Shift {
        from_h: num_in(hm, "from_h", &hp, 0.0, 24.0)?,
        to_h: num_in(hm, "to_h", &hp, 0.0, 24.0)?,
        sensible_w: num_in(hm, "people_sensible_w", &hp, 0.0, 1.0e5)?,
        latent_w: num_in(hm, "people_latent_w", &hp, 0.0, 1.0e5)?,
        lighting_w: num_in(hm, "lighting_w", &hp, 0.0, 1.0e5)?,
    };
    if shift.to_h <= shift.from_h {
        return Err(format!(
            "{hp}.to_h must come after from_h (a shift within one day)"
        ));
    }
    let mut shields = SmallMap::new();
    if let Some(s) = field(m, "shields") {
        let shp = format!("{p}.shields");
        for (id, e) in obj_of(s, &shp)? {
            let ep = format!("{shp}.{id}");
            let em = obj_of(e, &ep)?;
            let front = opt_num_in(em, "front_transmittance", &ep, 0.0, 1.0)?;
            let top = opt_num_in(em, "top_transmittance", &ep, 0.0, 1.0)?;
            if front.is_none() && top.is_none() {
                return Err(format!(
                    "{ep} needs front_transmittance or top_transmittance"
                ));
            }
            shields.insert(
                id.clone(),
                Shield {
                    front: front.unwrap_or(1.0),
                    top: top.unwrap_or(1.0),
                },
            );
        }
    }
    let thresholds = match field(m, "thresholds") {
        None => None,
        Some(t) => {
            let tp = format!("{p}.thresholds");
            let tm = obj_of(t, &tp)?;
            let basis = str_in(tm, "basis", &tp)?.trim().to_owned();
            if basis.is_empty() {
                return Err(format!(
                    "{tp}.basis must name the rule the thresholds come from"
                ));
            }
            Some(Thresholds {
                scope_k: num_in(tm, "scope_k", &tp, 270.0, 330.0)?,
                control_k: num_in(tm, "control_k", &tp, 270.0, 330.0)?,
                radiant_control_k: num_in(tm, "radiant_control_k", &tp, 270.0, 330.0)?,
                radiant_excess_k: num_in(tm, "radiant_excess_k", &tp, 0.0, 30.0)?,
                basis,
            })
        }
    };
    Ok(HeatRequest {
        stations,
        shift,
        makeup: air_state(m, "makeup_air", p)?,
        transfer: air_state(m, "transfer_air", p)?,
        shields,
        thresholds,
    })
}

// ---------------------------------------------------------------------------------------------
// Radiation
// ---------------------------------------------------------------------------------------------

type P3 = [f64; 3];

fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: P3, b: P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: P3, b: P3) -> P3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length(a: P3) -> f64 {
    det::sqrt(dot(a, a))
}

/// Solid angle [sr] the triangle with corners `a`, `b`, `c` (relative to the viewpoint)
/// subtends (Van Oosterom and Strackee, IEEE Trans. Biomed. Eng. 30 (1983) 125).
fn triangle_sr(a: P3, b: P3, c: P3) -> f64 {
    let (la, lb, lc) = (length(a), length(b), length(c));
    let numerator = dot(a, cross(b, c)).abs();
    let denominator = la * lb * lc + dot(a, b) * lc + dot(a, c) * lb + dot(b, c) * la;
    2.0 * det::atan2(numerator, denominator)
}

/// The flat face an appliance's radiant heat leaves by.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Face {
    /// Corners in order round the face [m].
    corners: [P3; 4],
    /// Outward normal.
    normal: P3,
    area_m2: f64,
    /// Fraction of its radiation a shield lets through.
    transmittance: f64,
}

impl Face {
    /// View factor from a small sphere at `p`: the solid angle over 4 pi; zero behind the face.
    fn view_from(&self, p: P3) -> f64 {
        if dot(sub(p, self.corners[0]), self.normal) <= 0.0 {
            return 0.0;
        }
        let r = self.corners.map(|c| sub(c, p));
        (triangle_sr(r[0], r[1], r[2]) + triangle_sr(r[0], r[2], r[3]))
            / (4.0 * std::f64::consts::PI)
    }
}

/// `a`'s radiating face: its door (the front face) when it cooks behind one, else its top.
fn face_of(a: &ApplianceHeat, door: bool, shield: Option<Shield>) -> Face {
    let [x0, y0, x1, y1] = a.rect.map(|mm| mm / 1_000.0);
    let h = a.height_mm / 1_000.0;
    if !door {
        return Face {
            corners: [[x0, y0, h], [x1, y0, h], [x1, y1, h], [x0, y1, h]],
            normal: [0.0, 0.0, 1.0],
            area_m2: (x1 - x0) * (y1 - y0),
            transmittance: shield.map_or(1.0, |s| s.top),
        };
    }
    let (corners, normal, width) = match a.front {
        Side::XMax => (
            [[x1, y0, 0.0], [x1, y1, 0.0], [x1, y1, h], [x1, y0, h]],
            [1.0, 0.0, 0.0],
            y1 - y0,
        ),
        Side::XMin => (
            [[x0, y0, 0.0], [x0, y1, 0.0], [x0, y1, h], [x0, y0, h]],
            [-1.0, 0.0, 0.0],
            y1 - y0,
        ),
        Side::YMax => (
            [[x0, y1, 0.0], [x1, y1, 0.0], [x1, y1, h], [x0, y1, h]],
            [0.0, 1.0, 0.0],
            x1 - x0,
        ),
        Side::YMin => (
            [[x0, y0, 0.0], [x1, y0, 0.0], [x1, y0, h], [x0, y0, h]],
            [0.0, -1.0, 0.0],
            x1 - x0,
        ),
    };
    Face {
        corners,
        normal,
        area_m2: width * h,
        transmittance: shield.map_or(1.0, |s| s.front),
    }
}

/// Mean radiant temperature at `p` [K]: surfaces at `wall_k`, plus each face's excess exitance
/// [W/m2] seen through its shield.
fn mrt_k(p: P3, wall_k: f64, lit: &[(Face, f64)]) -> f64 {
    let sigma = STEFAN_BOLTZMANN_W_M2_K4;
    let w2 = wall_k * wall_k;
    let excess: f64 = lit
        .iter()
        .map(|(f, m)| f.view_from(p) * m * f.transmittance)
        .sum();
    det::sqrt(det::sqrt(w2 * w2 + excess / sigma))
}

// ---------------------------------------------------------------------------------------------
// Air
// ---------------------------------------------------------------------------------------------

/// National Weather Service heat index [K] of air at `t_k` and relative humidity `rh`
/// (<https://www.wpc.ncep.noaa.gov/html/heatindex_equation.shtml>): Steadman's simple form
/// averaged with the temperature, and from 80 F the Rothfusz regression with its low- and
/// high-humidity adjustments.
fn heat_index_k(t_k: f64, rh: f64) -> f64 {
    let t = k_to_f(t_k);
    let r = 100.0 * rh;
    let simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + r * 0.094);
    let average = 0.5 * (simple + t);
    if average < 80.0 {
        return f_to_k(average);
    }
    let mut hi = -42.379 + 2.049_015_23 * t + 10.143_331_27 * r
        - 0.224_755_41 * t * r
        - 0.006_837_83 * t * t
        - 0.054_817_17 * r * r
        + 0.001_228_74 * t * t * r
        + 0.000_852_82 * t * r * r
        - 0.000_001_99 * t * t * r * r;
    if r < 13.0 && (80.0..=112.0).contains(&t) {
        hi -= (13.0 - r) / 4.0 * det::sqrt((17.0 - (t - 95.0).abs()) / 17.0);
    } else if r > 85.0 && (80.0..=87.0).contains(&t) {
        hi += (r - 85.0) / 10.0 * ((87.0 - t) / 5.0);
    }
    f_to_k(hi)
}

fn humidity_ratio(s: AirState, p_pa: f64) -> f64 {
    WATER_PER_AIR * s.pv_pa / (p_pa - s.pv_pa)
}

/// The supply that replaces the exhaust: its temperature [K] and humidity ratio [kg/kg dry air].
fn supply(
    room: &RoomHeat,
    makeup: AirState,
    transfer: Option<AirState>,
) -> Result<(f64, f64), String> {
    let (p, m, m_mua) = (room.p_pa, room.exhaust_dry_kg_s, room.makeup_dry_kg_s);
    let w_mua = humidity_ratio(makeup, p);
    let m_tr = m - m_mua;
    if m_tr <= 0.0 {
        return Ok((makeup.t_k, w_mua));
    }
    let tr = transfer.ok_or(
        "operation.heat.transfer_air (air_k, rh) is required: the make-up air units replace \
         less than the hoods exhaust",
    )?;
    Ok((
        (m_mua * makeup.t_k + m_tr * tr.t_k) / m,
        (m_mua * w_mua + m_tr * humidity_ratio(tr, p)) / m,
    ))
}

/// Room air [K] and relative humidity from the supply `(t_s, w_s)`, the heat into the air [W],
/// the cooking vapour (arriving at the boiling point) and the crew's moisture [kg/s].
fn room_air(
    room: &RoomHeat,
    (t_s, w_s): (f64, f64),
    heat_w: f64,
    cooking_kg_s: f64,
    crew_kg_s: f64,
) -> Result<(f64, f64), String> {
    let m = room.exhaust_dry_kg_s;
    let cp = room.cp_air_j_kg_k + w_s * CP_VAPOUR_J_KG_K;
    let cv = cooking_kg_s * CP_VAPOUR_J_KG_K;
    let t = (m * cp * t_s + heat_w + cv * room.boil_k) / (m * cp + cv);
    let w = w_s + (cooking_kg_s + crew_kg_s) / m;
    let pv = w * room.p_pa / (WATER_PER_AIR + w);
    Ok((t, (pv / psat_pa(t)?).min(1.0)))
}

/// Declared layer-allocation rule for steady two-zone room heat stratification
/// (`frankensim-jm0o9.3.6`, ungraded).
///
/// Splits appliance radiant heat, spilled cooking plumes, crew sensible heat, and lighting heat
/// between a lower occupied zone (`z < interface_height_m`, covering ISO 7243 ankle `0.1 m` and
/// abdomen `1.1 m`) and an upper stratified hood/canopy zone (`z >= interface_height_m`, covering
/// head `1.7 m`). Default shares reflect displacement-ventilation heat-source stratification
/// measurements (*ASHRAE Transactions*, 1995; *Building and Environment*, 2012; *Energy and
/// Buildings*, 2018).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoZoneLayerAllocation {
    /// Stratification interface elevation [m] separating lower occupied zone from upper hot layer.
    pub interface_height_m: f64,
    /// Fraction of total dry-air exhaust flow exhausting directly from the upper stratified layer
    /// (`in (0, 1)`; remainder sweeps the lower occupied zone).
    pub upper_exhaust_share: f64,
    /// Share of appliance radiant heat absorbed on lower surfaces and re-convected to lower zone.
    pub radiant_lower_share: f64,
    /// Share of crew sensible heat entering the lower occupied zone (remainder rises in plumes).
    pub crew_lower_share: f64,
    /// Share of spilled cooking plume heat entrained in the lower zone (remainder rises buoyantly).
    pub spilled_lower_share: f64,
    /// Share of lighting heat reaching the lower occupied zone by downward radiation.
    pub lighting_lower_share: f64,
}

impl Default for TwoZoneLayerAllocation {
    fn default() -> Self {
        Self {
            interface_height_m: 1.5,
            upper_exhaust_share: 0.55,
            radiant_lower_share: 0.40,
            crew_lower_share: 0.50,
            spilled_lower_share: 0.10,
            lighting_lower_share: 0.20,
        }
    }
}

impl TwoZoneLayerAllocation {
    /// Validate all declared layer-allocation bounds.
    ///
    /// # Errors
    /// Any share outside `[0, 1]`, `upper_exhaust_share` not strictly inside `(0, 1)`, or
    /// non-positive interface height.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.interface_height_m.is_finite() && self.interface_height_m > 0.0) {
            return Err(format!(
                "two-zone interface_height_m must be positive, got {}",
                self.interface_height_m
            ));
        }
        if !(self.upper_exhaust_share.is_finite()
            && self.upper_exhaust_share > 0.0
            && self.upper_exhaust_share < 1.0)
        {
            return Err(format!(
                "two-zone upper_exhaust_share must lie in (0, 1), got {}",
                self.upper_exhaust_share
            ));
        }
        for (name, val) in [
            ("radiant_lower_share", self.radiant_lower_share),
            ("crew_lower_share", self.crew_lower_share),
            ("spilled_lower_share", self.spilled_lower_share),
            ("lighting_lower_share", self.lighting_lower_share),
        ] {
            if !(val.is_finite() && (0.0..=1.0).contains(&val)) {
                return Err(format!("two-zone {name} must be in [0, 1], got {val}"));
            }
        }
        Ok(())
    }

    /// Cited literature basis for the default stratification allocation (journal and year only).
    #[must_use]
    pub const fn cited_basis() -> &'static str {
        "Displacement-ventilation stratified-room heat-source split (ASHRAE Transactions, 1995; \
         Building and Environment, 2012; Energy and Buildings, 2018)"
    }
}

/// Steady two-zone room air solution (`frankensim-jm0o9.3.6`, ungraded).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoZoneRoomState {
    /// Grade basis label (`"ungraded"`).
    pub basis: &'static str,
    /// Lower occupied zone dry-bulb air temperature [K] (`z < interface_height_m`).
    pub lower_air_k: f64,
    /// Lower occupied zone relative humidity in `[0, 1]`.
    pub lower_rh: f64,
    /// Upper stratified zone dry-bulb air temperature [K] (`z >= interface_height_m`).
    pub upper_air_k: f64,
    /// Upper stratified zone relative humidity in `[0, 1]`.
    pub upper_rh: f64,
    /// Sensible heat allocated to the lower occupied zone [W].
    pub q_lower_w: f64,
    /// Sensible heat allocated to the upper stratified zone [W].
    pub q_upper_w: f64,
    /// Dry-air ventilation mass flow sweeping the lower occupied zone [kg/s].
    pub m_lower_kg_s: f64,
    /// Dry-air ventilation mass flow exhausting the upper stratified zone [kg/s].
    pub m_upper_kg_s: f64,
    /// Effective moist-air specific heat per kg dry air [J/(kg K)].
    pub cp_moist_j_kg_k: f64,
    /// True when thermally stably stratified (`upper_air_k >= lower_air_k`); false if buoyant
    /// overturning collapsed both layers to the well-mixed state.
    pub stratified: bool,
    /// Lower-layer energy book residual [W].
    pub lower_energy_residual_w: f64,
    /// Upper-layer energy book residual [W].
    pub upper_energy_residual_w: f64,
    /// Combined two-zone room energy book residual [W].
    pub total_energy_residual_w: f64,
    /// Stratification interface height [m].
    pub interface_height_m: f64,
}

impl TwoZoneRoomState {
    /// Local air `(temperature_k, rh)` seen at standing height `z_m` (`HEIGHTS_M = [0.1, 1.1, 1.7]`).
    #[must_use]
    pub fn air_at_height(&self, z_m: f64) -> (f64, f64) {
        if z_m < self.interface_height_m {
            (self.lower_air_k, self.lower_rh)
        } else {
            (self.upper_air_k, self.upper_rh)
        }
    }
}

/// Solve the closed-form steady two-zone room energy and moisture balance (`frankensim-jm0o9.3.6`).
///
/// For a stably stratified hood-dominated room with zero cooking vapour sensible carryover,
/// `upper_air_k - supply_k == q_upper_w / (m_upper_kg_s * cp_moist_j_kg_k)` and
/// `lower_air_k - supply_k == q_lower_w / (m_lower_kg_s * cp_moist_j_kg_k)` identically.
///
/// # Errors
/// Invalid allocation, non-positive exhaust mass flow, or saturation pressure refusal.
#[allow(clippy::too_many_arguments)]
pub fn solve_steady_two_zone(
    allocation: TwoZoneLayerAllocation,
    supply_k: f64,
    supply_w: f64,
    exhaust_dry_kg_s: f64,
    cp_air_j_kg_k: f64,
    p_pa: f64,
    boil_k: f64,
    radiant_w: f64,
    spilled_w: f64,
    crew_sensible_w: f64,
    lighting_w: f64,
    cooking_vapour_kg_s: f64,
    crew_vapour_kg_s: f64,
) -> Result<TwoZoneRoomState, String> {
    allocation.validate()?;
    if !(exhaust_dry_kg_s.is_finite() && exhaust_dry_kg_s > 0.0) {
        return Err(format!(
            "two-zone exhaust_dry_kg_s must be positive, got {exhaust_dry_kg_s}"
        ));
    }
    let cp = cp_air_j_kg_k + supply_w * CP_VAPOUR_J_KG_K;
    let m_up = allocation.upper_exhaust_share * exhaust_dry_kg_s;
    let m_lo = (1.0 - allocation.upper_exhaust_share) * exhaust_dry_kg_s;

    let q_lo = allocation.radiant_lower_share * radiant_w
        + allocation.spilled_lower_share * spilled_w
        + allocation.crew_lower_share * crew_sensible_w
        + allocation.lighting_lower_share * lighting_w;
    let q_tot = radiant_w + spilled_w + crew_sensible_w + lighting_w;
    let q_up = q_tot - q_lo;

    let v_cook_lo = allocation.spilled_lower_share * cooking_vapour_kg_s;
    let v_cook_up = cooking_vapour_kg_s - v_cook_lo;
    let cv_lo = v_cook_lo * CP_VAPOUR_J_KG_K;
    let cv_up = v_cook_up * CP_VAPOUR_J_KG_K;

    let t_lo_raw = (m_lo * cp * supply_k + q_lo + cv_lo * boil_k) / (m_lo * cp + cv_lo);
    let t_up_raw = (m_up * cp * supply_k + q_up + cv_up * boil_k) / (m_up * cp + cv_up);

    let (t_lo, t_up, w_lo, w_up, stratified, res_lo, res_up) = if t_up_raw >= t_lo_raw {
        let w_lo = supply_w + (v_cook_lo + crew_vapour_kg_s) / m_lo;
        let w_up = supply_w + v_cook_up / m_up;
        let r_lo = m_lo * cp * (t_lo_raw - supply_k) - (q_lo + cv_lo * (boil_k - t_lo_raw));
        let r_up = m_up * cp * (t_up_raw - supply_k) - (q_up + cv_up * (boil_k - t_up_raw));
        (t_lo_raw, t_up_raw, w_lo, w_up, true, r_lo, r_up)
    } else {
        // Buoyant overturning collapses unstable cold-over-hot profiles to well-mixed air.
        let cv_tot = cooking_vapour_kg_s * CP_VAPOUR_J_KG_K;
        let t_mix = (exhaust_dry_kg_s * cp * supply_k + q_tot + cv_tot * boil_k)
            / (exhaust_dry_kg_s * cp + cv_tot);
        let w_mix = supply_w + (cooking_vapour_kg_s + crew_vapour_kg_s) / exhaust_dry_kg_s;
        let r_tot =
            exhaust_dry_kg_s * cp * (t_mix - supply_k) - (q_tot + cv_tot * (boil_k - t_mix));
        (t_mix, t_mix, w_mix, w_mix, false, 0.5 * r_tot, 0.5 * r_tot)
    };

    let rh_of = |t: f64, w: f64| -> Result<f64, String> {
        let pv = w * p_pa / (WATER_PER_AIR + w);
        Ok((pv / psat_pa(t)?).min(1.0))
    };

    Ok(TwoZoneRoomState {
        basis: "ungraded",
        lower_air_k: t_lo,
        lower_rh: rh_of(t_lo, w_lo)?,
        upper_air_k: t_up,
        upper_rh: rh_of(t_up, w_up)?,
        q_lower_w: q_lo,
        q_upper_w: q_up,
        m_lower_kg_s: m_lo,
        m_upper_kg_s: m_up,
        cp_moist_j_kg_k: cp,
        stratified,
        lower_energy_residual_w: res_lo,
        upper_energy_residual_w: res_up,
        total_energy_residual_w: res_lo + res_up,
        interface_height_m: allocation.interface_height_m,
    })
}

/// Station WBGT and height-resolved air temperatures over [`HEIGHTS_M`] (`[0.1, 1.1, 1.7]` m)
/// under a steady two-zone stratified room (`frankensim-jm0o9.3.6`, ungraded).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoZoneStationHour {
    /// Grade basis label (`"ungraded"`).
    pub basis: &'static str,
    /// Air temperatures [K] at `[0.1, 1.1, 1.7]` m.
    pub height_air_k: [f64; 3],
    /// ISO 7243 1:2:1 weighted mean radiant temperature [K].
    pub mrt_k: f64,
    /// ISO 7243 1:2:1 weighted globe temperature [K].
    pub globe_k: f64,
    /// ISO 7243 1:2:1 weighted indoor WBGT [K].
    pub wbgt_k: f64,
}

/// Evaluate ISO 7243 1:2:1 height-weighted WBGT at standing station `(x_m, y_m)` using the
/// lower/upper stratified air states of `zone` across `HEIGHTS_M = [0.1, 1.1, 1.7]`.
///
/// # Errors
/// WBGT solver refusal.
pub fn evaluate_two_zone_station_wbgt(
    zone: &TwoZoneRoomState,
    air_speed_m_s: f64,
    p_pa: f64,
    height_mrt_k: [f64; 3],
) -> Result<TwoZoneStationHour, String> {
    let mut height_air_k = [0.0; 3];
    let mut sum = [0.0; 3];
    for (idx, ((z, w), mrt)) in HEIGHTS_M
        .into_iter()
        .zip(WEIGHTS)
        .zip(height_mrt_k)
        .enumerate()
    {
        let (air_k, rh) = zone.air_at_height(z);
        height_air_k[idx] = air_k;
        let s = solve_indoor_wbgt(
            WbgtInputs::new(air_k, rh, mrt, air_speed_m_s).with_barometric_pressure_pa(p_pa),
        )
        .map_err(|e| format!("two-zone station WBGT at z={z} m: {e}"))?;
        sum[0] += w * mrt;
        sum[1] += w * s.globe_temperature_k;
        sum[2] += w * s.wbgt_indoor_k;
    }
    Ok(TwoZoneStationHour {
        basis: "ungraded",
        height_air_k,
        mrt_k: sum[0],
        globe_k: sum[1],
        wbgt_k: sum[2],
    })
}

/// Hourly means of a day's per-step series.
fn hourly(series: &[f64], per_hour: usize) -> [f64; HOURS] {
    std::array::from_fn(|h| {
        series[h * per_hour..(h + 1) * per_hour].iter().sum::<f64>() / per_hour as f64
    })
}

// ---------------------------------------------------------------------------------------------
// One day type
// ---------------------------------------------------------------------------------------------

/// A station over one hour.
#[derive(Clone, Copy, Debug, PartialEq)]
struct StationHour {
    mrt_k: f64,
    globe_k: f64,
    wbgt_k: f64,
    heat_index_k: f64,
}

fn station_hour(
    st: &Station,
    (air_k, rh): (f64, f64),
    p_pa: f64,
    lit: &[(Face, f64)],
) -> Result<StationHour, String> {
    let mut sum = [0.0; 3];
    for (z, w) in HEIGHTS_M.into_iter().zip(WEIGHTS) {
        let mrt = mrt_k([st.x_m, st.y_m, z], air_k, lit);
        let s = solve_indoor_wbgt(
            WbgtInputs::new(air_k, rh, mrt, st.air_speed_m_s).with_barometric_pressure_pa(p_pa),
        )
        .map_err(|e| format!("station {}: WBGT: {e}", st.id))?;
        sum[0] += w * mrt;
        sum[1] += w * s.globe_temperature_k;
        sum[2] += w * s.wbgt_indoor_k;
    }
    Ok(StationHour {
        mrt_k: sum[0],
        globe_k: sum[1],
        wbgt_k: sum[2],
        heat_index_k: heat_index_k(air_k, rh),
    })
}

/// The room and every station over one day type.
#[derive(Clone, Debug, PartialEq)]
struct Day {
    /// Per hour: staffed share, supply [K], air [K], relative humidity, heat into the air,
    /// radiant and spilled plume heat [W], vapour [kg/s].
    share: [f64; HOURS],
    supply_k: [f64; HOURS],
    air_k: [f64; HOURS],
    rh: [f64; HOURS],
    heat_w: [f64; HOURS],
    radiant_w: [f64; HOURS],
    spilled_w: [f64; HOURS],
    vapour_kg_s: [f64; HOURS],
    /// Per station, per hour.
    stations: Vec<Vec<StationHour>>,
    /// Per appliance: radiating face, peak hourly radiant and spilled heat [W].
    appliances: Vec<(String, Option<String>, bool, f64, f64)>,
}

fn day_of(
    room: &RoomHeat,
    request: &HeatRequest,
    makeup: &[AirState; HOURS],
    doors: &SmallSet<String>,
) -> Result<Day, String> {
    let per_hour = room.steps / HOURS;
    if per_hour == 0 || per_hour * HOURS != room.steps {
        return Err(format!(
            "operation.heat: a day of {} steps does not split into hours",
            room.steps
        ));
    }
    if room.exhaust_dry_kg_s <= 0.0 {
        return Err(
            "operation.heat: no hood exhausts the kitchen, so nothing carries its heat out"
                .to_owned(),
        );
    }
    let mut lit = Vec::new();
    let mut day = Day {
        share: std::array::from_fn(|h| request.shift.share(h)),
        supply_k: [0.0; HOURS],
        air_k: [0.0; HOURS],
        rh: [0.0; HOURS],
        heat_w: [0.0; HOURS],
        radiant_w: [0.0; HOURS],
        spilled_w: [0.0; HOURS],
        vapour_kg_s: [0.0; HOURS],
        stations: vec![Vec::with_capacity(HOURS); request.stations.len()],
        appliances: Vec::new(),
    };
    for a in &room.appliances {
        let door = doors.contains(&a.fixture_id);
        let face = face_of(a, door, request.shields.get(&a.fixture_id).copied());
        if face.area_m2 <= 0.0 {
            return Err(format!(
                "operation.heat: {} has no area to radiate from",
                a.fixture_id
            ));
        }
        let [radiant, spilled, vapour] = [&a.radiant_w, &a.room_plume_w, &a.room_vapour_kg_s]
            .map(|series| hourly(series, per_hour));
        for h in 0..HOURS {
            day.radiant_w[h] += radiant[h];
            day.spilled_w[h] += spilled[h];
            day.vapour_kg_s[h] += vapour[h];
        }
        let peak = |x: &[f64; HOURS]| x.iter().copied().fold(0.0_f64, f64::max);
        day.appliances.push((
            a.fixture_id.clone(),
            a.hood_id.clone(),
            door,
            peak(&radiant),
            peak(&spilled),
        ));
        lit.push((face, radiant));
    }
    let shift = request.shift;
    for h in 0..HOURS {
        let s = supply(room, makeup[h], request.transfer)?;
        day.supply_k[h] = s.0;
        day.heat_w[h] = day.radiant_w[h]
            + day.spilled_w[h]
            + day.share[h] * (shift.sensible_w + shift.lighting_w);
        let crew = day.share[h] * shift.latent_w / SKIN_LATENT_J_KG;
        let air = room_air(room, s, day.heat_w[h], day.vapour_kg_s[h], crew)?;
        (day.air_k[h], day.rh[h]) = air;
        let exitance: Vec<(Face, f64)> = lit.iter().map(|(f, r)| (*f, r[h] / f.area_m2)).collect();
        for (i, st) in request.stations.iter().enumerate() {
            day.stations[i].push(station_hour(st, air, room.p_pa, &exitance)?);
        }
    }
    Ok(day)
}

fn r3(v: f64) -> JsonValue {
    num(round3(v))
}

fn peak_of(x: &[f64; HOURS]) -> f64 {
    x.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

#[allow(clippy::too_many_lines)]
fn day_json(name: &str, room: &RoomHeat, request: &HeatRequest, day: &Day) -> JsonValue {
    let hours: Vec<JsonValue> = (0..HOURS)
        .map(|h| {
            object(vec![
                ("hour", num(h as f64)),
                ("staffed_share", r3(day.share[h])),
                ("supply_k", r3(day.supply_k[h])),
                ("air_k", r3(day.air_k[h])),
                ("rh", r3(day.rh[h])),
                ("heat_w", r3(day.heat_w[h])),
                ("radiant_w", r3(day.radiant_w[h])),
                ("spilled_w", r3(day.spilled_w[h])),
                ("vapour_g_s", r3(1_000.0 * day.vapour_kg_s[h])),
            ])
        })
        .collect();
    let room_json = object(vec![
        ("supply_dry_kg_s", r3(room.exhaust_dry_kg_s)),
        ("makeup_dry_kg_s", r3(room.makeup_dry_kg_s)),
        ("peak_air_k", r3(peak_of(&day.air_k))),
        ("peak_rh", r3(peak_of(&day.rh))),
        ("peak_heat_w", r3(peak_of(&day.heat_w))),
        ("hours", JsonValue::Array(hours)),
    ]);
    let appliances = day
        .appliances
        .iter()
        .map(|(id, hood, door, radiant, spilled)| {
            object(vec![
                ("fixture_id", text(id)),
                ("hood_id", hood.as_deref().map_or(JsonValue::Null, text)),
                ("radiates_from", text(if *door { "door" } else { "top" })),
                ("peak_radiant_w", r3(*radiant)),
                ("peak_spilled_w", r3(*spilled)),
            ])
        })
        .collect();
    let stations = request
        .stations
        .iter()
        .zip(&day.stations)
        .map(|(st, hours)| {
            let mut counts = [0.0; 3];
            let mut peak: Option<usize> = None;
            let rows = hours
                .iter()
                .enumerate()
                .map(|(h, s)| {
                    let mut pairs = vec![
                        ("hour", num(h as f64)),
                        ("air_k", r3(day.air_k[h])),
                        ("rh", r3(day.rh[h])),
                        ("mrt_k", r3(s.mrt_k)),
                        ("globe_k", r3(s.globe_k)),
                        ("wbgt_k", r3(s.wbgt_k)),
                        ("heat_index_k", r3(s.heat_index_k)),
                    ];
                    if day.share[h] > 0.0 {
                        if peak.is_none_or(|p| s.wbgt_k > hours[p].wbgt_k) {
                            peak = Some(h);
                        }
                        if let Some(t) = &request.thresholds {
                            let crossed = t.crossed(day.air_k[h], s.globe_k, s.heat_index_k);
                            for (c, x) in counts.iter_mut().zip(crossed) {
                                if x {
                                    *c += day.share[h];
                                }
                            }
                            let names = ["in_scope", "high_radiant", "control"];
                            pairs.push((
                                "crossed",
                                strings(
                                    names
                                        .iter()
                                        .zip(crossed)
                                        .filter(|(_, x)| *x)
                                        .map(|(n, _)| *n),
                                ),
                            ));
                        }
                    }
                    object(pairs)
                })
                .collect();
            let mut pairs = vec![
                ("station_id", text(&st.id)),
                ("x_m", r3(st.x_m)),
                ("y_m", r3(st.y_m)),
                ("air_speed_m_s", r3(st.air_speed_m_s)),
            ];
            if let Some(p) = peak {
                pairs.push((
                    "peak",
                    object(vec![
                        ("hour", num(p as f64)),
                        ("wbgt_k", r3(hours[p].wbgt_k)),
                        ("globe_k", r3(hours[p].globe_k)),
                        ("mrt_k", r3(hours[p].mrt_k)),
                        ("air_k", r3(day.air_k[p])),
                        ("rh", r3(day.rh[p])),
                        ("heat_index_k", r3(hours[p].heat_index_k)),
                    ]),
                ));
            }
            if request.thresholds.is_some() {
                pairs.push(("hours_in_scope", r3(counts[0])));
                pairs.push(("hours_high_radiant", r3(counts[1])));
                pairs.push(("hours_control", r3(counts[2])));
            }
            pairs.push(("hours", JsonValue::Array(rows)));
            object(pairs)
        })
        .collect();
    object(vec![
        ("day_type", text(name)),
        ("room", room_json),
        ("appliances", JsonValue::Array(appliances)),
        ("stations", JsonValue::Array(stations)),
    ])
}

// ---------------------------------------------------------------------------------------------
// The section
// ---------------------------------------------------------------------------------------------

/// `operation.heat`'s station heat map over every day type of the operating month.
///
/// # Errors
/// A required input of `operation.heat` is missing or out of range, a station stands inside an
/// appliance, a shield names a fixture whose heat is not counted, the room heat cannot be
/// computed (see [`room_heat`]), or a WBGT balance refuses.
#[allow(clippy::too_many_lines)]
pub(crate) fn section(
    operation: Option<&JsonValue>,
    kitchen: Kitchen<'_>,
    month: Option<&OperatingMonth>,
    dir: &Path,
) -> Result<Option<JsonValue>, String> {
    let Some(JsonValue::Object(op)) = operation else {
        return Ok(None);
    };
    let Some(v) = field(op, "heat") else {
        return Ok(None);
    };
    let month = month.ok_or("operation.heat needs operation.schedule")?;
    let request = parse(v, kitchen.site)?;
    let design = makeup_day(operation, dir)?;
    let (makeup, makeup_json): ([AirState; HOURS], JsonValue) = match (request.makeup, &design) {
        (Some(s), _) => (
            [s; HOURS],
            object(vec![
                ("source", text("operation.heat.makeup_air")),
                ("supply_k", r3(s.t_k)),
                ("supply_rh", r3(s.pv_pa / psat_pa(s.t_k)?)),
            ]),
        ),
        (None, Some(d)) => {
            let mut hours = Vec::with_capacity(HOURS);
            for h in 0..HOURS {
                hours.push(object(vec![
                    ("hour", num(h as f64)),
                    ("outdoor_k", r3(d.outdoor_k[h])),
                    ("supply_k", r3(d.supply_k[h])),
                    ("supply_rh", r3(d.supply_pv_pa[h] / psat_pa(d.supply_k[h])?)),
                ]));
            }
            (
                std::array::from_fn(|h| AirState {
                    t_k: d.supply_k[h],
                    pv_pa: d.supply_pv_pa[h],
                }),
                object(vec![
                    (
                        "source",
                        text("operation.ventilation (hottest climate day)"),
                    ),
                    ("climate", text(&d.file)),
                    ("month", num(f64::from(d.month))),
                    ("day", num(f64::from(d.day))),
                    ("hours", JsonValue::Array(hours)),
                ]),
            )
        }
        (None, None) => {
            return Err(
                "operation.heat needs operation.heat.makeup_air (air_k, rh) or \
                        operation.ventilation.climate for the make-up air"
                    .to_owned(),
            );
        }
    };
    let mut not_computed: Vec<String> = kitchen
        .overhead
        .iter()
        .map(|id| {
            format!(
                "heat of {id}: an overhead fixture; the assembly gives its height above a pass, \
                 not the floor"
            )
        })
        .collect();
    if request.thresholds.is_none() {
        not_computed.push(
            "heat thresholds: operation.heat.thresholds is not given, so no hour is screened"
                .to_owned(),
        );
    }
    let mut sources = Vec::new();
    let mut days = Vec::new();
    for (i, run) in month.runs.iter().enumerate() {
        let room = room_heat(
            kitchen.lines,
            kitchen.free,
            kitchen.typed,
            month,
            kitchen.site,
            i,
        )?;
        for id in request.shields.keys() {
            if !room.appliances.iter().any(|a| &a.fixture_id == id) {
                return Err(format!(
                    "operation.heat.shields.{id} is not an appliance whose heat the map counts"
                ));
            }
        }
        for st in &request.stations {
            let (x, y) = (1_000.0 * st.x_m, 1_000.0 * st.y_m);
            if let Some(a) = room.appliances.iter().find(|a| {
                let [x0, y0, x1, y1] = a.rect;
                x > x0 && x < x1 && y > y0 && y < y1
            }) {
                return Err(format!(
                    "operation.heat.stations.{} stands inside {}",
                    st.id, a.fixture_id
                ));
            }
        }
        for m in &room.missing {
            let s = format!("heat not counted: {m}");
            if !not_computed.contains(&s) {
                not_computed.push(s);
            }
        }
        for b in &room.bases {
            if !sources.contains(b) {
                sources.push(b.clone());
            }
        }
        let day = day_of(&room, &request, &makeup, kitchen.doors)?;
        days.push(day_json(&run.day_type, &room, &request, &day));
    }
    let thresholds = request.thresholds.as_ref().map_or(JsonValue::Null, |t| {
        object(vec![
            ("scope_k", r3(t.scope_k)),
            ("control_k", r3(t.control_k)),
            ("radiant_control_k", r3(t.radiant_control_k)),
            ("radiant_excess_k", r3(t.radiant_excess_k)),
            ("basis", text(&t.basis)),
        ])
    });
    Ok(Some(object(vec![
        ("basis", text(&basis_for("station-heat", FAMILY))),
        ("source_bases", strings(sources.iter().map(String::as_str))),
        ("heights_m", JsonValue::Array(HEIGHTS_M.map(num).to_vec())),
        (
            "height_weights",
            JsonValue::Array(WEIGHTS.map(num).to_vec()),
        ),
        ("makeup_air", makeup_json),
        ("thresholds", thresholds),
        ("assumptions", strings(ASSUMPTIONS)),
        (
            "not_computed",
            strings(not_computed.iter().map(String::as_str)),
        ),
        ("day_types", JsonValue::Array(days)),
    ])))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CA: f64 = 300.928;

    fn thresholds() -> Thresholds {
        Thresholds {
            scope_k: CA,
            control_k: 303.706,
            radiant_control_k: CA,
            radiant_excess_k: 2.778,
            basis: "California Title 8 section 3396 (test)".to_owned(),
        }
    }

    /// A 600 x 800 mm griddle, 900 mm tall, front facing +x at x = 0.8 m.
    fn griddle(radiant_w: f64, plume_w: f64, steps: usize, on: (usize, usize)) -> ApplianceHeat {
        let series = |w: f64| -> Vec<f64> {
            (0..steps)
                .map(|k| if (on.0..on.1).contains(&k) { w } else { 0.0 })
                .collect()
        };
        ApplianceHeat {
            fixture_id: "griddle-1".to_owned(),
            rect: [0.0, 1_000.0, 800.0, 1_600.0],
            height_mm: 900.0,
            front: Side::XMax,
            radiant_w: series(radiant_w),
            room_plume_w: series(plume_w),
            room_vapour_kg_s: series(0.0),
            hood_id: Some("hood-1".to_owned()),
        }
    }

    /// A day of 24 hourly steps, one hood exhausting 1 kg/s of dry air, all of it replaced by
    /// make-up air.
    fn room(appliances: Vec<ApplianceHeat>) -> RoomHeat {
        RoomHeat {
            steps: HOURS,
            p_pa: 101_325.0,
            cp_air_j_kg_k: 1_006.0,
            boil_k: 373.12,
            exhaust_dry_kg_s: 1.0,
            makeup_dry_kg_s: 1.0,
            appliances,
            bases: vec!["test".to_owned()],
            missing: Vec::new(),
        }
    }

    fn request(shields: &[(&str, f64)]) -> HeatRequest {
        HeatRequest {
            stations: vec![
                Station {
                    id: "line".to_owned(),
                    x_m: 1.2,
                    y_m: 1.3,
                    air_speed_m_s: 0.25,
                },
                Station {
                    id: "prep".to_owned(),
                    x_m: 4.0,
                    y_m: 5.0,
                    air_speed_m_s: 0.15,
                },
            ],
            shift: Shift {
                from_h: 9.0,
                to_h: 21.5,
                sensible_w: 600.0,
                latent_w: 900.0,
                lighting_w: 400.0,
            },
            makeup: None,
            transfer: None,
            shields: shields
                .iter()
                .map(|(id, t)| ((*id).to_owned(), Shield { front: *t, top: *t }))
                .collect(),
            thresholds: Some(thresholds()),
        }
    }

    fn makeup(t_k: f64) -> [AirState; HOURS] {
        [AirState {
            t_k,
            pv_pa: 0.5 * psat_pa(t_k).expect("psat"),
        }; HOURS]
    }

    #[test]
    fn a_rectangle_subtends_its_closed_form_solid_angle() {
        // 2 x 2 m square, 1 m below its centre: 4 atan(1 / sqrt(3)) = 2 pi / 3.
        let f = Face {
            corners: [
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [1.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
            ],
            normal: [0.0, 0.0, 1.0],
            area_m2: 4.0,
            transmittance: 1.0,
        };
        let centre = f.view_from([0.0, 0.0, 1.0]) * 4.0 * std::f64::consts::PI;
        assert!(
            (centre - 2.0 * std::f64::consts::PI / 3.0).abs() < 1e-12,
            "{centre}"
        );
        // Over a corner of a 1 x 2 m quarter, 1 m up: atan(ab / (d sqrt(d2 + a2 + b2))).
        let q = Face {
            corners: [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 2.0, 0.0],
                [0.0, 2.0, 0.0],
            ],
            ..f
        };
        let corner = q.view_from([0.0, 0.0, 1.0]) * 4.0 * std::f64::consts::PI;
        let exact = (2.0_f64 / 6.0_f64.sqrt()).atan();
        assert!((corner - exact).abs() < 1e-12, "{corner} vs {exact}");
        // Behind the face it sees nothing; far off, about its area over the distance squared.
        assert!(f.view_from([0.0, 0.0, -1.0]).abs() < f64::EPSILON);
        let far = f.view_from([0.0, 0.0, 100.0]) * 4.0 * std::f64::consts::PI;
        let far_exact = 4.0 * (1.0 / (100.0 * 10_002.0_f64.sqrt())).atan();
        assert!((far - far_exact).abs() < 1e-16, "{far} vs {far_exact}");
        assert!((far - 4.0e-4).abs() < 1e-7, "{far}");
        eprintln!(
            "[kitchen_heat] solid angle centre={centre:.12} corner={corner:.12} far={far:.3e}"
        );
    }

    #[test]
    fn heat_index_matches_the_weather_service_table() {
        // NWS heat index chart values (F): (T, RH%) -> HI, to the chart's whole degree.
        for (t, rh, chart) in [
            (90.0, 70.0, 106.0),
            (86.0, 50.0, 88.0),
            (100.0, 40.0, 109.0),
            (80.0, 40.0, 80.0),
        ] {
            let hi = k_to_f(heat_index_k(f_to_k(t), rh / 100.0));
            eprintln!("[kitchen_heat] heat index T={t} F RH={rh} % -> {hi:.2} F (chart {chart})");
            assert!((hi - chart).abs() < 1.0, "T={t} RH={rh}: {hi} vs {chart}");
        }
        // Below 80 F the averaged simple form: 70 F at 50 % RH.
        let mild = k_to_f(heat_index_k(f_to_k(70.0), 0.5));
        assert!((mild - 0.5 * (0.5 * (70.0 + 61.0 + 2.4 + 4.7) + 70.0)).abs() < 1e-9);
    }

    #[test]
    fn with_no_appliances_on_every_station_is_the_room() {
        let r = room(vec![griddle(0.0, 0.0, HOURS, (0, 0))]);
        let day = day_of(&r, &request(&[]), &makeup(297.15), &SmallSet::new()).expect("day");
        for (i, hours) in day.stations.iter().enumerate() {
            for (h, s) in hours.iter().enumerate() {
                assert!(
                    (s.mrt_k - day.air_k[h]).abs() < 1e-9,
                    "station {i} hour {h}"
                );
                assert!(
                    (s.globe_k - day.air_k[h]).abs() < 1e-6,
                    "station {i} hour {h}"
                );
            }
        }
        // Off shift, the room is the supply.
        assert!((day.air_k[3] - 297.15).abs() < 1e-9, "{}", day.air_k[3]);
        // On shift the crew and lights warm it by (600 + 400) W / (1 kg/s * cp).
        let cp = 1_006.0 + humidity_ratio(makeup(297.15)[0], 101_325.0) * CP_VAPOUR_J_KG_K;
        assert!((day.air_k[12] - 297.15 - 1_000.0 / cp).abs() < 1e-6);
        eprintln!(
            "[kitchen_heat] no appliances: air 03h={:.3} K 12h={:.3} K rh 12h={:.3}",
            day.air_k[3], day.air_k[12], day.rh[12]
        );
    }

    #[test]
    fn a_planted_radiant_shield_lowers_the_globe_temperature() {
        let r = room(vec![griddle(3_000.0, 800.0, HOURS, (10, 14))]);
        let bare = day_of(&r, &request(&[]), &makeup(297.15), &SmallSet::new()).expect("bare");
        let shielded = day_of(
            &r,
            &request(&[("griddle-1", 0.2)]),
            &makeup(297.15),
            &SmallSet::new(),
        )
        .expect("shielded");
        let (b, s) = (bare.stations[0][12], shielded.stations[0][12]);
        eprintln!(
            "[kitchen_heat] shield: line globe {:.3} -> {:.3} K, wbgt {:.3} -> {:.3} K, air {:.3} K",
            b.globe_k, s.globe_k, b.wbgt_k, s.wbgt_k, bare.air_k[12]
        );
        assert!(
            b.globe_k > bare.air_k[12] + 0.5,
            "the griddle warms the line globe"
        );
        assert!(
            s.globe_k < b.globe_k - 0.2,
            "{} vs {}",
            s.globe_k,
            b.globe_k
        );
        assert!(s.wbgt_k < b.wbgt_k);
        // The shield moves no heat out of the room: the air is the same.
        assert!((bare.air_k[12] - shielded.air_k[12]).abs() < 1e-12);
        // The far prep station barely sees the griddle.
        assert!(bare.stations[1][12].globe_k < b.globe_k - 0.5);
        // A door appliance radiates through its front instead: the line sees more of it.
        let doors: SmallSet<String> = ["griddle-1".to_owned()].into();
        let door = day_of(&r, &request(&[]), &makeup(297.15), &doors).expect("door");
        assert!(door.stations[0][12].mrt_k > b.mrt_k);
    }

    #[test]
    fn threshold_flags_land_on_the_right_hours() {
        // 12 kW of radiant and spilled heat from 11:00 to 14:00 into 1 kg/s of supply at 296 K.
        let r = room(vec![griddle(4_000.0, 8_000.0, HOURS, (11, 14))]);
        let req = request(&[]);
        let day = day_of(&r, &req, &makeup(296.0), &SmallSet::new()).expect("day");
        let json = day_json("weekday", &r, &req, &day);
        let JsonValue::Object(m) = &json else {
            panic!("object")
        };
        let JsonValue::Array(stations) = &m["stations"] else {
            panic!("stations")
        };
        let JsonValue::Object(line) = &stations[0] else {
            panic!("line")
        };
        let JsonValue::Array(hours) = &line["hours"] else {
            panic!("hours")
        };
        let crossed = |h: usize| -> Vec<String> {
            let JsonValue::Object(row) = &hours[h] else {
                panic!("row")
            };
            match row.get("crossed") {
                Some(JsonValue::Array(a)) => a
                    .iter()
                    .map(|x| match x {
                        JsonValue::String(s) => s.clone(),
                        _ => panic!("name"),
                    })
                    .collect(),
                _ => Vec::new(),
            }
        };
        for h in 0..HOURS {
            let c = crossed(h);
            eprintln!(
                "[kitchen_heat] hour {h:02}: air {:.2} K globe {:.2} K hi {:.2} K crossed {c:?}",
                day.air_k[h], day.stations[0][h].globe_k, day.stations[0][h].heat_index_k
            );
            if (11..14).contains(&h) {
                assert!(c.contains(&"control".to_owned()), "hour {h}: {c:?}");
                assert!(c.contains(&"in_scope".to_owned()), "hour {h}: {c:?}");
            } else {
                assert!(c.is_empty(), "hour {h}: {c:?}");
            }
        }
        // Off shift nothing is screened even when hot: move the heat to 22:00-24:00.
        let late = room(vec![griddle(4_000.0, 8_000.0, HOURS, (22, 24))]);
        let d = day_of(&late, &req, &makeup(296.0), &SmallSet::new()).expect("late");
        let j = day_json("weekday", &late, &req, &d);
        let JsonValue::Object(m) = &j else {
            panic!("object")
        };
        let JsonValue::Array(st) = &m["stations"] else {
            panic!("stations")
        };
        let JsonValue::Object(line) = &st[0] else {
            panic!("line")
        };
        assert_eq!(line.get("hours_control"), Some(&num(0.0)));
        assert!(d.air_k[22] > CA + 3.0, "{}", d.air_k[22]);
        // The half-hour of shift in 21:00 counts half an hour.
        assert!((req.shift.share(21) - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn the_map_is_deterministic_and_transfer_air_is_required_when_the_make_up_air_falls_short() {
        let r = room(vec![griddle(3_000.0, 800.0, HOURS, (10, 14))]);
        let req = request(&[]);
        let a = day_of(&r, &req, &makeup(297.15), &SmallSet::new()).expect("a");
        let b = day_of(&r, &req, &makeup(297.15), &SmallSet::new()).expect("b");
        assert_eq!(a, b);
        let short = RoomHeat {
            makeup_dry_kg_s: 0.85,
            ..r.clone()
        };
        let err = day_of(&short, &req, &makeup(297.15), &SmallSet::new()).expect_err("short");
        assert!(err.contains("transfer_air"), "{err}");
        let with = HeatRequest {
            transfer: Some(AirState {
                t_k: 299.15,
                pv_pa: 0.5 * psat_pa(299.15).expect("psat"),
            }),
            ..req
        };
        let mixed = day_of(&short, &with, &makeup(297.15), &SmallSet::new()).expect("mixed");
        assert!((mixed.supply_k[0] - (0.85 * 297.15 + 0.15 * 299.15)).abs() < 1e-9);
        let none = RoomHeat {
            exhaust_dry_kg_s: 0.0,
            makeup_dry_kg_s: 0.0,
            ..r
        };
        let err = day_of(&none, &with, &makeup(297.15), &SmallSet::new()).expect_err("none");
        assert!(err.contains("no hood exhausts"), "{err}");
    }

    /// frankensim-jm0o9.3.6 (Item 3): steady two-zone room heat matches closed form
    /// `T_upper - T_supply = Q_upper / (m_upper * c_p)` to `< 1e-9`, closes both layer energy
    /// books, runs cooler in the occupied zone (`1.1 m`) than one well-mixed zone, and obeys
    /// AF-514: moving a declared share of radiant heat to the lower layer raises the `1.1 m`
    /// station temperature and WBGT while lowering the upper layer temperature.
    #[test]
    fn two_zone_room_heat_matches_closed_form_closes_layer_books_and_obeys_radiant_split_ordering()
    {
        let alloc = TwoZoneLayerAllocation::default();
        assert!(!TwoZoneLayerAllocation::cited_basis().is_empty());
        let supply_k = 295.15;
        let supply_w = 0.008;
        let m_exh = 2.0_f64;
        let cp_air = 1_005.0_f64;
        let p_pa = 101_325.0_f64;
        let boil_k = 373.15;
        let radiant_w = 6_000.0;
        let spilled_w = 8_000.0;
        let crew_w = 1_200.0;
        let light_w = 1_000.0;

        let zone = solve_steady_two_zone(
            alloc, supply_k, supply_w, m_exh, cp_air, p_pa, boil_k, radiant_w, spilled_w, crew_w,
            light_w, 0.0, 0.0004,
        )
        .expect("steady two-zone");
        assert_eq!(zone.basis, "ungraded");
        assert!(zone.stratified);

        // 1. Exact EV-301 closed form to < 1e-9 on both layers.
        let expected_dt_up = zone.q_upper_w / (zone.m_upper_kg_s * zone.cp_moist_j_kg_k);
        let expected_dt_lo = zone.q_lower_w / (zone.m_lower_kg_s * zone.cp_moist_j_kg_k);
        assert!(
            ((zone.upper_air_k - supply_k) - expected_dt_up).abs() < 1.0e-9,
            "upper rise {:.12} vs closed form {:.12}",
            zone.upper_air_k - supply_k,
            expected_dt_up
        );
        assert!(
            ((zone.lower_air_k - supply_k) - expected_dt_lo).abs() < 1.0e-9,
            "lower rise {:.12} vs closed form {:.12}",
            zone.lower_air_k - supply_k,
            expected_dt_lo
        );

        // 2. Layer energy books close to machine precision.
        assert!(zone.lower_energy_residual_w.abs() < 1.0e-9);
        assert!(zone.upper_energy_residual_w.abs() < 1.0e-9);
        assert!(zone.total_energy_residual_w.abs() < 1.0e-9);
        let q_tot = radiant_w + spilled_w + crew_w + light_w;
        let t_well_mixed = supply_k + q_tot / (m_exh * zone.cp_moist_j_kg_k);
        assert!(
            zone.lower_air_k < t_well_mixed && t_well_mixed < zone.upper_air_k,
            "stratified room must put lower zone ({:.2} K) below well-mixed ({t_well_mixed:.2} K) \
             and upper zone ({:.2} K) above it",
            zone.lower_air_k,
            zone.upper_air_k
        );

        // 3. AF-514: moving a declared share of radiant heat from upper to lower layer raises the
        //    1.1 m station temperature & WBGT and lowers the upper layer temperature.
        let mut shifted_alloc = alloc;
        shifted_alloc.radiant_lower_share = 0.65;
        let shifted = solve_steady_two_zone(
            shifted_alloc,
            supply_k,
            supply_w,
            m_exh,
            cp_air,
            p_pa,
            boil_k,
            radiant_w,
            spilled_w,
            crew_w,
            light_w,
            0.0,
            0.0004,
        )
        .expect("shifted two-zone");
        assert!(shifted.stratified);
        assert!(shifted.total_energy_residual_w.abs() < 1.0e-9);

        let st_base = evaluate_two_zone_station_wbgt(
            &zone,
            0.25,
            p_pa,
            [
                zone.lower_air_k + 6.0,
                zone.lower_air_k + 8.0,
                zone.upper_air_k + 4.0,
            ],
        )
        .expect("base station");
        let st_shifted = evaluate_two_zone_station_wbgt(
            &shifted,
            0.25,
            p_pa,
            [
                shifted.lower_air_k + 6.0,
                shifted.lower_air_k + 8.0,
                shifted.upper_air_k + 4.0,
            ],
        )
        .expect("shifted station");
        assert_eq!(st_base.basis, "ungraded");
        assert!(
            st_shifted.height_air_k[1] > st_base.height_air_k[1],
            "1.1 m station air temperature must rise when radiant heat moves to lower layer \
             ({:.3} vs {:.3} K)",
            st_shifted.height_air_k[1],
            st_base.height_air_k[1]
        );
        assert!(
            shifted.upper_air_k < zone.upper_air_k,
            "upper layer temperature must drop when radiant heat moves to lower layer \
             ({:.3} vs {:.3} K)",
            shifted.upper_air_k,
            zone.upper_air_k
        );
        assert!(
            st_shifted.wbgt_k > st_base.wbgt_k,
            "ISO 7243 1:2:1 weighted WBGT (75% in lower zone) must rise ({:.3} vs {:.3} K)",
            st_shifted.wbgt_k,
            st_base.wbgt_k
        );
    }
}
