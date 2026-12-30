//! The operating month of a kitchen (beads `frankensim-hzfis.4.2`-`.4.4`): the request's
//! appliances run through their days on the appliance-day engine
//! ([`crate::kitchen_appliance`]), metered and priced. `kitchen-run` adds the result as its
//! `bill` section when the request has an `operation.schedule`; without one the report is
//! unchanged.
//!
//! - **Bill** (`operation.schedule`, `operation.tariff`): day types with their counts per
//!   month. Each modelled appliance runs its [`OperatingDay`] on every day type (one a day type
//!   does not list is off all day, its pilot still burning); a fixture without a model runs a
//!   typed duty (a fraction of its rated power per interval, labelled `typed_duty`) or is listed
//!   under `not_computed`. The summed electric power goes through the 900 s
//!   [`UtilityDemandMeterComponent`]; each fixture's share of a day's peak is its mean power over
//!   the peak window, so the shares sum to the peak. Electricity is priced by time-of-use window,
//!   the month's peak at the demand rate, gas per therm (and per therm-hour of its peak when the
//!   tariff has a gas demand charge), plus fixed charges. With `operation.carbon` (the
//!   operator's kg CO2 per kWh of their grid and per therm of gas), the month's CO2.
//! - **Start-up card** (`operation.startup`): switch-on times with every listed appliance ready
//!   by its ready-by time that cost the month least at the tariff (demand and energy); without a
//!   tariff, those that cut the start-up day's 900 s peak. Ties go to the least energy spent
//!   idling before ready-by. The search is a deterministic multi-start coordinate pattern search
//!   over the appliances' preheat curves (each computed once from cold and shifted, exact on the
//!   step grid), and the times in the operator's own schedule are one of its starts; the chosen
//!   times and the all-on-at-staff-arrival baseline are then re-run in full.
//! - **Idle-setback advisor** (`operation.setback`): each appliance's idle hours and what they
//!   cost, and what a setback (a lower set point, or a lower burner setting) or switching off in
//!   the idle gaps before a food load would save, with the minutes of readiness lost (the extra
//!   time the next load takes to recover), ranked by money saved a year.
//! - **Fryer oil life** (`operation.oil`, bead `frankensim-hzfis.12`; its own `oil` section):
//!   each fryer's total polar materials (TPM) through the operator's week from a fresh fill. The
//!   days are the appliance-day engine's, whose vat ages its oil at every step's temperature;
//!   the week adds the food's oil uptake, the operator's top-off and filtering, and changes the
//!   oil at the close before a day would take it to the discard limit. It reports the discard
//!   day, the steady cycle's fresh oil and cost a month, and the same under the setback
//!   advisor's setback and switch-off, so an idle setback reports its oil savings beside its
//!   energy. Each day type splits the oil one vat loses into oil absorbed by the food and
//!   the film left on its surface after draining. Both count toward the same top-off.
//!
//! Every day type is one day, midnight to midnight, starting with the meter's window empty.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::Path;

use crate::json_read::{SmallMap, SmallSet, sort_slice_by, sort_usize_by};

use fs_multiphase::OilCardV1;
use fs_ports::component::{Component, Proposal};
use fs_scenario::kitchen::{
    FixtureInstance, HeatingSourceKind, JsonValue, KitchenAssembly, barometric_pressure_pa,
};
use fs_thermal::facility::{
    NSF3_SANITIZING_RINSE_MIN_K, UtilityDemandMeterComponent, UtilityDemandMeterState,
};

use crate::kitchen_appliance::{
    AirFryerSpec, BoosterSpec, BurnerFuel, BurnerStyle, CabinetCalibration, CabinetSpec,
    DayAppliance, DayEvent, DayPhase, DayTrace, EMISSIVITY_WATER, FoodLoad, FryerSpec, GRADED,
    GriddleCalibration, GriddleSpec, HobBurner, KettleSpec, MicrowaveOvenSpec, OperatingDay,
    OvenFoodFaceSplit, OvenSpec, PanBase, PanMaterial, PotSpec, SteamGenerator, SteamLossModel,
    StripLampSpec, THERM_J, ToasterSpec, WaterBathSpec, WaterUse, basis_at, basis_for,
    calibrate_cabinet, calibrate_convection_oven, calibrate_griddle, calibrate_steam_leak,
    cookware_max_safe_k, cookware_surface_emissivity, k_to_f, load_cooking_oil_card, run_day,
    with_cx,
};
use crate::kitchen_cooling::parse_cabinet_fields;
use crate::kitchen_food::{ClosureFamily, FoodCard, FoodGeometry, FoodSpec, find_food_card};
use crate::kitchen_run::{field, num, num_in, obj_of, object, only_fields, round3, strings, text};

/// One operating day [s]: every day type is simulated midnight to midnight.
pub const DAY_S: f64 = 86_400.0;
/// Billing demand window [s].
pub const DEMAND_WINDOW_S: f64 = 900.0;
/// Resolution of the start-up card's switch-on times [s] (rounded up to the step grid).
pub const STARTUP_GRID_S: f64 = 60.0;
/// How far the start-up card runs an appliance on to find a preheat that overruns its ready-by
/// time [s].
const PREHEAT_SEARCH_S: f64 = 4.0 * 3_600.0;
/// Two start-up cards whose peaks [kW] or monthly charges differ by less than this are a tie,
/// broken on idle energy.
const CARD_TIE: f64 = 1.0e-6;
/// Stream seed of the appliance days and meters.
const SEED: u64 = 4_402;

// ---------------------------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------------------------

/// An appliance model: what runs the fixture's day, and how many identical units it has.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    /// The appliance-day model of one unit.
    pub appliance: DayAppliance,
    /// Identical units running the same day (vats of a battery, burners of a range, zones of a
    /// suite).
    pub units: f64,
}

impl Model {
    /// Kitchen family of this model.
    #[must_use]
    pub const fn family(&self) -> &'static str {
        match self.appliance {
            DayAppliance::Fryer(_) => "commercial-deep-fryers",
            DayAppliance::GasHob { .. } => "gas-ranges-and-woks",
            DayAppliance::InductionHob { .. } => "electric-and-induction-ranges",
            DayAppliance::Oven { .. } => "commercial-ovens-and-steamers",
            DayAppliance::Griddle { .. } => "griddles-charbroilers-and-salamanders",
            DayAppliance::Cabinet { .. } => "hot-holding-cabinets-and-cambros",
            DayAppliance::Kettle { .. } => "boiling-pots-tilt-skillets-and-kettles",
            DayAppliance::Booster { .. } => "dish-pit-booster-heater-and-warewasher-load",
            DayAppliance::HeatLamp { .. } => "overhead-ir-heat-lamps",
            DayAppliance::WaterBath { .. } => "sous-vide-immersion-circulators",
            DayAppliance::Toaster { .. } => "conveyor-and-popup-toasters",
            DayAppliance::AirFryer { .. } => "commercial-air-fryers",
            DayAppliance::Microwave { .. } => "commercial-microwaves",
        }
    }

    /// The family whose committed grades may label this model's outputs: its own, except a gas
    /// burner other than the graded open top on natural gas, or an induction pan other than the
    /// graded tri-ply at the pot's diameter, which no reference measured and so have none (`""`,
    /// which `basis_for` labels `ungraded`).
    #[must_use]
    pub fn grade_family(&self) -> &'static str {
        match &self.appliance {
            DayAppliance::Fryer(spec)
                if spec.oil != OilCardV1::canola_refined()
                    && spec.oil != OilCardV1::peanut_refined() =>
            {
                ""
            }
            DayAppliance::GasHob { burner, .. } if !burner.is_reference() => "",
            DayAppliance::InductionHob { pan, .. } if !pan.is_reference() => "",
            DayAppliance::Oven { spec, .. }
                if spec.food_face_split.is_some()
                    || spec.steam.is_some_and(|g| g.losses.is_some()) =>
            {
                ""
            }
            _ => self.family(),
        }
    }

    /// The set point the model holds when its day gives none (fryers, ovens, griddles, holding
    /// cabinets, kettles, dish boosters, water baths, air fryers); hobs hold the boil, and a heat
    /// lamp, a toaster and a microwave oven have no thermostat.
    #[must_use]
    pub const fn own_setpoint_k(&self) -> Option<f64> {
        match &self.appliance {
            DayAppliance::Fryer(spec) => Some(spec.setpoint_k),
            DayAppliance::Oven { setpoint_k, .. }
            | DayAppliance::Griddle { setpoint_k, .. }
            | DayAppliance::Cabinet { setpoint_k, .. }
            | DayAppliance::Kettle { setpoint_k, .. }
            | DayAppliance::Booster { setpoint_k, .. }
            | DayAppliance::WaterBath { setpoint_k, .. }
            | DayAppliance::AirFryer { setpoint_k, .. } => Some(*setpoint_k),
            _ => None,
        }
    }
}

/// A fixture without a model: a fraction of its rated power per interval.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedDuty {
    /// Rated electric power or gas firing (HHV) [W].
    pub rated_w: f64,
    /// Whether the fixture burns gas.
    pub gas: bool,
    /// Interval of each fraction [s].
    pub step_s: f64,
    /// Fraction of rated power in each interval, covering the day.
    pub fractions: Vec<f64>,
}

/// One kind of day (weekday, weekend, catering day) and how often it comes.
#[derive(Debug, Clone, PartialEq)]
pub struct DayType {
    /// Days of this type in a month.
    pub days_per_month: f64,
    /// The day of each modelled appliance that runs on this day type.
    pub(crate) days: SmallMap<String, OperatingDay>,
    /// Typed duties of fixtures without a model.
    pub(crate) typed: SmallMap<String, TypedDuty>,
}

/// A parsed `operation.schedule`.
#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    /// Simulation step [s]: a whole number of seconds dividing 900.
    pub step_s: f64,
    /// Kitchen air temperature [K].
    pub room_k: f64,
    /// Site pressure [Pa].
    pub p_pa: f64,
    /// Appliance models by fixture id.
    pub(crate) models: SmallMap<String, Model>,
    /// Day types by name.
    pub(crate) day_types: SmallMap<String, DayType>,
    /// Powered fixtures with neither a model nor a typed duty: not in the bill.
    pub not_computed: Vec<String>,
}

impl Schedule {
    /// Steps in a day.
    #[must_use]
    pub fn steps(&self) -> usize {
        (DAY_S / self.step_s).round() as usize
    }

    /// The day `fixture` runs on `day_type`: its listed day, or switched off all day.
    #[must_use]
    pub fn day(&self, day_type: &str, fixture: &str) -> OperatingDay {
        self.day_types
            .get(day_type)
            .and_then(|d| d.days.get(fixture))
            .cloned()
            .unwrap_or_else(|| OperatingDay {
                horizon_s: DAY_S,
                step_s: self.step_s,
                room_k: self.room_k,
                p_pa: self.p_pa,
                on: Vec::new(),
                setpoints: Vec::new(),
                settings: Vec::new(),
                loads: Vec::new(),
                door_openings: Vec::new(),
                steam: Vec::new(),
                water: Vec::new(),
            })
    }
}

/// A time-of-use window of the energy rate.
#[derive(Debug, Clone, PartialEq)]
pub struct TouPeriod {
    /// Name on the bill (`on-peak`).
    pub name: String,
    /// Start, hours after midnight.
    pub from_h: f64,
    /// End (exclusive), hours after midnight.
    pub to_h: f64,
    /// Energy rate [currency/kWh].
    pub per_kwh: f64,
    /// Day types the window applies to; empty = every day type.
    pub day_types: Vec<String>,
}

impl TouPeriod {
    fn applies(&self, day_type: &str) -> bool {
        self.day_types.is_empty() || self.day_types.iter().any(|d| d == day_type)
    }
}

/// A gas demand charge on the month's peak gas rate.
#[derive(Debug, Clone, PartialEq)]
pub struct GasDemand {
    /// Rate [currency per therm/h per month].
    pub per_therm_hour_month: f64,
    /// Window the peak gas rate is averaged over [s].
    pub window_s: f64,
}

/// A parsed `operation.tariff`.
#[derive(Debug, Clone, PartialEq)]
pub struct Tariff {
    /// ISO 4217 code of every amount.
    pub currency: String,
    /// Fixed charges a month.
    pub fixed_per_month: f64,
    /// Energy rate outside every time-of-use window [currency/kWh].
    pub energy_per_kwh: f64,
    /// Time-of-use windows.
    pub tou: Vec<TouPeriod>,
    /// Demand rate on the month's 900 s peak [currency/kW-month].
    pub demand_per_kw_month: f64,
    /// Gas rate [currency/therm].
    pub gas_per_therm: f64,
    /// Gas demand charge, when the tariff has one.
    pub gas_demand: Option<GasDemand>,
}

impl Tariff {
    /// Refuse negative or non-finite rates, empty or reversed windows and windows that overlap
    /// on a day type they share.
    ///
    /// # Errors
    /// The first problem found, named.
    pub fn validate(&self) -> Result<(), String> {
        if self.currency.len() != 3 || !self.currency.bytes().all(|b| b.is_ascii_uppercase()) {
            return Err(format!(
                "tariff currency {:?} must be a three-letter ISO 4217 code",
                self.currency
            ));
        }
        for (name, v) in [
            ("fixed_per_month", self.fixed_per_month),
            ("energy_per_kwh", self.energy_per_kwh),
            ("demand_per_kw_month", self.demand_per_kw_month),
            ("gas_per_therm", self.gas_per_therm),
        ] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!("tariff {name} must be finite and non-negative"));
            }
        }
        let mut names = SmallSet::new();
        for p in &self.tou {
            if p.name.is_empty() || !names.insert(p.name.as_str()) {
                return Err(format!(
                    "tariff window name {:?} is empty or repeated",
                    p.name
                ));
            }
            if !(0.0..24.0).contains(&p.from_h) || !(p.to_h > p.from_h && p.to_h <= 24.0) {
                return Err(format!(
                    "tariff window {} must run forward within the day: from_h {} to_h {}",
                    p.name, p.from_h, p.to_h
                ));
            }
            if !(p.per_kwh.is_finite() && p.per_kwh >= 0.0) {
                return Err(format!(
                    "tariff window {} rate must be non-negative",
                    p.name
                ));
            }
        }
        for (i, a) in self.tou.iter().enumerate() {
            for b in &self.tou[i + 1..] {
                let share_day = a.day_types.is_empty()
                    || b.day_types.is_empty()
                    || a.day_types.iter().any(|d| b.day_types.contains(d));
                if share_day && a.from_h < b.to_h && b.from_h < a.to_h {
                    return Err(format!(
                        "tariff windows {} and {} overlap on a day type they share",
                        a.name, b.name
                    ));
                }
            }
        }
        if let Some(g) = &self.gas_demand {
            if !(g.per_therm_hour_month.is_finite() && g.per_therm_hour_month >= 0.0) {
                return Err("tariff gas demand rate must be non-negative".to_owned());
            }
            if !(g.window_s >= 60.0 && g.window_s <= DAY_S) {
                return Err("tariff gas demand window must lie in [60 s, 1 day]".to_owned());
            }
        }
        Ok(())
    }

    /// One day's electric energy split by window: kWh in each time-of-use window (tariff order)
    /// and kWh outside them. Power is constant over each step; a step that straddles a window
    /// edge is split at the edge.
    #[must_use]
    pub fn split_energy(
        &self,
        day_type: &str,
        electric_kw: &[f64],
        step_s: f64,
    ) -> (Vec<f64>, f64) {
        let mut by = vec![0.0; self.tou.len()];
        let mut rest = 0.0;
        for (k, &kw) in electric_kw.iter().enumerate() {
            let (a, b) = (k as f64 * step_s, (k + 1) as f64 * step_s);
            let kwh = kw * step_s / 3_600.0;
            let mut left = kwh;
            for (i, p) in self.tou.iter().enumerate() {
                if !p.applies(day_type) {
                    continue;
                }
                let overlap = (b.min(p.to_h * 3_600.0) - a.max(p.from_h * 3_600.0)).max(0.0);
                if overlap > 0.0 {
                    let share = kwh * overlap / step_s;
                    by[i] += share;
                    left -= share;
                }
            }
            rest += left;
        }
        (by, rest)
    }

    /// Cost of one day's electric energy.
    #[must_use]
    pub fn energy_cost(&self, day_type: &str, electric_kw: &[f64], step_s: f64) -> f64 {
        let (by, rest) = self.split_energy(day_type, electric_kw, step_s);
        by.iter()
            .zip(&self.tou)
            .map(|(kwh, p)| kwh * p.per_kwh)
            .sum::<f64>()
            + rest * self.energy_per_kwh
    }
}

/// `operation.startup`: the day type the card is for, when staff arrive, and when each listed
/// appliance must be ready.
#[derive(Debug, Clone, PartialEq)]
pub struct StartupRequest {
    /// Day type.
    pub day_type: String,
    /// Earliest switch-on [s after midnight]; the baseline switches everything on then.
    pub staff_arrive_s: f64,
    /// Ready-by time of each appliance [s after midnight].
    pub(crate) ready_by: SmallMap<String, f64>,
}

/// What an idle setback does to an appliance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Setback {
    /// Hold this set point in the idle gaps [K] (fryers, induction).
    Setpoint(f64),
    /// Turn the burner down to this fraction of full input in the idle gaps (gas hobs).
    Setting(f64),
}

/// `operation.setback`: the shortest idle gap worth acting on and each appliance's setback.
#[derive(Debug, Clone, PartialEq)]
pub struct SetbackRequest {
    /// Idle gaps shorter than this are left alone [s].
    pub min_gap_s: f64,
    /// Setback by fixture id.
    pub(crate) appliances: SmallMap<String, Setback>,
}

// ---------------------------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------------------------

#[inline(never)]
pub(crate) fn req<'a>(
    m: &'a BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<&'a JsonValue, String> {
    field(m, key).ok_or_else(|| format!("{path}.{key} is required"))
}

#[inline(never)]
pub(crate) fn str_in<'a>(
    m: &'a BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<&'a str, String> {
    match req(m, key, path)? {
        JsonValue::String(s) => Ok(s),
        _ => Err(format!("{path}.{key} must be a string")),
    }
}

#[inline(never)]
pub(crate) fn whole_in(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
    lo: f64,
    hi: f64,
) -> Result<f64, String> {
    let v = num_in(m, key, path, lo, hi)?;
    if v.fract() == 0.0 {
        Ok(v)
    } else {
        Err(format!("{path}.{key} must be a whole number"))
    }
}

#[inline(never)]
fn bool_in(m: &BTreeMap<String, JsonValue>, key: &str, path: &str) -> Result<bool, String> {
    match req(m, key, path)? {
        JsonValue::Bool(b) => Ok(*b),
        _ => Err(format!("{path}.{key} must be true or false")),
    }
}

/// An optional array of `[a, b]` number pairs.
fn time_pairs(v: Option<&JsonValue>, path: &str) -> Result<Vec<(f64, f64)>, String> {
    let Some(v) = v else {
        return Ok(Vec::new());
    };
    let JsonValue::Array(items) = v else {
        return Err(format!("{path} must be an array of [a, b] pairs"));
    };
    items
        .iter()
        .map(|item| match item {
            JsonValue::Array(p) => match p.as_slice() {
                [JsonValue::Number(a), JsonValue::Number(b)] => Ok((*a, *b)),
                _ => Err(format!("{path}: every entry must be a pair of numbers")),
            },
            _ => Err(format!("{path}: every entry must be a pair of numbers")),
        })
        .collect()
}

fn parse_pot(v: &JsonValue, p: &str) -> Result<PotSpec, String> {
    let m = obj_of(v, p)?;
    Ok(PotSpec {
        water_kg: num_in(m, "water_kg", p, 0.01, 500.0)?,
        vessel_kg: num_in(m, "vessel_kg", p, 0.01, 200.0)?,
        vessel_cp: num_in(m, "vessel_cp_j_kg_k", p, 100.0, 5_000.0)?,
        diameter_m: num_in(m, "diameter_m", p, 0.05, 1.5)?,
        height_m: num_in(m, "height_m", p, 0.03, 1.5)?,
        emissivity: num_in(m, "emissivity", p, 0.01, 1.0)?,
    })
}

/// Parse the appliance model at path `p` for fixture `id` (`fx`), checking that its kind fits
/// the fixture's heating source.
pub(crate) fn parse_model(
    p: &str,
    id: &str,
    v: &JsonValue,
    fx: &FixtureInstance,
    session: &mut Session<'_>,
) -> Result<Model, String> {
    let p = p.to_owned();
    let m = obj_of(v, &p)?;
    let kind = str_in(m, "kind", &p)?;
    let units = whole_in(m, "units", &p, 1.0, 64.0)?;
    let fits = match kind {
        "fryer" => matches!(fx.heating_source, HeatingSourceKind::ElectricResistance),
        "gas_hob" => matches!(fx.heating_source, HeatingSourceKind::GasBurner),
        "induction_hob" => matches!(fx.heating_source, HeatingSourceKind::InductionCoil),
        "oven" | "griddle" | "cabinet" | "kettle" | "dish_booster" | "heat_lamp" | "water_bath"
        | "toaster" | "air_fryer" | "microwave" => {
            matches!(fx.heating_source, HeatingSourceKind::ElectricResistance)
        }
        other => return Err(unknown_kind(&p, other)),
    };
    if !fits {
        return Err(format!(
            "{p}: a {kind} model cannot run fixture {id}, which is heated by {:?}",
            fx.heating_source
        ));
    }
    Ok(Model {
        appliance: session.appliance(&p, v)?,
        units,
    })
}

/// The appliance a model at `p` describes (`kind` fryer, gas_hob, induction_hob, oven, griddle,
/// cabinet, kettle, dish_booster, heat_lamp, water_bath, toaster, air_fryer or microwave), apart
/// from the fixture it runs.
pub(crate) fn parse_appliance(p: &str, v: &JsonValue) -> Result<DayAppliance, String> {
    let m = obj_of(v, p)?;
    let appliance = match str_in(m, "kind", p)? {
        "fryer" => {
            let oil = match str_in(m, "oil", p)? {
                "canola-refined" => OilCardV1::canola_refined(),
                "peanut-refined" => OilCardV1::peanut_refined(),
                other => load_cooking_oil_card(other).map_err(|e| format!("{p}.oil: {e}"))?,
            };
            let spec = FryerSpec {
                rated_w: num_in(m, "rated_w", p, 1.0, 1.0e6)?,
                element_rated_v: num_in(m, "element_rated_v", p, 1.0, 1_000.0)?,
                supply_v: num_in(m, "supply_v", p, 1.0, 1_000.0)?,
                active_oil_kg: num_in(m, "active_oil_kg", p, 0.1, 500.0)?,
                coldzone_oil_kg: num_in(m, "coldzone_oil_kg", p, 0.0, 500.0)?,
                vat_width_m: num_in(m, "vat_width_m", p, 0.05, 3.0)?,
                vat_depth_m: num_in(m, "vat_depth_m", p, 0.05, 3.0)?,
                vat_height_m: num_in(m, "vat_height_m", p, 0.05, 3.0)?,
                setpoint_k: num_in(m, "setpoint_k", p, 300.0, 600.0)?,
                frypot_sheet_m: num_in(m, "frypot_sheet_m", p, 1.0e-4, 0.02)?,
                thermostat_differential_k: num_in(m, "thermostat_differential_k", p, 0.01, 30.0)?,
                sensor_tau_s: num_in(m, "sensor_tau_s", p, 0.01, 600.0)?,
                oil,
            };
            spec.validate().map_err(|e| format!("{p}: {e}"))?;
            DayAppliance::Fryer(spec)
        }
        "gas_hob" => DayAppliance::GasHob {
            input_hhv_w: num_in(m, "input_hhv_w", p, 100.0, 1.0e6)?,
            pilot_hhv_w: num_in(m, "pilot_hhv_w", p, 0.0, 1.0e4)?,
            pot: parse_pot(req(m, "pot", p)?, &format!("{p}.pot"))?,
            burner: parse_burner(m, p)?,
        },
        "induction_hob" => {
            let input_w = num_in(m, "input_w", p, 100.0, 1.0e5)?;
            let supply_v = num_in(m, "supply_v", p, 100.0, 1_000.0)?;
            let band_k = num_in(m, "band_k", p, 0.1, 50.0)?;
            let pot = parse_pot(req(m, "pot", p)?, &format!("{p}.pot"))?;
            let pan = parse_pan(m, p, pot.diameter_m)?;
            DayAppliance::InductionHob {
                input_w,
                supply_v,
                band_k,
                pot,
                pan,
            }
        }
        "oven" => parse_oven(m, p)?,
        "griddle" => parse_griddle(m, p)?,
        "cabinet" => parse_cabinet_model(m, p)?,
        "kettle" => parse_kettle(m, p)?,
        "dish_booster" => DayAppliance::Booster {
            spec: BoosterSpec {
                element_w: num_in(m, "element_w", p, 100.0, 2.0e5)?,
                tank_kg: num_in(m, "tank_kg", p, 0.5, 2_000.0)?,
                standing_w_k: num_in(m, "standing_loss_w_k", p, 0.0, 100.0)?,
                differential_k: num_in(m, "thermostat_differential_k", p, 0.01, 30.0)?,
            },
            setpoint_k: num_in(m, "setpoint_k", p, 300.0, 372.0)?,
        },
        "heat_lamp" => parse_heat_lamp(m, p)?,
        "water_bath" => parse_water_bath(m, p)?,
        "toaster" => parse_toaster(m, p)?,
        "air_fryer" => parse_air_fryer(m, p)?,
        "microwave" => parse_microwave(m, p)?,
        other => return Err(unknown_kind(p, other)),
    };
    Ok(appliance)
}

fn unknown_kind(p: &str, kind: &str) -> String {
    format!(
        "{p}.kind {kind:?} is not fryer, gas_hob, induction_hob, oven, griddle, cabinet, kettle, \
         dish_booster, heat_lamp, water_bath, toaster, air_fryer or microwave"
    )
}

/// An electric boiling kettle (`kind` kettle): its elements, its bowl (`diameter_m`, `depth_m`,
/// the `capacity_l` it is rated for, its inside's cookware `surface` card), its jacket
/// (`jacket_height_m` of heated wall, `metal_kg` of steel, `jacket_water_kg`, its own limit
/// `jacket_max_k`), its shell's insulation, its `lid`, its thermostat and the kitchen's relative
/// humidity.
fn parse_kettle(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<DayAppliance, String> {
    let spec = KettleSpec {
        element_w: num_in(m, "element_w", p, 100.0, 2.0e5)?,
        diameter_m: num_in(m, "diameter_m", p, 0.05, 2.0)?,
        depth_m: num_in(m, "depth_m", p, 0.03, 2.0)?,
        capacity_m3: num_in(m, "capacity_l", p, 0.1, 2_000.0)? * 1.0e-3,
        jacket_height_m: num_in(m, "jacket_height_m", p, 0.0, 2.0)?,
        metal_kg: num_in(m, "metal_kg", p, 0.1, 1_000.0)?,
        jacket_water_kg: num_in(m, "jacket_water_kg", p, 0.0, 500.0)?,
        jacket_max_k: num_in(m, "jacket_max_k", p, 330.0, 700.0)?,
        insulation_m: num_in(m, "insulation_m", p, 1.0e-3, 0.3)?,
        insulation_w_m_k: num_in(m, "insulation_w_m_k", p, 1.0e-3, 50.0)?,
        skin_emissivity: num_in(m, "skin_emissivity", p, 0.01, 1.0)?,
        lid: bool_in(m, "lid", p)?,
        surface_card: str_in(m, "surface", p)?.to_owned(),
        differential_k: num_in(m, "thermostat_differential_k", p, 0.01, 30.0)?,
    };
    spec.validate().map_err(|e| format!("{p}: {e}"))?;
    Ok(DayAppliance::Kettle {
        spec,
        setpoint_k: num_in(m, "setpoint_k", p, 280.0, 400.0)?,
        room_rh: num_in(m, "room_rh", p, 0.0, 1.0)?,
    })
}

/// An electric strip lamp over a pass shelf (`kind` heat_lamp): its element (input, diameter,
/// heated length, emissivity), its reflector and opening (`width_m` by `length_m`, as large as
/// the shelf below), its height over the shelf, the shelf's sheet and the kitchen's relative
/// humidity.
fn parse_heat_lamp(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<DayAppliance, String> {
    let spec = StripLampSpec {
        element_w: num_in(m, "element_w", p, 10.0, 1.0e5)?,
        element_diameter_m: num_in(m, "element_diameter_m", p, 1.0e-3, 0.2)?,
        element_length_m: num_in(m, "element_length_m", p, 0.01, 100.0)?,
        element_emissivity: num_in(m, "element_emissivity", p, 0.01, 1.0)?,
        reflector_absorptivity: num_in(m, "reflector_absorptivity", p, 0.0, 1.0)?,
        width_m: num_in(m, "width_m", p, 0.02, 10.0)?,
        length_m: num_in(m, "length_m", p, 0.02, 20.0)?,
        height_m: num_in(m, "height_m", p, 0.02, 5.0)?,
        shelf_sheet_m: num_in(m, "shelf_sheet_m", p, 5.0e-4, 0.05)?,
    };
    spec.validate().map_err(|e| format!("{p}: {e}"))?;
    Ok(DayAppliance::HeatLamp {
        spec,
        room_rh: num_in(m, "room_rh", p, 0.0, 1.0)?,
    })
}

/// A sous vide bath under a circulator (`kind` water_bath): the circulator's input, the tub
/// inside (`tub_width_m` by `tub_length_m` by `tub_height_m`), the water in it, its wall and lid
/// (thickness, conductivity, emissivity), the heat capacity that follows the water (`tub_j_k`),
/// the share of the surface left `open_share` (0 under a lid, 1 open), its set point and the
/// kitchen's relative humidity.
fn parse_water_bath(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<DayAppliance, String> {
    let spec = WaterBathSpec {
        element_w: num_in(m, "element_w", p, 10.0, 1.0e5)?,
        tub_m: [
            num_in(m, "tub_width_m", p, 0.05, 3.0)?,
            num_in(m, "tub_length_m", p, 0.05, 3.0)?,
            num_in(m, "tub_height_m", p, 0.05, 2.0)?,
        ],
        water_kg: num_in(m, "water_kg", p, 0.5, 2_000.0)?,
        wall_m: num_in(m, "wall_m", p, 1.0e-4, 0.2)?,
        wall_w_m_k: num_in(m, "wall_w_m_k", p, 1.0e-3, 400.0)?,
        skin_emissivity: num_in(m, "skin_emissivity", p, 0.01, 1.0)?,
        tub_j_k: num_in(m, "tub_j_k", p, 1.0, 1.0e7)?,
        open_share: num_in(m, "open_share", p, 0.0, 1.0)?,
    };
    spec.validate().map_err(|e| format!("{p}: {e}"))?;
    Ok(DayAppliance::WaterBath {
        spec,
        setpoint_k: num_in(m, "setpoint_k", p, 293.0, 371.0)?,
        room_rh: num_in(m, "room_rh", p, 0.0, 1.0)?,
    })
}

/// A toaster (`kind` toaster): the input of all its elements, the `slices` it toasts at once, the
/// plane of elements beside each face of a slice (`plane_width_m` by `plane_height_m`, `gap_m`
/// from it), the elements (diameter, heated length of all together, emissivity), their
/// reflector, the case (steel mass, outside area, emissivity), whether the elements stay on
/// without bread (`always_on`, a conveyor) and the kitchen's relative humidity.
fn parse_toaster(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<DayAppliance, String> {
    let spec = ToasterSpec {
        element_w: num_in(m, "element_w", p, 10.0, 1.0e5)?,
        slices: whole_in(m, "slices", p, 1.0, 100.0)? as usize,
        plane_m: [
            num_in(m, "plane_width_m", p, 0.02, 1.0)?,
            num_in(m, "plane_height_m", p, 0.02, 1.0)?,
        ],
        gap_m: num_in(m, "gap_m", p, 1.0e-3, 0.5)?,
        element_diameter_m: num_in(m, "element_diameter_m", p, 1.0e-4, 0.05)?,
        element_length_m: num_in(m, "element_length_m", p, 0.01, 200.0)?,
        element_emissivity: num_in(m, "element_emissivity", p, 0.01, 1.0)?,
        reflector_absorptivity: num_in(m, "reflector_absorptivity", p, 0.0, 1.0)?,
        case_kg: num_in(m, "case_kg", p, 0.05, 500.0)?,
        case_m2: num_in(m, "case_m2", p, 0.01, 20.0)?,
        case_emissivity: num_in(m, "case_emissivity", p, 0.01, 1.0)?,
        always_on: bool_in(m, "always_on", p)?,
    };
    spec.validate().map_err(|e| format!("{p}: {e}"))?;
    Ok(DayAppliance::Toaster {
        spec,
        room_rh: num_in(m, "room_rh", p, 0.0, 1.0)?,
    })
}

/// An electric air fryer (`kind` air_fryer): its element input, its cavity inside, the metal that
/// warms with the air, its insulation, the kitchen air its fan draws through (`vent_m3_s`), the
/// coefficient from its air stream to the food, its thermostat and the kitchen's relative
/// humidity.
fn parse_air_fryer(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<DayAppliance, String> {
    let spec = AirFryerSpec {
        element_w: num_in(m, "element_w", p, 100.0, 1.0e5)?,
        cavity_m: [
            num_in(m, "cavity_width_m", p, 0.05, 2.0)?,
            num_in(m, "cavity_depth_m", p, 0.05, 2.0)?,
            num_in(m, "cavity_height_m", p, 0.05, 2.0)?,
        ],
        metal_kg: num_in(m, "metal_kg", p, 0.05, 200.0)?,
        insulation_m: num_in(m, "insulation_m", p, 1.0e-4, 0.3)?,
        insulation_w_m_k: num_in(m, "insulation_w_m_k", p, 1.0e-3, 10.0)?,
        vent_m3_s: num_in(m, "vent_m3_s", p, 0.0, 0.1)?,
        food_h_w_m2_k: num_in(m, "food_h_w_m2_k", p, 5.0, 200.0)?,
        differential_k: num_in(m, "thermostat_differential_k", p, 0.01, 30.0)?,
    };
    spec.validate().map_err(|e| format!("{p}: {e}"))?;
    Ok(DayAppliance::AirFryer {
        spec,
        setpoint_k: num_in(m, "setpoint_k", p, 300.0, 520.0)?,
        room_rh: num_in(m, "room_rh", p, 0.0, 1.0)?,
    })
}

/// A microwave oven (`kind` microwave): its output by the litre test (IEC 60705), its electrical
/// input, its inside, the share of the waves over a dish that also reach its underside
/// (`underside_share`, 0 on a shelf close over the metal floor) and the kitchen's relative
/// humidity.
fn parse_microwave(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<DayAppliance, String> {
    let spec = MicrowaveOvenSpec {
        output_w: num_in(m, "output_w", p, 50.0, 2.0e4)?,
        input_w: num_in(m, "input_w", p, 50.0, 5.0e4)?,
        cavity_m: [
            num_in(m, "cavity_width_m", p, 0.05, 2.0)?,
            num_in(m, "cavity_height_m", p, 0.05, 2.0)?,
            num_in(m, "cavity_depth_m", p, 0.05, 2.0)?,
        ],
        underside_share: num_in(m, "underside_share", p, 0.0, 1.0)?,
    };
    spec.validate().map_err(|e| format!("{p}: {e}"))?;
    Ok(DayAppliance::Microwave {
        spec,
        room_rh: num_in(m, "room_rh", p, 0.0, 1.0)?,
    })
}

/// An electric hot-food holding cabinet (`kind` cabinet): its construction under `cabinet`, as
/// the cooling validator's holders take it but for the two numbers no sheet gives (the door-edge
/// conductance and the fittings' heat capacity), its set point, an optional humidity setting
/// (`rh_set`) and the kitchen's relative humidity. Those two come from a published dry idle rate
/// and preheat at the test site's pressure (`test_p_pa`), calibrated as the F2140 grade
/// calibrates its record ([`calibrate_cabinet`], preheats stepped at 1 s, the test room at the
/// kitchen's humidity, which a dry cabinet with its doors shut does not exchange).
fn parse_cabinet_model(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<DayAppliance, String> {
    let cp = format!("{p}.cabinet");
    let c = obj_of(req(m, "cabinet", p)?, &cp)?;
    for k in ["door_edge_w_m_k", "fittings_j_k_m3"] {
        if field(c, k).is_some() {
            return Err(format!(
                "{cp}.{k}: kitchen-run calibrates it from the published idle and preheat; \
                 remove it"
            ));
        }
    }
    let base: CabinetSpec = parse_cabinet_fields(c, &cp, Some((0.0, 0.0)))?;
    base.validate().map_err(|e| format!("{cp}: {e}"))?;
    let room_rh = num_in(m, "room_rh", p, 0.0, 1.0)?;
    let calibration = CabinetCalibration {
        idle_room_k: num_in(m, "idle_room_k", p, 250.0, 330.0)?,
        idle_k: num_in(m, "idle_k", p, 300.0, 400.0)?,
        idle_w: num_in(m, "idle_w", p, 1.0, 2.0e4)?,
        preheat_room_k: num_in(m, "preheat_room_k", p, 250.0, 330.0)?,
        final_k: num_in(m, "preheat_final_k", p, 300.0, 400.0)?,
        preheat_s: num_in(m, "preheat_s", p, 1.0, 14_400.0)?,
        preheat_j: num_in(m, "preheat_j", p, 1.0e3, 1.0e9)?,
    };
    let test_p_pa = num_in(m, "test_p_pa", p, 5.0e4, 1.2e5)?;
    let (door_edge_w_m_k, fittings_j_k_m3) =
        calibrate_cabinet(&base, test_p_pa, room_rh, &calibration, 1.0)
            .map_err(|e| format!("{p}: {e}"))?;
    let spec = CabinetSpec {
        fittings_j_k_m3,
        door_edge_w_m_k,
        ..base
    };
    spec.validate().map_err(|e| format!("{p}: {e}"))?;
    Ok(DayAppliance::Cabinet {
        spec,
        setpoint_k: num_in(m, "setpoint_k", p, 300.0, 400.0)?,
        rh_set: crate::kitchen_run::opt_num_in(m, "rh_set", p, 0.01, 0.99)?,
        room_rh,
    })
}

/// An electric convection oven (`kind` oven): its cavity, measured element input, thermostat
/// differential and set point, the apparent coefficient from its fan-stirred cavity to the food
/// on its racks (fan-forced convection ovens measure 15 to 40 W/(m^2 K), Journal of Food
/// Engineering, 2006), the full-size pans it holds and the kitchen's relative humidity. Its two
/// hidden numbers, the conductance to the room and the heat capacity heated with the cavity air,
/// come from a published convection idle rate and preheat, calibrated as cook-yield calibrates
/// an ASTM record ([`calibrate_convection_oven`]). A combination oven also gives its steam
/// generator (`steam_generator_w`, `steam_water_in_k`) and a published steam idle rate
/// (`steam_idle_w` in a room at `steam_idle_room_k`, the test site at `test_p_pa`) its leak is
/// calibrated from ([`calibrate_steam_leak`], as the F2861 grade calibrates its record); its day
/// types then run it on the generator alone inside their `steam` intervals. A `mode` field is
/// refused, not ignored: the day's intervals choose the mode.
///
/// The elements run at `input_w` whenever the thermostat calls, so a preheat whose published mean
/// power is well under that input runs short here. A combination oven's is
/// ([`crate::kitchen_appliance::calibrate_combi_oven`] fits its heat-up limit too, as cook-yield
/// uses); this day does not take that limit yet.
fn parse_oven(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<DayAppliance, String> {
    if field(m, "mode").is_some() {
        return Err(format!(
            "{p}.mode: a kitchen-run oven heats by convection outside its day types' steam \
             intervals and on its steam generator inside them; give those instead"
        ));
    }
    let steam_keys = [
        "steam_generator_w",
        "steam_water_in_k",
        "steam_idle_w",
        "steam_idle_room_k",
        "test_p_pa",
    ];
    let given = steam_keys.iter().filter(|k| field(m, k).is_some()).count();
    if given != 0 && given != steam_keys.len() {
        return Err(format!(
            "{p}: a combination oven gives all of {} or none",
            steam_keys.join(", ")
        ));
    }
    let (ua_w_k, cavity_j_k) = calibrate_convection_oven(
        num_in(m, "idle_w", p, 1.0, 2.0e4)?,
        num_in(m, "idle_cavity_k", p, 300.0, 600.0)?,
        num_in(m, "idle_room_k", p, 250.0, 330.0)?,
        num_in(m, "preheat_j", p, 1.0e3, 1.0e9)?,
        num_in(m, "preheat_s", p, 1.0, 14_400.0)?,
        num_in(m, "preheat_final_k", p, 300.0, 600.0)?,
        num_in(m, "preheat_room_k", p, 250.0, 330.0)?,
    )
    .map_err(|e| format!("{p}: {e}"))?;
    let split_keys = [
        "air_speed_m_s",
        "liner_emissivity",
        "liner_card",
        "liner_seasoned",
        "food_emissivity",
        "view_factor_scale",
    ];
    let has_split = split_keys.iter().any(|k| field(m, k).is_some());
    let has_override = field(m, "food_h_w_m2_k").is_some();
    let (food_h_w_m2_k, food_face_split) = match (has_override, has_split) {
        (true, true) => {
            return Err(format!(
                "{p}: give either `food_h_w_m2_k` (apparent override) or the convective/radiative \
                 split fields (`air_speed_m_s` + `liner_emissivity`/`liner_card`), not both"
            ));
        }
        (false, false) => {
            return Err(format!(
                "{p}: missing `food_h_w_m2_k` (or `air_speed_m_s` + `liner_emissivity`/`liner_card`)"
            ));
        }
        (true, false) => (num_in(m, "food_h_w_m2_k", p, 5.0, 200.0)?, None),
        (false, true) => {
            let air_speed_m_s = num_in(m, "air_speed_m_s", p, 0.05, 30.0)?;
            let food_emissivity = if field(m, "food_emissivity").is_some() {
                num_in(m, "food_emissivity", p, 1.0e-3, 1.0)?
            } else {
                EMISSIVITY_WATER
            };
            let view_factor_scale = if field(m, "view_factor_scale").is_some() {
                num_in(m, "view_factor_scale", p, 1.0e-3, 1.0)?
            } else {
                1.0
            };
            let mut liner_max_k = f64::INFINITY;
            let liner_emissivity = match (field(m, "liner_emissivity"), field(m, "liner_card")) {
                (Some(_), Some(_)) => {
                    return Err(format!(
                        "{p}: give either `liner_emissivity` or `liner_card`, not both"
                    ));
                }
                (Some(_), None) => num_in(m, "liner_emissivity", p, 1.0e-3, 1.0)?,
                (None, Some(_)) => {
                    let card_id = str_in(m, "liner_card", p)?;
                    let seasoned = match field(m, "liner_seasoned") {
                        None => false,
                        Some(JsonValue::Bool(b)) => *b,
                        Some(_) => {
                            return Err(format!("{p}.liner_seasoned: expected a boolean"));
                        }
                    };
                    liner_max_k = cookware_max_safe_k(card_id).map_err(|e| format!("{p}: {e}"))?;
                    cookware_surface_emissivity(card_id, seasoned)
                        .map_err(|e| format!("{p}: {e}"))?
                }
                (None, None) => {
                    return Err(format!(
                        "{p}: convective+radiative split requires `liner_emissivity` or `liner_card`"
                    ));
                }
            };
            let split = OvenFoodFaceSplit {
                air_speed_m_s,
                food_emissivity,
                liner_emissivity,
                view_factor_scale,
                liner_max_k,
            };
            split.validate().map_err(|e| format!("{p}: {e}"))?;
            (27.5, Some(split))
        }
    };
    let spec = OvenSpec {
        cavity_m: [
            num_in(m, "cavity_width_m", p, 0.1, 3.0)?,
            num_in(m, "cavity_depth_m", p, 0.1, 3.0)?,
            num_in(m, "cavity_height_m", p, 0.1, 3.0)?,
        ],
        element_w: num_in(m, "input_w", p, 1.0e3, 1.0e5)?,
        differential_k: num_in(m, "differential_k", p, 0.1, 20.0)?,
        cavity_j_k,
        ua_w_k,
        heat_up_k_s: None,
        food_h_w_m2_k,
        food_face_split,
        steam: None,
    };
    spec.validate().map_err(|e| format!("{p}: {e}"))?;
    let loss_keys = [
        "steam_generator_efficiency",
        "steam_load_bypass_fraction",
        "steam_load_door_open_s",
        "steam_non_negative_drain",
        "steam_drain_quench_target_k",
        "steam_quench_water_in_k",
    ];
    let has_steam_losses = loss_keys.iter().any(|k| field(m, k).is_some());
    if has_steam_losses && given == 0 {
        return Err(format!(
            "{p}: steam loss parameters ({}) require a steam generator ({})",
            loss_keys.join(", "),
            steam_keys.join(", ")
        ));
    }
    let spec = if given == 0 {
        spec
    } else {
        let water_in_k = num_in(m, "steam_water_in_k", p, 274.0, 330.0)?;
        let losses = if has_steam_losses {
            let generator_efficiency =
                crate::kitchen_run::opt_num_in(m, "steam_generator_efficiency", p, 0.100_001, 1.0)?
                    .unwrap_or(1.0);
            let load_bypass_fraction =
                crate::kitchen_run::opt_num_in(m, "steam_load_bypass_fraction", p, 0.0, 0.499_999)?
                    .unwrap_or(0.0);
            let load_door_open_s =
                crate::kitchen_run::opt_num_in(m, "steam_load_door_open_s", p, 0.0, 120.0)?
                    .unwrap_or(0.0);
            let non_negative_drain = match field(m, "steam_non_negative_drain") {
                None => false,
                Some(JsonValue::Bool(b)) => *b,
                Some(_) => {
                    return Err(format!("{p}.steam_non_negative_drain must be a boolean"));
                }
            };
            let drain_quench_target_k =
                crate::kitchen_run::opt_num_in(m, "steam_drain_quench_target_k", p, 290.0, 369.9)?;
            let quench_water_in_k =
                crate::kitchen_run::opt_num_in(m, "steam_quench_water_in_k", p, 274.0, 330.0)?;
            let model = SteamLossModel {
                generator_efficiency,
                load_bypass_fraction,
                load_door_open_s,
                non_negative_drain,
                drain_quench_target_k,
                quench_water_in_k,
            };
            model
                .validate(water_in_k)
                .map_err(|e| format!("{p}: {e}"))?;
            Some(model)
        } else {
            None
        };
        let with_generator = OvenSpec {
            steam: Some(SteamGenerator {
                element_w: num_in(m, "steam_generator_w", p, 1.0e3, 1.0e5)?,
                water_in_k,
                leak_kg_s: 0.0,
                losses,
            }),
            ..spec
        };
        let leak_kg_s = calibrate_steam_leak(
            &with_generator,
            num_in(m, "test_p_pa", p, 5.0e4, 1.2e5)?,
            num_in(m, "steam_idle_room_k", p, 250.0, 330.0)?,
            num_in(m, "steam_idle_w", p, 1.0, 5.0e4)?,
        )
        .map_err(|e| format!("{p}: {e}"))?;
        let combi = OvenSpec {
            steam: with_generator
                .steam
                .map(|g| SteamGenerator { leak_kg_s, ..g }),
            ..with_generator
        };
        combi.validate().map_err(|e| format!("{p}: {e}"))?;
        combi
    };
    Ok(DayAppliance::Oven {
        spec,
        setpoint_k: num_in(m, "setpoint_k", p, 300.0, 600.0)?,
        pan_capacity: num_in(m, "pan_capacity", p, 1.0, 40.0)?,
        room_rh: num_in(m, "room_rh", p, 0.0, 1.0)?,
    })
}

/// An electric griddle (`kind` griddle): its plate (width, depth, thickness, conductivity,
/// density, specific heat and cooking-surface emissivity), its zones, measured input, thermostat
/// differential and set point, the contact conductance between plate and food, and the kitchen's
/// relative humidity. Its two hidden numbers, the chassis conductance and the heat capacity
/// clamped under the plate, come from a published idle rate and preheat at the test site's
/// pressure (`test_p_pa`), calibrated as the F1275 grade calibrates its record
/// ([`calibrate_griddle`], preheats stepped at 1 s).
fn parse_griddle(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<DayAppliance, String> {
    let zones = whole_in(m, "zones", p, 1.0, 12.0)?;
    let base = GriddleSpec {
        plate_m: [
            num_in(m, "plate_width_m", p, 0.1, 5.0)?,
            num_in(m, "plate_depth_m", p, 0.1, 5.0)?,
        ],
        thickness_m: num_in(m, "thickness_m", p, 1.0e-3, 0.1)?,
        plate_k_w_m_k: num_in(m, "plate_k_w_m_k", p, 1.0, 500.0)?,
        plate_rho_kg_m3: num_in(m, "plate_rho_kg_m3", p, 1_000.0, 20_000.0)?,
        plate_cp_j_kg_k: num_in(m, "plate_cp_j_kg_k", p, 100.0, 2_000.0)?,
        emissivity: num_in(m, "emissivity", p, 0.01, 1.0)?,
        zones: zones as usize,
        zone_w: num_in(m, "input_w", p, 1.0e3, 1.0e5)? / zones,
        differential_k: num_in(m, "differential_k", p, 0.1, 20.0)?,
        attached_j_k_m2: 0.0,
        chassis_w_m2_k: 0.0,
    };
    base.validate().map_err(|e| format!("{p}: {e}"))?;
    let calibration = GriddleCalibration {
        idle_room_k: num_in(m, "idle_room_k", p, 250.0, 330.0)?,
        idle_surface_k: num_in(m, "idle_surface_k", p, 300.0, 600.0)?,
        idle_w: num_in(m, "idle_w", p, 1.0, 5.0e4)?,
        preheat_room_k: num_in(m, "preheat_room_k", p, 250.0, 330.0)?,
        ready_k: num_in(m, "preheat_ready_k", p, 300.0, 600.0)?,
        preheat_s: num_in(m, "preheat_s", p, 1.0, 14_400.0)?,
        preheat_j: num_in(m, "preheat_j", p, 1.0e3, 1.0e9)?,
    };
    let test_p_pa = num_in(m, "test_p_pa", p, 5.0e4, 1.2e5)?;
    let (chassis_w_m2_k, attached_j_k_m2) =
        calibrate_griddle(&base, test_p_pa, &calibration, 1.0).map_err(|e| format!("{p}: {e}"))?;
    let spec = GriddleSpec {
        attached_j_k_m2,
        chassis_w_m2_k,
        ..base
    };
    spec.validate().map_err(|e| format!("{p}: {e}"))?;
    Ok(DayAppliance::Griddle {
        spec,
        setpoint_k: num_in(m, "setpoint_k", p, 300.0, 600.0)?,
        contact_w_m2_k: num_in(m, "contact_w_m2_k", p, 10.0, 1.0e4)?,
        room_rh: num_in(m, "room_rh", p, 0.0, 1.0)?,
    })
}

/// A gas hob's burner: `burner` (`open_top`, `sealed` or `infrared`) and `fuel` (`natural_gas`
/// or `propane`), each optional. Left out, they are the graded open top on natural gas.
fn parse_burner(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<HobBurner, String> {
    let mut b = HobBurner::default();
    if field(m, "burner").is_some() {
        b.style = match str_in(m, "burner", p)? {
            "open_top" => BurnerStyle::OpenTop,
            "sealed" => BurnerStyle::Sealed,
            "infrared" => BurnerStyle::Infrared,
            other => {
                return Err(format!(
                    "{p}.burner {other:?} is not open_top, sealed or infrared"
                ));
            }
        };
    }
    if field(m, "fuel").is_some() {
        b.fuel = match str_in(m, "fuel", p)? {
            "natural_gas" => BurnerFuel::Methane,
            "propane" => BurnerFuel::Propane,
            other => {
                return Err(format!("{p}.fuel {other:?} is not natural_gas or propane"));
            }
        };
    }
    Ok(b)
}

/// An induction hob's pan: `pan` (`tri_ply_stainless`, `cast_iron` or `pure_aluminum`) and
/// `pan_base_diameter_m` (its conducting base, when not the pot's diameter), each optional. Left
/// out, they are the graded tri-ply base at the pot's diameter. A base stated at the pot's own
/// diameter (`pot_diameter_m`, to 1e-9) is that same default: it builds the same coil, so it is
/// the graded pan, not an ungraded one.
fn parse_pan(
    m: &BTreeMap<String, JsonValue>,
    p: &str,
    pot_diameter_m: f64,
) -> Result<PanBase, String> {
    let mut pan = PanBase::default();
    if field(m, "pan").is_some() {
        pan.material = match str_in(m, "pan", p)? {
            "tri_ply_stainless" => PanMaterial::TriPlyStainless,
            "cast_iron" => PanMaterial::CastIron,
            "pure_aluminum" => PanMaterial::PureAluminum,
            other => {
                return Err(format!(
                    "{p}.pan {other:?} is not tri_ply_stainless, cast_iron or pure_aluminum"
                ));
            }
        };
    }
    if field(m, "pan_base_diameter_m").is_some() {
        let d = num_in(m, "pan_base_diameter_m", p, 0.02, 0.6)?;
        if (d - pot_diameter_m).abs() > 1.0e-9 * pot_diameter_m {
            pan.diameter_m = Some(d);
        }
    }
    Ok(pan)
}

/// Parse the food at `fp` (card, closure family, geometry, cells), reading each card once.
pub(crate) fn parse_food(
    v: &JsonValue,
    fp: &str,
    cards: &mut SmallMap<String, FoodCard>,
    card_dir: &Path,
) -> Result<FoodSpec, String> {
    read_food(v, fp, cards, card_dir, None)
}

pub(crate) type FoodLookup = fn(&str) -> Result<Option<FoodCard>, String>;

fn read_food(
    v: &JsonValue,
    fp: &str,
    cards: &mut SmallMap<String, FoodCard>,
    card_dir: &Path,
    lookup: Option<FoodLookup>,
) -> Result<FoodSpec, String> {
    let fp = fp.to_owned();
    let food = obj_of(v, &fp)?;
    let card_id = str_in(food, "card", &fp)?;
    let card = if let Some(c) = cards.get(card_id) {
        c.clone()
    } else {
        let installed = lookup
            .map_or(Ok(None), |find| find(card_id))
            .map_err(|e| format!("{fp}: {e}"))?;
        let c = if let Some(card) = installed {
            card
        } else {
            let (_, card_text) =
                find_food_card(card_dir, card_id).map_err(|e| format!("{fp}: {e}"))?;
            FoodCard::parse(card_id, &card_text).map_err(|e| format!("{fp}: {e}"))?
        };
        cards.insert(card_id.to_owned(), c.clone());
        c
    };
    let family =
        ClosureFamily::parse(str_in(food, "family", &fp)?).map_err(|e| format!("{fp}: {e}"))?;
    let gp = format!("{fp}.geometry");
    let g = obj_of(req(food, "geometry", &fp)?, &gp)?;
    let geometry = match str_in(g, "shape", &gp)? {
        "slab" => FoodGeometry::Slab {
            thickness_m: num_in(g, "thickness_m", &gp, 1.0e-4, 0.3)?,
            area_m2: num_in(g, "area_m2", &gp, 1.0e-6, 1.0)?,
            both_faces: bool_in(g, "both_faces", &gp)?,
        },
        "cylinder" => FoodGeometry::Cylinder {
            radius_m: num_in(g, "radius_m", &gp, 1.0e-4, 0.3)?,
            length_m: num_in(g, "length_m", &gp, 1.0e-4, 2.0)?,
        },
        "sphere" => FoodGeometry::Sphere {
            radius_m: num_in(g, "radius_m", &gp, 1.0e-4, 0.3)?,
        },
        other => {
            return Err(format!(
                "{gp}.shape {other:?} is not slab, cylinder or sphere"
            ));
        }
    };
    Ok(FoodSpec {
        card,
        family,
        geometry,
        n_cells: whole_in(food, "n_cells", &fp, 2.0, 200.0)? as usize,
    })
}

fn parse_load(
    v: &JsonValue,
    p: &str,
    cards: &mut SmallMap<String, FoodCard>,
    card_dir: &Path,
) -> Result<FoodLoad, String> {
    parse_load_into(v, p, cards, card_dir, LoadPlace::Basket, None)
}

/// Where a model's food loads go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoadPlace {
    /// A fryer's baskets: `basket` required.
    Basket,
    /// An oven's racks.
    Racks,
    /// A griddle's plate: the food a one-sided slab, its floor on the plate.
    Plate,
    /// The shelf under a heat lamp: the food a one-sided slab, its floor on a dish.
    Shelf,
    /// A bag in a water bath.
    Bath,
    /// A toaster's slots or belt: slices, two-faced slabs.
    Slots,
    /// An air fryer's one basket.
    AirBasket,
    /// A microwave oven's shelf.
    MicrowaveShelf,
}

/// A food load at `p`: into a fryer's basket (`basket` required), onto an oven's racks, onto a
/// griddle's plate or under a heat lamp (`basket` refused; a griddle's and a lamp's food a
/// one-sided slab), into a water bath, a toaster (slices, two-faced slabs), an air fryer or a
/// microwave oven.
fn parse_load_into(
    v: &JsonValue,
    p: &str,
    cards: &mut SmallMap<String, FoodCard>,
    card_dir: &Path,
    place: LoadPlace,
    lookup: Option<FoodLookup>,
) -> Result<FoodLoad, String> {
    let m = obj_of(v, p)?;
    refuse_fry_h(m, p)?;
    let basket = match place {
        LoadPlace::Basket => whole_in(m, "basket", p, 0.0, 16.0)? as usize,
        _ if field(m, "basket").is_some() => {
            let where_ = match place {
                LoadPlace::Racks => "an oven load goes on its racks",
                LoadPlace::Shelf => "a heat lamp's load goes on the shelf under it",
                LoadPlace::Bath => "a water bath's load hangs in its water",
                LoadPlace::Slots => "a toaster's load goes between its elements",
                LoadPlace::MicrowaveShelf => "a microwave oven's load goes on its shelf",
                LoadPlace::AirBasket => {
                    return Err(format!(
                        "{p}.basket: an air fryer has one basket; leave it out"
                    ));
                }
                _ => "a griddle load goes on its plate",
            };
            return Err(format!("{p}.basket: {where_}, not in a basket"));
        }
        _ => 0,
    };
    let food = read_food(
        req(m, "food", p)?,
        &format!("{p}.food"),
        cards,
        card_dir,
        lookup,
    )?;
    if matches!(place, LoadPlace::Plate | LoadPlace::Shelf)
        && !matches!(
            food.geometry,
            FoodGeometry::Slab {
                both_faces: false,
                ..
            }
        )
    {
        let whose = if place == LoadPlace::Plate {
            "a griddle load"
        } else {
            "a heat lamp's load"
        };
        return Err(format!(
            "{p}.food.geometry: {whose} is a one-sided slab (shape slab, both_faces false), its \
             floor on the plate"
        ));
    }
    if place == LoadPlace::Slots
        && !matches!(
            food.geometry,
            FoodGeometry::Slab {
                both_faces: true,
                ..
            }
        )
    {
        return Err(format!(
            "{p}.food.geometry: a toaster's load is slices (shape slab, both_faces true)"
        ));
    }
    Ok(FoodLoad {
        at_s: num_in(m, "at_s", p, 0.0, DAY_S)?,
        duration_s: num_in(m, "duration_s", p, 1.0, DAY_S)?,
        basket,
        food,
        mass_kg: num_in(m, "mass_kg", p, 1.0e-3, 50.0)?,
        t0_k: num_in(m, "t0_k", p, 200.0, 400.0)?,
    })
}

/// Refuse a fried load that puts in its oil-side coefficient: the fryer computes it every step
/// from its vat and the food's own steam (frankensim-jm0o9.2.8), and a request that still
/// carries one must not be read as if it were used.
pub(crate) fn refuse_fry_h(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<(), String> {
    if field(m, "h_w_m2_k").is_some() {
        return Err(format!(
            "{p}.h_w_m2_k: a fried load's oil-side coefficient is computed from the vat and the \
             food's own steam (frankensim-jm0o9.2.8); remove it"
        ));
    }
    Ok(())
}

struct DayContext<'a> {
    step_s: f64,
    room_k: f64,
    p_pa: f64,
    cards: &'a mut SmallMap<String, FoodCard>,
    card_dir: &'a Path,
    lookup: Option<FoodLookup>,
}

fn parse_day(
    v: &JsonValue,
    p: &str,
    model: &Model,
    cx: &mut DayContext<'_>,
) -> Result<OperatingDay, String> {
    let m = obj_of(v, p)?;
    only_fields(
        m,
        p,
        &[
            "on",
            "loads",
            "water",
            "steam",
            "door_openings",
            "setpoints",
            "settings",
        ],
    )?;
    let on = time_pairs(Some(req(m, "on", p)?), &format!("{p}.on"))?;
    let loads = match field(m, "loads") {
        None => Vec::new(),
        Some(JsonValue::Array(items)) if items.is_empty() => Vec::new(),
        Some(JsonValue::Array(items)) => {
            let place = match model.appliance {
                DayAppliance::Fryer(_) => LoadPlace::Basket,
                DayAppliance::Oven { .. } => LoadPlace::Racks,
                DayAppliance::Griddle { .. } => LoadPlace::Plate,
                DayAppliance::HeatLamp { .. } => LoadPlace::Shelf,
                DayAppliance::WaterBath { .. } => LoadPlace::Bath,
                DayAppliance::Toaster { .. } => LoadPlace::Slots,
                DayAppliance::AirFryer { .. } => LoadPlace::AirBasket,
                DayAppliance::Microwave { .. } => LoadPlace::MicrowaveShelf,
                _ => {
                    return Err(format!(
                        "{p}.loads: only a fryer, an oven, a griddle, a heat lamp, a water bath, \
                         a toaster, an air fryer or a microwave oven takes food loads"
                    ));
                }
            };
            items
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    parse_load_into(
                        l,
                        &format!("{p}.loads[{i}]"),
                        cx.cards,
                        cx.card_dir,
                        place,
                        cx.lookup,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?
        }
        Some(_) => return Err(format!("{p}.loads must be an array")),
    };
    let dp = format!("{p}.door_openings");
    let door_openings = time_pairs(field(m, "door_openings"), &dp)?;
    if !door_openings.is_empty() && !matches!(model.appliance, DayAppliance::Cabinet { .. }) {
        return Err(format!(
            "{dp}: only a holding cabinet's doors are scheduled"
        ));
    }
    let sp = format!("{p}.steam");
    let steam = time_pairs(field(m, "steam"), &sp)?;
    if !steam.is_empty()
        && !matches!(
            &model.appliance,
            DayAppliance::Oven { spec, .. } if spec.steam.is_some()
        )
    {
        return Err(format!(
            "{sp}: only a combination oven (an oven model with a steam generator) runs on steam"
        ));
    }
    Ok(OperatingDay {
        horizon_s: DAY_S,
        step_s: cx.step_s,
        room_k: cx.room_k,
        p_pa: cx.p_pa,
        on,
        setpoints: time_pairs(field(m, "setpoints"), &format!("{p}.setpoints"))?,
        settings: time_pairs(field(m, "settings"), &format!("{p}.settings"))?,
        loads,
        door_openings,
        steam,
        water: parse_water(field(m, "water"), &format!("{p}.water"), &model.appliance)?,
    })
}

/// Most water uses one day may list or repeat into.
const MOST_WATER_USES: usize = 20_000;

/// A kettle's batches or a dish booster's draws: `at_s`, `for_s`, `kg` and `in_k` each, and for
/// one that repeats, `repeat_every_s` and the time `until_s` before which the last one starts.
fn parse_water(
    v: Option<&JsonValue>,
    p: &str,
    appliance: &DayAppliance,
) -> Result<Vec<WaterUse>, String> {
    let items = match v {
        None => return Ok(Vec::new()),
        Some(JsonValue::Array(items)) => items,
        Some(_) => return Err(format!("{p} must be an array")),
    };
    if !items.is_empty()
        && !matches!(
            appliance,
            DayAppliance::Kettle { .. } | DayAppliance::Booster { .. }
        )
    {
        return Err(format!("{p}: only a kettle or a dish booster takes water"));
    }
    let mut uses = Vec::new();
    for (i, item) in items.iter().enumerate() {
        let ip = format!("{p}[{i}]");
        let m = obj_of(item, &ip)?;
        let one = WaterUse {
            at_s: num_in(m, "at_s", &ip, 0.0, DAY_S)?,
            for_s: num_in(m, "for_s", &ip, 0.5, DAY_S)?,
            kg: num_in(m, "kg", &ip, 1.0e-3, 2_000.0)?,
            in_k: num_in(m, "in_k", &ip, 273.16, 372.0)?,
        };
        let (every_s, until_s) = match (field(m, "repeat_every_s"), field(m, "until_s")) {
            (None, None) => (DAY_S, one.at_s + 1.0),
            (Some(_), Some(_)) => (
                num_in(m, "repeat_every_s", &ip, one.for_s, DAY_S)?,
                num_in(m, "until_s", &ip, one.at_s, DAY_S)?,
            ),
            _ => {
                return Err(format!(
                    "{ip}: a repeated use gives both repeat_every_s and until_s"
                ));
            }
        };
        let mut n = 0.0;
        while one.at_s + n * every_s < until_s - 1.0e-9 {
            if uses.len() == MOST_WATER_USES {
                return Err(format!(
                    "{p}: a day holds at most {MOST_WATER_USES} water uses"
                ));
            }
            uses.push(WaterUse {
                at_s: one.at_s + n * every_s,
                ..one
            });
            n += 1.0;
        }
    }
    sort_slice_by(&mut uses, |a, b| a.at_s.total_cmp(&b.at_s));
    if let Some(w) = uses
        .windows(2)
        .find(|w| w[1].at_s < w[0].at_s + w[0].for_s - 1.0e-9)
    {
        return Err(format!(
            "{p}: the use at {} s starts before the one at {} s has ended",
            w[1].at_s, w[0].at_s
        ));
    }
    Ok(uses)
}

fn parse_typed(
    v: &JsonValue,
    p: &str,
    step_s: f64,
    fixtures: &SmallMap<&str, &FixtureInstance>,
    models: &SmallMap<String, Model>,
) -> Result<SmallMap<String, TypedDuty>, String> {
    let m = obj_of(v, p)?;
    let typed_step = whole_in(m, "step_s", p, step_s, DAY_S)?;
    let ratio = typed_step / step_s;
    if ratio.fract() != 0.0 || (DAY_S / typed_step).fract() != 0.0 {
        return Err(format!(
            "{p}.step_s must be a multiple of the schedule step ({step_s} s) that divides the day"
        ));
    }
    let n = (DAY_S / typed_step).round() as usize;
    let mut out = SmallMap::new();
    for (id, series) in obj_of(req(m, "fixtures", p)?, &format!("{p}.fixtures"))? {
        let fp = format!("{p}.fixtures.{id}");
        let fx = fixtures
            .get(id.as_str())
            .ok_or_else(|| format!("{fp}: no fixture {id} in the assembly"))?;
        if models.contains_key(id) {
            return Err(format!(
                "{fp}: {id} has a model; a typed duty is for fixtures without one"
            ));
        }
        if !(fx.rated_power_w > 0.0)
            || matches!(fx.heating_source, HeatingSourceKind::PassiveInsulated)
        {
            return Err(format!("{fp}: {id} draws no rated power"));
        }
        let JsonValue::Array(items) = series else {
            return Err(format!("{fp} must be an array of fractions"));
        };
        let fractions = items
            .iter()
            .map(|x| match x {
                JsonValue::Number(f) if (0.0..=1.0).contains(f) => Ok(*f),
                _ => Err(format!("{fp}: fractions must lie in [0, 1]")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if fractions.len() != n {
            return Err(format!(
                "{fp} has {} fractions; {n} of {typed_step} s cover the day",
                fractions.len()
            ));
        }
        out.insert(
            id.clone(),
            TypedDuty {
                rated_w: fx.rated_power_w,
                gas: matches!(fx.heating_source, HeatingSourceKind::GasBurner),
                step_s: typed_step,
                fractions,
            },
        );
    }
    Ok(out)
}

/// Parse `operation.schedule` against the assembly. Food cards are found by walking up from
/// `card_dir` (see [`find_food_card`]).
///
/// # Errors
/// A malformed or out-of-range field, a model or typed duty naming a fixture the assembly does
/// not have or cannot run, or a food card that cannot be found.
pub fn parse_schedule(
    v: &JsonValue,
    assembly: &KitchenAssembly,
    card_dir: &Path,
    session: &mut Session<'_>,
) -> Result<Schedule, String> {
    let p = "operation.schedule";
    let m = obj_of(v, p)?;
    only_fields(
        m,
        p,
        &[
            "step_s",
            "room_k",
            "site_elevation_m",
            "models",
            "day_types",
        ],
    )?;
    let step_s = whole_in(m, "step_s", p, 1.0, 60.0)?;
    if (DEMAND_WINDOW_S / step_s).fract() != 0.0 {
        return Err(format!(
            "{p}.step_s must divide the 900 s demand window: 1, 2, 3, 4, 5, 6, 9, 10, 12, 15, 18, \
             20, 25, 30, 36, 45, 50 or 60 s"
        ));
    }
    let room_k = num_in(m, "room_k", p, 250.0, 330.0)?;
    let elevation_m = num_in(m, "site_elevation_m", p, -500.0, 9_000.0)?;
    let p_pa =
        barometric_pressure_pa(elevation_m).map_err(|e| format!("{p}.site_elevation_m: {e}"))?;
    let fixtures: SmallMap<&str, &FixtureInstance> = assembly
        .fixtures
        .iter()
        .map(|f| (f.fixture_id.as_str(), f))
        .collect();
    let mut models = SmallMap::new();
    if let Some(ms) = field(m, "models") {
        for (id, mv) in obj_of(ms, &format!("{p}.models"))? {
            let fx = fixtures
                .get(id.as_str())
                .ok_or_else(|| format!("{p}.models.{id}: no fixture {id} in the assembly"))?;
            models.insert(
                id.clone(),
                parse_model(&format!("{p}.models.{id}"), id, mv, fx, session)?,
            );
        }
    }
    let dts = obj_of(req(m, "day_types", p)?, &format!("{p}.day_types"))?;
    if dts.is_empty() {
        return Err(format!("{p}.day_types must name at least one day type"));
    }
    let mut cards = SmallMap::new();
    let mut day_types = SmallMap::new();
    for (name, dv) in dts {
        let dp = format!("{p}.day_types.{name}");
        let d = obj_of(dv, &dp)?;
        only_fields(d, &dp, &["days_per_month", "appliances", "typed_duty"])?;
        let mut days = SmallMap::new();
        if let Some(apps) = field(d, "appliances") {
            for (id, day) in obj_of(apps, &format!("{dp}.appliances"))? {
                let ap = format!("{dp}.appliances.{id}");
                let model = models
                    .get(id)
                    .ok_or_else(|| format!("{ap}: {id} has no model in {p}.models"))?;
                let mut cx = DayContext {
                    step_s,
                    room_k,
                    p_pa,
                    cards: &mut cards,
                    card_dir,
                    lookup: session.lookup_food,
                };
                days.insert(id.clone(), parse_day(day, &ap, model, &mut cx)?);
            }
        }
        let typed = match field(d, "typed_duty") {
            Some(t) => parse_typed(t, &format!("{dp}.typed_duty"), step_s, &fixtures, &models)?,
            None => SmallMap::new(),
        };
        day_types.insert(
            name.clone(),
            DayType {
                days_per_month: num_in(d, "days_per_month", &dp, 0.0, 31.0)?,
                days,
                typed,
            },
        );
    }
    // A change that misspells a day type adds a second one instead.
    let days = |d: &DayType| d.days_per_month;
    let month: f64 = day_types.values().map(days).sum();
    if month > 31.0 + 1e-9 {
        let each: Vec<String> = day_types
            .iter()
            .map(|(name, d)| format!("{name} {}", days(d)))
            .collect();
        return Err(format!(
            "{p}.day_types add up to {month} days a month ({}); a month has at most 31",
            each.join(", ")
        ));
    }
    let typed_ids: SmallSet<&str> = day_types
        .values()
        .flat_map(|d: &DayType| d.typed.keys().map(String::as_str))
        .collect();
    let not_computed = assembly
        .fixtures
        .iter()
        .filter(|f| {
            f.rated_power_w > 0.0
                && !matches!(f.heating_source, HeatingSourceKind::PassiveInsulated)
                && !models.contains_key(&f.fixture_id)
                && !typed_ids.contains(f.fixture_id.as_str())
        })
        .map(|f| f.fixture_id.clone())
        .collect();
    Ok(Schedule {
        step_s,
        room_k,
        p_pa,
        models,
        day_types,
        not_computed,
    })
}

/// Parse `operation.tariff`.
///
/// # Errors
/// A malformed field, or a tariff [`Tariff::validate`] refuses.
pub fn parse_tariff(v: &JsonValue) -> Result<Tariff, String> {
    let p = "operation.tariff";
    let m = obj_of(v, p)?;
    only_fields(
        m,
        p,
        &[
            "currency",
            "fixed_per_month",
            "energy_per_kwh",
            "tou",
            "demand_per_kw_month",
            "gas_per_therm",
            "gas_demand",
        ],
    )?;
    let mut tou = Vec::new();
    match field(m, "tou") {
        None => {}
        Some(JsonValue::Array(items)) => {
            for (i, item) in items.iter().enumerate() {
                let tp = format!("{p}.tou[{i}]");
                let t = obj_of(item, &tp)?;
                only_fields(t, &tp, &["name", "from_h", "to_h", "per_kwh", "day_types"])?;
                let day_types = match field(t, "day_types") {
                    None => Vec::new(),
                    Some(JsonValue::Array(ds)) => ds
                        .iter()
                        .map(|d| match d {
                            JsonValue::String(s) => Ok(s.clone()),
                            _ => Err(format!("{tp}.day_types must be strings")),
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                    Some(_) => return Err(format!("{tp}.day_types must be an array")),
                };
                tou.push(TouPeriod {
                    name: str_in(t, "name", &tp)?.to_owned(),
                    from_h: num_in(t, "from_h", &tp, 0.0, 24.0)?,
                    to_h: num_in(t, "to_h", &tp, 0.0, 24.0)?,
                    per_kwh: num_in(t, "per_kwh", &tp, 0.0, 100.0)?,
                    day_types,
                });
            }
        }
        Some(_) => return Err(format!("{p}.tou must be an array")),
    }
    let gas_demand = match field(m, "gas_demand") {
        None => None,
        Some(g) => {
            let gp = format!("{p}.gas_demand");
            let gm = obj_of(g, &gp)?;
            Some(GasDemand {
                per_therm_hour_month: num_in(gm, "per_therm_hour_month", &gp, 0.0, 1.0e4)?,
                window_s: num_in(gm, "window_s", &gp, 60.0, DAY_S)?,
            })
        }
    };
    let tariff = Tariff {
        currency: str_in(m, "currency", p)?.to_owned(),
        fixed_per_month: num_in(m, "fixed_per_month", p, 0.0, 1.0e7)?,
        energy_per_kwh: num_in(m, "energy_per_kwh", p, 0.0, 100.0)?,
        tou,
        demand_per_kw_month: num_in(m, "demand_per_kw_month", p, 0.0, 1.0e4)?,
        gas_per_therm: num_in(m, "gas_per_therm", p, 0.0, 1.0e3)?,
        gas_demand,
    };
    tariff.validate().map_err(|e| format!("{p}: {e}"))?;
    Ok(tariff)
}

fn parse_startup(v: &JsonValue, schedule: &Schedule) -> Result<StartupRequest, String> {
    let p = "operation.startup";
    let m = obj_of(v, p)?;
    let day_type = str_in(m, "day_type", p)?.to_owned();
    if !schedule.day_types.contains_key(&day_type) {
        return Err(format!(
            "{p}.day_type {day_type:?} is not a schedule day type"
        ));
    }
    let staff_arrive_s = num_in(m, "staff_arrive_s", p, 0.0, DAY_S)?;
    if (staff_arrive_s / schedule.step_s).fract() != 0.0 {
        return Err(format!(
            "{p}.staff_arrive_s must lie on the schedule's step grid"
        ));
    }
    let mut ready_by = SmallMap::new();
    for (id, t) in obj_of(req(m, "ready_by", p)?, &format!("{p}.ready_by"))? {
        match t {
            JsonValue::Number(t) if *t > staff_arrive_s && *t <= DAY_S => {
                ready_by.insert(id.clone(), *t);
            }
            _ => {
                return Err(format!(
                    "{p}.ready_by.{id} must be a time after staff arrival, within the day"
                ));
            }
        }
    }
    if ready_by.is_empty() {
        return Err(format!("{p}.ready_by must name at least one appliance"));
    }
    Ok(StartupRequest {
        day_type,
        staff_arrive_s,
        ready_by,
    })
}

fn parse_setback(v: &JsonValue, schedule: &Schedule) -> Result<SetbackRequest, String> {
    let p = "operation.setback";
    let m = obj_of(v, p)?;
    let min_gap_s = num_in(m, "min_gap_s", p, 60.0, DAY_S)?;
    let mut appliances = SmallMap::new();
    for (id, sv) in obj_of(req(m, "appliances", p)?, &format!("{p}.appliances"))? {
        let ap = format!("{p}.appliances.{id}");
        let model = schedule
            .models
            .get(id)
            .ok_or_else(|| format!("{ap}: {id} has no model in operation.schedule.models"))?;
        let s = obj_of(sv, &ap)?;
        let setback = match model.appliance {
            DayAppliance::GasHob { .. }
            | DayAppliance::HeatLamp { .. }
            | DayAppliance::Toaster { .. }
            | DayAppliance::Microwave { .. } => {
                Setback::Setting(num_in(s, "setback_setting", &ap, 0.0, 0.99)?)
            }
            _ => Setback::Setpoint(num_in(s, "setback_k", &ap, 280.0, 600.0)?),
        };
        appliances.insert(id.clone(), setback);
    }
    Ok(SetbackRequest {
        min_gap_s,
        appliances,
    })
}

// ---------------------------------------------------------------------------------------------
// Running and metering a day type
// ---------------------------------------------------------------------------------------------

/// One fixture's power over a simulated day, on the schedule's step grid.
#[derive(Debug, Clone, PartialEq)]
pub struct FixtureDay {
    /// Fixture id.
    pub fixture_id: String,
    /// `basis` of its numbers: the model family's grades, or `typed_duty`.
    pub basis: String,
    /// Electric power at the meter over each step, all units [W].
    pub electric_w: Vec<f64>,
    /// Gas input (HHV) over each step, all units [W].
    pub gas_w: Vec<f64>,
    /// The model's day for one unit; `None` for a typed duty.
    pub trace: Option<DayTrace>,
    /// Identical units behind the series.
    pub units: f64,
    /// What one unit did for its users, for the report: a kettle's `batches`, a dish booster's
    /// `draws`, a heat lamp's `held` food.
    pub served: Option<(&'static str, JsonValue)>,
}

/// One day type, run and metered.
#[derive(Debug, Clone, PartialEq)]
pub struct DayRun {
    /// Day type.
    pub day_type: String,
    /// Days of this type a month.
    pub days_per_month: f64,
    /// Every computed fixture: models first, then typed duties, each in id order.
    pub fixtures: Vec<FixtureDay>,
    /// Summed electric power over each step [kW].
    pub total_kw: Vec<f64>,
    /// The meter's 900 s peak [kW].
    pub peak_kw: f64,
    /// End of the peak window [s after midnight].
    pub peak_end_s: f64,
    /// Each fixture's mean electric power over the peak window [kW], parallel to `fixtures`.
    pub peak_share_kw: Vec<f64>,
    /// Electricity [kWh].
    pub electric_kwh: f64,
    /// Gas [therm].
    pub gas_therm: f64,
    /// Peak gas rate over the tariff's gas demand window [therm/h], when it has one.
    pub gas_peak_therm_h: Option<f64>,
}

/// Follows the appliance days a kitchen command runs, which is where its time goes.
pub trait Watch {
    /// These days are going to be run.
    fn expect(&mut self, days: &[(DayAppliance, OperatingDay)]);
    /// `appliance` is about to run `day`; `what` names it. `false` stops the command first.
    fn before(&mut self, appliance: &DayAppliance, day: &OperatingDay, what: &str) -> bool;
    /// It has run.
    fn after(&mut self);
}

/// One kitchen command's memory: the appliances it has fitted to their published tests and the
/// days it has run. The same appliance doing the same day gives the same numbers, so a what-if
/// that changes the tariff runs nothing again, and one that changes the fryer runs the fryer.
#[derive(Default)]
pub struct Session<'w> {
    /// The native CLI may supply a library. Browser sessions use their embedded food cards.
    pub(crate) lookup_food: Option<FoodLookup>,
    fitted: Vec<(JsonValue, DayAppliance)>,
    ran: Vec<(DayAppliance, OperatingDay, DayTrace)>,
    watch: Option<&'w mut dyn Watch>,
    stopped: bool,
}

impl<'w> Session<'w> {
    /// A session `watch` follows and may stop.
    pub fn watched(watch: &'w mut dyn Watch) -> Self {
        Self {
            watch: Some(watch),
            ..Self::default()
        }
    }

    /// Whether anything follows this session.
    pub(crate) const fn is_watched(&self) -> bool {
        self.watch.is_some()
    }

    /// Whether the watch stopped the work since this was last asked.
    pub(crate) fn take_stop(&mut self) -> bool {
        std::mem::take(&mut self.stopped)
    }

    /// Tell the watch which days are coming.
    pub(crate) fn expect(&mut self, days: &[(DayAppliance, OperatingDay)]) {
        if let Some(watch) = &mut self.watch {
            watch.expect(days);
        }
    }

    /// The appliance `v` describes at `p`, fitted once however many fixtures it stands for.
    fn appliance(&mut self, p: &str, v: &JsonValue) -> Result<DayAppliance, String> {
        if let Some((_, appliance)) = self.fitted.iter().find(|(same, _)| same == v) {
            return Ok(appliance.clone());
        }
        let appliance = parse_appliance(p, v)?;
        self.fitted.push((v.clone(), appliance.clone()));
        Ok(appliance)
    }

    /// What `model` does over `day`; `what` names the run.
    fn run(&mut self, model: &Model, day: &OperatingDay, what: &str) -> Result<DayTrace, String> {
        let appliance = &model.appliance;
        if let Some((_, _, trace)) = self.ran.iter().find(|(a, d, _)| a == appliance && d == day) {
            return Ok(trace.clone());
        }
        if let Some(watch) = &mut self.watch
            && !watch.before(appliance, day, what)
        {
            self.stopped = true;
            return Err("the time limit was reached".to_owned());
        }
        let trace = with_cx(SEED, |cx| run_day(appliance, day, cx))?;
        if let Some(watch) = &mut self.watch {
            watch.after();
        }
        self.ran
            .push((appliance.clone(), day.clone(), trace.clone()));
        Ok(trace)
    }
}

/// Add to `days` what the month of `operation` runs: each distinct appliance day once, and up to
/// three more an appliance for the start-up card (its preheat, all on, the card) and two a day
/// type for the setback advisor (set back, off).
///
/// # Errors
/// As [`parse_schedule`], and a malformed `operation.startup` or `operation.setback`.
pub(crate) fn foresee(
    operation: Option<&JsonValue>,
    assembly: &KitchenAssembly,
    card_dir: &Path,
    session: &mut Session<'_>,
    days: &mut Vec<(DayAppliance, OperatingDay)>,
) -> Result<(), String> {
    let Some(JsonValue::Object(op)) = operation else {
        return Ok(());
    };
    let Some(v) = field(op, "schedule") else {
        return Ok(());
    };
    let schedule = parse_schedule(v, assembly, card_dir, session)?;
    let startup = field(op, "startup")
        .map(|v| parse_startup(v, &schedule))
        .transpose()?;
    let setback = field(op, "setback")
        .map(|v| parse_setback(v, &schedule))
        .transpose()?;
    for day_type in schedule.day_types.keys() {
        for (id, model) in &schedule.models {
            let day = schedule.day(day_type, id);
            if days.iter().any(|(a, d)| *a == model.appliance && *d == day) {
                continue;
            }
            let on_card = startup
                .as_ref()
                .is_some_and(|s| s.day_type == *day_type && s.ready_by.contains_key(id));
            let set_back = setback
                .as_ref()
                .is_some_and(|s| s.appliances.contains_key(id));
            let runs = 1 + 3 * usize::from(on_card) + 2 * usize::from(set_back);
            days.extend(std::iter::repeat_n((model.appliance.clone(), day), runs));
        }
    }
    Ok(())
}

/// One model's row of a day type: its series from `trace`, the run of `day`, and its basis at
/// the point the appliance, the day's food and the run give.
fn model_series(
    id: &str,
    model: &Model,
    day: &OperatingDay,
    trace: DayTrace,
    n: usize,
) -> Result<FixtureDay, String> {
    if trace.electric_w.len() != n {
        return Err(format!(
            "{id}: the day ran {} steps, not {n}",
            trace.electric_w.len()
        ));
    }
    Ok(FixtureDay {
        fixture_id: id.to_owned(),
        basis: model.appliance.day_basis(model.grade_family(), day, &trace),
        electric_w: trace.electric_w.iter().map(|w| w * model.units).collect(),
        gas_w: trace.gas_w.iter().map(|w| w * model.units).collect(),
        served: served(&model.appliance, day, &trace),
        trace: Some(trace),
        units: model.units,
    })
}

/// What food out of a water bath prints beside its numbers.
const BATH_GAP: &str = "the middle comes up late here: 27 mm of mahi-mahi in a 55 C bath was measured at 36.4 C \
     after 10 min and 52.0 C after 25, and computes 29.0 and 48.3";
/// What food out of an air fryer prints beside its numbers.
const AIR_FRYER_GAP: &str = "the middle stays too cool and the food dries too far here: potato strips at 180 C \
     were measured at about 91 C inside after 3 min and boiling from 5.5, and compute 68 to 70 C; after \
     21 min 21 % of their water was left and 3 % computes (frankensim-bzueu)";

/// What a tray out of a microwave oven prints beside its numbers.
const MICROWAVE_GAP: &str = "the food dries too far here: 300 g of mashed potato lost 46 g in 5 min in a 1,000 W oven \
     and 27 g in a 650 W one, and computes 58 and 42 to 45 g";
/// What any other load out of a microwave oven prints beside its numbers.
const MICROWAVE_EVEN_GAP: &str = "heated evenly here: only a one-sided slab at least eight penetration depths wide \
     (about 80 mm in wet food) gets a coldest and a hottest spot; probe the coldest part of this load";

/// What `appliance` did for its users over `day`, by its run's events.
fn served(
    appliance: &DayAppliance,
    day: &OperatingDay,
    trace: &DayTrace,
) -> Option<(&'static str, JsonValue)> {
    let opt = |v: Option<f64>| v.map_or(JsonValue::Null, |x| num(round3(x)));
    // Each use's start, recovery and end, by its index.
    let uses = match appliance {
        DayAppliance::HeatLamp { .. }
        | DayAppliance::WaterBath { .. }
        | DayAppliance::Toaster { .. }
        | DayAppliance::AirFryer { .. }
        | DayAppliance::Microwave { .. } => day.loads.len(),
        _ => day.water.len(),
    };
    let mut through: Vec<Option<f64>> = vec![None; uses];
    let mut rows: Vec<(Option<f64>, Option<f64>, Option<(f64, f64, f64)>)> =
        vec![(None, None, None); uses];
    for e in &trace.events {
        match *e {
            DayEvent::LoadIn { at_s, load } if load < uses => rows[load].0 = Some(at_s),
            DayEvent::Recovered {
                load, recovery_s, ..
            } if load < uses => rows[load].1 = Some(recovery_s),
            DayEvent::LoadOut {
                at_s,
                load,
                core_k,
                water_loss_fraction,
                ..
            } if load < uses => rows[load].2 = Some((at_s, core_k, water_loss_fraction)),
            DayEvent::Through { load, after_s, .. } if load < uses => {
                through[load] = Some(after_s);
            }
            _ => {}
        }
    }
    match appliance {
        DayAppliance::Kettle { .. } => {
            let batches = rows
                .iter()
                .zip(&day.water)
                .map(|(&(filled, heat_up, out), w)| {
                    let heat_up_kwh = filled
                        .zip(heat_up)
                        .map(|(a, s)| trace.mean_over(&trace.electric_w, a, a + s) * s / 3.6e6);
                    object(vec![
                        ("filled_s", opt(filled)),
                        ("kg", num(round3(w.kg))),
                        ("heat_up_s", opt(heat_up)),
                        ("heat_up_kwh", opt(heat_up_kwh)),
                        ("emptied_s", opt(out.map(|o| o.0))),
                        ("out_k", opt(out.map(|o| o.1))),
                        ("water_lost_kg", opt(out.map(|o| o.2 * w.kg))),
                    ])
                })
                .collect();
            Some(("batches", JsonValue::Array(batches)))
        }
        DayAppliance::Booster { .. } => {
            let outlets: Vec<f64> = rows.iter().filter_map(|r| r.2.map(|o| o.1)).collect();
            let coldest = outlets.iter().copied().reduce(f64::min);
            // Count draw means at the component's threshold before rounding for display.
            let below = outlets
                .iter()
                .filter(|&&k| k < NSF3_SANITIZING_RINSE_MIN_K)
                .count();
            Some((
                "draws",
                object(vec![
                    ("count", num(outlets.len() as f64)),
                    (
                        "water_kg",
                        num(round3(
                            rows.iter()
                                .zip(&day.water)
                                .filter(|(r, _)| r.2.is_some())
                                .map(|(_, w)| w.kg)
                                .sum(),
                        )),
                    ),
                    ("coldest_out_k", opt(coldest)),
                    ("below_180f", num(below as f64)),
                ]),
            ))
        }
        DayAppliance::HeatLamp { .. } => {
            let held = rows
                .iter()
                .zip(&day.loads)
                .map(|(&(placed, _, out), l)| {
                    object(vec![
                        ("food", text(&l.food.card.id)),
                        ("placed_s", opt(placed)),
                        ("placed_k", num(round3(l.t0_k))),
                        ("taken_s", opt(out.map(|o| o.0))),
                        ("centre_k", opt(out.map(|o| o.1))),
                        ("water_lost", opt(out.map(|o| o.2))),
                    ])
                })
                .collect();
            Some(("held", JsonValue::Array(held)))
        }
        DayAppliance::WaterBath { .. }
        | DayAppliance::Toaster { .. }
        | DayAppliance::AirFryer { .. } => {
            let bath = matches!(appliance, DayAppliance::WaterBath { .. });
            let gap = match appliance {
                DayAppliance::WaterBath { .. } => text(BATH_GAP),
                DayAppliance::AirFryer { .. } => text(AIR_FRYER_GAP),
                _ => JsonValue::Null,
            };
            let cooked = rows
                .iter()
                .zip(&day.loads)
                .zip(&through)
                .map(|((&(in_at, _, out), l), &through_s)| {
                    let mut row = vec![
                        ("food", text(&l.food.card.id)),
                        ("kg", num(round3(l.mass_kg))),
                        ("in_s", opt(in_at)),
                        ("out_s", opt(out.map(|o| o.0))),
                        ("centre_k", opt(out.map(|o| o.1))),
                    ];
                    if bath {
                        row.push(("centre_at_bath_after_s", opt(through_s)));
                    } else {
                        row.push(("water_lost", opt(out.map(|o| o.2))));
                    }
                    row.push(("known_gap", gap.clone()));
                    object(row)
                })
                .collect();
            Some(("cooked", JsonValue::Array(cooked)))
        }
        DayAppliance::Microwave { .. } => {
            // Each load's readings as it came out.
            let mut heated = vec![None; uses];
            for e in &trace.events {
                if let DayEvent::Heated {
                    load,
                    mean_k,
                    coldest_k,
                    hottest_k,
                    absorbed_j,
                    safe_after_s,
                    dry_after_s,
                    ..
                } = *e
                {
                    heated[load] = Some((
                        mean_k,
                        coldest_k,
                        hottest_k,
                        absorbed_j,
                        safe_after_s,
                        dry_after_s,
                    ));
                }
            }
            let reheated = rows
                .iter()
                .zip(&day.loads)
                .zip(&heated)
                .map(|((&(in_at, _, out), l), h)| {
                    let spots = h.is_some_and(|h| h.1.is_some());
                    object(vec![
                        ("food", text(&l.food.card.id)),
                        ("kg", num(round3(l.mass_kg))),
                        ("in_s", opt(in_at)),
                        ("out_s", opt(out.map(|o| o.0))),
                        ("mean_k", opt(h.map(|h| h.0))),
                        ("coldest_k", opt(h.and_then(|h| h.1))),
                        ("hottest_k", opt(h.and_then(|h| h.2))),
                        ("coldest_at_165f_after_s", opt(h.and_then(|h| h.4))),
                        ("part_boiled_dry_after_s", opt(h.and_then(|h| h.5))),
                        ("absorbed_kwh", opt(h.map(|h| h.3 / 3.6e6))),
                        ("water_lost", opt(out.map(|o| o.2))),
                        (
                            "known_gap",
                            text(if spots {
                                MICROWAVE_GAP
                            } else {
                                MICROWAVE_EVEN_GAP
                            }),
                        ),
                    ])
                })
                .collect();
            Some(("reheated", JsonValue::Array(reheated)))
        }
        _ => None,
    }
}

fn typed_series(id: &str, duty: &TypedDuty, step_s: f64, n: usize) -> FixtureDay {
    let per = (duty.step_s / step_s).round() as usize;
    let w: Vec<f64> = (0..n)
        .map(|k| duty.rated_w * duty.fractions[k / per])
        .collect();
    let zeros = vec![0.0; n];
    let (electric_w, gas_w) = if duty.gas { (zeros, w) } else { (w, zeros) };
    FixtureDay {
        fixture_id: id.to_owned(),
        basis: "typed_duty".to_owned(),
        electric_w,
        gas_w,
        trace: None,
        units: 1.0,
        served: None,
    }
}

/// Peak and energy of `series_kw` (constant over each `step_s`) on the demand meter with a
/// `window_s` window.
fn rolling_peak(series_kw: &[f64], step_s: f64, window_s: f64) -> Result<(f64, f64), String> {
    with_cx(SEED, |cx| {
        let meter = if window_s == DEMAND_WINDOW_S {
            UtilityDemandMeterComponent::standard_15min()
        } else {
            UtilityDemandMeterComponent::new(window_s, 1.0)
        }
        .map_err(|e| format!("demand meter: {e}"))?;
        let mut state = UtilityDemandMeterState::zero();
        let mut next = UtilityDemandMeterState::zero();
        let mut out = [0.0_f64; 5];
        for &kw in series_kw {
            let step = meter
                .propose(&state, step_s, &[kw, 0.0], &mut next, &mut out, cx)
                .map_err(|e| format!("demand meter step: {e}"))?;
            if !matches!(step, Proposal::Step(_)) {
                return Err("the demand meter refused a step".to_owned());
            }
            std::mem::swap(&mut state, &mut next);
        }
        Ok((state.peak_demand_kw, state.cumulative_kwh))
    })
}

/// The step that ends the first `w`-step window with the largest mean, and that mean. Steps
/// before midnight count as zero, as on the meter. Windows within a part in 10^12 of each other
/// tie, so rounding in the running sums cannot move the peak to a later equal window.
fn peak_window(series_kw: &[f64], w: usize) -> (usize, f64) {
    let mut prefix = Vec::with_capacity(series_kw.len() + 1);
    prefix.push(0.0_f64);
    for x in series_kw {
        prefix.push(prefix[prefix.len() - 1] + x);
    }
    let mut best = (0usize, 0.0_f64);
    for k in 0..series_kw.len() {
        let lo = (k + 1).saturating_sub(w);
        let mean = (prefix[k + 1] - prefix[lo]) / w as f64;
        if mean > best.1 * (1.0 + 1.0e-12) {
            best = (k, mean);
        }
    }
    best
}

/// Meter a day of `fixtures` (each `n` steps of `step_s`).
///
/// # Errors
/// The meter refuses a step, or its peak and the window sweep disagree.
pub fn meter_day(
    day_type: &str,
    days_per_month: f64,
    fixtures: Vec<FixtureDay>,
    n: usize,
    step_s: f64,
    gas_window_s: Option<f64>,
) -> Result<DayRun, String> {
    let total_kw: Vec<f64> = (0..n)
        .map(|k| fixtures.iter().map(|f| f.electric_w[k]).sum::<f64>() / 1_000.0)
        .collect();
    let (peak_kw, electric_kwh) = rolling_peak(&total_kw, step_s, DEMAND_WINDOW_S)?;
    let w = (DEMAND_WINDOW_S / step_s).round() as usize;
    let (end, swept_kw) = peak_window(&total_kw, w);
    if (swept_kw - peak_kw).abs() > 1.0e-9 * peak_kw.max(1.0) {
        return Err(format!(
            "{day_type}: the meter's peak {peak_kw} kW and the window sweep's {swept_kw} kW disagree"
        ));
    }
    let lo = (end + 1).saturating_sub(w);
    let peak_share_kw = fixtures
        .iter()
        .map(|f| f.electric_w[lo..=end].iter().sum::<f64>() / w as f64 / 1_000.0)
        .collect();
    let gas_therm = fixtures
        .iter()
        .map(|f| f.gas_w.iter().sum::<f64>() * step_s / THERM_J)
        .sum();
    let gas_peak_therm_h = match gas_window_s {
        None => None,
        Some(window_s) => {
            let gas_kw: Vec<f64> = (0..n)
                .map(|k| fixtures.iter().map(|f| f.gas_w[k]).sum::<f64>() / 1_000.0)
                .collect();
            let (peak, _) = rolling_peak(&gas_kw, step_s, window_s)?;
            Some(peak * 1_000.0 * 3_600.0 / THERM_J)
        }
    };
    Ok(DayRun {
        day_type: day_type.to_owned(),
        days_per_month,
        fixtures,
        total_kw,
        peak_kw,
        peak_end_s: (end + 1) as f64 * step_s,
        peak_share_kw,
        electric_kwh,
        gas_therm,
        gas_peak_therm_h,
    })
}

/// Run every computed fixture through `day_type` and meter the day.
///
/// # Errors
/// An appliance day is refused or fails (named by fixture and day type), or the meter fails.
pub fn run_day_type(
    schedule: &Schedule,
    day_type: &str,
    gas_window_s: Option<f64>,
    session: &mut Session<'_>,
) -> Result<DayRun, String> {
    let dt = schedule
        .day_types
        .get(day_type)
        .ok_or_else(|| format!("no day type {day_type}"))?;
    let n = schedule.steps();
    let mut fixtures = Vec::new();
    for (id, model) in &schedule.models {
        let day = schedule.day(day_type, id);
        let what = format!("{id} on {day_type}");
        let trace = session
            .run(model, &day, &what)
            .map_err(|e| format!("{what}: {e}"))?;
        fixtures.push(model_series(id, model, &day, trace, n)?);
    }
    for (id, duty) in &dt.typed {
        fixtures.push(typed_series(id, duty, schedule.step_s, n));
    }
    meter_day(
        day_type,
        dt.days_per_month,
        fixtures,
        n,
        schedule.step_s,
        gas_window_s,
    )
}

/// Replace the series of each fixture in `replaced` and meter the day again.
fn remeter(
    run: &DayRun,
    replaced: Vec<FixtureDay>,
    step_s: f64,
    gas_window_s: Option<f64>,
) -> Result<DayRun, String> {
    let mut fixtures = run.fixtures.clone();
    for r in replaced {
        if let Some(f) = fixtures.iter_mut().find(|f| f.fixture_id == r.fixture_id) {
            *f = r;
        }
    }
    let n = run.total_kw.len();
    meter_day(
        &run.day_type,
        run.days_per_month,
        fixtures,
        n,
        step_s,
        gas_window_s,
    )
}

// ---------------------------------------------------------------------------------------------
// The month's bill
// ---------------------------------------------------------------------------------------------

/// One line of the bill.
#[derive(Debug, Clone, PartialEq)]
pub struct BillLine {
    /// What is charged.
    pub line: String,
    /// Quantity billed.
    pub quantity: f64,
    /// Unit of the quantity.
    pub unit: &'static str,
    /// Rate per unit.
    pub rate: f64,
    /// Amount.
    pub amount: f64,
}

/// The month: totals over its day types, the peak, and the bill when there is a tariff.
#[derive(Debug, Clone, PartialEq)]
pub struct MonthBill {
    /// Electricity [kWh].
    pub electric_kwh: f64,
    /// Gas [therm].
    pub gas_therm: f64,
    /// The month's 900 s peak: the highest day type's peak [kW].
    pub peak_kw: f64,
    /// The day type that sets it.
    pub peak_day_type: Option<String>,
    /// The month's peak gas rate [therm/h], when the tariff has a gas demand charge.
    pub gas_peak_therm_h: Option<f64>,
    /// Bill lines; empty without a tariff.
    pub lines: Vec<BillLine>,
}

impl MonthBill {
    /// Sum of the lines whose name starts with `prefix`.
    #[must_use]
    pub fn amount(&self, prefix: &str) -> f64 {
        self.lines
            .iter()
            .filter(|l| l.line.starts_with(prefix))
            .map(|l| l.amount)
            .sum()
    }

    /// The bill's total.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.lines.iter().map(|l| l.amount).sum()
    }
}

/// The month's peak over the day types that occur: `(kW, day type)`.
fn month_peak<'a>(runs: impl IntoIterator<Item = &'a DayRun>) -> (f64, Option<String>) {
    let mut best = (0.0_f64, None);
    for r in runs {
        if r.days_per_month > 0.0 && (best.1.is_none() || r.peak_kw > best.0) {
            best = (r.peak_kw, Some(r.day_type.clone()));
        }
    }
    best
}

/// Total and price the month.
#[must_use]
pub fn price_month(runs: &[DayRun], tariff: Option<&Tariff>, step_s: f64) -> MonthBill {
    let electric_kwh = runs.iter().map(|r| r.days_per_month * r.electric_kwh).sum();
    let gas_therm = runs.iter().map(|r| r.days_per_month * r.gas_therm).sum();
    let (peak_kw, peak_day_type) = month_peak(runs);
    let gas_peak_therm_h = runs
        .iter()
        .filter(|r| r.days_per_month > 0.0)
        .filter_map(|r| r.gas_peak_therm_h)
        .reduce(f64::max);
    let mut lines = Vec::new();
    if let Some(t) = tariff {
        let mut by = vec![0.0; t.tou.len()];
        let mut rest = 0.0;
        for r in runs {
            let (b, o) = t.split_energy(&r.day_type, &r.total_kw, step_s);
            for (acc, kwh) in by.iter_mut().zip(b) {
                *acc += r.days_per_month * kwh;
            }
            rest += r.days_per_month * o;
        }
        for (p, kwh) in t.tou.iter().zip(by) {
            lines.push(BillLine {
                line: format!("Electricity, {}", p.name),
                quantity: kwh,
                unit: "kWh",
                rate: p.per_kwh,
                amount: kwh * p.per_kwh,
            });
        }
        lines.push(BillLine {
            line: if t.tou.is_empty() {
                "Electricity".to_owned()
            } else {
                "Electricity, other hours".to_owned()
            },
            quantity: rest,
            unit: "kWh",
            rate: t.energy_per_kwh,
            amount: rest * t.energy_per_kwh,
        });
        lines.push(BillLine {
            line: "Demand, 15-minute peak".to_owned(),
            quantity: peak_kw,
            unit: "kW",
            rate: t.demand_per_kw_month,
            amount: peak_kw * t.demand_per_kw_month,
        });
        lines.push(BillLine {
            line: "Gas".to_owned(),
            quantity: gas_therm,
            unit: "therm",
            rate: t.gas_per_therm,
            amount: gas_therm * t.gas_per_therm,
        });
        if let (Some(g), Some(peak)) = (&t.gas_demand, gas_peak_therm_h) {
            lines.push(BillLine {
                line: "Gas demand, peak rate".to_owned(),
                quantity: peak,
                unit: "therm/h",
                rate: g.per_therm_hour_month,
                amount: peak * g.per_therm_hour_month,
            });
        }
        lines.push(BillLine {
            line: "Fixed charges".to_owned(),
            quantity: 1.0,
            unit: "month",
            rate: t.fixed_per_month,
            amount: t.fixed_per_month,
        });
    }
    MonthBill {
        electric_kwh,
        gas_therm,
        peak_kw,
        peak_day_type,
        gas_peak_therm_h,
        lines,
    }
}

/// Cost of one fixture-day's energy (electricity by window, gas per therm), no demand charge.
fn day_energy_cost(
    t: &Tariff,
    day_type: &str,
    electric_w: &[f64],
    gas_w: &[f64],
    step_s: f64,
) -> f64 {
    let kw: Vec<f64> = electric_w.iter().map(|w| w / 1_000.0).collect();
    t.energy_cost(day_type, &kw, step_s)
        + gas_w.iter().sum::<f64>() * step_s / THERM_J * t.gas_per_therm
}

/// `HH:MM` of a time of day.
#[must_use]
pub fn clock(t_s: f64) -> String {
    let m = (t_s.rem_euclid(DAY_S) / 60.0).round() as i64;
    format!("{:02}:{:02}", (m / 60) % 24, m % 60)
}

// ---------------------------------------------------------------------------------------------
// The start-up card
// ---------------------------------------------------------------------------------------------

/// One appliance on the start-up card.
#[derive(Debug, Clone, PartialEq)]
pub struct StartupRow {
    /// Fixture id.
    pub fixture_id: String,
    /// Switch-on [s after midnight].
    pub switch_on_s: f64,
    /// Ready (in its ready band) [s after midnight], from the exact re-run.
    pub ready_s: f64,
    /// Must be ready by [s after midnight].
    pub ready_by_s: f64,
    /// Preheat from cold [s].
    pub preheat_s: f64,
}

/// The start-up card and the baseline it is measured against.
#[derive(Debug, Clone, PartialEq)]
pub struct StartupCard {
    /// One row per appliance, by switch-on time.
    pub rows: Vec<StartupRow>,
    /// The day with every listed appliance switched on at staff arrival, re-run exactly.
    pub all_on: DayRun,
    /// The day with the card's switch-on times, re-run exactly.
    pub card: DayRun,
    /// Energy spent ready before ready-by, all on at arrival [kWh, electric plus gas].
    pub all_on_idle_kwh: f64,
    /// The same with the card [kWh].
    pub card_idle_kwh: f64,
    /// Candidate schedules the search evaluated.
    pub evaluations: usize,
}

struct CardUnit<'a> {
    id: String,
    model: &'a Model,
    day: OperatingDay,
    ready_by: f64,
    curve_e: Vec<f64>,
    curve_g: Vec<f64>,
    preheat_s: f64,
    latest: f64,
}

fn value_at(schedule: &[(f64, f64)], t: f64) -> Option<f64> {
    let mut v = None;
    for &(from, x) in schedule {
        if t >= from {
            v = Some(x);
        }
    }
    v
}

fn with_first_on(day: &OperatingDay, start: f64) -> OperatingDay {
    let mut d = day.clone();
    if let Some(first) = d.on.first_mut() {
        first.0 = start;
    }
    d
}

fn first_ready(trace: &DayTrace) -> Option<f64> {
    trace.events.iter().find_map(|e| match *e {
        DayEvent::Ready { at_s, .. } => Some(at_s),
        _ => None,
    })
}

/// Energy of one fixture-day (all units) over steps starting in `[t0, t1)` [kWh].
fn energy_between(f: &FixtureDay, t0: f64, t1: f64, step_s: f64) -> f64 {
    f.electric_w
        .iter()
        .zip(&f.gas_w)
        .enumerate()
        .filter(|(k, _)| {
            let t = *k as f64 * step_s;
            t >= t0 - 1.0e-9 && t < t1 - 1.0e-9
        })
        .map(|(_, (e, g))| (e + g) * step_s / 3.6e6)
        .sum()
}

/// Find switch-on times for the appliances in `req`, every one ready by its ready-by time. With a
/// `tariff` they cut the month's demand and energy charges, where `other_peak_kw` is the highest
/// 900 s of the other day types; without one they cut the start-up day's 900 s peak. The search
/// ends when moving no one appliance by 15, 5, 2 or 1 minutes helps; moving two at once might. Ties
/// go to the least energy spent ready before ready-by. `base` is the bill's run of the day type
/// (the other fixtures come from it). A gas demand charge is not weighed.
///
/// # Errors
/// An appliance has no model or no day on the day type, its first switch-on interval ends
/// before its ready-by time, a load goes in before it, or the ready-by time is earlier than its
/// preheat from staff arrival allows (the message names the earliest feasible time).
#[allow(clippy::too_many_lines)]
pub fn startup_card(
    schedule: &Schedule,
    req: &StartupRequest,
    base: &DayRun,
    gas_window_s: Option<f64>,
    tariff: Option<(&Tariff, f64)>,
    session: &mut Session<'_>,
) -> Result<StartupCard, String> {
    let step = schedule.step_s;
    let n = schedule.steps();
    let grid = step * (STARTUP_GRID_S / step).ceil();
    let arrive = req.staff_arrive_s;
    let p = "operation.startup.ready_by";
    let mut units = Vec::new();
    for (id, &ready_by) in &req.ready_by {
        let model = schedule
            .models
            .get(id)
            .ok_or_else(|| format!("{p}.{id}: {id} has no model"))?;
        let day = schedule.day_types[&req.day_type]
            .days
            .get(id)
            .cloned()
            .ok_or_else(|| format!("{p}.{id}: {id} has no day on {}", req.day_type))?;
        let &(_, first_off) = day
            .on
            .first()
            .ok_or_else(|| format!("{p}.{id}: {id} is not switched on on {}", req.day_type))?;
        if first_off < ready_by {
            return Err(format!(
                "{p}.{id}: {id} switches off at {} ({first_off} s), before its ready-by time",
                clock(first_off)
            ));
        }
        if day.loads.iter().any(|l| l.at_s < ready_by) {
            return Err(format!(
                "{p}.{id}: a load goes into {id} before its ready-by time"
            ));
        }
        let horizon = ((ready_by - arrive) / step).ceil() * step;
        let curve_day = OperatingDay {
            horizon_s: horizon,
            step_s: step,
            room_k: day.room_k,
            p_pa: day.p_pa,
            on: vec![(0.0, horizon)],
            setpoints: value_at(&day.setpoints, ready_by)
                .map(|v| vec![(0.0, v)])
                .unwrap_or_default(),
            settings: value_at(&day.settings, ready_by)
                .map(|v| vec![(0.0, v)])
                .unwrap_or_default(),
            loads: Vec::new(),
            door_openings: Vec::new(),
            steam: Vec::new(),
            water: Vec::new(),
        };
        let curve = session
            .run(model, &curve_day, &format!("{id} preheat"))
            .map_err(|e| format!("{id} preheat: {e}"))?;
        let preheat_s = match curve.preheats().next() {
            Some(s) => s,
            // The preheat overruns the ready-by: run on to say when it would be ready.
            None => {
                let long = (PREHEAT_SEARCH_S / step).ceil() * step;
                let on_past = OperatingDay {
                    horizon_s: long,
                    on: vec![(0.0, long)],
                    ..curve_day
                };
                session
                    .run(model, &on_past, &format!("{id} preheat"))
                    .map_err(|e| format!("{id} preheat: {e}"))?
                    .preheats()
                    .next()
                    .ok_or_else(|| {
                        format!(
                            "{p}.{id}: switched on at staff arrival ({}) {id} does not come up to \
                             temperature within {:.0} h",
                            clock(arrive),
                            long / 3_600.0
                        )
                    })?
            }
        };
        if arrive + preheat_s > ready_by + 1.0e-9 {
            return Err(format!(
                "{p}.{id}: {} is earlier than {id}'s {preheat_s:.0} s preheat allows; the \
                 earliest it can be ready is {} ({} s), switched on at staff arrival ({})",
                clock(ready_by),
                clock(arrive + preheat_s),
                arrive + preheat_s,
                clock(arrive)
            ));
        }
        let latest = arrive + ((ready_by - preheat_s - arrive) / grid).floor() * grid;
        units.push(CardUnit {
            id: id.clone(),
            model,
            day,
            ready_by,
            curve_e: curve.electric_w.iter().map(|w| w * model.units).collect(),
            curve_g: curve.gas_w.iter().map(|w| w * model.units).collect(),
            preheat_s,
            latest,
        });
    }

    // Everything on at staff arrival, exactly.
    let all_on_days = units
        .iter()
        .map(|u| {
            let day = with_first_on(&u.day, arrive);
            let t = session
                .run(u.model, &day, &format!("{} all on", u.id))
                .map_err(|e| format!("{} all on: {e}", u.id))?;
            model_series(&u.id, u.model, &day, t, n)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let card_ids: SmallSet<&str> = units.iter().map(|u| u.id.as_str()).collect();
    // Everything but the card's appliances before their ready-by times.
    let mut fixed_w: Vec<f64> = (0..n)
        .map(|k| {
            base.fixtures
                .iter()
                .filter(|f| !card_ids.contains(f.fixture_id.as_str()))
                .map(|f| f.electric_w[k])
                .sum()
        })
        .collect();
    for (u, f) in units.iter().zip(&all_on_days) {
        for (k, w) in fixed_w.iter_mut().enumerate() {
            if k as f64 * step >= u.ready_by - 1.0e-9 {
                *w += f.electric_w[k];
            }
        }
    }
    let w = (DEMAND_WINDOW_S / step).round() as usize;
    let mut evaluations = 0usize;
    let mut evaluate = |s: &[f64]| -> (f64, f64) {
        evaluations += 1;
        let mut total = fixed_w.clone();
        let (mut idle, mut gas_j) = (0.0, 0.0);
        for (u, &si) in units.iter().zip(s) {
            let k0 = (si / step).round() as usize;
            let kr = ((u.ready_by / step).ceil() as usize).min(n);
            for k in k0..kr {
                let j = k - k0;
                let (e, g) = (u.curve_e[j], u.curve_g[j]);
                total[k] += e;
                gas_j += g * step;
                if k as f64 * step >= si + u.preheat_s - 1.0e-9 {
                    idle += (e + g) * step / 3.6e6;
                }
            }
        }
        let kw: Vec<f64> = total.iter().map(|x| x / 1_000.0).collect();
        let peak = peak_window(&kw, w).1;
        let cost = tariff.map_or(peak, |(t, other_peak_kw)| {
            t.demand_per_kw_month * peak.max(other_peak_kw)
                + base.days_per_month
                    * (t.energy_cost(&req.day_type, &kw, step) + gas_j / THERM_J * t.gas_per_therm)
        });
        (cost, idle)
    };
    let better = |a: (f64, f64), b: (f64, f64)| {
        a.0 < b.0 - CARD_TIE || ((a.0 - b.0).abs() <= CARD_TIE && a.1 < b.1 - 1.0e-9)
    };

    // Seeds: all on at arrival; the operator's own times, no later than ready in time allows;
    // each as late as it can be; one after another, latest last.
    let own: Vec<f64> = units
        .iter()
        .map(|u| {
            let on = ((u.day.on[0].0 - arrive) / step).round() * step + arrive;
            on.clamp(arrive, u.latest)
        })
        .collect();
    let just_in_time: Vec<f64> = units.iter().map(|u| u.latest).collect();
    let mut order: Vec<usize> = (0..units.len()).collect();
    sort_usize_by(&mut order, &mut |a, b| {
        units[a].latest.total_cmp(&units[b].latest).then(a.cmp(&b))
    });
    let mut in_turn = vec![arrive; units.len()];
    let mut next_start = f64::INFINITY;
    for &i in order.iter().rev() {
        let want = units[i].latest.min(next_start - units[i].preheat_s);
        let snapped = arrive + ((want - arrive) / grid).floor() * grid;
        in_turn[i] = snapped.clamp(arrive, units[i].latest);
        next_start = in_turn[i];
    }
    let mut best_s = vec![arrive; units.len()];
    let mut best = evaluate(&best_s);
    for seed in [own, just_in_time, in_turn] {
        let v = evaluate(&seed);
        if better(v, best) {
            best = v;
            best_s = seed;
        }
    }
    // Multi-scale coordinate pattern search over the switch-on times. A fine step can make a coarse
    // one pay again, so the scales are gone through until a whole pass finds nothing.
    for _ in 0..8 {
        let mut moved = false;
        for scale in [900.0, 300.0, 120.0, 60.0] {
            let delta = (scale / grid).round().max(1.0) * grid;
            for _ in 0..8 {
                let mut improved = false;
                for i in 0..units.len() {
                    for sign in [-1.0, 1.0] {
                        let next = (best_s[i] + sign * delta).clamp(arrive, units[i].latest);
                        if (next - best_s[i]).abs() < 1.0e-9 {
                            continue;
                        }
                        let mut trial = best_s.clone();
                        trial[i] = next;
                        let v = evaluate(&trial);
                        if better(v, best) {
                            best = v;
                            best_s = trial;
                            improved = true;
                        }
                    }
                }
                if !improved {
                    break;
                }
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }

    // The card's days, exactly.
    let mut rows = Vec::new();
    let mut card_days = Vec::new();
    let (mut all_on_idle_kwh, mut card_idle_kwh) = (0.0, 0.0);
    for ((u, &si), all_on) in units.iter().zip(&best_s).zip(&all_on_days) {
        let card_day = with_first_on(&u.day, si);
        let t = session
            .run(u.model, &card_day, &format!("{} card", u.id))
            .map_err(|e| format!("{} card: {e}", u.id))?;
        let ready_s = first_ready(&t)
            .ok_or_else(|| format!("{}: the card's day never comes up to temperature", u.id))?;
        if ready_s > u.ready_by + 1.0e-6 {
            return Err(format!(
                "{}: switched on at {} it is ready at {}, after its ready-by {}",
                u.id,
                clock(si),
                clock(ready_s),
                clock(u.ready_by)
            ));
        }
        let all_on_ready = all_on
            .trace
            .as_ref()
            .and_then(first_ready)
            .unwrap_or(u.ready_by);
        all_on_idle_kwh += energy_between(all_on, all_on_ready, u.ready_by, step);
        let f = model_series(&u.id, u.model, &card_day, t, n)?;
        card_idle_kwh += energy_between(&f, ready_s, u.ready_by, step);
        card_days.push(f);
        rows.push(StartupRow {
            fixture_id: u.id.clone(),
            switch_on_s: si,
            ready_s,
            ready_by_s: u.ready_by,
            preheat_s: u.preheat_s,
        });
    }
    sort_slice_by(&mut rows, |a, b| {
        a.switch_on_s
            .total_cmp(&b.switch_on_s)
            .then_with(|| a.fixture_id.cmp(&b.fixture_id))
    });
    let all_on = remeter(base, all_on_days, step, gas_window_s)?;
    let card = remeter(base, card_days, step, gas_window_s)?;
    Ok(StartupCard {
        rows,
        all_on,
        card,
        all_on_idle_kwh,
        card_idle_kwh,
        evaluations,
    })
}

// ---------------------------------------------------------------------------------------------
// The idle-setback advisor
// ---------------------------------------------------------------------------------------------

/// What an appliance's idle hours cost over a year.
#[derive(Debug, Clone, PartialEq)]
pub struct IdleCost {
    /// Fixture id.
    pub fixture_id: String,
    /// `basis` of the numbers.
    pub basis: String,
    /// Hours ready with nothing in [h/year].
    pub idle_hours_per_year: f64,
    /// Electricity while idle, all units [kWh/year].
    pub idle_kwh_per_year: f64,
    /// Gas while idle, all units [therm/year].
    pub idle_therm_per_year: f64,
    /// Energy cost of the idle hours [currency/year]; `None` without a tariff.
    pub idle_cost_per_year: Option<f64>,
}

/// A setback or switch-off in an appliance's idle gaps, and what it saves.
#[derive(Debug, Clone, PartialEq)]
pub struct Alternative {
    /// Fixture id.
    pub fixture_id: String,
    /// `setback` or `off`.
    pub action: &'static str,
    /// What it does, in words.
    pub detail: String,
    /// `basis` of the numbers.
    pub basis: String,
    /// Idle gaps acted on [per month].
    pub gaps_per_month: f64,
    /// Electricity saved [kWh/year].
    pub kwh_saved_per_year: f64,
    /// Gas saved [therm/year].
    pub therm_saved_per_year: f64,
    /// Energy and demand charges saved [currency/year]; `None` without a tariff.
    pub cost_saved_per_year: Option<f64>,
    /// Longest extra time the next load takes to recover after a gap [min].
    pub readiness_lost_min: f64,
}

/// The advisor's findings.
#[derive(Debug, Clone, PartialEq)]
pub struct SetbackAdvice {
    /// Idle cost of each appliance asked about.
    pub idle: Vec<IdleCost>,
    /// Alternatives, best first.
    pub alternatives: Vec<Alternative>,
    /// `(fixture, action, reason)` for each alternative not offered.
    pub not_offered: Vec<(String, &'static str, String)>,
    /// The day of one unit under each offered alternative, on every day type it acts on.
    pub days: Vec<AltTrace>,
}

/// One unit's day under an alternative.
#[derive(Debug, Clone, PartialEq)]
pub struct AltTrace {
    /// Fixture id.
    pub fixture_id: String,
    /// `setback` or `off`.
    pub action: &'static str,
    /// Day type.
    pub day_type: String,
    /// The day.
    pub trace: DayTrace,
}

/// Basis of a model's idle-energy numbers: its family's grades when one of them is an idle-rate
/// grade, lent only inside their envelopes (frankensim-jm0o9.2.5).
#[must_use]
pub fn idle_basis(model: &Model) -> String {
    let family = model.grade_family();
    if GRADED
        .iter()
        .any(|g| g.family == family && g.metric.contains("idle"))
    {
        basis_at("idle-energy", family, &model.appliance.envelope_point())
    } else {
        "ungraded".to_owned()
    }
}

/// Idle runs of a day that end at a food load: `(start_s, end_s)` of each, at least `min_s`.
fn idle_gaps(trace: &DayTrace, step_s: f64, min_s: f64) -> Vec<(f64, f64)> {
    let mut gaps = Vec::new();
    let mut start: Option<usize> = None;
    for (k, ph) in trace.phase.iter().enumerate() {
        match (ph, start) {
            (DayPhase::Idle, None) => start = Some(k),
            (DayPhase::Idle, Some(_)) => {}
            (DayPhase::Cooking, Some(a)) => {
                let (t0, t1) = (a as f64 * step_s, k as f64 * step_s);
                if t1 - t0 >= min_s - 1.0e-9 {
                    gaps.push((t0, t1));
                }
                start = None;
            }
            (_, Some(_)) => start = None,
            _ => {}
        }
    }
    gaps
}

/// `schedule` with `value` inside each gap, and outside them what it was.
fn hold_in_gaps(
    schedule: &[(f64, f64)],
    gaps: &[(f64, f64)],
    value: f64,
    outside: f64,
) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = schedule
        .iter()
        .filter(|(t, _)| !gaps.iter().any(|&(a, b)| *t >= a && *t < b))
        .copied()
        .collect();
    for &(a, b) in gaps {
        out.push((a, value));
        out.push((b, value_at(schedule, b).unwrap_or(outside)));
    }
    sort_slice_by(&mut out, |x, y| x.0.total_cmp(&y.0));
    out.dedup_by(|later, earlier| later.0 == earlier.0);
    out
}

/// Switch-on intervals with the gaps cut out.
fn cut_gaps(on: &[(f64, f64)], gaps: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for &(a, b) in on {
        let mut pieces = vec![(a, b)];
        for &(g0, g1) in gaps {
            pieces = pieces
                .into_iter()
                .flat_map(|(x, y)| {
                    if g1 <= x || g0 >= y {
                        vec![(x, y)]
                    } else {
                        [(x, g0), (g1, y)]
                            .into_iter()
                            .filter(|(p, q)| q > p)
                            .collect()
                    }
                })
                .collect();
        }
        out.extend(pieces);
    }
    out
}

/// Seconds from `t` until load `load` (the one that goes in at `t`) has recovered, or until
/// the next load or the end of the day when it never does.
fn recovery_after(trace: &DayTrace, t: f64) -> f64 {
    let load = trace.events.iter().find_map(|e| match *e {
        DayEvent::LoadIn { at_s, load } if (at_s - t).abs() < 1.0e-6 => Some(load),
        _ => None,
    });
    let recovered = load.and_then(|l| {
        trace.events.iter().find_map(|e| match *e {
            DayEvent::Recovered {
                load, recovery_s, ..
            } if load == l => Some(recovery_s),
            _ => None,
        })
    });
    recovered.unwrap_or_else(|| {
        let next = trace
            .events
            .iter()
            .find_map(|e| match *e {
                DayEvent::LoadIn { at_s, .. } if at_s > t + 1.0e-6 => Some(at_s),
                _ => None,
            })
            .unwrap_or(DAY_S);
        next - t
    })
}

/// An alternative's day: the fixture's new series and the idle gaps it acts on, each from the
/// gap's start to the load that ends it.
struct AltDay {
    day_type: String,
    fixture: FixtureDay,
    gaps: Vec<(f64, f64)>,
}

/// Each asked-about appliance's idle cost, and what a setback or switch-off in its idle gaps
/// would save, ranked by money saved a year (energy saved without a tariff).
///
/// # Errors
/// An alternative day is refused or fails, or the meter fails.
#[allow(clippy::too_many_lines)]
pub fn setback_advice(
    schedule: &Schedule,
    req: &SetbackRequest,
    runs: &[DayRun],
    tariff: Option<&Tariff>,
    gas_window_s: Option<f64>,
    session: &mut Session<'_>,
) -> Result<SetbackAdvice, String> {
    let step = schedule.step_s;
    let n = schedule.steps();
    let (base_peak, _) = month_peak(runs);
    let mut advice = SetbackAdvice {
        idle: Vec::new(),
        alternatives: Vec::new(),
        not_offered: Vec::new(),
        days: Vec::new(),
    };
    for (id, &setback) in &req.appliances {
        let model = &schedule.models[id];
        let fam_basis = idle_basis(model);
        let mut idle = IdleCost {
            fixture_id: id.clone(),
            basis: fam_basis.clone(),
            idle_hours_per_year: 0.0,
            idle_kwh_per_year: 0.0,
            idle_therm_per_year: 0.0,
            idle_cost_per_year: tariff.map(|_| 0.0),
        };
        let mut setback_days = Vec::new();
        let mut off_days = Vec::new();
        let mut why_not_setback = None;
        let mut why_not_off = None;
        let mut any_gap = false;
        for r in runs {
            let Some(f) = r.fixtures.iter().find(|f| &f.fixture_id == id) else {
                continue;
            };
            let Some(trace) = &f.trace else {
                continue;
            };
            let year = 12.0 * r.days_per_month;
            let idle_mask = |k: usize| trace.phase.get(k) == Some(&DayPhase::Idle);
            let idle_e: Vec<f64> = (0..n)
                .map(|k| if idle_mask(k) { f.electric_w[k] } else { 0.0 })
                .collect();
            let idle_g: Vec<f64> = (0..n)
                .map(|k| if idle_mask(k) { f.gas_w[k] } else { 0.0 })
                .collect();
            idle.idle_hours_per_year += year * trace.totals.idle_s / 3_600.0;
            idle.idle_kwh_per_year += year * idle_e.iter().sum::<f64>() * step / 3.6e6;
            idle.idle_therm_per_year += year * idle_g.iter().sum::<f64>() * step / THERM_J;
            if let (Some(t), Some(c)) = (tariff, idle.idle_cost_per_year.as_mut()) {
                *c += year * day_energy_cost(t, &r.day_type, &idle_e, &idle_g, step);
            }
            let gaps = idle_gaps(trace, step, req.min_gap_s);
            if gaps.is_empty() {
                continue;
            }
            any_gap = true;
            let day = schedule.day(&r.day_type, id);
            // Setback across every gap.
            let setback_day = match setback {
                Setback::Setpoint(v) => {
                    let outside = model.own_setpoint_k();
                    let sp_at = |t: f64| value_at(&day.setpoints, t).or(outside);
                    if gaps.iter().any(|&(a, _)| sp_at(a).is_none_or(|sp| v >= sp)) {
                        why_not_setback = Some(format!(
                            "the setback {v:.1} K is not below the set point in every idle gap"
                        ));
                        None
                    } else {
                        let mut d = day.clone();
                        d.setpoints = hold_in_gaps(&day.setpoints, &gaps, v, outside.unwrap_or(v));
                        Some(d)
                    }
                }
                Setback::Setting(u) => {
                    let mut d = day.clone();
                    d.settings = hold_in_gaps(&day.settings, &gaps, u, 1.0);
                    Some(d)
                }
            };
            if let Some(d) = setback_day {
                let t = session
                    .run(model, &d, &format!("{id} set back on {}", r.day_type))
                    .map_err(|e| format!("{id} setback on {}: {e}", r.day_type))?;
                setback_days.push(AltDay {
                    day_type: r.day_type.clone(),
                    fixture: model_series(id, model, &d, t, n)?,
                    gaps: gaps.clone(),
                });
            }
            // Off in the gaps longer than a preheat (by a minute at least), back on one preheat
            // ahead of the next load.
            match trace.preheats().next() {
                None => why_not_off = Some("it never comes up to temperature".to_owned()),
                Some(preheat_s) => {
                    let long: Vec<(f64, f64)> = gaps
                        .iter()
                        .copied()
                        .filter(|(a, b)| b - a - preheat_s >= STARTUP_GRID_S - 1.0e-9)
                        .collect();
                    if long.is_empty() {
                        why_not_off.get_or_insert_with(|| {
                            format!(
                                "no idle gap on {} is a minute longer than its {:.1} min preheat",
                                r.day_type,
                                preheat_s / 60.0
                            )
                        });
                    } else {
                        let off: Vec<(f64, f64)> =
                            long.iter().map(|&(a, b)| (a, b - preheat_s)).collect();
                        let mut d = day.clone();
                        d.on = cut_gaps(&day.on, &off);
                        let t = session
                            .run(model, &d, &format!("{id} off on {}", r.day_type))
                            .map_err(|e| format!("{id} off on {}: {e}", r.day_type))?;
                        off_days.push(AltDay {
                            day_type: r.day_type.clone(),
                            fixture: model_series(id, model, &d, t, n)?,
                            gaps: long,
                        });
                    }
                }
            }
        }
        advice.idle.push(idle);
        if !any_gap {
            let reason = format!(
                "no idle gap of at least {:.0} min ends at a food load",
                req.min_gap_s / 60.0
            );
            advice
                .not_offered
                .push((id.clone(), "setback", reason.clone()));
            advice.not_offered.push((id.clone(), "off", reason));
            continue;
        }
        for (action, days, why_not) in [
            ("setback", setback_days, why_not_setback),
            ("off", off_days, why_not_off),
        ] {
            if days.is_empty() {
                advice.not_offered.push((
                    id.clone(),
                    action,
                    why_not.unwrap_or_else(|| "no idle gap qualifies".to_owned()),
                ));
                continue;
            }
            let mut alt = Alternative {
                fixture_id: id.clone(),
                action,
                detail: match (action, setback) {
                    ("off", _) => {
                        "switch off in idle gaps a minute or more longer than a preheat, \
                                   back on one preheat ahead of the next load"
                            .to_owned()
                    }
                    (_, Setback::Setpoint(v)) => format!(
                        "hold {:.0} F in idle gaps of at least {:.0} min, back to the set point \
                         at the next load",
                        k_to_f(v),
                        req.min_gap_s / 60.0
                    ),
                    (_, Setback::Setting(u)) => format!(
                        "turn down to {:.0} % in idle gaps of at least {:.0} min",
                        u * 100.0,
                        req.min_gap_s / 60.0
                    ),
                },
                basis: fam_basis.clone(),
                gaps_per_month: 0.0,
                kwh_saved_per_year: 0.0,
                therm_saved_per_year: 0.0,
                cost_saved_per_year: tariff.map(|_| 0.0),
                readiness_lost_min: 0.0,
            };
            let mut alt_runs = Vec::new();
            for a in &days {
                let r = runs
                    .iter()
                    .find(|r| r.day_type == a.day_type)
                    .ok_or("day type vanished")?;
                let base_f = r
                    .fixtures
                    .iter()
                    .find(|f| &f.fixture_id == id)
                    .ok_or("fixture vanished")?;
                let year = 12.0 * r.days_per_month;
                alt.gaps_per_month += r.days_per_month * a.gaps.len() as f64;
                alt.kwh_saved_per_year += year
                    * (base_f.electric_w.iter().sum::<f64>()
                        - a.fixture.electric_w.iter().sum::<f64>())
                    * step
                    / 3.6e6;
                alt.therm_saved_per_year += year
                    * (base_f.gas_w.iter().sum::<f64>() - a.fixture.gas_w.iter().sum::<f64>())
                    * step
                    / THERM_J;
                if let (Some(t), Some(c)) = (tariff, alt.cost_saved_per_year.as_mut()) {
                    *c += year
                        * (day_energy_cost(
                            t,
                            &r.day_type,
                            &base_f.electric_w,
                            &base_f.gas_w,
                            step,
                        ) - day_energy_cost(
                            t,
                            &r.day_type,
                            &a.fixture.electric_w,
                            &a.fixture.gas_w,
                            step,
                        ));
                }
                if let (Some(bt), Some(at)) = (&base_f.trace, &a.fixture.trace) {
                    for &(_, g1) in &a.gaps {
                        let lost =
                            (recovery_after(at, g1) - recovery_after(bt, g1)).max(0.0) / 60.0;
                        alt.readiness_lost_min = alt.readiness_lost_min.max(lost);
                    }
                }
                alt_runs.push(remeter(r, vec![a.fixture.clone()], step, gas_window_s)?);
                if let Some(t) = &a.fixture.trace {
                    advice.days.push(AltTrace {
                        fixture_id: id.clone(),
                        action,
                        day_type: a.day_type.clone(),
                        trace: t.clone(),
                    });
                }
            }
            if let (Some(t), Some(c)) = (tariff, alt.cost_saved_per_year.as_mut()) {
                let (alt_peak, _) = month_peak(runs.iter().map(|r| {
                    alt_runs
                        .iter()
                        .find(|a| a.day_type == r.day_type)
                        .unwrap_or(r)
                }));
                *c += 12.0 * (base_peak - alt_peak) * t.demand_per_kw_month;
            }
            advice.alternatives.push(alt);
        }
    }
    let kwh_equivalent =
        |a: &Alternative| a.kwh_saved_per_year + a.therm_saved_per_year * THERM_J / 3.6e6;
    sort_slice_by(&mut advice.alternatives, |a, b| {
        let (ka, kb) = match (a.cost_saved_per_year, b.cost_saved_per_year) {
            (Some(x), Some(y)) => (x, y),
            _ => (kwh_equivalent(a), kwh_equivalent(b)),
        };
        kb.total_cmp(&ka)
            .then_with(|| a.fixture_id.cmp(&b.fixture_id))
            .then_with(|| a.action.cmp(b.action))
    });
    Ok(advice)
}

// ---------------------------------------------------------------------------------------------
// The report section
// ---------------------------------------------------------------------------------------------

fn opt_money(v: Option<f64>) -> JsonValue {
    v.map_or(JsonValue::Null, |x| num(round3(x)))
}

fn appliance_row(f: &FixtureDay, share_kw: f64, step_s: f64, cost: Option<f64>) -> JsonValue {
    let kwh = f.electric_w.iter().sum::<f64>() * step_s / 3.6e6;
    let therm = f.gas_w.iter().sum::<f64>() * step_s / THERM_J;
    let mut pairs = vec![
        ("fixture_id", text(&f.fixture_id)),
        ("basis", text(&f.basis)),
        ("units", num(f.units)),
        ("electric_kwh", num(round3(kwh))),
        ("gas_therm", num(round3(therm))),
        ("peak_share_kw", num(round3(share_kw))),
        ("energy_cost", opt_money(cost)),
    ];
    // A modelled appliance's day: how many steps its model ran and its energy by phase. The four
    // phases (standby is switched off, its pilots burning) add up to the metered energy, so a
    // reader can see the model ran and that its books close.
    if let Some(t) = &f.trace {
        let tot = &t.totals;
        pairs.extend([
            ("steps", num(t.t_s.len() as f64)),
            ("idle_hours", num(round3(tot.idle_s / 3_600.0))),
            ("preheat_kwh", num(round3(f.units * tot.preheat_kwh))),
            ("idle_kwh", num(round3(f.units * tot.idle_kwh))),
            ("cooking_kwh", num(round3(f.units * tot.cooking_kwh))),
            ("standby_kwh", num(round3(f.units * tot.standby_kwh))),
            ("cycles", num(tot.cycles as f64)),
        ]);
        // A gas hob's exhaust, for the hood and the room: the main burners' exhaust mass, and the
        // carbon dioxide and water of the main burners and the standing pilots. No reference
        // measured a burner's emissions, so it carries no family's grade. Its carbon monoxide is
        // left out: see `BurnerExhaust`.
        if let Some(x) = &tot.burner_exhaust {
            pairs.push((
                "burner_exhaust",
                object(vec![
                    ("basis", text(&basis_for("burner-exhaust", ""))),
                    ("exhaust_kg", num(round3(f.units * x.exhaust_kg))),
                    ("co2_kg", num(round3(f.units * x.co2_kg))),
                    ("h2o_kg", num(round3(f.units * x.h2o_kg))),
                ]),
            ));
        }
        // A fryer's food streams, for the hood and the oil (frankensim-jm0o9.2.8): the steam its
        // loads gave off into the oil, which leaves the open vat for the hood, and the oil they
        // carried off, in the oil and on the lift. No reference measured them, so they carry no
        // family's grade. A fryer is the one model with an oil to age.
        if tot.oil_tpm_pct.is_some() {
            pairs.push((
                "fry_streams",
                object(vec![
                    ("basis", text(&basis_for("fryer-food-streams", ""))),
                    ("steam_kg", num(round3(f.units * tot.food_water_out_kg))),
                    ("oil_taken_kg", num(round3(f.units * tot.oil_uptake_kg))),
                ]),
            ));
        }
    }
    if let Some((what, rows)) = &f.served {
        pairs.push((what, rows.clone()));
    }
    object(pairs)
}

fn startup_json(
    card: &StartupCard,
    runs: &[DayRun],
    req: &StartupRequest,
    tariff: Option<&Tariff>,
    step_s: f64,
) -> JsonValue {
    let others = runs.iter().filter(|r| r.day_type != req.day_type);
    let (month_all_on, _) = month_peak(others.clone().chain(std::iter::once(&card.all_on)));
    let (month_card, _) = month_peak(others.chain(std::iter::once(&card.card)));
    let days = card.card.days_per_month;
    let energy = |run: &DayRun| {
        tariff.map(|t| {
            run.fixtures
                .iter()
                .map(|f| day_energy_cost(t, &run.day_type, &f.electric_w, &f.gas_w, step_s))
                .sum::<f64>()
        })
    };
    let demand_saved = tariff.map(|t| (month_all_on - month_card) * t.demand_per_kw_month);
    let energy_saved = match (energy(&card.all_on), energy(&card.card)) {
        (Some(a), Some(c)) => Some(days * (a - c)),
        _ => None,
    };
    let saved = match (demand_saved, energy_saved) {
        (Some(d), Some(e)) => Some(d + e),
        _ => None,
    };
    let side = |run: &DayRun, idle_kwh: f64| {
        object(vec![
            ("peak_15min_kw", num(round3(run.peak_kw))),
            ("peak_window_end", text(&clock(run.peak_end_s))),
            ("idle_kwh_before_ready_by", num(round3(idle_kwh))),
            ("energy_cost", opt_money(energy(run))),
        ])
    };
    object(vec![
        ("day_type", text(&req.day_type)),
        ("staff_arrive", text(&clock(req.staff_arrive_s))),
        ("staff_arrive_s", num(req.staff_arrive_s)),
        (
            "rows",
            JsonValue::Array(
                card.rows
                    .iter()
                    .map(|r| {
                        object(vec![
                            ("fixture_id", text(&r.fixture_id)),
                            ("switch_on", text(&clock(r.switch_on_s))),
                            ("switch_on_s", num(r.switch_on_s)),
                            ("ready", text(&clock(r.ready_s))),
                            ("ready_s", num(r.ready_s)),
                            ("ready_by", text(&clock(r.ready_by_s))),
                            ("ready_by_s", num(r.ready_by_s)),
                            ("preheat_s", num(r.preheat_s)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "all_on_at_arrival",
            side(&card.all_on, card.all_on_idle_kwh),
        ),
        ("card", side(&card.card, card.card_idle_kwh)),
        (
            "day_peak_kw_saved",
            num(round3(card.all_on.peak_kw - card.card.peak_kw)),
        ),
        ("month_peak_kw_all_on", num(round3(month_all_on))),
        ("month_peak_kw_card", num(round3(month_card))),
        ("demand_saved_per_month", opt_money(demand_saved)),
        ("energy_saved_per_month", opt_money(energy_saved)),
        ("saved_per_month", opt_money(saved)),
        ("evaluations", num(card.evaluations as f64)),
    ])
}

fn setback_json(a: &SetbackAdvice, req: &SetbackRequest) -> JsonValue {
    object(vec![
        ("min_gap_s", num(req.min_gap_s)),
        (
            "idle",
            JsonValue::Array(
                a.idle
                    .iter()
                    .map(|i| {
                        object(vec![
                            ("fixture_id", text(&i.fixture_id)),
                            ("basis", text(&i.basis)),
                            ("idle_hours_per_year", num(round3(i.idle_hours_per_year))),
                            ("idle_kwh_per_year", num(round3(i.idle_kwh_per_year))),
                            ("idle_therm_per_year", num(round3(i.idle_therm_per_year))),
                            ("idle_cost_per_year", opt_money(i.idle_cost_per_year)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "alternatives",
            JsonValue::Array(
                a.alternatives
                    .iter()
                    .enumerate()
                    .map(|(rank, x)| {
                        object(vec![
                            ("rank", num((rank + 1) as f64)),
                            ("fixture_id", text(&x.fixture_id)),
                            ("action", text(x.action)),
                            ("detail", text(&x.detail)),
                            ("basis", text(&x.basis)),
                            ("gaps_per_month", num(round3(x.gaps_per_month))),
                            ("kwh_saved_per_year", num(round3(x.kwh_saved_per_year))),
                            ("therm_saved_per_year", num(round3(x.therm_saved_per_year))),
                            ("cost_saved_per_year", opt_money(x.cost_saved_per_year)),
                            ("readiness_lost_min", num(round3(x.readiness_lost_min))),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "not_offered",
            JsonValue::Array(
                a.not_offered
                    .iter()
                    .map(|(id, action, reason)| {
                        object(vec![
                            ("fixture_id", text(id)),
                            ("action", text(action)),
                            ("reason", text(reason)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

/// A request's operating month: its schedule and tariff, and every day type run once. The bill
/// prices it and the ventilation section ([`crate::kitchen_vent`]) reads its appliance days.
#[derive(Debug, Clone, PartialEq)]
pub struct OperatingMonth {
    /// The parsed `operation.schedule`.
    pub schedule: Schedule,
    /// The parsed `operation.tariff`, when the request has one.
    pub tariff: Option<Tariff>,
    /// The tariff's gas demand window [s], when it has one.
    pub gas_window_s: Option<f64>,
    /// Every day type, run and metered, in day-type name order.
    pub runs: Vec<DayRun>,
}

/// Parse the request's schedule and tariff and run every day type: `None` when the request has
/// no `operation.schedule`.
///
/// # Errors
/// A tariff, start-up card, setback or ventilation request without a schedule, or anything
/// [`parse_schedule`], [`parse_tariff`] or [`run_day_type`] refuses.
pub fn operating_month(
    operation: Option<&JsonValue>,
    assembly: &KitchenAssembly,
    card_dir: &Path,
    session: &mut Session<'_>,
) -> Result<Option<OperatingMonth>, String> {
    let Some(JsonValue::Object(op)) = operation else {
        return Ok(None);
    };
    let Some(sv) = field(op, "schedule") else {
        for key in [
            "tariff",
            "startup",
            "setback",
            "ventilation",
            "oil",
            "carbon",
        ] {
            if field(op, key).is_some() {
                return Err(format!("operation.{key} needs operation.schedule"));
            }
        }
        return Ok(None);
    };
    let schedule = parse_schedule(sv, assembly, card_dir, session)?;
    let tariff = field(op, "tariff").map(parse_tariff).transpose()?;
    if let Some(t) = &tariff {
        for p in &t.tou {
            if let Some(d) = p
                .day_types
                .iter()
                .find(|d| !schedule.day_types.contains_key(*d))
            {
                return Err(format!(
                    "operation.tariff window {} names day type {d:?}, which the schedule lacks",
                    p.name
                ));
            }
        }
    }
    let gas_window_s = tariff
        .as_ref()
        .and_then(|t| t.gas_demand.as_ref())
        .map(|g| g.window_s);
    let runs = schedule
        .day_types
        .keys()
        .map(|name| run_day_type(&schedule, name, gas_window_s, session))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(OperatingMonth {
        schedule,
        tariff,
        gas_window_s,
        runs,
    }))
}

/// The `bill` section of a kitchen-run report for the request's [`OperatingMonth`].
///
/// # Errors
/// Anything [`startup_card`] or [`setback_advice`] (or their request parsers) refuses.
#[allow(clippy::too_many_lines)]
pub fn bill_section(
    operation: Option<&JsonValue>,
    m: &OperatingMonth,
    session: &mut Session<'_>,
) -> Result<JsonValue, String> {
    let Some(JsonValue::Object(op)) = operation else {
        return Err("the bill needs an operation object".to_owned());
    };
    let (schedule, tariff, runs, gas_window_s) = (&m.schedule, &m.tariff, &m.runs, m.gas_window_s);
    let step = schedule.step_s;
    let month = price_month(runs, tariff.as_ref(), step);
    let startup = match field(op, "startup") {
        None => None,
        Some(v) => {
            let req = parse_startup(v, schedule)?;
            let base = runs
                .iter()
                .find(|r| r.day_type == req.day_type)
                .ok_or("start-up day type vanished")?;
            let (other_peak_kw, _) = month_peak(runs.iter().filter(|r| r.day_type != req.day_type));
            let priced = tariff.as_ref().map(|t| (t, other_peak_kw));
            let card = startup_card(schedule, &req, base, gas_window_s, priced, session)?;
            Some(startup_json(&card, runs, &req, tariff.as_ref(), step))
        }
    };
    let setback = match field(op, "setback") {
        None => None,
        Some(v) => {
            let req = parse_setback(v, schedule)?;
            let advice =
                setback_advice(schedule, &req, runs, tariff.as_ref(), gas_window_s, session)?;
            Some(setback_json(&advice, &req))
        }
    };

    let day_rows = runs
        .iter()
        .map(|r| {
            let cost = |f: &FixtureDay| {
                tariff
                    .as_ref()
                    .map(|t| day_energy_cost(t, &r.day_type, &f.electric_w, &f.gas_w, step))
            };
            object(vec![
                ("day_type", text(&r.day_type)),
                ("days_per_month", num(r.days_per_month)),
                ("electric_kwh", num(round3(r.electric_kwh))),
                ("gas_therm", num(round3(r.gas_therm))),
                ("peak_15min_kw", num(round3(r.peak_kw))),
                ("peak_window_end", text(&clock(r.peak_end_s))),
                ("peak_window_end_s", num(r.peak_end_s)),
                (
                    "energy_cost",
                    opt_money(
                        tariff
                            .as_ref()
                            .map(|t| t.energy_cost(&r.day_type, &r.total_kw, step)),
                    ),
                ),
                (
                    "gas_cost",
                    opt_money(tariff.as_ref().map(|t| r.gas_therm * t.gas_per_therm)),
                ),
                (
                    "appliances",
                    JsonValue::Array(
                        r.fixtures
                            .iter()
                            .zip(&r.peak_share_kw)
                            .map(|(f, &share)| appliance_row(f, share, step, cost(f)))
                            .collect(),
                    ),
                ),
            ])
        })
        .collect();
    let peak_run = month
        .peak_day_type
        .as_ref()
        .and_then(|d| runs.iter().find(|r| &r.day_type == d));
    let attribution = peak_run.map_or_else(Vec::new, |r| {
        r.fixtures
            .iter()
            .zip(&r.peak_share_kw)
            .filter(|(_, kw)| **kw > 0.0)
            .map(|(f, kw)| {
                object(vec![
                    ("fixture_id", text(&f.fixture_id)),
                    ("kw", num(round3(*kw))),
                    ("basis", text(&f.basis)),
                ])
            })
            .collect()
    });
    let has_tariff = tariff.is_some();
    let money = |prefix: &str| {
        if has_tariff {
            num(round3(month.amount(prefix)))
        } else {
            JsonValue::Null
        }
    };
    let month_json = object(vec![
        ("electric_kwh", num(round3(month.electric_kwh))),
        ("gas_therm", num(round3(month.gas_therm))),
        ("peak_15min_kw", num(round3(month.peak_kw))),
        (
            "peak_day_type",
            month.peak_day_type.as_deref().map_or(JsonValue::Null, text),
        ),
        (
            "gas_peak_therm_per_h",
            month
                .gas_peak_therm_h
                .map_or(JsonValue::Null, |x| num(round3(x))),
        ),
        ("peak_attribution", JsonValue::Array(attribution)),
        ("energy_cost", money("Electricity")),
        ("demand_cost", money("Demand")),
        ("gas_cost", {
            if has_tariff {
                num(round3(month.amount("Gas") - month.amount("Gas demand")))
            } else {
                JsonValue::Null
            }
        }),
        ("gas_demand_cost", money("Gas demand")),
        ("fixed_cost", money("Fixed")),
        (
            "total_cost",
            if has_tariff {
                num(round3(month.total()))
            } else {
                JsonValue::Null
            },
        ),
    ]);
    let lines = month
        .lines
        .iter()
        .map(|l| {
            object(vec![
                ("line", text(&l.line)),
                ("quantity", num(round3(l.quantity))),
                ("unit", text(l.unit)),
                ("rate", num(l.rate)),
                ("amount", num(round3(l.amount))),
            ])
        })
        .collect();
    let mut not_computed: Vec<String> = schedule
        .not_computed
        .iter()
        .map(|id| format!("{id}: no appliance model and no typed duty; not in the bill"))
        .collect();
    if !has_tariff {
        not_computed.push("bill costs: needs operation.tariff".to_owned());
    }
    let carbon = match field(op, "carbon") {
        Some(v) => Some(carbon_json(v, month.electric_kwh, month.gas_therm)?),
        None => {
            not_computed.push(
                "bill carbon: needs operation.carbon (kg_co2_per_kwh and kg_co2_per_therm)"
                    .to_owned(),
            );
            None
        }
    };
    let mut pairs = vec![
        (
            "basis",
            text(
                "appliance days (F0) and typed duty on the 900 s demand meter, priced at the \
                 request's tariff",
            ),
        ),
        (
            "currency",
            tariff
                .as_ref()
                .map_or(JsonValue::Null, |t| text(&t.currency)),
        ),
        ("step_s", num(step)),
        ("room_k", num(schedule.room_k)),
        ("site_pressure_pa", num(round3(schedule.p_pa))),
        ("day_types", JsonValue::Array(day_rows)),
        ("month", month_json),
        ("lines", JsonValue::Array(lines)),
        (
            "fixtures_not_in_bill",
            strings(schedule.not_computed.iter().map(String::as_str)),
        ),
        (
            "not_computed",
            strings(not_computed.iter().map(String::as_str)),
        ),
    ];
    let mut food_packs = BTreeMap::new();
    for day in schedule
        .day_types
        .values()
        .flat_map(|kind| kind.days.values())
    {
        for load in &day.loads {
            let card = &load.food.card;
            if let Some(hash) = card.pack_hash {
                food_packs.insert(card.id.clone(), text(&hash.to_hex()));
            }
        }
    }
    if !food_packs.is_empty() {
        pairs.push(("food_pack_hashes", JsonValue::Object(food_packs)));
    }
    if let Some(s) = startup {
        pairs.push(("startup_card", s));
    }
    if let Some(s) = setback {
        pairs.push(("setback_advisor", s));
    }
    if let Some(c) = carbon {
        pairs.push(("carbon", c));
    }
    Ok(object(pairs))
}

/// The bill's `carbon` block: the month's metered electricity and gas times the operator's
/// emission factors (`operation.carbon`; nothing is defaulted, since grid factors differ by
/// region and year).
fn carbon_json(v: &JsonValue, electric_kwh: f64, gas_therm: f64) -> Result<JsonValue, String> {
    let p = "operation.carbon";
    let m = obj_of(v, p)?;
    let per_kwh = num_in(m, "kg_co2_per_kwh", p, 0.0, 5.0)?;
    let per_therm = num_in(m, "kg_co2_per_therm", p, 0.0, 50.0)?;
    let (electric, gas) = (electric_kwh * per_kwh, gas_therm * per_therm);
    Ok(object(vec![
        (
            "basis",
            text(
                "the month's metered electricity and gas times the request's emission factors; \
                 make-up air and fans are not in the bill",
            ),
        ),
        ("kg_co2_per_kwh", num(per_kwh)),
        ("kg_co2_per_therm", num(per_therm)),
        ("electric_kg_per_month", num(round3(electric))),
        ("gas_kg_per_month", num(round3(gas))),
        ("total_kg_per_month", num(round3(electric + gas))),
        (
            "total_t_per_year",
            num(round3((electric + gas) * 12.0 / 1_000.0)),
        ),
    ]))
}

// ---------------------------------------------------------------------------------------------
// Fryer oil life
// ---------------------------------------------------------------------------------------------

/// Kitchen family whose committed grades label the oil-life numbers.
pub const OIL_FAMILY: &str = "fryer-oil-aging";
/// Calendar days in a month [d].
const MONTH_DAYS: f64 = 365.25 / 12.0;
/// Days a fresh fill is followed looking for the steady cycle of changes (three years) [d].
const OIL_HORIZON_DAYS: usize = 1_096;

const OIL_ASSUMPTIONS: [&str; 6] = [
    "total polar materials grow by the vat's own thermo-oxidative and polymerisation kinetics \
     (the oil card's Arrhenius constants, the free surface over the fry-zone oil), run by the \
     appliance-day engine at every step's oil temperature; the rate does not depend on the \
     polar materials already formed, so a day adds the same increment to oil of any age, scaled \
     up as the fry-zone oil runs low",
    "the food takes up oil at the vat's TPM; a top-off adds fresh oil at fresh_tpm_pct and mixes \
     with the whole vat",
    "filtering at close removes polar_removed_fraction of the polar materials (the operator's \
     tester before and after) and oil_lost_kg of oil, on every every_days-th operating day",
    "the oil is changed at close when the next day of the week would take it to the discard \
     limit, or its food would draw the fry zone below the elements",
    "a month is 365.25/12 days of the week repeated; the monthly oil is the steady cycle of \
     changes and top-offs a fresh fill on the week's first day settles into",
    "free fatty acids follow the frying steam through the vat's hydrolysis (the oil card's \
     Arrhenius rate over its contact time), carried day to day as the polar materials are, \
     topped off at the card's fresh value; filtering does not remove them, and they are reported \
     with the smoke point the card gives at the close's free fatty acids and polar materials, \
     not used to change the oil",
];

/// One operating day of a vat's oil week.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OilDay {
    /// Total polar materials the day adds to the oil of a full vat [percentage points]: the
    /// appliance-day engine's vat aging from fresh oil (`DayTotals::oil_tpm_pct`).
    pub tpm_gain_pct: f64,
    /// Free fatty acids the day adds to the oil of a full vat [percentage points of lipid]: the
    /// engine's hydrolysis by the frying steam, from fresh oil (`DayTotals::oil_ffa_gain_pct`).
    pub ffa_gain_pct: f64,
    /// Oil the food takes up [kg].
    pub uptake_kg: f64,
}

/// Filtering at close.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OilFilter {
    /// Every this many operating days.
    pub every_days: usize,
    /// Share of the polar materials one filtering removes.
    pub polar_removed_fraction: f64,
    /// Oil one filtering leaves in the paper and powder [kg].
    pub oil_lost_kg: f64,
}

/// How an operator keeps one vat's oil.
#[derive(Debug, Clone, PartialEq)]
pub struct OilPractice {
    /// The vat's oil card (its fresh free fatty acids, their discard limit, its smoke point).
    pub oil: OilCardV1,
    /// Oil in a full vat, fry zone and cold zone [kg].
    pub fill_kg: f64,
    /// Fry-zone oil of a full vat [kg]: the vat's aging rate goes with its free surface over it.
    pub active_kg: f64,
    /// Total polar materials of fresh oil [%].
    pub fresh_tpm_pct: f64,
    /// Total polar materials at which the oil is discarded [%].
    pub discard_tpm_pct: f64,
    /// Share of the shortfall from the fill line topped up with fresh oil at each close.
    pub top_off_fraction: f64,
    /// Filtering, when the operator filters.
    pub filter: Option<OilFilter>,
}

/// Why the oil was changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OilChange {
    /// The next day would take it to the discard limit.
    Tpm,
    /// The next day's food would draw the fry zone below the elements.
    Level,
}

/// One day of a vat's oil.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OilDayRow {
    /// Days since the first fill (0 for its first day).
    pub day: usize,
    /// Index into the week.
    pub slot: usize,
    /// TPM at opening [%].
    pub open_tpm_pct: f64,
    /// TPM at close, after any filtering and top-off, before any change [%].
    pub close_tpm_pct: f64,
    /// Free fatty acids at opening [% of lipid].
    pub open_ffa_pct: f64,
    /// Free fatty acids at close, after any top-off, before any change [% of lipid].
    pub close_ffa_pct: f64,
    /// The oil card's smoke point at the close's free fatty acids and TPM [K].
    pub close_smoke_point_k: f64,
    /// Whether the close's free fatty acids are at or over the card's discard limit (reported,
    /// not acted on).
    pub ffa_over_limit: bool,
    /// Oil in the vat at close, after any top-off, before any change [kg].
    pub close_kg: f64,
    /// Oil the food took up [kg].
    pub uptake_kg: f64,
    /// Whether the oil was filtered at close.
    pub filtered: bool,
    /// Fresh oil bought: the first fill on the first day, each close's top-off, and a full fill
    /// when the oil is changed at close [kg].
    pub bought_kg: f64,
    /// Whether the oil was changed at close.
    pub changed: bool,
}

/// A vat's oil followed from a fresh fill on the week's first day.
#[derive(Debug, Clone, PartialEq)]
pub struct OilLife {
    /// The days from the first fill to the end of the week of the first change (the first week
    /// when the oil is never changed).
    pub days: Vec<OilDayRow>,
    /// The first change: `(days since the fill, TPM at that close [%], why)`; `None` when the
    /// oil is never changed within three years.
    pub first: Option<(usize, f64, OilChange)>,
    /// Days of the steady cycle the life settles into (whole lives over three years when no
    /// fresh start repeats, the last week when the oil is never changed).
    pub cycle_days: usize,
    /// Oil changes in the cycle.
    pub cycle_changes: usize,
    /// Fresh oil bought over the cycle [kg].
    pub cycle_bought_kg: f64,
    /// TPM at the last close of three years when the oil is never changed [%].
    pub never_changed_tpm_pct: Option<f64>,
    /// Whether one operating day takes fresh oil to the discard limit.
    pub passes_limit_in_one_day: bool,
}

/// One vat's oil followed from a fresh fill on the first day of `week` (`None` a closed day).
///
/// Each operating day adds the vat's own aging, run at a full fill, scaled by the fry-zone oil of
/// a full vat over the fry-zone oil in the vat that morning; the food takes up oil at the vat's
/// TPM. Free fatty acids, from the frying steam's hydrolysis, go the same way, except that
/// filtering leaves them; each close reports them and the card's smoke point at them and the
/// TPM. At close the oil is filtered on its rhythm, then topped up with fresh oil, and changed
/// when the next day of the week would take it to the discard limit or its food would draw the
/// fry zone dry. A fresh start on the same day of the week and of the filter rhythm as an earlier
/// one repeats its life, so the cycle between them is the steady state.
///
/// # Errors
/// An empty week, or a day whose food and filtering take more oil than the fry zone holds.
#[allow(clippy::too_many_lines)]
pub fn oil_life(week: &[Option<OilDay>], p: &OilPractice) -> Result<OilLife, String> {
    let n = week.len();
    if n == 0 {
        return Err("the oil week has no days".to_owned());
    }
    let lost = p.filter.map_or(0.0, |f| f.oil_lost_kg);
    if let Some(d) = week
        .iter()
        .flatten()
        .find(|d| d.uptake_kg + lost >= p.active_kg)
    {
        return Err(format!(
            "the food and filtering take {:.2} kg of oil in a day, more than the {:.2} kg fry \
             zone holds",
            d.uptake_kg + lost,
            p.active_kg
        ));
    }
    let cold_kg = p.fill_kg - p.active_kg;
    let gain = |d: &OilDay, kg: f64| d.tpm_gain_pct * p.active_kg / (kg - cold_kg);
    // Free fatty acids go as the polar materials do (frankensim-jm0o9.2.9): the steam's increment
    // scaled up as the fry-zone oil runs low, diluted by a top-off at the card's fresh value.
    let ffa_gain = |d: &OilDay, kg: f64| d.ffa_gain_pct * p.active_kg / (kg - cold_kg);
    let fresh_ffa_pct = 100.0 * p.oil.ffa_fresh;
    let smoke_k =
        |ffa_pct: f64, tpm_pct: f64| p.oil.smoke_point_k(ffa_pct / 100.0, tpm_pct / 100.0);
    let every = p.filter.map_or(1, |f| f.every_days);
    let horizon = OIL_HORIZON_DAYS.div_ceil(n) * n;
    // Fresh oil bought for each day: a fill on a fresh start's day, top-offs at its close.
    let mut bought = vec![0.0; horizon + 1];
    bought[0] = p.fill_kg;
    let (mut tpm, mut kg, mut ran) = (p.fresh_tpm_pct, p.fill_kg, 0usize);
    let mut ffa = fresh_ffa_pct;
    let mut seen = SmallMap::from([((0usize, 0usize), 0usize)]);
    let mut starts = vec![0usize];
    let (mut first, mut cycle) = (None, None);
    let mut rows = Vec::new();
    let shown = |first: Option<(usize, f64, OilChange)>| first.map_or(n, |f| f.0.div_ceil(n) * n);
    for d in 0..horizon {
        let slot = d % n;
        let mut row = OilDayRow {
            day: d,
            slot,
            open_tpm_pct: tpm,
            close_tpm_pct: tpm,
            open_ffa_pct: ffa,
            close_ffa_pct: ffa,
            close_smoke_point_k: smoke_k(ffa, tpm),
            ffa_over_limit: false,
            close_kg: kg,
            uptake_kg: 0.0,
            filtered: false,
            bought_kg: if d == 0 { p.fill_kg } else { 0.0 },
            changed: false,
        };
        if let Some(od) = &week[slot] {
            tpm += gain(od, kg);
            ffa += ffa_gain(od, kg);
            kg -= od.uptake_kg;
            row.uptake_kg = od.uptake_kg;
            ran += 1;
            if let Some(f) = p.filter.filter(|_| ran % every == 0) {
                tpm *= 1.0 - f.polar_removed_fraction;
                kg -= f.oil_lost_kg;
                row.filtered = true;
            }
        }
        let add = p.top_off_fraction * (p.fill_kg - kg);
        if add > 0.0 {
            tpm = (tpm * kg + p.fresh_tpm_pct * add) / (kg + add);
            ffa = (ffa * kg + fresh_ffa_pct * add) / (kg + add);
            kg += add;
            bought[d] += add;
            row.bought_kg += add;
        }
        row.close_tpm_pct = tpm;
        row.close_ffa_pct = ffa;
        row.close_smoke_point_k = smoke_k(ffa, tpm);
        row.ffa_over_limit = ffa >= 100.0 * p.oil.ffa_discard_limit;
        row.close_kg = kg;
        let why = match week[(d + 1) % n] {
            Some(next) if kg - next.uptake_kg - cold_kg <= 0.0 => Some(OilChange::Level),
            Some(next) if tpm + gain(&next, kg) >= p.discard_tpm_pct => Some(OilChange::Tpm),
            _ => None,
        };
        if let Some(why) = why {
            row.changed = true;
            row.bought_kg += p.fill_kg;
            first.get_or_insert((d + 1, tpm, why));
            (tpm, kg, ffa) = (p.fresh_tpm_pct, p.fill_kg, fresh_ffa_pct);
            bought[d + 1] += p.fill_kg;
            starts.push(d + 1);
            if cycle.is_none() {
                let key = ((d + 1) % n, ran % every);
                match seen.get(&key) {
                    Some(&s) => cycle = Some((s, d + 1)),
                    None => {
                        seen.insert(key, d + 1);
                    }
                }
            }
        }
        rows.push(row);
        if cycle.is_some() && rows.len() >= shown(first) {
            break;
        }
    }
    rows.truncate(shown(first));
    let (s, e) = match (cycle, starts.last()) {
        (Some(c), _) => c,
        (None, Some(&last)) if last > 0 => (0, last),
        _ => (horizon - n, horizon),
    };
    Ok(OilLife {
        days: rows,
        first,
        cycle_days: e - s,
        cycle_changes: starts.iter().filter(|&&x| x >= s && x < e).count(),
        cycle_bought_kg: bought[s..e].iter().sum(),
        never_changed_tpm_pct: first.is_none().then_some(tpm),
        passes_limit_in_one_day: week
            .iter()
            .flatten()
            .any(|d| p.fresh_tpm_pct + d.tpm_gain_pct >= p.discard_tpm_pct),
    })
}

/// A parsed `operation.oil`.
struct OilRequest {
    /// The week in order: a day type, or `None` closed.
    week: Vec<Option<String>>,
    /// `(currency, per kg)` of fresh oil.
    price: Option<(String, f64)>,
    /// Each fryer's practice.
    fryers: SmallMap<String, OilPractice>,
}

fn parse_oil(v: &JsonValue, schedule: &Schedule) -> Result<OilRequest, String> {
    let p = "operation.oil";
    let m = obj_of(v, p)?;
    let JsonValue::Array(days) = req(m, "week", p)? else {
        return Err(format!("{p}.week must be an array of day types"));
    };
    if days.is_empty() {
        return Err(format!("{p}.week must name at least one day"));
    }
    let week = days
        .iter()
        .enumerate()
        .map(|(i, d)| match d {
            JsonValue::String(s) if s == "closed" => Ok(None),
            JsonValue::String(s) if schedule.day_types.contains_key(s) => Ok(Some(s.clone())),
            _ => Err(format!(
                "{p}.week[{i}] must be \"closed\" or a day type of operation.schedule"
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let price = match field(m, "price") {
        None => None,
        Some(pv) => {
            let pp = format!("{p}.price");
            let pm = obj_of(pv, &pp)?;
            Some((
                str_in(pm, "currency", &pp)?.to_owned(),
                num_in(pm, "per_kg", &pp, 0.0, 1_000.0)?,
            ))
        }
    };
    let mut fryers = SmallMap::new();
    for (id, fv) in obj_of(req(m, "fryers", p)?, &format!("{p}.fryers"))? {
        let fp = format!("{p}.fryers.{id}");
        let Some(Model {
            appliance: DayAppliance::Fryer(spec),
            ..
        }) = schedule.models.get(id)
        else {
            return Err(format!(
                "{fp}: {id} is not a fryer in operation.schedule.models"
            ));
        };
        let f = obj_of(fv, &fp)?;
        let fresh_tpm_pct = num_in(f, "fresh_tpm_pct", &fp, 0.0, 30.0)?;
        let discard_tpm_pct = num_in(f, "discard_tpm_pct", &fp, 1.0, 60.0)?;
        if discard_tpm_pct <= fresh_tpm_pct {
            return Err(format!("{fp}.discard_tpm_pct must be above fresh_tpm_pct"));
        }
        let filter = match field(f, "filter") {
            None => None,
            Some(xv) => {
                let xp = format!("{fp}.filter");
                let x = obj_of(xv, &xp)?;
                Some(OilFilter {
                    every_days: whole_in(x, "every_days", &xp, 1.0, 366.0)? as usize,
                    polar_removed_fraction: num_in(x, "polar_removed_fraction", &xp, 0.0, 0.9)?,
                    oil_lost_kg: num_in(x, "oil_lost_kg", &xp, 0.0, spec.active_oil_kg)?,
                })
            }
        };
        fryers.insert(
            id.clone(),
            OilPractice {
                oil: spec.oil.clone(),
                fill_kg: spec.active_oil_kg + spec.coldzone_oil_kg,
                active_kg: spec.active_oil_kg,
                fresh_tpm_pct,
                discard_tpm_pct,
                top_off_fraction: num_in(f, "top_off_fraction", &fp, 0.0, 1.0)?,
                filter,
            },
        );
    }
    if fryers.is_empty() {
        return Err(format!("{p}.fryers must name at least one fryer"));
    }
    Ok(OilRequest {
        week,
        price,
        fryers,
    })
}

/// Fresh oil `units` vats buy a month in the steady cycle [kg].
fn monthly_oil_kg(life: &OilLife, units: f64) -> f64 {
    units * life.cycle_bought_kg / life.cycle_days as f64 * MONTH_DAYS
}

fn life_numbers(life: &OilLife, units: f64, per_kg: Option<f64>) -> Vec<(&'static str, JsonValue)> {
    let kg = monthly_oil_kg(life, units);
    let (days, changes) = (life.cycle_days as f64, life.cycle_changes as f64);
    let first = life.first;
    vec![
        (
            "first_life_days",
            first.map_or(JsonValue::Null, |f| num(f.0 as f64)),
        ),
        (
            "tpm_at_change_pct",
            first.map_or(JsonValue::Null, |f| num(round3(f.1))),
        ),
        (
            "change_reason",
            first.map_or(JsonValue::Null, |f| {
                text(match f.2 {
                    OilChange::Tpm => "discard_limit",
                    OilChange::Level => "oil_level",
                })
            }),
        ),
        (
            "mean_life_days",
            if changes > 0.0 {
                num(round3(days / changes))
            } else {
                JsonValue::Null
            },
        ),
        (
            "changes_per_month",
            num(round3(changes / days * MONTH_DAYS)),
        ),
        ("oil_kg_per_month", num(round3(kg))),
        ("oil_cost_per_month", opt_money(per_kg.map(|c| c * kg))),
        (
            "never_changed_tpm_pct",
            life.never_changed_tpm_pct
                .map_or(JsonValue::Null, |t| num(round3(t))),
        ),
        (
            "passes_limit_in_one_day",
            JsonValue::Bool(life.passes_limit_in_one_day),
        ),
    ]
}

/// Free fatty acids [% of lipid] to five decimals: a day adds about a thousandth of a point, which
/// [`round3`] would round away.
fn round5(v: f64) -> f64 {
    (v * 100_000.0).round() / 100_000.0
}

fn oil_days_json(life: &OilLife, week: &[Option<String>], per_kg: Option<f64>) -> JsonValue {
    JsonValue::Array(
        life.days
            .iter()
            .map(|d| {
                object(vec![
                    ("day", num((d.day + 1) as f64)),
                    (
                        "day_type",
                        text(week[d.slot].as_deref().unwrap_or("closed")),
                    ),
                    ("open_tpm_pct", num(round3(d.open_tpm_pct))),
                    ("close_tpm_pct", num(round3(d.close_tpm_pct))),
                    ("open_ffa_pct", num(round5(d.open_ffa_pct))),
                    ("close_ffa_pct", num(round5(d.close_ffa_pct))),
                    ("close_smoke_point_k", num(round3(d.close_smoke_point_k))),
                    ("ffa_over_limit", JsonValue::Bool(d.ffa_over_limit)),
                    ("close_oil_kg", num(round3(d.close_kg))),
                    ("uptake_kg", num(round3(d.uptake_kg))),
                    ("filtered", JsonValue::Bool(d.filtered)),
                    ("bought_kg", num(round3(d.bought_kg))),
                    ("oil_cost", opt_money(per_kg.map(|c| c * d.bought_kg))),
                    ("changed", JsonValue::Bool(d.changed)),
                ])
            })
            .collect(),
    )
}

/// The `oil` section of a kitchen-run report (bead `frankensim-hzfis.12`): each listed fryer's
/// oil followed through `operation.oil.week` from a fresh fill (one vat's days), the steady cycle
/// of changes and top-offs it settles into priced a month for all its vats, and the same under
/// the setback advisor's setback and switch-off when `operation.setback` lists the fryer. `None`
/// without `operation.oil`.
///
/// # Errors
/// A malformed `operation.oil`, a setback the advisor refuses, or a week [`oil_life`] refuses.
#[allow(clippy::too_many_lines)]
pub fn oil_section(
    operation: Option<&JsonValue>,
    m: &OperatingMonth,
    session: &mut Session<'_>,
) -> Result<Option<JsonValue>, String> {
    let Some(JsonValue::Object(op)) = operation else {
        return Ok(None);
    };
    let Some(v) = field(op, "oil") else {
        return Ok(None);
    };
    let r = parse_oil(v, &m.schedule)?;
    let advice = match field(op, "setback") {
        None => None,
        Some(sv) => {
            let mut req = parse_setback(sv, &m.schedule)?;
            req.appliances.retain(|id, _| r.fryers.contains_key(id));
            if req.appliances.is_empty() {
                None
            } else {
                Some(setback_advice(
                    &m.schedule,
                    &req,
                    &m.runs,
                    m.tariff.as_ref(),
                    m.gas_window_s,
                    session,
                )?)
            }
        }
    };
    let per_kg = r.price.as_ref().map(|(_, c)| *c);
    let mut fryers = Vec::new();
    for (id, practice) in &r.fryers {
        let units = m.schedule.models[id].units;
        // One vat's day on `day_type`: the advisor's under `action` where it ran one, else the
        // schedule's.
        let day = |day_type: &str, action: Option<&str>| -> Result<(OilDay, f64), String> {
            let alt = action.and_then(|a| {
                advice
                    .as_ref()?
                    .days
                    .iter()
                    .find(|x| &x.fixture_id == id && x.action == a && x.day_type == day_type)
            });
            let trace = match alt {
                Some(x) => &x.trace,
                None => m
                    .runs
                    .iter()
                    .find(|x| x.day_type == day_type)
                    .and_then(|x| x.fixtures.iter().find(|f| &f.fixture_id == id))
                    .and_then(|f| f.trace.as_ref())
                    .ok_or_else(|| format!("{id} has no day on {day_type}"))?,
            };
            let no_oil = || format!("{id}'s day carries no oil state");
            let oil_day = OilDay {
                tpm_gain_pct: trace.totals.oil_tpm_pct.ok_or_else(no_oil)?,
                ffa_gain_pct: trace.totals.oil_ffa_gain_pct.ok_or_else(no_oil)?,
                uptake_kg: trace.totals.oil_uptake_kg,
            };
            Ok((oil_day, trace.totals.oil_film_kg))
        };
        let follow = |action: Option<&str>| -> Result<(Vec<JsonValue>, OilLife), String> {
            let (mut types, mut listed, mut week) = (Vec::new(), SmallSet::new(), Vec::new());
            for d in &r.week {
                let Some(dt) = d else {
                    week.push(None);
                    continue;
                };
                let (od, film_kg) = day(dt, action)?;
                if listed.insert(dt.as_str()) {
                    types.push(object(vec![
                        ("day_type", text(dt)),
                        ("tpm_gain_pct", num(round3(od.tpm_gain_pct))),
                        ("ffa_gain_pct", num(round5(od.ffa_gain_pct))),
                        ("oil_uptake_kg", num(round3(od.uptake_kg))),
                        ("oil_absorbed_kg", num(round3(od.uptake_kg - film_kg))),
                        ("oil_film_kg", num(round3(film_kg))),
                    ]));
                }
                week.push(Some(od));
            }
            Ok((types, oil_life(&week, practice)?))
        };
        let (types, base) = follow(None)?;
        let base_kg = monthly_oil_kg(&base, units);
        let mut pairs = vec![
            ("fixture_id", text(id)),
            ("units", num(units)),
            ("fill_kg", num(round3(practice.fill_kg))),
            ("fry_zone_kg", num(round3(practice.active_kg))),
            ("fresh_tpm_pct", num(practice.fresh_tpm_pct)),
            ("discard_tpm_pct", num(practice.discard_tpm_pct)),
            ("top_off_fraction", num(practice.top_off_fraction)),
            (
                "filter",
                practice.filter.map_or(JsonValue::Null, |f| {
                    object(vec![
                        ("every_days", num(f.every_days as f64)),
                        ("polar_removed_fraction", num(f.polar_removed_fraction)),
                        ("oil_lost_kg", num(f.oil_lost_kg)),
                    ])
                }),
            ),
        ];
        pairs.extend(life_numbers(&base, units, per_kg));
        pairs.push(("day_types", JsonValue::Array(types)));
        pairs.push(("days", oil_days_json(&base, &r.week, per_kg)));
        let (mut alternatives, mut not_offered) = (Vec::new(), Vec::new());
        if let Some(a) = &advice {
            for action in ["setback", "off"] {
                if let Some(x) = a
                    .alternatives
                    .iter()
                    .find(|x| &x.fixture_id == id && x.action == action)
                {
                    let (types, life) = follow(Some(action))?;
                    let saved = base_kg - monthly_oil_kg(&life, units);
                    let mut alt = vec![("action", text(action)), ("detail", text(&x.detail))];
                    alt.extend(life_numbers(&life, units, per_kg));
                    alt.extend([
                        ("oil_kg_saved_per_month", num(round3(saved))),
                        (
                            "oil_cost_saved_per_month",
                            opt_money(per_kg.map(|c| c * saved)),
                        ),
                        ("day_types", JsonValue::Array(types)),
                    ]);
                    alternatives.push(object(alt));
                }
                for (fid, act, why) in &a.not_offered {
                    if fid == id && *act == action {
                        not_offered
                            .push(object(vec![("action", text(act)), ("reason", text(why))]));
                    }
                }
            }
        }
        pairs.push(("alternatives", JsonValue::Array(alternatives)));
        pairs.push(("not_offered", JsonValue::Array(not_offered)));
        fryers.push(object(pairs));
    }
    let not_computed: Vec<&str> = if r.price.is_none() {
        vec!["oil cost: operation.oil.price (currency, per_kg) is missing"]
    } else {
        Vec::new()
    };
    Ok(Some(object(vec![
        ("basis", text(&basis_for("oil-aging", OIL_FAMILY))),
        (
            "week",
            JsonValue::Array(
                r.week
                    .iter()
                    .map(|d| text(d.as_deref().unwrap_or("closed")))
                    .collect(),
            ),
        ),
        (
            "currency",
            r.price.as_ref().map_or(JsonValue::Null, |(c, _)| text(c)),
        ),
        ("price_per_kg", per_kg.map_or(JsonValue::Null, num)),
        ("assumptions", strings(OIL_ASSUMPTIONS)),
        ("not_computed", strings(not_computed)),
        ("fryers", JsonValue::Array(fryers)),
    ])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kitchen_appliance::{FRYPOT_SHEET_14GA_M, INCH_M, LB_KG, basis_for, f_to_k};
    use std::path::PathBuf;

    const STEP: f64 = 3.0;

    fn run_day_type(s: &Schedule, day_type: &str, window_s: Option<f64>) -> Result<DayRun, String> {
        super::run_day_type(s, day_type, window_s, &mut Session::default())
    }

    fn startup_card(
        s: &Schedule,
        req: &StartupRequest,
        base: &DayRun,
        window_s: Option<f64>,
        tariff: Option<(&Tariff, f64)>,
    ) -> Result<StartupCard, String> {
        super::startup_card(s, req, base, window_s, tariff, &mut Session::default())
    }

    fn setback_advice(
        s: &Schedule,
        req: &SetbackRequest,
        runs: &[DayRun],
        tariff: Option<&Tariff>,
        window_s: Option<f64>,
    ) -> Result<SetbackAdvice, String> {
        super::setback_advice(s, req, runs, tariff, window_s, &mut Session::default())
    }

    /// A fried load that still puts in its oil-side coefficient is refused, naming the field and
    /// the bead that made the fryer compute it (frankensim-jm0o9.2.8), rather than read as if
    /// it were used.
    #[test]
    fn a_fried_load_that_puts_in_its_coefficient_is_refused() {
        let load = JsonValue::Object(
            [("h_w_m2_k".to_owned(), JsonValue::Number(900.0))]
                .into_iter()
                .collect(),
        );
        let err = parse_load(&load, "loads[0]", &mut SmallMap::new(), Path::new("."))
            .expect_err("a load with h_w_m2_k");
        assert!(
            err.starts_with("loads[0].h_w_m2_k: ") && err.contains("frankensim-jm0o9.2.8"),
            "{err}"
        );
    }

    /// A five-pan electric convection oven as a kitchen-run model: its idle and preheat
    /// calibrate its two hidden numbers, it runs a metered day, carries the oven family's grades
    /// inside their envelope, and the start-up card switches it on in time.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn an_oven_model_calibrates_runs_its_day_and_starts_up_in_time() {
        let n = JsonValue::Number;
        let obj = |pairs: Vec<(&str, JsonValue)>| {
            JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
        };
        let oven_json = |extra: Vec<(&str, JsonValue)>| {
            let mut pairs = vec![
                ("kind", JsonValue::String("oven".to_owned())),
                ("cavity_width_m", n(0.74)),
                ("cavity_depth_m", n(0.56)),
                ("cavity_height_m", n(0.51)),
                ("input_w", n(14_000.0)),
                ("differential_k", n(2.0)),
                ("setpoint_k", n(f_to_k(350.0))),
                ("food_h_w_m2_k", n(27.5)),
                ("pan_capacity", n(5.0)),
                ("room_rh", n(0.5)),
                ("idle_w", n(1_500.0)),
                ("idle_cavity_k", n(f_to_k(350.0))),
                ("idle_room_k", n(f_to_k(75.0))),
                ("preheat_j", n(1.6 * 3.6e6)),
                ("preheat_s", n(13.0 * 60.0)),
                ("preheat_final_k", n(f_to_k(340.0))),
                ("preheat_room_k", n(f_to_k(75.0))),
            ];
            pairs.extend(extra);
            obj(pairs)
        };
        let appliance = parse_appliance("models.oven", &oven_json(Vec::new())).expect("oven");
        let DayAppliance::Oven { spec, .. } = &appliance else {
            panic!("an oven model: {appliance:?}");
        };
        let rise = f_to_k(350.0) - f_to_k(75.0);
        assert!(
            (spec.ua_w_k * rise - 1_500.0).abs() < 1.0e-9,
            "the idle calibrates the walls"
        );
        let model = Model {
            appliance: appliance.clone(),
            units: 1.0,
        };
        assert_eq!(model.family(), "commercial-ovens-and-steamers");
        assert_eq!(model.own_setpoint_k(), Some(f_to_k(350.0)));
        let day = OperatingDay {
            horizon_s: DAY_S,
            step_s: STEP,
            room_k: f_to_k(75.0),
            p_pa: 101_325.0,
            on: vec![(6.0 * 3_600.0, 21.0 * 3_600.0)],
            setpoints: Vec::new(),
            settings: Vec::new(),
            loads: Vec::new(),
            door_openings: Vec::new(),
            steam: Vec::new(),
            water: Vec::new(),
        };
        let s = schedule(vec![("oven", model, day)]);
        let run = run_day_type(&s, "weekday", None).expect("oven day");
        let f = &run.fixtures[0];
        let kwh: f64 = f.electric_w.iter().sum::<f64>() * STEP / 3.6e6;
        let trace = f.trace.as_ref().expect("a model trace");
        println!(
            "case=ops-oven kwh={kwh:.3} peak_kw={:.3} preheat_kwh={:.3} idle_kwh={:.3} basis={}",
            run.peak_kw, trace.totals.preheat_kwh, trace.totals.idle_kwh, f.basis
        );
        assert!(
            f.basis.starts_with("graded") && f.basis.contains("outside"),
            "{}",
            f.basis
        );
        // A 37.2 kW roll-in lies outside both graded oven envelopes: it carries no grade.
        let roll_in = parse_appliance("models.oven", &oven_json(vec![("input_w", n(37_200.0))]))
            .expect("roll-in");
        let label = basis_at(
            "appliance-day",
            "commercial-ovens-and-steamers",
            &roll_in.envelope_point(),
        );
        assert!(
            label.starts_with("ungraded (outside every graded envelope"),
            "{label}"
        );
        assert!(
            kwh > 15.0 * 1.4 && kwh < 15.0 * 1.6 + 3.0,
            "15 h at about 1.5 kW: {kwh}"
        );
        assert!(
            run.peak_kw > 4.5,
            "the preheat surge sets the peak: {} kW",
            run.peak_kw
        );
        let req = StartupRequest {
            day_type: "weekday".to_owned(),
            staff_arrive_s: 5.0 * 3_600.0,
            ready_by: SmallMap::from([("oven".to_owned(), 6.0 * 3_600.0)]),
        };
        let card = startup_card(&s, &req, &run, None, None).expect("card");
        let row = &card.rows[0];
        println!(
            "case=ops-oven-startup on={} ready={} preheat_s={:.0}",
            clock(row.switch_on_s),
            clock(row.ready_s),
            row.preheat_s
        );
        assert!(
            row.ready_s <= row.ready_by_s && row.preheat_s > 60.0,
            "{row:?}"
        );
        // A steam mode is refused, not ignored; an oven load in a basket too.
        let e = parse_appliance(
            "models.oven",
            &oven_json(vec![("mode", JsonValue::String("steam".to_owned()))]),
        )
        .expect_err("steam mode");
        assert!(e.contains("convection"), "{e}");
        let basket = obj(vec![("basket", n(0.0))]);
        let e = parse_load_into(
            &basket,
            "loads[0]",
            &mut SmallMap::new(),
            Path::new("."),
            LoadPlace::Racks,
            None,
        )
        .expect_err("basket");
        assert!(e.contains("racks"), "{e}");
    }

    /// The F1275 electric griddle as a kitchen-run model, from the numbers its report and sheet
    /// print: its idle and preheat calibrate its two hidden numbers, it runs a metered day,
    /// carries the griddle family's grade on a day of the patties that envelope names, and the
    /// start-up card switches it on in time.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn a_griddle_model_calibrates_runs_its_day_and_starts_up_in_time() {
        let n = JsonValue::Number;
        let obj = |pairs: Vec<(&str, JsonValue)>| {
            JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
        };
        let griddle_json = |extra: Vec<(&str, JsonValue)>| {
            let mut pairs = vec![
                ("kind", JsonValue::String("griddle".to_owned())),
                ("plate_width_m", n(36.0 * 0.0254)),
                ("plate_depth_m", n(24.0 * 0.0254)),
                ("thickness_m", n(0.75 * 0.0254)),
                ("plate_k_w_m_k", n(51.9)),
                ("plate_rho_kg_m3", n(7_861.0)),
                ("plate_cp_j_kg_k", n(460.5)),
                ("emissivity", n(0.078)),
                ("zones", n(3.0)),
                ("input_w", n(11_000.0)),
                ("differential_k", n(5.0 / 1.8)),
                ("setpoint_k", n(f_to_k(375.0))),
                ("contact_w_m2_k", n(300.0)),
                ("room_rh", n(0.5)),
                ("idle_w", n(1_500.0)),
                ("idle_surface_k", n(f_to_k(373.0))),
                ("idle_room_k", n(f_to_k(76.9))),
                ("preheat_j", n(2.71 * 3.6e6)),
                ("preheat_s", n(15.28 * 60.0)),
                ("preheat_ready_k", n(f_to_k(350.0))),
                ("preheat_room_k", n(f_to_k(75.9))),
                ("test_p_pa", n(101_325.0)),
            ];
            pairs.extend(extra);
            obj(pairs)
        };
        let appliance =
            parse_appliance("models.griddle", &griddle_json(Vec::new())).expect("griddle");
        let DayAppliance::Griddle { spec, .. } = &appliance else {
            panic!("a griddle model: {appliance:?}");
        };
        println!(
            "case=ops-griddle-calibration chassis_w_m2_k={:.4} attached_j_k_m2={:.1}",
            spec.chassis_w_m2_k, spec.attached_j_k_m2
        );
        assert!(spec.chassis_w_m2_k > 0.0 && spec.attached_j_k_m2 > 0.0);
        let model = Model {
            appliance: appliance.clone(),
            units: 1.0,
        };
        assert_eq!(model.family(), "griddles-charbroilers-and-salamanders");
        assert_eq!(model.own_setpoint_k(), Some(f_to_k(375.0)));
        let day = OperatingDay {
            horizon_s: DAY_S,
            step_s: STEP,
            room_k: f_to_k(75.0),
            p_pa: 101_325.0,
            on: vec![(6.0 * 3_600.0, 21.0 * 3_600.0)],
            setpoints: Vec::new(),
            settings: Vec::new(),
            loads: Vec::new(),
            door_openings: Vec::new(),
            steam: Vec::new(),
            water: Vec::new(),
        };
        let s = schedule(vec![("griddle", model, day)]);
        let run = run_day_type(&s, "weekday", None).expect("griddle day");
        let f = &run.fixtures[0];
        let kwh: f64 = f.electric_w.iter().sum::<f64>() * STEP / 3.6e6;
        let trace = f.trace.as_ref().expect("a model trace");
        println!(
            "case=ops-griddle kwh={kwh:.3} peak_kw={:.3} preheat_kwh={:.3} idle_kwh={:.3} basis={}",
            run.peak_kw, trace.totals.preheat_kwh, trace.totals.idle_kwh, f.basis
        );
        // F1275 graded a heavy load of quarter-pound patties: a day with no food on the plate
        // carries no grade, and the same griddle on a day of those patties carries it.
        assert!(
            f.basis.starts_with("ungraded") && f.basis.contains("food not given"),
            "{}",
            f.basis
        );
        let griddles = "griddles-charbroilers-and-salamanders";
        let patties = |a: &DayAppliance| {
            a.envelope_point()
                .category("food", "1/4 lb 80/20 beef patties")
        };
        let label = basis_at("appliance-day", griddles, &patties(&appliance));
        assert!(
            label.starts_with("graded") && label.contains("outside"),
            "{label}"
        );
        // A 72 in, 24 kW griddle (twice the plate, so twice the idle and preheat energy) lies
        // outside the F1275 envelope: it carries no grade.
        let wide = parse_appliance(
            "models.griddle",
            &griddle_json(vec![
                ("plate_width_m", n(72.0 * 0.0254)),
                ("zones", n(6.0)),
                ("input_w", n(24_000.0)),
                ("idle_w", n(3_000.0)),
                ("preheat_j", n(2.0 * 2.71 * 3.6e6)),
            ]),
        )
        .expect("wide griddle");
        let label = basis_at("appliance-day", griddles, &patties(&wide));
        assert!(
            label.starts_with("ungraded (outside every graded envelope")
                && label.contains("input_w"),
            "{label}"
        );
        // Calibrated to a 1.5 kW idle at a 373 F surface, it idles near that at a 375 F set point.
        assert!(
            kwh > 15.0 * 1.35 && kwh < 15.0 * 1.65 + 3.0,
            "15 h at about 1.5 kW: {kwh}"
        );
        assert!(
            run.peak_kw > 8.0,
            "the 11 kW preheat sets the peak: {} kW",
            run.peak_kw
        );
        let req = StartupRequest {
            day_type: "weekday".to_owned(),
            staff_arrive_s: 5.0 * 3_600.0,
            ready_by: SmallMap::from([("griddle".to_owned(), 6.5 * 3_600.0)]),
        };
        let card = startup_card(&s, &req, &run, None, None).expect("card");
        let row = &card.rows[0];
        println!(
            "case=ops-griddle-startup on={} ready={} preheat_s={:.0}",
            clock(row.switch_on_s),
            clock(row.ready_s),
            row.preheat_s
        );
        assert!(
            row.ready_s <= row.ready_by_s && row.preheat_s > 60.0,
            "{row:?}"
        );
        // A griddle load goes on the plate, a one-sided slab; an idle the plate's own surface
        // already exceeds calibrates nothing.
        let basket = obj(vec![("basket", n(0.0))]);
        let e = parse_load_into(
            &basket,
            "loads[0]",
            &mut SmallMap::new(),
            Path::new("."),
            LoadPlace::Plate,
            None,
        )
        .expect_err("basket");
        assert!(e.contains("plate"), "{e}");
        let e = parse_appliance("models.griddle", &griddle_json(vec![("idle_w", n(100.0))]))
            .expect_err("idle below the surface loss");
        assert!(e.contains("cooking surface alone"), "{e}");
    }

    /// The F2140 calibration cabinet as a kitchen-run model, from the numbers its report and
    /// sheet print: its dry idle and preheat calibrate its two hidden numbers, it runs a metered
    /// day with lunch-hour door openings, carries the cabinet family's grades inside their
    /// envelope, and the start-up card switches it on in time.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn a_cabinet_model_calibrates_runs_its_day_and_starts_up_in_time() {
        let n = JsonValue::Number;
        let obj = |pairs: Vec<(&str, JsonValue)>| {
            JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
        };
        let inch = 0.0254;
        let (liner, skin) = (0.0312 * inch, 0.0375 * inch);
        let construction = |extra: Vec<(&str, JsonValue)>| {
            let mut pairs = vec![
                (
                    "interior_m",
                    JsonValue::Array(vec![n(23.0 * inch), n(25.5 * inch), n(58.5 * inch)]),
                ),
                ("wall_m", n(0.5 * (32.75 - 23.0) * inch - liner - skin)),
                ("liner_m", n(liner)),
                ("skin_m", n(skin)),
                ("insulation_k_w_m_k", n(0.04)),
                ("insulation_rho_kg_m3", n(105.0)),
                ("insulation_cp_j_kg_k", n(720.0)),
                ("doors", n(1.0)),
                (
                    "door_m",
                    JsonValue::Array(vec![n(23.0 * inch), n(58.5 * inch)]),
                ),
                ("element_w", n(1_200.0)),
                ("differential_k", n(1.0)),
                ("skin_emissivity", n(0.17)),
                ("pan_water_kg", n(0.0)),
                ("humidity_w", n(0.0)),
                ("seal_air_kg_s", n(0.0)),
                ("hold_k", n(f_to_k(150.0))),
            ];
            pairs.extend(extra);
            obj(pairs)
        };
        let cabinet_json = |extra: Vec<(&str, JsonValue)>, build: JsonValue| {
            let mut pairs = vec![
                ("kind", JsonValue::String("cabinet".to_owned())),
                ("cabinet", build),
                ("setpoint_k", n(f_to_k(150.0))),
                ("room_rh", n(0.5)),
                ("idle_w", n(296.2)),
                ("idle_k", n(f_to_k(148.5))),
                ("idle_room_k", n(f_to_k(75.0))),
                ("preheat_j", n(260.8 * 3_600.0)),
                ("preheat_s", n(13.92 * 60.0)),
                ("preheat_final_k", n(f_to_k(150.0))),
                ("preheat_room_k", n(f_to_k(75.0))),
                ("test_p_pa", n(99_559.6)),
            ];
            pairs.extend(extra);
            obj(pairs)
        };
        let appliance = parse_appliance(
            "models.cabinet",
            &cabinet_json(Vec::new(), construction(Vec::new())),
        )
        .expect("cabinet");
        let DayAppliance::Cabinet { spec, .. } = &appliance else {
            panic!("a cabinet model: {appliance:?}");
        };
        println!(
            "case=ops-cabinet-calibration door_edge_w_m_k={:.6} fittings_j_k_m3={:.1}",
            spec.door_edge_w_m_k, spec.fittings_j_k_m3
        );
        assert!(spec.door_edge_w_m_k > 0.0 && spec.fittings_j_k_m3 > 0.0);
        let model = Model {
            appliance: appliance.clone(),
            units: 1.0,
        };
        assert_eq!(model.family(), "hot-holding-cabinets-and-cambros");
        assert_eq!(model.own_setpoint_k(), Some(f_to_k(150.0)));
        let day = OperatingDay {
            horizon_s: DAY_S,
            step_s: STEP,
            room_k: f_to_k(75.0),
            p_pa: 101_325.0,
            on: vec![(6.0 * 3_600.0, 21.0 * 3_600.0)],
            setpoints: Vec::new(),
            settings: Vec::new(),
            loads: Vec::new(),
            door_openings: (0..8)
                .map(|k| (11.0 * 3_600.0 + 900.0 * f64::from(k), 20.0))
                .collect(),
            steam: Vec::new(),
            water: Vec::new(),
        };
        let s = schedule(vec![("cabinet", model, day)]);
        let run = run_day_type(&s, "weekday", None).expect("cabinet day");
        let f = &run.fixtures[0];
        let kwh: f64 = f.electric_w.iter().sum::<f64>() * STEP / 3.6e6;
        let trace = f.trace.as_ref().expect("a model trace");
        println!(
            "case=ops-cabinet kwh={kwh:.3} peak_kw={:.3} preheat_kwh={:.3} idle_kwh={:.3} \
             in_use_kwh={:.3} held_w={:.1} basis={}",
            run.peak_kw,
            trace.totals.preheat_kwh,
            trace.totals.idle_kwh,
            trace.totals.cooking_kwh,
            trace.held_mean_w().unwrap_or(f64::NAN),
            f.basis
        );
        assert!(
            f.basis.starts_with("graded") && f.basis.contains("astm-f2140"),
            "{}",
            f.basis
        );
        // Calibrated to a 296 W dry idle: 15 h held near that, a preheat and the lunch's doors.
        assert!(kwh > 15.0 * 0.25 && kwh < 15.0 * 0.35 + 1.0, "{kwh} kWh");
        assert!(trace.totals.cooking_kwh > 0.0, "the doors put it in use");
        let req = StartupRequest {
            day_type: "weekday".to_owned(),
            staff_arrive_s: 5.0 * 3_600.0,
            ready_by: SmallMap::from([("cabinet".to_owned(), 6.5 * 3_600.0)]),
        };
        let card = startup_card(&s, &req, &run, None, None).expect("card");
        let row = &card.rows[0];
        println!(
            "case=ops-cabinet-startup on={} ready={} preheat_s={:.0}",
            clock(row.switch_on_s),
            clock(row.ready_s),
            row.preheat_s
        );
        assert!(
            row.ready_s <= row.ready_by_s && row.preheat_s > 60.0,
            "{row:?}"
        );
        // The two calibrated numbers are not inputs; an idle under the walls' own loss calibrates
        // nothing.
        let e = parse_appliance(
            "models.cabinet",
            &cabinet_json(Vec::new(), construction(vec![("door_edge_w_m_k", n(1.0))])),
        )
        .expect_err("a calibrated number given");
        assert!(e.contains("calibrates it"), "{e}");
        let e = parse_appliance(
            "models.cabinet",
            &cabinet_json(vec![("idle_w", n(20.0))], construction(Vec::new())),
        )
        .expect_err("idle below the walls' loss");
        assert!(e.contains("walls alone"), "{e}");
    }

    /// The five-pan oven of the test above as a combination oven, with the F2861 combi's
    /// generator over its convection input and its steam idle at the same ratio: the leak
    /// calibrates from the steam idle, a day's steam interval runs on the generator, and the day's
    /// mixed modes carry no grade.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn a_combination_oven_model_calibrates_its_leak_and_runs_a_steam_morning() {
        let n = JsonValue::Number;
        let obj = |pairs: Vec<(&str, JsonValue)>| {
            JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
        };
        let combi_json = |extra: Vec<(&str, JsonValue)>| {
            let mut pairs = vec![
                ("kind", JsonValue::String("oven".to_owned())),
                ("cavity_width_m", n(0.74)),
                ("cavity_depth_m", n(0.56)),
                ("cavity_height_m", n(0.51)),
                ("input_w", n(14_000.0)),
                ("differential_k", n(2.0)),
                ("setpoint_k", n(f_to_k(350.0))),
                ("food_h_w_m2_k", n(27.5)),
                ("pan_capacity", n(5.0)),
                ("room_rh", n(0.5)),
                ("idle_w", n(1_500.0)),
                ("idle_cavity_k", n(f_to_k(350.0))),
                ("idle_room_k", n(f_to_k(75.0))),
                ("preheat_j", n(1.6 * 3.6e6)),
                ("preheat_s", n(13.0 * 60.0)),
                ("preheat_final_k", n(f_to_k(340.0))),
                ("preheat_room_k", n(f_to_k(75.0))),
                ("steam_generator_w", n(14_000.0 * 18.0 / 21.6)),
                ("steam_water_in_k", n(f_to_k(76.3))),
                ("steam_idle_w", n(1_500.0 * 0.86 / 1.06)),
                ("steam_idle_room_k", n(f_to_k(76.3))),
                ("test_p_pa", n(99_559.6)),
            ];
            pairs.extend(extra);
            obj(pairs)
        };
        let appliance = parse_appliance("models.combi", &combi_json(Vec::new())).expect("combi");
        let DayAppliance::Oven { spec, .. } = &appliance else {
            panic!("an oven model: {appliance:?}");
        };
        let generator = spec.steam.expect("a steam generator");
        println!(
            "case=ops-combi-calibration ua_w_k={:.4} cavity_j_k={:.1} generator_w={:.1} \
             leak_kg_s={:.6e}",
            spec.ua_w_k, spec.cavity_j_k, generator.element_w, generator.leak_kg_s
        );
        assert!(generator.leak_kg_s > 0.0);
        let model = Model {
            appliance: appliance.clone(),
            units: 1.0,
        };
        let day = OperatingDay {
            horizon_s: DAY_S,
            step_s: STEP,
            room_k: f_to_k(75.0),
            p_pa: 101_325.0,
            on: vec![(6.0 * 3_600.0, 21.0 * 3_600.0)],
            setpoints: Vec::new(),
            settings: Vec::new(),
            loads: Vec::new(),
            door_openings: Vec::new(),
            steam: vec![(6.0 * 3_600.0, 8.0 * 3_600.0)],
            water: Vec::new(),
        };
        let s = schedule(vec![("combi", model, day)]);
        let run = run_day_type(&s, "weekday", None).expect("combi day");
        let f = &run.fixtures[0];
        let kwh: f64 = f.electric_w.iter().sum::<f64>() * STEP / 3.6e6;
        let trace = f.trace.as_ref().expect("a model trace");
        println!(
            "case=ops-combi kwh={kwh:.3} steam_water_kg={:.3} residual={:.2e} basis={}",
            trace.totals.steam_water_kg, trace.totals.energy_residual_rel, f.basis
        );
        assert!(trace.totals.steam_water_kg > 0.0);
        assert!(trace.totals.energy_residual_rel < 1.0e-9);
        assert!(
            f.basis.starts_with("ungraded") && f.basis.contains("convection and steam"),
            "{}",
            f.basis
        );
        // A generator needs all its numbers; a steam idle under the walls' loss calibrates
        // nothing; `mode` stays refused.
        let partial = obj(vec![
            ("kind", JsonValue::String("oven".to_owned())),
            ("steam_generator_w", n(10_000.0)),
        ]);
        let e = parse_appliance("models.combi", &partial).expect_err("a partial generator");
        assert!(e.contains("all of"), "{e}");
        let e = parse_appliance(
            "models.combi",
            &combi_json(vec![("steam_idle_w", n(100.0))]),
        )
        .expect_err("a steam idle under the walls' loss");
        assert!(e.contains("walls alone"), "{e}");
        let e = parse_appliance(
            "models.combi",
            &combi_json(vec![("mode", JsonValue::String("steam".to_owned()))]),
        )
        .expect_err("a mode field");
        assert!(e.contains("steam intervals"), "{e}");
    }

    /// A pan base stated at the pot's own diameter is the graded default pan (it builds the same
    /// coil), and a base of another diameter stays the one stated.
    #[test]
    fn a_pan_base_at_the_pots_diameter_is_the_graded_pan() {
        let n = JsonValue::Number;
        let obj = |pairs: Vec<(&str, JsonValue)>| {
            JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
        };
        let pan_of = |base_m: f64| {
            let hob = obj(vec![
                ("kind", JsonValue::String("induction_hob".to_owned())),
                ("input_w", n(3_500.0)),
                ("supply_v", n(240.0)),
                ("band_k", n(2.0)),
                ("pan_base_diameter_m", n(base_m)),
                (
                    "pot",
                    obj(vec![
                        ("water_kg", n(10.0)),
                        ("vessel_kg", n(2.0)),
                        ("vessel_cp_j_kg_k", n(500.0)),
                        ("diameter_m", n(0.32)),
                        ("height_m", n(0.2)),
                        ("emissivity", n(0.3)),
                    ]),
                ),
            ]);
            match parse_appliance("models[0]", &hob).expect("induction hob") {
                DayAppliance::InductionHob { pan, .. } => pan,
                other => panic!("parsed as {other:?}"),
            }
        };
        assert!(pan_of(0.32).is_reference(), "{:?}", pan_of(0.32));
        assert_eq!(pan_of(0.28).diameter_m, Some(0.28));
        assert!(!pan_of(0.28).is_reference());
    }

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    /// The ASTM F1361 reference fryer (17 kW at 208 V, 14 x 18 x 7.5 in vat, 50 lb of oil).
    fn fryer(setpoint_f: f64) -> Model {
        Model {
            appliance: DayAppliance::Fryer(FryerSpec {
                rated_w: 17_000.0,
                element_rated_v: 208.0,
                supply_v: 208.0,
                active_oil_kg: 18.0,
                coldzone_oil_kg: 4.7,
                vat_width_m: 14.0 * INCH_M,
                vat_depth_m: 18.0 * INCH_M,
                vat_height_m: 7.5 * INCH_M,
                setpoint_k: f_to_k(setpoint_f),
                frypot_sheet_m: FRYPOT_SHEET_14GA_M,
                thermostat_differential_k: 6.0 / 1.8,
                sensor_tau_s: 30.0,
                oil: OilCardV1::canola_refined(),
            }),
            units: 1.0,
        }
    }

    fn fries_load(at_s: f64, lb: f64) -> FoodLoad {
        let (_, card_text) =
            find_food_card(&repo_root(), "potato-russet-fry-cut").expect("fry card");
        FoodLoad {
            at_s,
            duration_s: 180.0,
            basket: 0,
            food: FoodSpec {
                card: FoodCard::parse("potato-russet-fry-cut", &card_text).expect("card"),
                family: ClosureFamily::PlantTissue,
                geometry: FoodGeometry::Slab {
                    thickness_m: 0.375 * INCH_M,
                    area_m2: 0.375 * INCH_M * 3.0 * INCH_M,
                    both_faces: true,
                },
                n_cells: 8,
            },
            mass_kg: lb * LB_KG,
            t0_k: f_to_k(0.0),
        }
    }

    fn day(on: Vec<(f64, f64)>, loads: Vec<FoodLoad>) -> OperatingDay {
        OperatingDay {
            horizon_s: DAY_S,
            step_s: STEP,
            room_k: f_to_k(75.0),
            p_pa: 101_325.0,
            on,
            setpoints: Vec::new(),
            settings: Vec::new(),
            loads,
            door_openings: Vec::new(),
            steam: Vec::new(),
            water: Vec::new(),
        }
    }

    fn schedule(models: Vec<(&str, Model, OperatingDay)>) -> Schedule {
        let mut ms = SmallMap::new();
        let mut days = SmallMap::new();
        for (id, m, d) in models {
            ms.insert(id.to_owned(), m);
            days.insert(id.to_owned(), d);
        }
        Schedule {
            step_s: STEP,
            room_k: f_to_k(75.0),
            p_pa: 101_325.0,
            models: ms,
            day_types: SmallMap::from([(
                "weekday".to_owned(),
                DayType {
                    days_per_month: 22.0,
                    days,
                    typed: SmallMap::new(),
                },
            )]),
            not_computed: Vec::new(),
        }
    }

    fn flat(id: &str, electric_kw: f64, gas_kw: f64, n: usize) -> FixtureDay {
        FixtureDay {
            fixture_id: id.to_owned(),
            basis: "typed_duty".to_owned(),
            electric_w: vec![electric_kw * 1_000.0; n],
            gas_w: vec![gas_kw * 1_000.0; n],
            trace: None,
            units: 1.0,
            served: None,
        }
    }

    fn tariff() -> Tariff {
        Tariff {
            currency: "USD".to_owned(),
            fixed_per_month: 35.0,
            energy_per_kwh: 0.10,
            tou: vec![TouPeriod {
                name: "on-peak".to_owned(),
                from_h: 12.0,
                to_h: 18.0,
                per_kwh: 0.20,
                day_types: Vec::new(),
            }],
            demand_per_kw_month: 15.0,
            gas_per_therm: 1.20,
            gas_demand: None,
        }
    }

    #[test]
    fn tariff_math_matches_the_hand_computed_bill() {
        // 10 kW and 2 kW of gas around the clock, 22 days: 60 kWh a day on-peak at $0.20,
        // 180 kWh off-peak at $0.10, a 10 kW peak at $15, 48 kWh of gas a day at $1.20/therm and
        // $35 fixed.
        let n = (DAY_S / 60.0) as usize;
        let run = meter_day(
            "weekday",
            22.0,
            vec![flat("a", 10.0, 2.0, n)],
            n,
            60.0,
            None,
        )
        .expect("meter");
        let bill = price_month(&[run], Some(&tariff()), 60.0);
        let therm = 48.0 * 3.6e6 / THERM_J;
        let expect = [
            ("Electricity, on-peak", 22.0 * 60.0, 22.0 * 60.0 * 0.20),
            (
                "Electricity, other hours",
                22.0 * 180.0,
                22.0 * 180.0 * 0.10,
            ),
            ("Demand, 15-minute peak", 10.0, 150.0),
            ("Gas", 22.0 * therm, 22.0 * therm * 1.20),
            ("Fixed charges", 1.0, 35.0),
        ];
        assert_eq!(bill.lines.len(), expect.len());
        for (line, (name, q, amount)) in bill.lines.iter().zip(expect) {
            assert_eq!(line.line, name);
            assert!(
                (line.quantity - q).abs() < 1.0e-9 * q.max(1.0),
                "{name}: {} vs {q}",
                line.quantity
            );
            assert!(
                (line.amount - amount).abs() < 1.0e-9 * amount.max(1.0),
                "{name}: {} vs {amount}",
                line.amount
            );
        }
        let total = 264.0 + 396.0 + 150.0 + 22.0 * therm * 1.20 + 35.0;
        assert!((bill.total() - total).abs() < 1.0e-9 * total);
        assert!((bill.peak_kw - 10.0).abs() < 1.0e-12);
    }

    #[test]
    fn tou_windows_split_straddling_steps_at_their_edges() {
        let mut t = tariff();
        t.tou[0].from_h = 12.25;
        let n = (DAY_S / 600.0) as usize;
        // 1 kW all day on 600 s steps: the step 12:10-12:20 straddles 12:15.
        let (by, rest) = t.split_energy("weekday", &vec![1.0; n], 600.0);
        assert!((by[0] - 5.75).abs() < 1.0e-12, "{}", by[0]);
        assert!((rest - 18.25).abs() < 1.0e-12, "{rest}");
        // The end hour belongs to the next window: power only in 18:00-18:10 is off-peak.
        let mut kw = vec![0.0; n];
        kw[108] = 6.0;
        let (by, rest) = t.split_energy("weekday", &kw, 600.0);
        assert_eq!(by[0], 0.0);
        assert!((rest - 1.0).abs() < 1.0e-12);
        // A window on other day types does not apply.
        t.tou[0].day_types = vec!["weekend".to_owned()];
        let (by, _) = t.split_energy("weekday", &vec![1.0; n], 600.0);
        assert_eq!(by[0], 0.0);
        // Empty, reversed and overlapping windows are refused.
        let mut bad = tariff();
        bad.tou[0].to_h = 12.0;
        assert!(bad.validate().unwrap_err().contains("forward"));
        let mut bad = tariff();
        bad.tou.push(TouPeriod {
            name: "shoulder".to_owned(),
            from_h: 17.0,
            to_h: 20.0,
            per_kwh: 0.15,
            day_types: Vec::new(),
        });
        assert!(bad.validate().unwrap_err().contains("overlap"));
        bad.tou[1].day_types = vec!["weekend".to_owned()];
        bad.tou[0].day_types = vec!["weekday".to_owned()];
        bad.validate().expect("disjoint day types may share hours");
    }

    #[test]
    fn peak_shares_sum_to_the_peak() {
        let n = (DAY_S / 10.0) as usize;
        let mut a = flat("a", 0.0, 0.0, n);
        let mut b = flat("b", 0.0, 0.0, n);
        let mut c = flat("c", 0.7, 0.0, n);
        for k in 0..n {
            let t = k as f64 * 10.0;
            if (6.0 * 3_600.0..6.5 * 3_600.0).contains(&t) {
                a.electric_w[k] = 17_000.0;
            }
            if (6.2 * 3_600.0..7.0 * 3_600.0).contains(&t) {
                b.electric_w[k] = 12_000.0 * (1.0 + (t / 700.0).sin()) / 2.0;
            }
            c.electric_w[k] += 300.0 * (t / 5_000.0).cos();
        }
        let run = meter_day("weekday", 22.0, vec![a, b, c], n, 10.0, None).expect("meter");
        let sum: f64 = run.peak_share_kw.iter().sum();
        assert!(
            (sum - run.peak_kw).abs() < 1.0e-9 * run.peak_kw,
            "{sum} vs {}",
            run.peak_kw
        );
        assert!(run.peak_kw > 20.0);
        assert!(
            (6.2 * 3_600.0..=6.75 * 3_600.0).contains(&run.peak_end_s),
            "{}",
            run.peak_end_s
        );
    }

    fn two_fryers() -> Schedule {
        let on = vec![(6.0 * 3_600.0, 14.0 * 3_600.0)];
        schedule(vec![
            ("fry-a", fryer(350.0), day(on.clone(), Vec::new())),
            ("fry-b", fryer(350.0), day(on, Vec::new())),
        ])
    }

    #[test]
    fn startup_card_staggers_identical_fryers_and_both_are_ready() {
        let s = two_fryers();
        let base = run_day_type(&s, "weekday", None).expect("day");
        let req = StartupRequest {
            day_type: "weekday".to_owned(),
            staff_arrive_s: 6.0 * 3_600.0,
            ready_by: SmallMap::from([
                ("fry-a".to_owned(), 7.0 * 3_600.0),
                ("fry-b".to_owned(), 7.0 * 3_600.0),
            ]),
        };
        let card = startup_card(&s, &req, &base, None, None).expect("card");
        for r in &card.rows {
            println!(
                "startup fixture={} on={} ready={} ready_by={} preheat_s={:.0}",
                r.fixture_id,
                clock(r.switch_on_s),
                clock(r.ready_s),
                clock(r.ready_by_s),
                r.preheat_s
            );
            assert!(r.ready_s <= r.ready_by_s, "{r:?}");
        }
        println!(
            "startup all_on_peak_kw={:.3} card_peak_kw={:.3} all_on_idle_kwh={:.3} card_idle_kwh={:.3} evaluations={}",
            card.all_on.peak_kw,
            card.card.peak_kw,
            card.all_on_idle_kwh,
            card.card_idle_kwh,
            card.evaluations
        );
        assert!(
            (card.rows[0].switch_on_s - card.rows[1].switch_on_s).abs() >= STARTUP_GRID_S,
            "staggered"
        );
        assert!(
            card.card.peak_kw < card.all_on.peak_kw - 1.0,
            "the stagger cuts the peak"
        );
        assert!(
            card.card_idle_kwh < card.all_on_idle_kwh,
            "less idling before ready-by"
        );
        let again = startup_card(&s, &req, &base, None, None).expect("card again");
        assert_eq!(again, card, "deterministic");
    }

    /// Lets `left` appliance days through, then stops.
    struct Stop {
        left: usize,
        ran: usize,
    }

    impl Watch for Stop {
        fn expect(&mut self, _: &[(DayAppliance, OperatingDay)]) {}
        fn before(&mut self, _: &DayAppliance, _: &OperatingDay, _: &str) -> bool {
            self.left > 0
        }
        fn after(&mut self) {
            self.left -= 1;
            self.ran += 1;
        }
    }

    #[test]
    fn a_session_runs_twin_fryers_once_and_gives_each_its_day() {
        let s = two_fryers();
        let mut watch = Stop { left: 1, ran: 0 };
        let mut session = Session::watched(&mut watch);
        let shared =
            super::run_day_type(&s, "weekday", None, &mut session).expect("one run is enough");
        let again = super::run_day_type(&s, "weekday", None, &mut session).expect("none is needed");
        assert!(!session.take_stop());
        assert_eq!(shared, again);
        let alone = |i: usize| {
            let (id, model) = s.models.iter().nth(i).expect("fryer");
            let one = schedule(vec![(id, model.clone(), s.day("weekday", id))]);
            run_day_type(&one, "weekday", None).expect("alone").fixtures[0].clone()
        };
        assert_eq!(shared.fixtures, vec![alone(0), alone(1)]);

        // Another set point is another run, and the watch refuses it.
        let hotter = schedule(vec![("fry-a", fryer(360.0), s.day("weekday", "fry-a"))]);
        let err = super::run_day_type(&hotter, "weekday", None, &mut session).unwrap_err();
        assert_eq!(err, "fry-a on weekday: the time limit was reached");
        assert!(session.take_stop() && !session.take_stop());
        drop(session);
        assert_eq!(watch.ran, 1);
    }

    #[test]
    fn startup_card_refuses_a_ready_by_its_preheat_cannot_meet() {
        let s = two_fryers();
        let base = run_day_type(&s, "weekday", None).expect("day");
        let req = StartupRequest {
            day_type: "weekday".to_owned(),
            staff_arrive_s: 6.0 * 3_600.0,
            ready_by: SmallMap::from([("fry-a".to_owned(), 6.0 * 3_600.0 + 120.0)]),
        };
        let err = startup_card(&s, &req, &base, None, None).unwrap_err();
        assert!(err.contains("earliest it can be ready is 06:"), "{err}");
    }

    /// One fryer, on 06:00-14:00: a basket at 07:00, then `gap_s` later another.
    fn gap_day(gap_s: f64) -> Schedule {
        let first = 7.0 * 3_600.0;
        schedule(vec![(
            "fry",
            fryer(350.0),
            day(
                vec![(6.0 * 3_600.0, 14.0 * 3_600.0)],
                vec![
                    fries_load(first, 3.0),
                    fries_load(first + 180.0 + gap_s, 3.0),
                ],
            ),
        )])
    }

    fn advise(s: &Schedule, min_gap_s: f64) -> SetbackAdvice {
        let runs = vec![run_day_type(s, "weekday", None).expect("day")];
        let req = SetbackRequest {
            min_gap_s,
            appliances: SmallMap::from([("fry".to_owned(), Setback::Setpoint(f_to_k(250.0)))]),
        };
        let a = setback_advice(s, &req, &runs, Some(&tariff()), None).expect("advice");
        for x in &a.alternatives {
            println!(
                "setback action={} kwh_per_year={:.1} cost_per_year={:.2} readiness_lost_min={:.1} gaps_per_month={}",
                x.action,
                x.kwh_saved_per_year,
                x.cost_saved_per_year.unwrap_or(f64::NAN),
                x.readiness_lost_min,
                x.gaps_per_month
            );
        }
        for (id, action, why) in &a.not_offered {
            println!("setback not_offered fixture={id} action={action} reason={why}");
        }
        a
    }

    #[test]
    fn setback_saves_energy_and_costs_reheat_minutes() {
        let s = gap_day(2.0 * 3_600.0);
        let a = advise(&s, 1_800.0);
        let setback = a
            .alternatives
            .iter()
            .find(|x| x.action == "setback")
            .expect("setback offered");
        assert!(setback.kwh_saved_per_year > 0.0);
        assert!(setback.cost_saved_per_year.expect("priced") > 0.0);
        assert!(setback.readiness_lost_min > 0.0);
        // Off comes back on one preheat ahead of the load, so the load finds hot oil.
        let off = a
            .alternatives
            .iter()
            .find(|x| x.action == "off")
            .expect("off offered");
        assert!(off.kwh_saved_per_year > 0.0);
        assert!(off.readiness_lost_min < 0.5, "{}", off.readiness_lost_min);
        assert!(off.readiness_lost_min < setback.readiness_lost_min);
        // The 17 kW, 50 lb fryer at 350 F sits inside the F1361 envelopes: the family's grades.
        assert_eq!(a.idle[0].basis, idle_basis(&s.models["fry"]));
        assert_eq!(
            a.idle[0].basis,
            basis_for("idle-energy", "commercial-deep-fryers")
        );
        let costs: Vec<f64> = a
            .alternatives
            .iter()
            .map(|x| x.cost_saved_per_year.unwrap_or(0.0))
            .collect();
        assert!(
            costs.windows(2).all(|w| w[0] >= w[1]),
            "ranked by money saved"
        );
        assert_eq!(advise(&s, 1_800.0), a, "deterministic");
    }

    #[test]
    fn off_is_not_offered_in_a_gap_shorter_than_the_preheat() {
        // Two idle gaps a weekday end at a basket: the wait from ready to the 07:00 basket and the
        // five minutes between baskets. A setback takes both; off takes only the first, since the
        // second is shorter than the fryer's preheat.
        let s = gap_day(300.0);
        let a = advise(&s, 120.0);
        let gaps = |action: &str| {
            a.alternatives
                .iter()
                .find(|x| x.action == action)
                .unwrap_or_else(|| panic!("{action} offered"))
                .gaps_per_month
        };
        assert!(gaps("off") > 0.0);
        assert_eq!(gaps("off"), gaps("setback") / 2.0);
    }

    #[test]
    fn five_idle_hours_draw_the_idle_rate() {
        // The F1361 idle test: oil at 351 F in 74.9 F room air, held from 06:00 to 12:00. The
        // idle hours the bill counts draw the whole-cycle idle rate measured from 07:00, within
        // what the first hour's soak of the cold zone and frypot adds.
        let mut d = day(vec![(6.0 * 3_600.0, 12.0 * 3_600.0)], Vec::new());
        d.room_k = f_to_k(74.9);
        let s = Schedule {
            room_k: f_to_k(74.9),
            ..schedule(vec![("fry", fryer(351.0), d)])
        };
        let run = run_day_type(&s, "weekday", None).expect("day");
        let trace = run.fixtures[0].trace.as_ref().expect("trace");
        let (a, b, cycles) = trace
            .whole_cycles(&trace.electric_w, 7.0 * 3_600.0, 12.0 * 3_600.0)
            .expect("cycles");
        let rate_w = trace.mean_over(&trace.electric_w, a, b);
        let idle_h = trace.totals.idle_s / 3_600.0;
        let idle_w = trace.totals.idle_kwh * 1_000.0 / idle_h;
        println!(
            "idle rate_w={rate_w:.1} cycles={cycles} idle_h={idle_h:.3} idle_kwh={:.4} \
             idle_mean_w={idle_w:.1}",
            trace.totals.idle_kwh
        );
        assert!(idle_h > 5.0, "{idle_h}");
        assert!(cycles >= 5, "{cycles} thermostat cycles");
        assert!(
            (idle_w - rate_w).abs() <= 0.1 * rate_w,
            "idle hours draw {idle_w:.1} W against a {rate_w:.1} W idle rate"
        );
    }

    /// A 50-lb vat (18 kg in the fry zone, 4.7 kg below the elements), 4 % fresh, out at 24 %.
    fn practice(top_off: f64, filter: Option<OilFilter>) -> OilPractice {
        OilPractice {
            oil: OilCardV1::canola_refined(),
            fill_kg: 22.7,
            active_kg: 18.0,
            fresh_tpm_pct: 4.0,
            discard_tpm_pct: 24.0,
            top_off_fraction: top_off,
            filter,
        }
    }

    fn open(gain: f64, uptake: f64) -> Option<OilDay> {
        Some(fried(gain, 0.0, uptake))
    }

    fn fried(tpm_gain: f64, ffa_gain: f64, uptake: f64) -> OilDay {
        OilDay {
            tpm_gain_pct: tpm_gain,
            ffa_gain_pct: ffa_gain,
            uptake_kg: uptake,
        }
    }

    /// frankensim-jm0o9.2.9: the oil assumptions say what the wiring does. A fried day adds free
    /// fatty acids to the oil exactly when the assumptions no longer say they are not followed,
    /// and say they follow the frying steam.
    #[test]
    fn the_oil_assumptions_say_free_fatty_acids_follow_the_steam_because_they_do() {
        let s = gap_day(2.0 * 3_600.0);
        let run = run_day_type(&s, "weekday", None).expect("day");
        let totals = run.fixtures[0].trace.as_ref().expect("trace").totals;
        let gain = totals
            .oil_ffa_gain_pct
            .expect("the fryer's day carries its oil's FFA");
        let rises = gain > 1.0e-9;
        let says = |words: &str| OIL_ASSUMPTIONS.iter().any(|a| a.contains(words));
        let (not_followed, follows) = (
            says("free fatty acids are not followed"),
            says("free fatty acids follow the frying steam"),
        );
        println!(
            "oil case=ffa-text day_ffa_gain_pct={gain:.6} steam_kg={:.4} rises={rises} \
             says_not_followed={not_followed} says_follows={follows}",
            totals.food_water_out_kg
        );
        assert_eq!(rises, !not_followed, "the text and the wiring disagree");
        assert_eq!(rises, follows, "the text and the wiring disagree");
        assert!(rises, "a fried day's steam forms no free fatty acids");
    }

    /// frankensim-jm0o9.2.9: free fatty acids are carried as the polar materials are (the day's
    /// increment scaled up as the fry-zone oil runs low, a top-off at the card's fresh value, a
    /// change back to fresh oil), except that filtering leaves them; each close reports them with
    /// the card's smoke point at them and the TPM.
    #[test]
    fn oil_life_carries_free_fatty_acids_but_filtering_leaves_them() {
        let f = OilFilter {
            every_days: 1,
            polar_removed_fraction: 0.2,
            oil_lost_kg: 0.3,
        };
        // Twelve points of TPM a day take 4 % oil past 24 % on day 2, so it changes at day 1's
        // close.
        let week = [Some(fried(12.0, 0.02, 0.5)); 7];
        let (plain, filtered) = (practice(1.0, None), practice(1.0, Some(f)));
        let fresh = 100.0 * plain.oil.ffa_fresh;
        let unf = oil_life(&week, &plain).expect("life");
        let fil = oil_life(&week, &filtered).expect("filtered life");
        // Day 1 by hand: a full vat (fry zone 18 of 22.7 kg) gains the day's 0.02 points, the food
        // takes 0.5 kg, the filter 0.3 kg, and the top-off refills the rest at the fresh value.
        let after_day = fresh + 0.02;
        let by_hand = |kg_left: f64| (after_day * kg_left + fresh * (22.7 - kg_left)) / 22.7;
        let (d_unf, d_fil) = (unf.days[0], fil.days[0]);
        println!(
            "oil case=ffa-carry fresh={fresh:.4} close_unfiltered={:.6} close_filtered={:.6} \
             smoke_k={:.2} tpm_unfiltered={:.4} tpm_filtered={:.4}",
            d_unf.close_ffa_pct,
            d_fil.close_ffa_pct,
            d_unf.close_smoke_point_k,
            d_unf.close_tpm_pct,
            d_fil.close_tpm_pct
        );
        assert!((d_unf.open_ffa_pct - fresh).abs() < 1.0e-12);
        assert!((d_unf.close_ffa_pct - by_hand(22.2)).abs() < 1.0e-12);
        assert!((d_fil.close_ffa_pct - by_hand(21.9)).abs() < 1.0e-12);
        // Filtering removed polar materials but no free fatty acids.
        assert!(d_fil.close_tpm_pct < d_unf.close_tpm_pct);
        let smoke = plain
            .oil
            .smoke_point_k(d_unf.close_ffa_pct / 100.0, d_unf.close_tpm_pct / 100.0);
        assert!((d_unf.close_smoke_point_k - smoke).abs() < 1.0e-9);
        assert!(!d_unf.ffa_over_limit);
        // A change brings fresh oil back: the next day opens at the fresh value.
        assert!(d_unf.changed, "day 1 should close with a change");
        assert!((unf.days[1].open_ffa_pct - fresh).abs() < 1.0e-12);
        // Free fatty acids never decide a change: the same life without them changes the same days.
        let tpm_only = oil_life(&[open(12.0, 0.5); 7], &plain).expect("tpm only");
        assert_eq!(unf.first, tpm_only.first);
        assert_eq!(unf.cycle_days, tpm_only.cycle_days);
    }

    fn log_life(case: &str, life: &OilLife) {
        for d in &life.days {
            println!(
                "oil case={case} day={} slot={} open_tpm_pct={:.3} close_tpm_pct={:.3} \
                 close_kg={:.3} uptake_kg={:.3} filtered={} bought_kg={:.3} changed={}",
                d.day + 1,
                d.slot,
                d.open_tpm_pct,
                d.close_tpm_pct,
                d.close_kg,
                d.uptake_kg,
                d.filtered,
                d.bought_kg,
                d.changed
            );
        }
        println!(
            "oil case={case} first={:?} cycle_days={} cycle_changes={} cycle_bought_kg={:.3} \
             never_changed_tpm_pct={:?} passes_limit_in_one_day={}",
            life.first,
            life.cycle_days,
            life.cycle_changes,
            life.cycle_bought_kg,
            life.never_changed_tpm_pct,
            life.passes_limit_in_one_day
        );
    }

    #[test]
    fn oil_climbs_without_top_off_and_a_top_off_dilutes_it() {
        let week = [open(3.0, 1.0); 7];
        let dry = oil_life(&week, &practice(0.0, None)).expect("life");
        log_life("no-top-off", &dry);
        let (life, _, why) = dry.first.expect("changed");
        assert_eq!(why, OilChange::Tpm);
        // TPM climbs every day, each day faster as the fry zone runs low.
        for w in dry.days[..life].windows(2) {
            assert!(w[1].close_tpm_pct > w[0].close_tpm_pct);
            assert!(
                w[1].close_tpm_pct - w[1].open_tpm_pct > w[0].close_tpm_pct - w[0].open_tpm_pct
            );
        }
        // By hand: a full vat gains 3 points; the next day runs on 17 kg of fry-zone oil.
        assert!((dry.days[0].close_tpm_pct - 7.0).abs() < 1.0e-12);
        assert!((dry.days[1].close_tpm_pct - (7.0 + 3.0 * 18.0 / 17.0)).abs() < 1.0e-12);
        let topped = oil_life(&week, &practice(1.0, None)).expect("life");
        log_life("top-off", &topped);
        // The top-off mixes 1 kg of 4 % oil into 21.7 kg of 7 % oil.
        let mixed = (7.0 * 21.7 + 4.0 * 1.0) / 22.7;
        assert!((topped.days[0].close_tpm_pct - mixed).abs() < 1.0e-12);
        for (a, b) in topped.days.iter().zip(&dry.days).take(life) {
            assert!(a.close_tpm_pct < b.close_tpm_pct);
        }
        assert!(topped.first.expect("changed").0 > life);
        // No service day reaches the limit, and a changed vat opens on fresh oil.
        for l in [&dry, &topped] {
            for w in l.days.windows(2) {
                assert!(w[0].close_tpm_pct < 24.0);
                if w[0].changed {
                    assert!((w[1].open_tpm_pct - 4.0).abs() < 1.0e-12);
                }
            }
        }
        assert_eq!(
            oil_life(&week, &practice(1.0, None)).expect("again"),
            topped,
            "deterministic"
        );
    }

    #[test]
    fn filtering_removes_its_share_and_the_cycle_prices_whole_lives() {
        // 3 points a day and no food: six-day lives (the seventh day would reach 25 %).
        let week = [open(3.0, 0.0); 7];
        let six = oil_life(&week, &practice(1.0, None)).expect("life");
        log_life("six-day-lives", &six);
        let (days, tpm, why) = six.first.expect("changed");
        assert_eq!((days, why), (6, OilChange::Tpm));
        assert!((tpm - 22.0).abs() < 1.0e-9);
        // Each fresh start falls a day earlier in the week: seven lives in six weeks repeat.
        assert_eq!((six.cycle_days, six.cycle_changes), (42, 7));
        assert!((six.cycle_bought_kg - 7.0 * 22.7).abs() < 1.0e-9);
        assert!((monthly_oil_kg(&six, 2.0) - 2.0 * 22.7 / 6.0 * MONTH_DAYS).abs() < 1.0e-9);
        assert_eq!(six.days.len(), 7);
        // A closed day adds nothing: six operating days take seven calendar days.
        let mut closed = vec![open(3.0, 0.0); 6];
        closed.push(None);
        let sunday = oil_life(&closed, &practice(1.0, None)).expect("life");
        log_life("closed-sunday", &sunday);
        assert_eq!(sunday.first.map(|f| f.0), Some(7));
        assert_eq!((sunday.cycle_days, sunday.cycle_changes), (7, 1));
        // Filtering every other day takes a tenth of the polar materials and 0.3 kg of oil.
        let f = OilFilter {
            every_days: 2,
            polar_removed_fraction: 0.1,
            oil_lost_kg: 0.3,
        };
        let filtered = oil_life(&week, &practice(1.0, Some(f))).expect("life");
        log_life("filter-every-other-day", &filtered);
        assert!(!filtered.days[0].filtered && filtered.days[1].filtered);
        let day2 = ((7.0 + 3.0) * 0.9 * 22.4 + 4.0 * 0.3) / 22.7;
        assert!((filtered.days[1].close_tpm_pct - day2).abs() < 1.0e-9);
        assert!(filtered.first.expect("changed").0 > 6);
        // With no top-off, 4 kg of food a day draws the 18 kg fry zone down: the oil is changed
        // before the fifth day would leave the elements bare, whatever its TPM.
        let thirsty = oil_life(&[open(0.5, 4.0); 7], &practice(0.0, None)).expect("life");
        assert_eq!(
            thirsty.first.map(|f| (f.0, f.2)),
            Some((4, OilChange::Level))
        );
        // A light fryer topped up daily settles where the top-off balances the aging.
        let light = oil_life(&[open(0.2, 2.0); 7], &practice(1.0, None)).expect("life");
        assert!(light.first.is_none());
        let settled = light.never_changed_tpm_pct.expect("never changed");
        assert!(
            (settled - (0.2 * 20.7 + 8.0) / 2.0).abs() < 1.0e-6,
            "{settled}"
        );
        assert_eq!(light.cycle_changes, 0);
        assert!((light.cycle_bought_kg - 7.0 * 2.0).abs() < 1.0e-9);
        assert!(
            oil_life(&[open(21.0, 0.0); 7], &practice(1.0, None))
                .expect("life")
                .passes_limit_in_one_day
        );
    }

    #[test]
    fn the_vat_ages_its_oil_by_its_kinetics_and_a_setback_or_switch_off_slows_it() {
        let s = gap_day(2.0 * 3_600.0);
        let DayAppliance::Fryer(spec) = &s.models["fry"].appliance else {
            panic!("fryer");
        };
        // The oil card's Arrhenius oxidation and polymerisation of fresh oil at a full fill,
        // integrated over a day's oil temperatures (each step at the temperature it starts
        // from) [%], and the hours the oil was hot.
        let kinetics = |trace: &DayTrace| {
            let oil = &spec.oil;
            let lipid = spec.active_oil_kg * oil.lipid_mass_fraction;
            let ffa = lipid * oil.ffa_fresh / (lipid + spec.coldzone_oil_kg);
            let surface = spec.vat_width_m * spec.vat_depth_m;
            let (mut t_prev, mut temp, mut tpm, mut hot_s) = (0.0, s.room_k, 0.0, 0.0);
            for (&t, &next) in trace.t_s.iter().zip(&trace.medium_k) {
                let rt = 8.314_462_618_153_24 * temp;
                tpm += (oil.k_ox_s_inv
                    * (-oil.ea_ox_j_mol / rt).exp()
                    * oil.oxidation_surface_factor_kg_m2
                    * (surface / lipid)
                    + oil.k_poly_s_inv * (-oil.ea_poly_j_mol / rt).exp() * ffa)
                    * (t - t_prev);
                if temp > spec.setpoint_k - 10.0 {
                    hot_s += t - t_prev;
                }
                (t_prev, temp) = (t, next);
            }
            (100.0 * tpm, hot_s / 3_600.0)
        };
        // With no food (the same day, its two loads left out) the day's TPM is exactly that.
        let idle = schedule(vec![(
            "fry",
            fryer(350.0),
            day(vec![(6.0 * 3_600.0, 14.0 * 3_600.0)], Vec::new()),
        )]);
        let run = run_day_type(&idle, "weekday", None).expect("idle day");
        let trace = run.fixtures[0].trace.as_ref().expect("trace");
        let idle_gain = trace.totals.oil_tpm_pct.expect("fryer oil");
        let (idle_kinetics, idle_hot_h) = kinetics(trace);
        println!(
            "oil vat idle day_gain_pct={idle_gain:.4} kinetics_pct={idle_kinetics:.4} \
             hot_h={idle_hot_h:.2}"
        );
        assert!((idle_gain - idle_kinetics).abs() <= 1.0e-4 * idle_gain);
        // With food it ages faster than that (frankensim-jm0o9.2.8): the food's steam hydrolyses
        // the oil (more free fatty acids to polymerise) and the food takes oil out (the same
        // surface oxidises less lipid). Declared before the run: under 5 %.
        let run = run_day_type(&s, "weekday", None).expect("day");
        let base = run.fixtures[0].trace.as_ref().expect("trace");
        let gain = base.totals.oil_tpm_pct.expect("fryer oil");
        let (fresh_kinetics, hot_h) = kinetics(base);
        println!(
            "oil vat day_gain_pct={gain:.4} fresh_oil_kinetics_pct={fresh_kinetics:.4} \
             hot_h={hot_h:.2} per_hot_h_pct={:.3}",
            gain / hot_h
        );
        assert!(
            gain > fresh_kinetics && gain < 1.05 * fresh_kinetics,
            "{gain} against {fresh_kinetics}"
        );
        // The advisor's setback and switch-off days age the oil less.
        let a = advise(&s, 1_800.0);
        let alt = |action: &str| {
            a.days
                .iter()
                .find(|x| x.action == action)
                .and_then(|x| x.trace.totals.oil_tpm_pct)
                .expect("alternative day")
        };
        let (setback, off) = (alt("setback"), alt("off"));
        println!("oil setback base_gain_pct={gain:.4} setback_pct={setback:.4} off_pct={off:.4}");
        assert!(setback < gain && off < gain);
        let monthly = |g: f64| {
            monthly_oil_kg(
                &oil_life(&[open(g, 0.5); 7], &practice(1.0, None)).expect("life"),
                1.0,
            )
        };
        assert!(monthly(setback) <= monthly(gain) && monthly(off) <= monthly(gain));
    }

    /// frankensim-jm0o9.3.7: `parse_appliance` accepts all 8 embedded cooking-oil cards (including
    /// `"soybean-refined"`), marks non-reference oils ungraded (`grade_family() == ""`), and keeps
    /// `"canola-refined"` on `"commercial-deep-fryers"`.
    #[test]
    fn fryer_model_accepts_soybean_oil_card_and_marks_non_reference_oils_ungraded() {
        let mk = |oil: &str| {
            fs_scenario::kitchen::parse_canonical_json(&format!(
                r#"{{"kind":"fryer","oil":"{oil}","rated_w":17000,"element_rated_v":208,"supply_v":208,"active_oil_kg":17.9,"coldzone_oil_kg":4.78,"vat_width_m":0.3556,"vat_depth_m":0.4572,"vat_height_m":0.1905,"setpoint_k":449.817,"frypot_sheet_m":0.00198,"thermostat_differential_k":2.222,"sensor_tau_s":20.0}}"#
            ))
            .expect("json")
        };
        let canola = Model {
            appliance: parse_appliance("m", &mk("canola-refined")).expect("canola"),
            units: 1.0,
        };
        assert_eq!(canola.grade_family(), "commercial-deep-fryers");

        let soy = Model {
            appliance: parse_appliance("m", &mk("soybean-refined")).expect("soybean"),
            units: 1.0,
        };
        assert_eq!(soy.grade_family(), "");
        if let DayAppliance::Fryer(spec) = &soy.appliance {
            assert!((spec.oil.t_smoke_fresh_k - 500.15).abs() < 1.0e-12);
        } else {
            panic!("expected fryer");
        }
        assert!(parse_appliance("m", &mk("motor-oil-10w30")).is_err());
    }

    /// frankensim-jm0o9.2.6: `parse_appliance` accepts convective+radiative split inputs
    /// (`air_speed_m_s` + `liner_card` / `liner_emissivity`) when `food_h_w_m2_k` is omitted,
    /// marks the out-of-domain split ungraded (`grade_family() == ""`), keeps `food_h_w_m2_k`
    /// override on `"commercial-ovens-and-steamers"`, and refuses ambiguous dual specification.
    #[test]
    fn oven_model_accepts_food_face_split_and_marks_out_of_domain_ungraded() {
        let base = r#""kind":"oven","cavity_width_m":0.74,"cavity_depth_m":0.56,"cavity_height_m":0.51,"input_w":14000,"differential_k":2.0,"setpoint_k":449.817,"pan_capacity":5,"room_rh":0.5,"idle_w":1500,"idle_cavity_k":449.817,"idle_room_k":297.15,"preheat_j":5760000,"preheat_s":780,"preheat_final_k":444.261,"preheat_room_k":297.15"#;
        let override_json = fs_scenario::kitchen::parse_canonical_json(&format!(
            r#"{{{base},"food_h_w_m2_k":27.5}}"#
        ))
        .expect("override json");
        let ov_model = Model {
            appliance: parse_appliance("m", &override_json).expect("override oven"),
            units: 1.0,
        };
        assert_eq!(ov_model.grade_family(), "commercial-ovens-and-steamers");

        let split_json = fs_scenario::kitchen::parse_canonical_json(&format!(
            r#"{{{base},"air_speed_m_s":1.5,"liner_card":"cookware-ss304","liner_seasoned":true}}"#
        ))
        .expect("split json");
        let split_model = Model {
            appliance: parse_appliance("m", &split_json).expect("split oven"),
            units: 1.0,
        };
        assert_eq!(split_model.grade_family(), "");
        if let DayAppliance::Oven { spec, .. } = &split_model.appliance {
            let split = spec.food_face_split.expect("food_face_split active");
            assert!((split.air_speed_m_s - 1.5).abs() < 1.0e-12);
            assert!((split.liner_emissivity - 0.58).abs() < 1.0e-12);
            assert!((split.food_emissivity - EMISSIVITY_WATER).abs() < 1.0e-12);
        } else {
            panic!("expected oven");
        }

        // Giving both apparent override and split keys must be refused cleanly.
        let both_json = fs_scenario::kitchen::parse_canonical_json(&format!(
            r#"{{{base},"food_h_w_m2_k":27.5,"air_speed_m_s":1.5,"liner_emissivity":0.2}}"#
        ))
        .expect("both json");
        let err = parse_appliance("m", &both_json).expect_err("ambiguous oven h");
        assert!(err.contains("not both"), "{err}");
    }

    /// An oven lined with PTFE runs at 350 F and is refused above 260 C, whether its model or a
    /// day's set point asks for it.
    #[test]
    fn an_oven_lined_with_ptfe_is_refused_above_its_safe_temperature() {
        let oven = |setpoint_k: f64, liner: &str| {
            let json = fs_scenario::kitchen::parse_canonical_json(&format!(
                r#"{{"kind":"oven","cavity_width_m":0.74,"cavity_depth_m":0.56,"cavity_height_m":0.51,"input_w":14000,"differential_k":2.0,"setpoint_k":{setpoint_k},"pan_capacity":5,"room_rh":0.5,"idle_w":1500,"idle_cavity_k":449.817,"idle_room_k":297.15,"preheat_j":5760000,"preheat_s":780,"preheat_final_k":444.261,"preheat_room_k":297.15,"air_speed_m_s":1.5,"liner_card":"{liner}"}}"#
            ))
            .expect("oven json");
            Model {
                appliance: parse_appliance("m", &json).expect("oven"),
                units: 1.0,
            }
        };
        let run = |model: Model, setpoints: Vec<(f64, f64)>| {
            let on = OperatingDay {
                setpoints,
                ..day(vec![(6.0 * 3_600.0, 8.0 * 3_600.0)], Vec::new())
            };
            run_day_type(&schedule(vec![("oven", model, on)]), "weekday", None).map(|r| r.peak_kw)
        };
        let ptfe = "cookware-ptfe-nonstick";
        assert!(run(oven(449.817, ptfe), Vec::new()).expect("350 F") > 0.0);
        assert!(run(oven(540.0, "cookware-ss304"), Vec::new()).expect("steel") > 0.0);
        let tin = "cookware-tin-lined-copper";
        assert!(run(oven(505.08, tin), Vec::new()).expect("at tin limit") > 0.0);
        let err = run(oven(449.817, tin), vec![(7.0 * 3_600.0, 505.09)])
            .expect_err("tin above its limit");
        assert!(err.contains("231.93 C"), "{err}");
        for err in [
            run(oven(540.0, ptfe), Vec::new()),
            run(oven(449.817, ptfe), vec![(7.0 * 3_600.0, 540.0)]),
        ] {
            let err = err.expect_err("PTFE at 267 C");
            assert!(
                err.contains("above the 260 C limit of its liner's card"),
                "{err}"
            );
        }
    }

    /// frankensim-jm0o9.3.2: `parse_appliance` accepts steam-loss model inputs on a combination
    /// oven, marks it ungraded (`grade_family() == ""`), keeps plain combi ovens graded on
    /// `"commercial-ovens-and-steamers"`, and refuses steam-loss keys without a steam generator.
    #[test]
    fn steam_loss_model_inputs_are_opt_in_and_ungraded() {
        let base_oven = r#""kind":"oven","cavity_width_m":0.74,"cavity_depth_m":0.56,"cavity_height_m":0.51,"input_w":14000,"differential_k":2.0,"setpoint_k":449.817,"food_h_w_m2_k":27.5,"pan_capacity":5,"room_rh":0.5,"idle_w":1500,"idle_cavity_k":449.817,"idle_room_k":297.15,"preheat_j":5760000,"preheat_s":780,"preheat_final_k":444.261,"preheat_room_k":297.15"#;
        let steam = r#""steam_generator_w":11666.667,"steam_water_in_k":297.76,"steam_idle_w":1216.98,"steam_idle_room_k":297.76,"test_p_pa":99559.6"#;

        let plain_json =
            fs_scenario::kitchen::parse_canonical_json(&format!(r#"{{{base_oven},{steam}}}"#))
                .expect("plain combi json");
        let base_combi = Model {
            appliance: parse_appliance("m", &plain_json).expect("plain combi"),
            units: 1.0,
        };
        assert_eq!(base_combi.grade_family(), "commercial-ovens-and-steamers");

        let lossy_json = fs_scenario::kitchen::parse_canonical_json(&format!(
            r#"{{{base_oven},{steam},"steam_generator_efficiency":0.92,"steam_load_bypass_fraction":0.08,"steam_load_door_open_s":25.0,"steam_non_negative_drain":true,"steam_drain_quench_target_k":333.15,"steam_quench_water_in_k":288.705556}}"#
        ))
        .expect("lossy combi json");
        let lossy_model = Model {
            appliance: parse_appliance("m", &lossy_json).expect("lossy combi"),
            units: 1.0,
        };
        assert_eq!(lossy_model.grade_family(), "");
        if let DayAppliance::Oven { spec, .. } = &lossy_model.appliance {
            let losses = spec
                .steam
                .expect("steam generator")
                .losses
                .expect("steam losses active");
            assert!((losses.generator_efficiency - 0.92).abs() < 1.0e-12);
            assert!((losses.load_bypass_fraction - 0.08).abs() < 1.0e-12);
            assert!((losses.load_door_open_s - 25.0).abs() < 1.0e-12);
            assert!(losses.non_negative_drain);
            assert!((losses.drain_quench_target_k.unwrap() - 333.15).abs() < 1.0e-12);
            assert!((losses.quench_water_in_k.unwrap() - 288.705_556).abs() < 1.0e-12);
        } else {
            panic!("expected combi oven");
        }

        let no_steam_json = fs_scenario::kitchen::parse_canonical_json(&format!(
            r#"{{{base_oven},"steam_generator_efficiency":0.92}}"#
        ))
        .expect("no-steam json");
        let err = parse_appliance("m", &no_steam_json).expect_err("steam losses without generator");
        assert!(err.contains("steam generator"), "{err}");
    }
}
