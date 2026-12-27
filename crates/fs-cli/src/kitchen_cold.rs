//! Cold rooms for the kitchen twin (bead `frankensim-hzfis.9`): for each walk-in and reach-in
//! listed under `operation.cold_rooms`, how long its product holds when the refrigeration stops,
//! what the door habits cost a day, and what the hottest hour of the operator's climate does to
//! the refrigeration and to the ice machine.
//!
//! **The room.** One well-mixed air node with the shelving, coil and panel skins lumped in (the
//! request's `structure_heat_capacity_j_k`, plus the internal volume's air at the set point,
//! USSA 1976 dry air). The envelope is the panel R-value over the fixture's exterior walls and
//! ceiling, which see the kitchen air, and over its floor, which sees the slab for a walk-in and
//! the kitchen air for a reach-in on legs. The door trades air by the Gosney-Olama two-way
//! buoyant exchange (`fs-airflow` `opening`) at the hour's open fraction (openings times their
//! seconds over the hour) and the curtain's transmission; a worn gasket is the same exchange
//! through a slit of the leak's area over the door's height, open all the time. Infiltration
//! counts its sensible, latent and frost parts, as the steady walk-in screen does.
//!
//! **The room as measured.** A room may carry `measured`: `leak_from_kitchen_w_k` replaces the
//! conductance of its panels towards the kitchen, and `capacity_fraction` scales what the
//! refrigeration removes while the compressor draws what it did (an iced coil, a failed fan, a low
//! charge). `kitchen-coldwatch` finds both in a temperature log and `assimilate` in readings.
//!
//! - **Outage** (`outage`): from `outage_start_h` the refrigeration and its fans are off and the
//!   room warms. Each product class is a load of its food card in the porous food solver
//!   (`kitchen_food`) starting at the set point: unpackaged it sees the room air by still-air
//!   convection and trades moisture with it; packaged it sees the air through the packaging's
//!   resistance and no moisture crosses. The room air gives the products the heat they take.
//!   The run reports the minutes until the room air and each class's core and warmest point
//!   cross the hold limit, with the door shut and with the planned openings, and a triage
//!   order: soonest core first, the more valuable first among equals.
//! - **Door discipline** (`door_discipline`): a day with the refrigeration on, the second of two
//!   so the start does not count. The evaporator takes heat in proportion to how far the air
//!   sits into the thermostat band, up to its capacity at the hour's condenser ambient (solved
//!   implicitly in the air temperature, so any step is stable); the compressor and condenser
//!   fans draw in proportion; the evaporator fans run except under an electric defrost; a
//!   defrost window stops the compressor and runs the heater. The day runs five ways (doors
//!   shut, as planned, without a curtain, with the strip curtain, with the gasket leak), each
//!   giving kWh, the tariff's cost on `day_type`, the warmest room air and the compressor's
//!   runtime; the door's share of each is that day less the doors-shut day.
//!   With `refrigeration.frosting_evaporator: true`, the evaporator is a separate
//!   fs-multiphase coil. The thermostat switches the refrigerant flow at the two band edges.
//!   The room and coil exchange the accepted air-port heat. Incoming humidity crosses the
//!   moisture port once, and electric defrost heats the coil after the direct box share.
//! - **Summer** (`summer`): the refrigeration cycle at the climate file's hottest hour
//!   (capacity, compressor power, condenser rejection, COP) against the planned day's peak
//!   hourly load, and the hours a day the compressor needs at that capacity.
//! - **Ice machine** (`ice_machine`): daily harvest at the rating air and water and at the
//!   hottest hour with the summer inlet water: the machine's Peng-Robinson cycle (`fs-multiphase`
//!   `IceHarvesterComponent`) over the enthalpy from inlet water to ice at the bin temperature
//!   (Choi-Okos 1986 water and ice, `fs-thermochem`).
//!
//! Refrigeration is either a cycle (`fs-multiphase` closed vapor-compression cycle: refrigerant,
//! evaporating temperature, compressor displacement and efficiencies, condenser conductance and
//! fouling) or the room's rated capacity at every ambient with the request's COP, which has no
//! summer section. Every number is ungraded: no measured walk-in pull-down, outage or doorway
//! data set is committed under `data/kitchens/grades/`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;

use crate::json_read::{SmallMap, sort_usize_by};

use fs_airflow::opening::{
    DoorwaySpec, GosneyOlamaSolution, MoistAirState, solve_gosney_olama_infiltration,
};
use fs_exec::Cx;
use fs_material::gas::{GasSpec, GasState};
use fs_multiphase::{
    CondenserEvaporatorHXComponent, CondenserEvaporatorHXConfig, CondenserEvaporatorHXStateV1,
    CycleOperatingPointV1, IceHarvesterComponent, IceHarvesterConfig, RefrigerantModelV1,
};
use fs_ports::component::{
    Component, Proposal, RefrigerantSpecies, STREAM_ENTHALPY_RATE, audit_mass_step, audit_step,
};
use fs_scenario::kitchen::{JsonValue, KitchenAssembly};
use fs_thermochem::caloric::proximate::{ChoiOkosTable, ICE_POINT_K};

use crate::kitchen_food::{
    Boundary, FoodBody, FoodCard, FoodGeometry, FoodSpec, Surface, spheroid_surface_m2,
};
use crate::kitchen_ops::{OperatingMonth, Tariff, parse_food, req, str_in};
use crate::kitchen_run::{field, num, num_in, obj_of, object, round3, text};
use crate::kitchen_vent::{ClimateDay, read_climate};

const DAY_S: f64 = 86_400.0;
const HOUR_S: f64 = 3_600.0;
/// Seed of the context the food loads step in.
const SEED: u64 = 9;
/// Pounds per kilogram (avoirdupois pound, 0.453 592 37 kg exactly).
const LB_PER_KG: f64 = 1.0 / 0.453_592_37;

/// Basis of a room whose refrigeration is a Peng-Robinson cycle.
pub const BASIS_CYCLE: &str = "ungraded; lumped room air, Gosney-Olama door exchange (fs-airflow), \
                               porous food loads (kitchen_food), Peng-Robinson refrigeration \
                               cycle (fs-multiphase)";
/// Basis of a room whose refrigeration is its rated capacity and a COP.
pub const BASIS_RATED: &str = "ungraded; lumped room air, Gosney-Olama door exchange (fs-airflow), \
                               porous food loads (kitchen_food), rated evaporator capacity and \
                               the request's COP";
/// Basis of the ice machine's harvest.
pub const BASIS_ICE: &str = "ungraded; Peng-Robinson ice machine cycle (fs-multiphase \
                             IceHarvesterComponent), Choi-Okos 1986 water and ice enthalpy";
/// The door-discipline days, in report order.
pub const DAY_VARIANTS: [&str; 5] = [
    "doors_shut",
    "as_planned",
    "without_curtain",
    "with_strip_curtain",
    "gasket_leak",
];

/// A door: its clear opening, how long one opening lasts, the curtain's transmission now, and
/// the room air's relative humidity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Door {
    /// Clear width [m].
    pub(crate) width_m: f64,
    /// Clear height [m].
    pub(crate) height_m: f64,
    /// Seconds one opening lasts.
    pub(crate) open_seconds: f64,
    /// Curtain transmission now, `1 - effectiveness` (1 = no curtain).
    pub(crate) curtain_transmission: f64,
    /// When true, scale steady Gosney–Olama exchange by the compiled-in offline
    /// CFD door-open duration factor `D_t(open_seconds)`.
    pub(crate) cfd_duration_closure: bool,
    /// Room air relative humidity in [0, 1].
    pub(crate) interior_rh: f64,
}

/// The kitchen side of every room.
#[derive(Clone, Copy, Debug)]
struct Kitchen {
    t_k: f64,
    rh: f64,
    p_pa: f64,
    slab_k: f64,
}

#[derive(Clone, Copy, Debug)]
struct Cycle {
    species: RefrigerantSpecies,
    t_evap_k: f64,
    superheat_k: f64,
    subcooling_k: f64,
    ua_cond_w_k: f64,
    swept_m3_s: f64,
    eta_isentropic: f64,
    eta_motor: f64,
    clearance_ratio: f64,
    fouling: f64,
}

#[derive(Clone, Copy, Debug)]
enum PlantSpec {
    Cycle {
        cycle: Cycle,
        shell_loss_fraction: f64,
    },
    Rated {
        cop: f64,
    },
}

#[derive(Clone, Debug)]
struct Defrost {
    starts_h: Vec<f64>,
    minutes: f64,
    heater_w: f64,
    to_box: f64,
}

impl Defrost {
    fn on(&self, time_of_day_s: f64) -> bool {
        self.starts_h
            .iter()
            .any(|&h| (time_of_day_s - h * HOUR_S).rem_euclid(DAY_S) < self.minutes * 60.0)
    }
}

#[derive(Clone, Debug)]
struct Refrigeration {
    outdoor: bool,
    frosting: bool,
    band_k: f64,
    evaporator_fan_w: f64,
    condenser_fan_w: f64,
    defrost: Defrost,
    plant: PlantSpec,
}

#[derive(Clone, Copy, Debug)]
struct BoxSpec {
    internal_volume_m3: f64,
    wall_r_m2_k_w: f64,
    setpoint_k: f64,
    evaporator_capacity_w: f64,
}

#[derive(Clone, Debug)]
struct Product {
    class: String,
    food: FoodSpec,
    mass_kg: f64,
    value_per_kg: f64,
    packaging_r: Option<f64>,
}

/// What the room's readings say in place of its panels and its cycle ([`parse_measured`]).
#[derive(Clone, Copy, Debug)]
struct MeasuredRoom {
    leak_from_kitchen_w_k: Option<f64>,
    capacity_fraction: f64,
}

impl MeasuredRoom {
    /// A room nobody measured: as its panels and its cycle say.
    const NONE: Self = Self {
        leak_from_kitchen_w_k: None,
        capacity_fraction: 1.0,
    };
}

#[derive(Clone, Debug)]
struct RoomRequest {
    measured: MeasuredRoom,
    box_spec: Option<BoxSpec>,
    door: Option<Door>,
    structure_j_k: f64,
    still_air_h: f64,
    hold_limit_k: f64,
    openings_by_hour: [f64; 24],
    strip_curtain_transmission: f64,
    gasket_leak_area_m2: f64,
    refrigeration: Refrigeration,
    products: Vec<Product>,
}

#[derive(Clone, Copy, Debug)]
struct IceRequest {
    cycle: Cycle,
    t_ice_bin_k: f64,
    bin_kg: f64,
    outdoor: bool,
    rating_air_k: f64,
    rating_water_k: f64,
    summer_water_k: f64,
}

struct ColdRequest {
    step_s: f64,
    start_h: f64,
    horizon_h: f64,
    day_type: Option<String>,
    climate: Option<(String, Vec<ClimateDay>)>,
    rooms: SmallMap<String, RoomRequest>,
    ice: Option<(String, IceRequest)>,
}

/// A room resolved against the assembly.
#[derive(Clone, Debug)]
struct Room {
    id: String,
    kind: &'static str,
    fixture_id: String,
    setpoint_k: f64,
    rated_capacity_w: f64,
    ua_kitchen_w_k: f64,
    ua_slab_w_k: f64,
    c_j_k: f64,
    door: Door,
}

/// The refrigeration at one condenser ambient.
#[derive(Clone, Copy, Debug, Default)]
struct Duty {
    capacity_w: f64,
    compressor_w: f64,
    rejection_w: f64,
    cop: f64,
    p_evap_pa: f64,
    h_in_j_kg: f64,
    flow_kg_s: f64,
}

/// The refrigeration of a room, ready to evaluate, and how much of its capacity it still delivers.
struct Plant {
    machine: Machine,
    delivered: f64,
}

impl Plant {
    /// The duty at a condenser ambient. A machine that delivers less than its capacity draws what
    /// it did, and rejects the heat it no longer takes from the room that much less.
    fn duty(&self, t_amb_k: f64) -> Result<Duty, String> {
        let mut d = self.machine.duty(t_amb_k)?;
        d.rejection_w -= d.capacity_w * (1.0 - self.delivered);
        d.capacity_w *= self.delivered;
        d.cop *= self.delivered;
        Ok(d)
    }

    /// The duty at each hour's condenser ambient, each distinct ambient solved once.
    fn duties(&self, ambient: &[f64; 24]) -> Result<[Duty; 24], String> {
        let mut solved: SmallMap<u64, Duty> = SmallMap::new();
        let mut out = [Duty::default(); 24];
        for (slot, &t) in out.iter_mut().zip(ambient) {
            *slot = match solved.get(&t.to_bits()) {
                Some(d) => *d,
                None => {
                    let d = self.duty(t)?;
                    solved.insert(t.to_bits(), d);
                    d
                }
            };
        }
        Ok(out)
    }
}

/// The refrigerating machine as built.
enum Machine {
    Cycle {
        cycle: Cycle,
        shell_loss_fraction: f64,
        model: Box<RefrigerantModelV1>,
    },
    Rated {
        capacity_w: f64,
        cop: f64,
    },
}

impl Machine {
    fn duty(&self, t_amb_k: f64) -> Result<Duty, String> {
        match self {
            Self::Rated { capacity_w, cop } => Ok(Duty {
                capacity_w: *capacity_w,
                compressor_w: capacity_w / cop,
                rejection_w: capacity_w * (1.0 + 1.0 / cop),
                cop: *cop,
                ..Duty::default()
            }),
            Self::Cycle {
                cycle,
                shell_loss_fraction,
                model,
            } => {
                let s = model
                    .solve_closed_cycle(CycleOperatingPointV1 {
                        t_evap_k: cycle.t_evap_k,
                        suction_superheat_k: cycle.superheat_k,
                        t_ambient_k: t_amb_k,
                        ua_cond_clean_w_k: cycle.ua_cond_w_k,
                        condenser_fouling_factor: cycle.fouling,
                        subcooling_k: cycle.subcooling_k,
                        swept_volume_m3_s: cycle.swept_m3_s,
                        eta_isentropic: cycle.eta_isentropic,
                        eta_motor: cycle.eta_motor,
                        shell_loss_fraction: *shell_loss_fraction,
                        clearance_ratio: cycle.clearance_ratio,
                        supercritical_pressure_pa: None,
                    })
                    .map_err(|e| format!("refrigeration cycle at {t_amb_k:.2} K ambient: {e}"))?;
                Ok(Duty {
                    capacity_w: s.q_evap_w,
                    compressor_w: s.w_comp_w,
                    rejection_w: s.q_cond_w,
                    cop: s.cop_cooling,
                    p_evap_pa: s.p_evap_pa,
                    h_in_j_kg: s.throttle.outlet_enthalpy_j_kg,
                    flow_kg_s: s.m_dot_kg_s,
                })
            }
        }
    }
}

/// The hottest hour of a climate file (the first, if several tie).
#[derive(Clone, Copy, Debug)]
struct Hottest {
    month: u32,
    day: u32,
    hour: usize,
    t_k: f64,
}

fn hottest(days: &[ClimateDay]) -> Hottest {
    let mut best = Hottest {
        month: 0,
        day: 0,
        hour: 0,
        t_k: f64::NEG_INFINITY,
    };
    for d in days {
        for (hour, &t_k) in d.t_k.iter().enumerate() {
            if t_k > best.t_k {
                best = Hottest {
                    month: d.month,
                    day: d.day,
                    hour,
                    t_k,
                };
            }
        }
    }
    best
}

/// The mean dry bulb of each hour of the day over the file's days.
fn average_day(days: &[ClimateDay]) -> [f64; 24] {
    let mut out = [0.0; 24];
    for d in days {
        for (slot, t) in out.iter_mut().zip(&d.t_k) {
            *slot += t;
        }
    }
    let n = days.len() as f64;
    out.map(|t| t / n)
}

// ---------------------------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------------------------

fn bool_in(m: &BTreeMap<String, JsonValue>, key: &str, p: &str) -> Result<bool, String> {
    match field(m, key) {
        Some(JsonValue::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("{p}.{key} must be true or false")),
        None => Err(format!("{p}.{key} is required")),
    }
}

fn numbers<'a>(v: &'a JsonValue, p: &str) -> Result<&'a [JsonValue], String> {
    match v {
        JsonValue::Array(a) => Ok(a),
        _ => Err(format!("{p} must be an array")),
    }
}

fn number(v: &JsonValue, p: &str, lo: f64, hi: f64) -> Result<f64, String> {
    match v {
        JsonValue::Number(x) if (lo..=hi).contains(x) => Ok(*x),
        _ => Err(format!("{p} must be a number in [{lo}, {hi}]")),
    }
}

fn condenser(m: &BTreeMap<String, JsonValue>, p: &str) -> Result<bool, String> {
    match str_in(m, "condenser", p)? {
        "outdoor" => Ok(true),
        "kitchen" => Ok(false),
        other => Err(format!("{p}.condenser {other:?} is not outdoor or kitchen")),
    }
}

fn species(name: &str, p: &str) -> Result<RefrigerantSpecies, String> {
    use RefrigerantSpecies::{R134a, R290, R404A, R448A, R744};
    let all = [R290, R404A, R448A, R134a, R744];
    all.into_iter().find(|s| s.as_str() == name).ok_or_else(|| {
        let names: Vec<&str> = all.into_iter().map(RefrigerantSpecies::as_str).collect();
        format!(
            "{p}.refrigerant {name:?} is not one of {}",
            names.join(", ")
        )
    })
}

fn parse_cycle(v: &JsonValue, p: &str) -> Result<Cycle, String> {
    let m = obj_of(v, p)?;
    Ok(Cycle {
        species: species(str_in(m, "refrigerant", p)?, p)?,
        t_evap_k: num_in(m, "t_evap_k", p, 200.0, 290.0)?,
        superheat_k: num_in(m, "suction_superheat_k", p, 0.5, 30.0)?,
        subcooling_k: num_in(m, "subcooling_k", p, 0.0, 30.0)?,
        ua_cond_w_k: num_in(m, "ua_cond_w_k", p, 1.0, 1.0e5)?,
        swept_m3_s: num_in(m, "swept_volume_m3_s", p, 1.0e-6, 1.0)?,
        eta_isentropic: num_in(m, "eta_isentropic", p, 0.21, 1.0)?,
        eta_motor: num_in(m, "eta_motor", p, 0.41, 1.0)?,
        clearance_ratio: num_in(m, "clearance_ratio", p, 0.0, 0.15)?,
        fouling: num_in(m, "condenser_fouling", p, 0.0, 5.0)?,
    })
}

fn parse_refrigeration(v: &JsonValue, p: &str) -> Result<Refrigeration, String> {
    let m = obj_of(v, p)?;
    let plant = match (field(m, "cycle"), field(m, "rated_cop")) {
        (Some(c), None) => {
            let cp = format!("{p}.cycle");
            PlantSpec::Cycle {
                cycle: parse_cycle(c, &cp)?,
                shell_loss_fraction: num_in(obj_of(c, &cp)?, "shell_loss_fraction", &cp, 0.0, 1.0)?,
            }
        }
        (None, Some(_)) => PlantSpec::Rated {
            cop: num_in(m, "rated_cop", p, 0.3, 10.0)?,
        },
        _ => return Err(format!("{p} needs exactly one of cycle and rated_cop")),
    };
    let frosting =
        field(m, "frosting_evaporator").is_some() && bool_in(m, "frosting_evaporator", p)?;
    if frosting && !matches!(plant, PlantSpec::Cycle { .. }) {
        return Err(format!(
            "{p}.frosting_evaporator needs a refrigeration cycle"
        ));
    }
    let dp = format!("{p}.defrost");
    let d = obj_of(req(m, "defrost", p)?, &dp)?;
    let starts_h = numbers(req(d, "starts_h", &dp)?, &format!("{dp}.starts_h"))?
        .iter()
        .map(|x| number(x, &format!("{dp}.starts_h[]"), 0.0, 23.999))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Refrigeration {
        outdoor: condenser(m, p)?,
        frosting,
        band_k: num_in(m, "thermostat_band_k", p, 0.1, 10.0)?,
        evaporator_fan_w: num_in(m, "evaporator_fan_w", p, 0.0, 1.0e4)?,
        condenser_fan_w: num_in(m, "condenser_fan_w", p, 0.0, 1.0e4)?,
        defrost: Defrost {
            starts_h,
            minutes: num_in(d, "minutes", &dp, 0.0, 180.0)?,
            heater_w: num_in(d, "heater_w", &dp, 0.0, 1.0e5)?,
            to_box: num_in(d, "heat_to_box_fraction", &dp, 0.0, 1.0)?,
        },
        plant,
    })
}

fn parse_door(v: &JsonValue, p: &str) -> Result<Door, String> {
    let m = obj_of(v, p)?;
    let curtain_transmission = match field(m, "strip_curtain_profile") {
        None => num_in(m, "curtain_transmission", p, 0.0, 1.0)?,
        Some(JsonValue::String(s)) => {
            if field(m, "curtain_transmission").is_some() {
                return Err(format!(
                    "{p}: supply either curtain_transmission or strip_curtain_profile, not both"
                ));
            }
            crate::kitchen_cfd_tables::walkin_strip_curtain_transmission(s)
                .map_err(|err| format!("{p}.strip_curtain_profile: {err}"))?
        }
        Some(_) => return Err(format!("{p}.strip_curtain_profile must be a string")),
    };
    let cfd_duration_closure = match field(m, "cfd_duration_closure") {
        None => false,
        Some(JsonValue::Bool(b)) => *b,
        Some(_) => return Err(format!("{p}.cfd_duration_closure must be a boolean")),
    };
    Ok(Door {
        width_m: num_in(m, "door_width_m", p, 0.1, 5.0)?,
        height_m: num_in(m, "door_height_m", p, 0.1, 5.0)?,
        open_seconds: num_in(m, "open_seconds", p, 0.0, 3_600.0)?,
        curtain_transmission,
        cfd_duration_closure,
        interior_rh: num_in(m, "interior_rh", p, 0.0, 1.0)?,
    })
}

fn parse_box(v: &JsonValue, p: &str) -> Result<BoxSpec, String> {
    let m = obj_of(v, p)?;
    Ok(BoxSpec {
        internal_volume_m3: num_in(m, "internal_volume_m3", p, 0.01, 1.0e4)?,
        wall_r_m2_k_w: num_in(m, "wall_r_value_m2_k_w", p, 0.1, 50.0)?,
        setpoint_k: num_in(m, "setpoint_k", p, 200.0, 300.0)?,
        evaporator_capacity_w: num_in(m, "evaporator_capacity_w", p, 1.0, 1.0e6)?,
    })
}

/// The room as `kitchen-coldwatch` or `assimilate` found it: `leak_from_kitchen_w_k`, the heat that
/// comes in from the kitchen for each kelvin (without the slab's), and `capacity_fraction`, the heat
/// the refrigeration removes over what its cycle or rating says.
fn parse_measured(v: &JsonValue, p: &str) -> Result<MeasuredRoom, String> {
    let m = obj_of(v, p)?;
    let of =
        |key: &str, lo: f64, hi: f64| field(m, key).map(|_| num_in(m, key, p, lo, hi)).transpose();
    Ok(MeasuredRoom {
        leak_from_kitchen_w_k: of("leak_from_kitchen_w_k", 0.01, 1.0e4)?,
        capacity_fraction: of("capacity_fraction", 0.01, 2.0)?.unwrap_or(1.0),
    })
}

fn parse_product(
    v: &JsonValue,
    p: &str,
    cards: &mut SmallMap<String, FoodCard>,
    dir: &Path,
) -> Result<Product, String> {
    let m = obj_of(v, p)?;
    let packaged = bool_in(m, "packaged", p)?;
    let packaging_r = if packaged {
        Some(num_in(m, "packaging_r_m2_k_w", p, 0.0, 10.0)?)
    } else if field(m, "packaging_r_m2_k_w").is_some() {
        return Err(format!("{p}.packaging_r_m2_k_w needs packaged: true"));
    } else {
        None
    };
    Ok(Product {
        class: str_in(m, "class", p)?.to_owned(),
        food: parse_food(req(m, "food", p)?, &format!("{p}.food"), cards, dir)?,
        mass_kg: num_in(m, "mass_kg", p, 0.01, 1.0e5)?,
        value_per_kg: num_in(m, "value_per_kg", p, 0.0, 1.0e5)?,
        packaging_r,
    })
}

fn parse_room(
    v: &JsonValue,
    p: &str,
    cards: &mut SmallMap<String, FoodCard>,
    dir: &Path,
) -> Result<RoomRequest, String> {
    let m = obj_of(v, p)?;
    let op = format!("{p}.openings_by_hour");
    let list = numbers(req(m, "openings_by_hour", p)?, &op)?;
    if list.len() != 24 {
        return Err(format!("{op} must hold 24 hourly counts"));
    }
    let mut openings_by_hour = [0.0; 24];
    for (slot, x) in openings_by_hour.iter_mut().zip(list) {
        *slot = number(x, &format!("{op}[]"), 0.0, 3_600.0)?;
    }
    let pp = format!("{p}.products");
    let mut products: Vec<Product> = Vec::new();
    for (i, x) in numbers(req(m, "products", p)?, &pp)?.iter().enumerate() {
        let product = parse_product(x, &format!("{pp}[{i}]"), cards, dir)?;
        if products.iter().any(|q| q.class == product.class) {
            return Err(format!("{pp}: class {:?} appears twice", product.class));
        }
        products.push(product);
    }
    let refrigeration =
        parse_refrigeration(req(m, "refrigeration", p)?, &format!("{p}.refrigeration"))?;
    let measured = match field(m, "measured") {
        None => MeasuredRoom::NONE,
        Some(v) => parse_measured(v, &format!("{p}.measured"))?,
    };
    if refrigeration.frosting && measured.capacity_fraction != 1.0 {
        return Err(format!(
            "{p}.measured.capacity_fraction: a frosting_evaporator computes its own loss of capacity"
        ));
    }
    Ok(RoomRequest {
        measured,
        box_spec: field(m, "box")
            .map(|b| parse_box(b, &format!("{p}.box")))
            .transpose()?,
        door: field(m, "door")
            .map(|d| parse_door(d, &format!("{p}.door")))
            .transpose()?,
        structure_j_k: num_in(m, "structure_heat_capacity_j_k", p, 0.0, 1.0e9)?,
        still_air_h: num_in(m, "still_air_h_w_m2_k", p, 0.5, 50.0)?,
        hold_limit_k: num_in(m, "hold_limit_k", p, 200.0, 330.0)?,
        openings_by_hour,
        strip_curtain_transmission: num_in(m, "strip_curtain_transmission", p, 0.0, 1.0)?,
        gasket_leak_area_m2: num_in(m, "gasket_leak_area_m2", p, 1.0e-6, 0.5)?,
        refrigeration,
        products,
    })
}

fn parse_ice(v: &JsonValue, p: &str) -> Result<(String, IceRequest), String> {
    let m = obj_of(v, p)?;
    Ok((
        str_in(m, "fixture_id", p)?.to_owned(),
        IceRequest {
            cycle: parse_cycle(req(m, "cycle", p)?, &format!("{p}.cycle"))?,
            t_ice_bin_k: num_in(m, "t_ice_bin_k", p, 221.0, 273.0)?,
            bin_kg: num_in(m, "bin_capacity_kg", p, 1.0, 1.0e4)?,
            outdoor: condenser(m, p)?,
            rating_air_k: num_in(m, "rating_air_k", p, 250.0, 330.0)?,
            rating_water_k: num_in(m, "rating_water_k", p, 274.0, 320.0)?,
            summer_water_k: num_in(m, "summer_water_k", p, 274.0, 320.0)?,
        },
    ))
}

fn parse_request(v: &JsonValue, dir: &Path) -> Result<ColdRequest, String> {
    let p = "operation.cold_rooms";
    let m = obj_of(v, p)?;
    let step_s = num_in(m, "step_s", p, 1.0, HOUR_S)?;
    if (HOUR_S / step_s).fract() != 0.0 {
        return Err(format!("{p}.step_s must divide the hour"));
    }
    let rp = format!("{p}.rooms");
    let mut cards = SmallMap::new();
    let mut rooms = SmallMap::new();
    for (id, e) in obj_of(req(m, "rooms", p)?, &rp)? {
        rooms.insert(
            id.clone(),
            parse_room(e, &format!("{rp}.{id}"), &mut cards, dir)?,
        );
    }
    if rooms.is_empty() {
        return Err(format!("{rp} must name at least one room"));
    }
    Ok(ColdRequest {
        step_s,
        start_h: num_in(m, "outage_start_h", p, 0.0, 23.999)?,
        horizon_h: num_in(m, "outage_horizon_h", p, 0.25, 72.0)?,
        day_type: field(m, "day_type")
            .map(|_| str_in(m, "day_type", p).map(str::to_owned))
            .transpose()?,
        climate: field(m, "climate")
            .map(|_| read_climate(m, dir, p))
            .transpose()?,
        rooms,
        ice: field(m, "ice_machine")
            .map(|x| parse_ice(x, &format!("{p}.ice_machine")))
            .transpose()?,
    })
}

// ---------------------------------------------------------------------------------------------
// Physics
// ---------------------------------------------------------------------------------------------

/// Why a room has no result: a missing input (reported, the run goes on) or a refusal.
enum Why {
    Skip(String),
    Fail(String),
}

impl From<String> for Why {
    fn from(e: String) -> Self {
        Self::Fail(e)
    }
}

/// Resolve a room against the assembly: a walk-in takes its box from the assembly and its door
/// from `operation.walk_in_doors` (or its own `door`); any other fixture (a reach-in) needs a
/// `box` and a `door`.
fn resolve(
    id: &str,
    rr: &RoomRequest,
    assembly: &KitchenAssembly,
    doors: &SmallMap<String, Door>,
    p_pa: f64,
) -> Result<Room, Why> {
    let p = format!("operation.cold_rooms.rooms.{id}");
    let walk_in = assembly.walk_ins.iter().find(|w| w.walkin_id == id);
    let (kind, fixture_id, spec, door) = if let Some(w) = walk_in {
        if rr.box_spec.is_some() {
            return Err(Why::Fail(format!(
                "{p}.box: a walk-in's box comes from the assembly's walk_ins"
            )));
        }
        let door = match (rr.door, doors.get(id)) {
            (Some(_), Some(_)) => {
                return Err(Why::Fail(format!(
                    "{p}.door: the walk-in already has operation.walk_in_doors.{id}"
                )));
            }
            (Some(d), None) | (None, Some(&d)) => d,
            (None, None) => {
                return Err(Why::Skip(format!(
                    "needs operation.walk_in_doors.{id} or {p}.door"
                )));
            }
        };
        let spec = BoxSpec {
            internal_volume_m3: w.internal_volume_m3,
            wall_r_m2_k_w: w.wall_r_value_m2_k_w,
            setpoint_k: w.setpoint_k,
            evaporator_capacity_w: w.evaporator_capacity_w,
        };
        ("walk-in", w.fixture_id.clone(), spec, door)
    } else {
        if !assembly.fixtures.iter().any(|f| f.fixture_id == id) {
            return Err(Why::Fail(format!(
                "{p}: {id} is neither a walk-in nor a fixture of the assembly"
            )));
        }
        let Some(spec) = rr.box_spec else {
            return Err(Why::Skip(format!(
                "needs {p}.box (internal_volume_m3, wall_r_value_m2_k_w, setpoint_k, \
                 evaporator_capacity_w)"
            )));
        };
        let Some(door) = rr.door else {
            return Err(Why::Skip(format!("needs {p}.door")));
        };
        ("reach-in", id.to_owned(), spec, door)
    };
    let fx = assembly
        .fixtures
        .iter()
        .find(|f| f.fixture_id == fixture_id)
        .ok_or_else(|| format!("{p}: the assembly has no fixture {fixture_id}"))?;
    if rr
        .openings_by_hour
        .iter()
        .any(|n| n * door.open_seconds > HOUR_S)
    {
        return Err(Why::Fail(format!(
            "{p}: an hour's openings times open_seconds exceed 3600 s"
        )));
    }
    if rr.hold_limit_k <= spec.setpoint_k {
        return Err(Why::Fail(format!(
            "{p}.hold_limit_k must lie above the set point {} K",
            spec.setpoint_k
        )));
    }
    let (w, d, h) = (fx.width_mm / 1e3, fx.depth_mm / 1e3, fx.height_mm / 1e3);
    let (walls_ceiling, floor) = (2.0 * (w + d) * h + w * d, w * d);
    let (ua_kitchen_w_k, ua_slab_w_k) = if kind == "walk-in" {
        (
            walls_ceiling / spec.wall_r_m2_k_w,
            floor / spec.wall_r_m2_k_w,
        )
    } else {
        ((walls_ceiling + floor) / spec.wall_r_m2_k_w, 0.0)
    };
    let ua_kitchen_w_k = rr.measured.leak_from_kitchen_w_k.unwrap_or(ua_kitchen_w_k);
    let air = GasState::try_new(&GasSpec::dry_air_ussa1976(), spec.setpoint_k, p_pa)
        .map_err(|e| format!("{p}: room air at the set point: {e:?}"))?;
    Ok(Room {
        id: id.to_owned(),
        kind,
        fixture_id,
        setpoint_k: spec.setpoint_k,
        rated_capacity_w: spec.evaporator_capacity_w,
        ua_kitchen_w_k,
        ua_slab_w_k,
        c_j_k: air.density * air.specific_heat_cp * spec.internal_volume_m3 + rr.structure_j_k,
        door,
    })
}

/// Gosney-Olama exchange load [W] through an opening of `width_m` by `height_m` with the room
/// air at `t_box_k` (sensible, latent and frost; negative when the room is the warmer side).
fn exchange(
    kitchen: Kitchen,
    door: Door,
    t_box_k: f64,
    width_m: f64,
    height_m: f64,
    transmission: f64,
) -> Result<GosneyOlamaSolution, String> {
    let mut spec = DoorwaySpec::gosney_olama(width_m, height_m)
        .with_curtain_transmission(transmission)
        .with_barometric_pressure_pa(kitchen.p_pa);
    if door.cfd_duration_closure {
        spec = spec.with_doorway_factor(crate::kitchen_cfd_tables::walkin_door_duration_factor(
            door.open_seconds,
        ));
    }
    solve_gosney_olama_infiltration(
        spec,
        MoistAirState::new(kitchen.t_k, kitchen.rh),
        MoistAirState::new(t_box_k, door.interior_rh),
    )
    .map_err(|e| format!("door exchange: {e}"))
}

fn exchange_w(
    kitchen: Kitchen,
    door: Door,
    t_box_k: f64,
    width_m: f64,
    height_m: f64,
    transmission: f64,
) -> Result<f64, String> {
    Ok(
        exchange(kitchen, door, t_box_k, width_m, height_m, transmission)?
            .total_refrigeration_load_w,
    )
}

fn open_fraction(rr: &RoomRequest, door: Door, hour: usize) -> f64 {
    rr.openings_by_hour[hour % 24] * door.open_seconds / HOUR_S
}

/// The heat-transfer coefficient a product's surface sees in still air [W/(m^2 K)].
fn product_h(rr: &RoomRequest, p: &Product) -> f64 {
    p.packaging_r
        .map_or(rr.still_air_h, |r| 1.0 / (1.0 / rr.still_air_h + r))
}

/// One piece's volume [m^3] and the area through which it trades heat [m^2] (a slab's two
/// faces both see the room air).
fn piece(g: FoodGeometry) -> (f64, f64) {
    match g {
        FoodGeometry::Slab {
            thickness_m,
            area_m2,
            ..
        } => (thickness_m * area_m2, 2.0 * area_m2),
        FoodGeometry::Cylinder { radius_m, length_m } => (
            PI * radius_m * radius_m * length_m,
            2.0 * PI * radius_m * length_m,
        ),
        FoodGeometry::Sphere { radius_m } => (
            4.0 / 3.0 * PI * radius_m * radius_m * radius_m,
            4.0 * PI * radius_m * radius_m,
        ),
        FoodGeometry::Spheroid { radius_m, aspect } => (
            4.0 / 3.0 * PI * radius_m * radius_m * radius_m,
            spheroid_surface_m2(radius_m, aspect),
        ),
    }
}

/// Longest outage step [s] the room air takes explicitly: half its heat capacity over its
/// conductance to the kitchen, the slab and the products.
fn longest_step_s(room: &Room, rr: &RoomRequest) -> Result<f64, String> {
    let mut k = room.ua_kitchen_w_k + room.ua_slab_w_k;
    for p in &rr.products {
        let rho = p.food.card.get("proximate", "rho_ref_20c")?;
        let (volume, area) = piece(p.food.geometry);
        k += product_h(rr, p) * area * p.mass_kg / (rho * volume);
    }
    Ok(0.5 * room.c_j_k / k.max(1e-12))
}

/// When `x` first reaches `limit` within a step from `x0` to `x1` starting at `t0_s`.
fn crossing(limit: f64, x0: f64, x1: f64, t0_s: f64, dt_s: f64) -> Option<f64> {
    (x0 < limit && x1 >= limit).then(|| t0_s + dt_s * (limit - x0) / (x1 - x0))
}

/// An outage run's crossing times [s after the outage starts] and its energy closure.
struct OutageRun {
    air_s: Option<f64>,
    core_s: Vec<Option<f64>>,
    warmest_s: Vec<Option<f64>>,
    closure: f64,
}

/// The refrigeration stops at `start_h`; the room warms for `horizon_s` (or until the room air
/// and every product have crossed the hold limit), with the planned openings when `doors`.
#[allow(clippy::too_many_arguments)]
fn outage(
    room: &Room,
    kitchen: Kitchen,
    rr: &RoomRequest,
    start_h: f64,
    horizon_s: f64,
    dt: f64,
    doors: bool,
    cx: &Cx<'_>,
) -> Result<OutageRun, String> {
    let p = format!("operation.cold_rooms.rooms.{}", room.id);
    let mut bodies = rr
        .products
        .iter()
        .map(|q| {
            FoodBody::new(&q.food, room.setpoint_k, q.mass_kg)
                .map_err(|e| format!("{p}.products[{}]: {e}", q.class))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let h0: Vec<f64> = bodies.iter().map(FoodBody::enthalpy_j).collect();
    let limit = rr.hold_limit_k;
    let n = bodies.len();
    let (mut air_s, mut core_s, mut warmest_s) = (None, vec![None; n], vec![None; n]);
    let (mut t, mut time, mut gained_j, mut matter_j) = (room.setpoint_k, 0.0, 0.0, 0.0);
    while time < horizon_s - 1e-9 {
        let hour = ((start_h * HOUR_S + time) / HOUR_S).floor() as usize;
        let u = if doors {
            open_fraction(rr, room.door, hour)
        } else {
            0.0
        };
        let door_w = if u > 0.0 {
            let d = room.door;
            u * exchange_w(kitchen, d, t, d.width_m, d.height_m, d.curtain_transmission)?
        } else {
            0.0
        };
        let gain_w = room.ua_kitchen_w_k * (kitchen.t_k - t)
            + room.ua_slab_w_k * (kitchen.slab_k - t)
            + door_w;
        let mut taken_j = 0.0;
        for (i, (body, q)) in bodies.iter_mut().zip(&rr.products).enumerate() {
            let (core0, warm0) = (body.core_k(), body.warmest_k());
            let h = product_h(rr, q);
            let surface = if q.packaging_r.is_some() {
                Surface::Contact {
                    t_k: t,
                    h_c_w_m2_k: h,
                }
            } else {
                Surface::Air {
                    t_k: t,
                    rh: room.door.interior_rh,
                    h_w_m2_k: h,
                }
            };
            let step = body
                .step(dt, Boundary::all(surface, kitchen.p_pa), cx)
                .map_err(|e| format!("{p}.products[{}]: {e}", q.class))?;
            taken_j += step.heat_in_j;
            matter_j += step.stream_enthalpy_in_j;
            if core_s[i].is_none() {
                core_s[i] = crossing(limit, core0, body.core_k(), time, dt);
            }
            if warmest_s[i].is_none() {
                warmest_s[i] = crossing(limit, warm0, body.warmest_k(), time, dt);
            }
        }
        let t1 = t + (gain_w * dt - taken_j) / room.c_j_k;
        gained_j += gain_w * dt;
        if air_s.is_none() {
            air_s = crossing(limit, t, t1, time, dt);
        }
        t = t1;
        time += dt;
        if air_s.is_some()
            && core_s.iter().all(Option::is_some)
            && warmest_s.iter().all(Option::is_some)
        {
            break;
        }
    }
    // What the envelope and door gave is held by the room's air and structure and, through
    // their faces, by the products (whose enthalpy also moved with the moisture they traded).
    let products_j: f64 = bodies
        .iter()
        .zip(&h0)
        .map(|(b, h)| b.enthalpy_j() - h)
        .sum();
    let held_j = room.c_j_k * (t - room.setpoint_k) + products_j - matter_j;
    Ok(OutageRun {
        air_s,
        core_s,
        warmest_s,
        closure: (held_j - gained_j).abs() / gained_j.abs().max(1.0),
    })
}

/// Air temperature after `dt` and the heat the evaporator removed meanwhile [W]: the evaporator
/// takes `cap` times how far the new air temperature sits into the band above `lo`, clamped to
/// [0, cap], solved implicitly so a step of any length is stable.
pub(crate) fn thermostat(
    t: f64,
    gain_w: f64,
    cap: f64,
    c: f64,
    lo: f64,
    band: f64,
    dt: f64,
) -> (f64, f64) {
    let idle = t + gain_w * dt / c;
    if idle <= lo || cap <= 0.0 {
        return (idle, 0.0);
    }
    let full = t + (gain_w - cap) * dt / c;
    if full >= lo + band {
        return (full, cap);
    }
    let g = cap / band;
    let t1 = (c * t / dt + gain_w + g * lo) / (c / dt + g);
    (t1, g * (t1 - lo))
}

/// The room air's heat gain at one moment and what made it.
struct Gains {
    /// Incoming vapor and the part of gain_w it carries, routed together if captured.
    vapor_kg_s: f64,
    vapor_w: f64,
    /// Heat into the room air [W]: panels, slab, door, gasket leak, fans and defrost heater.
    gain_w: f64,
    /// Hour of the day.
    hour: usize,
    /// A defrost is on.
    defrost: bool,
    /// Evaporator fans' draw [W].
    fans_w: f64,
    /// Defrost heater's draw [W].
    heater_w: f64,
}

/// What the room air at `t_k` gains `time_of_day_s` into the day: the door opens as the hour
/// plans through a curtain of `transmission` (`None`: it stays shut), and the gasket leaks or
/// not.
fn gains(
    room: &Room,
    kitchen: Kitchen,
    rr: &RoomRequest,
    t_k: f64,
    time_of_day_s: f64,
    transmission: Option<f64>,
    leak: bool,
) -> Result<Gains, String> {
    let refr = &rr.refrigeration;
    let d = room.door;
    let tod = time_of_day_s.rem_euclid(DAY_S);
    let hour = ((tod / HOUR_S).floor() as usize).min(23);
    let defrost = refr.defrost.on(tod);
    let fans_w = if defrost && refr.defrost.heater_w > 0.0 {
        0.0
    } else {
        refr.evaporator_fan_w
    };
    let heater_w = if defrost { refr.defrost.heater_w } else { 0.0 };
    let mut vapor_kg_s = 0.0;
    let mut vapor_w = 0.0;
    let mut ingress = |width, curtain, fraction: f64| -> Result<f64, String> {
        let s = exchange(kitchen, d, t_k, width, d.height_m, curtain)?;
        if s.moisture_infiltration_kg_s > 0.0 {
            vapor_kg_s += fraction * s.moisture_infiltration_kg_s;
            vapor_w += fraction * (s.latent_infiltration_power_w + s.frost_fusion_power_w);
        }
        Ok(fraction * s.total_refrigeration_load_w)
    };
    let door_w = match transmission {
        Some(transmission) => {
            let u = open_fraction(rr, d, hour);
            if u > 0.0 {
                ingress(d.width_m, transmission, u)?
            } else {
                0.0
            }
        }
        None => 0.0,
    };
    let leak_w = if leak {
        let width = rr.gasket_leak_area_m2 / d.height_m;
        ingress(width, 1.0, 1.0)?
    } else {
        0.0
    };
    Ok(Gains {
        vapor_kg_s,
        vapor_w,
        gain_w: room.ua_kitchen_w_k * (kitchen.t_k - t_k)
            + room.ua_slab_w_k * (kitchen.slab_k - t_k)
            + door_w
            + leak_w
            + fans_w
            + heater_w * refr.defrost.to_box,
        hour,
        defrost,
        fans_w,
        heater_w,
    })
}

/// The air side is evaluated at a fixed design lift for before/after comparisons.
/// Actual room heat removal comes directly from the component's air port.
struct FrostCoil {
    hx: CondenserEvaporatorHXComponent,
    state: CondenserEvaporatorHXStateV1,
    outputs: Vec<f64>,
    running: bool,
    lift_k: f64,
    defrost_start_w: Option<f64>,
}

#[derive(Default)]
struct FrostDay {
    clean_w: f64,
    minimum_w: f64,
    last_defrost_w: Option<(f64, f64)>,
    peak_kg: f64,
    incoming_kg: f64,
    drained_kg: f64,
    stored_delta_kg: f64,
    coil_error_j: f64,
    room_error_j: f64,
    defrost_heat_j: f64,
    steps: usize,
}

impl FrostDay {
    fn json(&self) -> JsonValue {
        object(vec![
            ("basis", text("ungraded")),
            ("steps", num(self.steps as f64)),
            ("clean_air_capacity_w", num(round3(self.clean_w))),
            ("min_air_capacity_w", num(round3(self.minimum_w))),
            (
                "before_defrost_air_capacity_w",
                self.last_defrost_w
                    .map_or(JsonValue::Null, |(w, _)| num(round3(w))),
            ),
            (
                "after_defrost_air_capacity_w",
                self.last_defrost_w
                    .map_or(JsonValue::Null, |(_, w)| num(round3(w))),
            ),
            ("peak_frost_kg", num(round3(self.peak_kg))),
            ("captured_kg", num(round3(self.incoming_kg))),
            ("drained_kg", num(round3(self.drained_kg))),
            ("storage_change_kg", num(round3(self.stored_delta_kg))),
            ("coil_defrost_kwh", num(round3(self.defrost_heat_j / 3.6e6))),
            (
                "energy_defect_j",
                num(self.coil_error_j + self.room_error_j),
            ),
            (
                "water_defect_kg",
                num((self.incoming_kg - self.drained_kg - self.stored_delta_kg).abs()),
            ),
        ])
    }
}

impl FrostCoil {
    fn new(room: &Room, cycle: Cycle, duty: Duty) -> Result<Self, String> {
        let lift_k = room.setpoint_k - cycle.t_evap_k;
        if lift_k <= 0.0 || cycle.t_evap_k >= ICE_POINT_K {
            return Err(
                "frosting_evaporator needs t_evap_k below freezing and the set point".into(),
            );
        }
        let mut config = CondenserEvaporatorHXConfig::evaporator_default(cycle.species);
        config.target_approach_k = cycle.superheat_k;
        let mut hx = CondenserEvaporatorHXComponent::new(config).map_err(|e| e.to_string())?;
        hx.prepare_evaporator(duty.p_evap_pa)
            .map_err(|e| e.to_string())?;
        let state = hx
            .initial_state(cycle.t_evap_k)
            .map_err(|e| e.to_string())?;
        let outputs = vec![0.0; hx.layout().output_len()];
        Ok(Self {
            hx,
            state,
            outputs,
            running: false,
            lift_k,
            defrost_start_w: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        room: &Room,
        refr: &Refrigeration,
        duty: Duty,
        gains: &Gains,
        t: f64,
        dt: f64,
        log: Option<&mut FrostDay>,
        cx: &Cx<'_>,
    ) -> Result<(f64, f64, f64), String> {
        // Switch the compressor at the band edges. Keep the coil and pan alive
        // during off intervals, including across the two simulated days.
        let half = 0.5 * refr.band_k;
        if gains.defrost || t <= room.setpoint_k - half {
            self.running = false;
        } else if t >= room.setpoint_k + half {
            self.running = true;
        }
        let flow = if self.running { duty.flow_kg_s } else { 0.0 };
        let capture = !gains.defrost && self.state.t_coil_k < ICE_POINT_K;
        let vapor = if capture { gains.vapor_kg_s } else { 0.0 };
        let air_gain = gains.gain_w - if capture { gains.vapor_w } else { 0.0 };
        let heater = gains.heater_w * (1.0 - refr.defrost.to_box);
        let inputs = self
            .hx
            .build_inputs(
                &self.state,
                dt,
                duty.p_evap_pa,
                duty.h_in_j_kg,
                flow,
                t,
                heater,
                1.0,
                vapor,
                1.0,
            )
            .map_err(|e| e.to_string())?;
        let mut next = self.state.clone();
        let Proposal::Step(receipt) = self
            .hx
            .propose(&self.state, dt, &inputs, &mut next, &mut self.outputs, cx)
            .map_err(|e| format!("frosting_evaporator at {} s: {e}", self.state.time_s))?
        else {
            return Err("frosting_evaporator requested a shorter step".into());
        };
        let layout = self.hx.layout();
        let ports = self.hx.ports();
        let audit = audit_step(
            ports,
            layout,
            dt,
            &inputs,
            &self.outputs,
            &receipt,
            self.state.stored_energy_j,
            next.stored_energy_j,
        )
        .map_err(|e| e.to_string())?;
        audit_mass_step(
            ports,
            layout,
            dt,
            &inputs,
            &self.outputs,
            Some(self.state.total_mass_kg()),
            Some(next.total_mass_kg()),
        )
        .map_err(|e| e.to_string())?;
        let probes = &self.outputs[layout.output_range(self.hx.probes_port())];
        let air_j = (air_gain - probes[1]) * dt;
        let t1 = t + air_j / room.c_j_k;
        if !t1.is_finite() {
            return Err("frosting_evaporator produced a non-finite room temperature".into());
        }
        // Pair the two edges of the same heating window, even across midnight.
        // A window still in progress at the end of the run has no recovery reading.
        if probes[8] != 0.0 && self.defrost_start_w.is_none() {
            self.defrost_start_w = Some(self.lift_k * self.hx.effective_ua_w_k(&self.state, 1.0));
        }
        let completed = if self.defrost_start_w.is_some() && !refr.defrost.on(next.time_s) {
            self.defrost_start_w.take()
        } else {
            None
        };
        if let Some(book) = log {
            book.steps += 1;
            let after_w = self.lift_k * probes[2];
            if book.steps == 1 {
                book.clean_w = self.lift_k * self.hx.config().ua_clean_w_k;
                book.minimum_w = self.lift_k * self.hx.effective_ua_w_k(&self.state, 1.0);
            }
            book.minimum_w = book.minimum_w.min(after_w);
            if let Some(before_w) = completed {
                book.last_defrost_w = Some((before_w, after_w));
            }
            book.peak_kg = book.peak_kg.max(self.state.m_frost_kg).max(next.m_frost_kg);
            book.incoming_kg += vapor * dt;
            book.drained_kg += next.cumulative_drain_kg - self.state.cumulative_drain_kg;
            book.stored_delta_kg += next.total_h2o_kg() - self.state.total_h2o_kg();
            book.defrost_heat_j += heater * dt;
            book.coil_error_j += audit.balance_defect_j.abs();
            book.room_error_j += (room.c_j_k * (t1 - t) - air_j).abs();
        }
        // Refrigerant ports are signed into the coil. The cycle carries
        // both sensible removal and deposition heat, less coil storage.
        let ref_w = -self.outputs[layout.output_range(0)][STREAM_ENTHALPY_RATE]
            - self.outputs[layout.output_range(1)][STREAM_ENTHALPY_RATE];
        self.state = next;
        Ok((t1, ref_w, if self.running { 1.0 } else { 0.0 }))
    }
}

/// One door-discipline day.
struct DayRun {
    frost: Option<FrostDay>,
    kw: Vec<f64>,
    kwh: f64,
    peak_k: f64,
    runtime: f64,
    removed_j: f64,
}

/// The second of two days with the refrigeration on, run as `variant` (see [`DAY_VARIANTS`]).
fn day(
    room: &Room,
    kitchen: Kitchen,
    rr: &RoomRequest,
    duties: &[Duty; 24],
    variant: &str,
    dt: f64,
    cx: &Cx<'_>,
) -> Result<DayRun, String> {
    let refr = &rr.refrigeration;
    let d = room.door;
    let (transmission, doors, leak) = match variant {
        "doors_shut" => (1.0, false, false),
        "without_curtain" => (1.0, true, false),
        "with_strip_curtain" => (rr.strip_curtain_transmission, true, false),
        "gasket_leak" => (d.curtain_transmission, true, true),
        _ => (d.curtain_transmission, true, false),
    };
    let steps = (DAY_S / dt).round() as usize;
    let lo = room.setpoint_k - 0.5 * refr.band_k;
    let mut t = room.setpoint_k;
    let mut coil = match refr.plant {
        PlantSpec::Cycle { cycle, .. } if refr.frosting => {
            let d = &refr.defrost;
            if dt > 60.0
                || d.starts_h.iter().any(|h| (h * HOUR_S / dt).fract() != 0.0)
                || (d.minutes * 60.0 / dt).fract() != 0.0
            {
                return Err(
                    "frosting_evaporator needs step_s <= 60 s and aligned defrost windows".into(),
                );
            }
            let heat = d.heater_w * (1.0 - d.to_box);
            if !d.starts_h.is_empty() && d.minutes > 0.0 && heat > 0.0 && heat <= 1.0 {
                return Err(
                    "frosting_evaporator needs more than 1 W to activate coil defrost".into(),
                );
            }
            Some(FrostCoil::new(room, cycle, duties[0])?)
        }
        _ => None,
    };
    let mut run = DayRun {
        frost: coil.as_ref().map(|_| FrostDay::default()),
        kw: Vec::with_capacity(steps),
        kwh: 0.0,
        peak_k: f64::NEG_INFINITY,
        runtime: 0.0,
        removed_j: 0.0,
    };
    for pass in 0..2 {
        for n in 0..steps {
            let tod = n as f64 * dt;
            let g = gains(
                room,
                kitchen,
                rr,
                t,
                tod,
                doors.then_some(transmission),
                leak,
            )?;
            let duty = duties[g.hour];
            let (t1, q, on) = if let Some(coil) = &mut coil {
                let book = if pass == 1 { run.frost.as_mut() } else { None };
                coil.step(room, refr, duty, &g, t, dt, book, cx)?
            } else {
                let cap = if g.defrost { 0.0 } else { duty.capacity_w };
                let (t1, q) = thermostat(t, g.gain_w, cap, room.c_j_k, lo, refr.band_k, dt);
                let on = if duty.capacity_w > 0.0 {
                    q / duty.capacity_w
                } else {
                    0.0
                };
                (t1, q, on)
            };
            let kw =
                (on * (duty.compressor_w + refr.condenser_fan_w) + g.fans_w + g.heater_w) / 1e3;
            if pass == 1 {
                run.kw.push(kw);
                run.kwh += kw * dt / HOUR_S;
                run.peak_k = run.peak_k.max(t1);
                run.runtime += on * dt / DAY_S;
                run.removed_j += q * dt;
            }
            t = t1;
        }
    }
    Ok(run)
}

// ---------------------------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------------------------

fn minutes(s: Option<f64>) -> JsonValue {
    s.map_or(JsonValue::Null, |s| num(round3(s / 60.0)))
}

/// Everything a room's report needs besides the room.
struct Context<'a> {
    kitchen: Kitchen,
    request: &'a ColdRequest,
    priced: Option<(&'a Tariff, &'a str)>,
    average: Option<[f64; 24]>,
    hottest: Option<Hottest>,
}

fn scenario_json(rr: &RoomRequest, run: &OutageRun) -> JsonValue {
    let products = rr
        .products
        .iter()
        .zip(run.core_s.iter().zip(&run.warmest_s))
        .map(|(q, (core, warm))| {
            object(vec![
                ("class", text(&q.class)),
                ("core_min", minutes(*core)),
                ("warmest_min", minutes(*warm)),
                ("value", num(round3(q.mass_kg * q.value_per_kg))),
            ])
        })
        .collect();
    object(vec![
        ("air_min", minutes(run.air_s)),
        ("products", JsonValue::Array(products)),
        ("energy_closure", num(run.closure)),
    ])
}

fn outage_json(
    room: &Room,
    rr: &RoomRequest,
    c: &Context<'_>,
    cx: &Cx<'_>,
) -> Result<JsonValue, String> {
    let r = c.request;
    let horizon_s = r.horizon_h * HOUR_S;
    let shut = outage(
        room, c.kitchen, rr, r.start_h, horizon_s, r.step_s, false, cx,
    )?;
    let planned = outage(
        room, c.kitchen, rr, r.start_h, horizon_s, r.step_s, true, cx,
    )?;
    let mut order: Vec<usize> = (0..rr.products.len()).collect();
    let value = |i: usize| rr.products[i].mass_kg * rr.products[i].value_per_kg;
    sort_usize_by(&mut order, &mut |a, b| {
        let ta = planned.core_s[a].unwrap_or(f64::INFINITY);
        let tb = planned.core_s[b].unwrap_or(f64::INFINITY);
        ta.total_cmp(&tb).then(value(b).total_cmp(&value(a)))
    });
    let triage = order
        .iter()
        .map(|&i| {
            object(vec![
                ("class", text(&rr.products[i].class)),
                ("core_min", minutes(planned.core_s[i])),
                ("value", num(round3(value(i)))),
            ])
        })
        .collect();
    Ok(object(vec![
        ("start_h", num(r.start_h)),
        ("horizon_h", num(r.horizon_h)),
        ("door_shut", scenario_json(rr, &shut)),
        ("planned_openings", scenario_json(rr, &planned)),
        ("triage", JsonValue::Array(triage)),
    ]))
}

/// The planned day's largest hourly load at the set point [W]: envelope, doors and fans.
fn peak_hour_load_w(room: &Room, kitchen: Kitchen, rr: &RoomRequest) -> Result<f64, String> {
    let (d, t) = (room.door, room.setpoint_k);
    let base = room.ua_kitchen_w_k * (kitchen.t_k - t)
        + room.ua_slab_w_k * (kitchen.slab_k - t)
        + rr.refrigeration.evaporator_fan_w;
    let door_full = exchange_w(kitchen, d, t, d.width_m, d.height_m, d.curtain_transmission)?;
    Ok((0..24)
        .map(|h| base + open_fraction(rr, d, h) * door_full)
        .fold(f64::NEG_INFINITY, f64::max))
}

/// The room's refrigeration, ready to evaluate, and the basis it gives the room's numbers.
fn plant_of(room: &Room, rr: &RoomRequest) -> Result<(Plant, &'static str), String> {
    let (machine, basis) = match rr.refrigeration.plant {
        PlantSpec::Cycle {
            cycle,
            shell_loss_fraction,
        } => (
            Machine::Cycle {
                cycle,
                shell_loss_fraction,
                model: Box::new(RefrigerantModelV1::for_species(cycle.species).map_err(|e| {
                    format!("{}: refrigerant {}: {e}", room.id, cycle.species.as_str())
                })?),
            },
            BASIS_CYCLE,
        ),
        PlantSpec::Rated { cop } => (
            Machine::Rated {
                capacity_w: room.rated_capacity_w,
                cop,
            },
            BASIS_RATED,
        ),
    };
    let delivered = rr.measured.capacity_fraction;
    Ok((Plant { machine, delivered }, basis))
}

#[allow(clippy::too_many_lines)]
fn room_json(
    room: &Room,
    rr: &RoomRequest,
    c: &Context<'_>,
    not_computed: &mut Vec<String>,
    cx: &Cx<'_>,
) -> Result<JsonValue, String> {
    let r = c.request;
    let id = &room.id;
    let longest = longest_step_s(room, rr)?;
    if r.step_s > longest {
        return Err(format!(
            "operation.cold_rooms.step_s {} s is too long for {id}: at most {:.0} s",
            r.step_s,
            longest.floor()
        ));
    }
    let (plant, basis) = plant_of(room, rr)?;
    let rated = matches!(plant.machine, Machine::Rated { .. });
    let ambient = if rated || !rr.refrigeration.outdoor {
        Some([c.kitchen.t_k; 24])
    } else {
        c.average
    };
    let mut row = vec![
        ("room_id", text(id)),
        ("kind", text(room.kind)),
        ("fixture_id", text(&room.fixture_id)),
        ("computed", JsonValue::Bool(true)),
        ("basis", text(basis)),
        ("setpoint_k", num(room.setpoint_k)),
        ("hold_limit_k", num(rr.hold_limit_k)),
        (
            "envelope_ua_w_k",
            num(round3(room.ua_kitchen_w_k + room.ua_slab_w_k)),
        ),
        ("heat_capacity_kj_k", num(round3(room.c_j_k / 1e3))),
        (
            "product_kg",
            num(round3(rr.products.iter().map(|q| q.mass_kg).sum())),
        ),
        ("outage", outage_json(room, rr, c, cx)?),
    ];
    let duties = match ambient {
        Some(a) => Some(plant.duties(&a)?),
        None => {
            not_computed.push(format!(
                "cold_rooms[{id}].door_discipline: an outdoor condenser needs \
                 operation.cold_rooms.climate"
            ));
            None
        }
    };
    let measured = &rr.measured;
    if let Some(leak) = measured.leak_from_kitchen_w_k {
        row.push(("measured_leak_from_kitchen_w_k", num(leak)));
    }
    if measured.capacity_fraction != 1.0 {
        row.push((
            "measured_capacity_fraction",
            num(measured.capacity_fraction),
        ));
    }
    let mut planned_day = None;
    if let Some(duties) = &duties {
        let mut runs = Vec::new();
        for v in DAY_VARIANTS {
            runs.push((v, day(room, c.kitchen, rr, duties, v, r.step_s, cx)?));
        }
        let cost = |kw: &[f64]| c.priced.map(|(t, d)| t.energy_cost(d, kw, r.step_s));
        let (shut_kwh, shut_cost) = (runs[0].1.kwh, cost(&runs[0].1.kw));
        let mut days = Vec::new();
        for (v, run) in &runs {
            let mut fields = vec![
                ("variant", text(v)),
                ("kwh", num(round3(run.kwh))),
                ("door_kwh", num(round3(run.kwh - shut_kwh))),
                ("box_peak_k", num(round3(run.peak_k))),
                ("runtime", num(round3(run.runtime))),
            ];
            if let Some(frost) = &run.frost {
                fields.push(("frost", frost.json()));
            }
            if let (Some(spent), Some(shut)) = (cost(&run.kw), shut_cost) {
                fields.push(("cost", num(round3(spent))));
                fields.push(("door_cost", num(round3(spent - shut))));
            }
            days.push(object(fields));
        }
        // DAY_VARIANTS order: doors shut, as planned, without curtain, strip curtain, leak.
        let (planned, bare, strip, leak) = (&runs[1].1, &runs[2].1, &runs[3].1, &runs[4].1);
        let mut dd = vec![
            (
                "condenser_ambient",
                text(if rated {
                    "rated capacity at every ambient"
                } else if rr.refrigeration.outdoor {
                    "outdoor, the climate file's average day"
                } else {
                    "kitchen air"
                }),
            ),
            ("days", JsonValue::Array(days)),
            (
                "above_limit_on_planned_day",
                JsonValue::Bool(planned.peak_k > rr.hold_limit_k),
            ),
            (
                "curtain_kwh_saved_per_year",
                num(round3(365.0 * (bare.kwh - strip.kwh))),
            ),
            (
                "gasket_leak_kwh_per_year",
                num(round3(365.0 * (leak.kwh - planned.kwh))),
            ),
        ];
        if let Some((tariff, day_type)) = c.priced {
            let price = |run: &DayRun| tariff.energy_cost(day_type, &run.kw, r.step_s);
            dd.push(("currency", text(&tariff.currency)));
            dd.push(("day_type", text(day_type)));
            dd.push((
                "curtain_saved_per_year",
                num(round3(365.0 * (price(bare) - price(strip)))),
            ));
            dd.push((
                "gasket_leak_cost_per_year",
                num(round3(365.0 * (price(leak) - price(planned)))),
            ));
        }
        planned_day = Some(planned.removed_j);
        row.push(("door_discipline", object(dd)));
    }
    if rated {
        not_computed.push(format!(
            "cold_rooms[{id}].summer: rated capacity does not follow the condenser ambient; \
             needs refrigeration.cycle"
        ));
    } else if let Some(hot) = c.hottest {
        let t_cond = if rr.refrigeration.outdoor {
            hot.t_k
        } else {
            c.kitchen.t_k
        };
        let duty = plant.duty(t_cond)?;
        let peak = peak_hour_load_w(room, c.kitchen, rr)?;
        let mut s = vec![
            ("month", num(f64::from(hot.month))),
            ("day", num(f64::from(hot.day))),
            ("hour", num(hot.hour as f64)),
            ("dry_bulb_k", num(round3(hot.t_k))),
            ("condenser_ambient_k", num(round3(t_cond))),
            ("capacity_w", num(round3(duty.capacity_w))),
            ("compressor_w", num(round3(duty.compressor_w))),
            ("rejection_w", num(round3(duty.rejection_w))),
            ("cop", num(round3(duty.cop))),
            ("rated_capacity_w", num(room.rated_capacity_w)),
            (
                "capacity_vs_rated",
                num(round3(duty.capacity_w / room.rated_capacity_w)),
            ),
            ("peak_hour_load_w", num(round3(peak))),
            ("capacity_short", JsonValue::Bool(duty.capacity_w < peak)),
        ];
        if let Some(removed_j) = planned_day {
            s.push((
                "hours_to_carry_day",
                num(round3(removed_j / duty.capacity_w / HOUR_S)),
            ));
        }
        row.push(("summer", object(s)));
    } else {
        not_computed.push(format!(
            "cold_rooms[{id}].summer: needs operation.cold_rooms.climate"
        ));
    }
    Ok(object(row))
}

/// A day's ice harvest [kg] at one air and inlet water temperature, and its report fields.
type Harvest = (f64, Vec<(&'static str, JsonValue)>);

fn ice_json(
    fixture_id: &str,
    ir: &IceRequest,
    c: &Context<'_>,
    not_computed: &mut Vec<String>,
) -> Result<JsonValue, String> {
    let p = "operation.cold_rooms.ice_machine";
    let cy = ir.cycle;
    let machine = IceHarvesterComponent::new(IceHarvesterConfig {
        species: cy.species,
        t_evap_k: cy.t_evap_k,
        suction_superheat_k: cy.superheat_k,
        subcooling_k: cy.subcooling_k,
        ua_cond_clean_w_k: cy.ua_cond_w_k,
        swept_volume_m3_s: cy.swept_m3_s,
        eta_isentropic: cy.eta_isentropic,
        eta_motor: cy.eta_motor,
        clearance_ratio: cy.clearance_ratio,
        t_ice_bin_k: ir.t_ice_bin_k,
        max_bin_capacity_kg: ir.bin_kg,
    })
    .map_err(|e| format!("{p}: {e}"))?;
    let table = ChoiOkosTable::ashrae_1986();
    let ice_c = ir.t_ice_bin_k - ICE_POINT_K;
    let at = |air_k: f64, water_k: f64| -> Result<Harvest, String> {
        let s = machine
            .evaluate_cycle(air_k, cy.fouling)
            .map_err(|e| format!("{p}: cycle at {air_k:.2} K: {e}"))?;
        let dh =
            table.water_enthalpy_0c_ref(water_k - ICE_POINT_K) - table.ice_enthalpy_0c_ref(ice_c);
        let kg_day = s.q_evap_w * DAY_S / dh;
        Ok((
            kg_day,
            vec![
                ("air_k", num(round3(air_k))),
                ("water_k", num(round3(water_k))),
                ("harvest_kg_per_day", num(round3(kg_day))),
                ("harvest_lb_per_day", num(round3(kg_day * LB_PER_KG))),
                ("compressor_w", num(round3(s.w_comp_w))),
                ("cop", num(round3(s.cop_cooling))),
                ("heat_rejected_w", num(round3(s.q_evap_w + s.w_comp_w))),
            ],
        ))
    };
    let (rated_kg, rating) = at(ir.rating_air_k, ir.rating_water_k)?;
    let mut out = vec![
        ("fixture_id", text(fixture_id)),
        ("computed", JsonValue::Bool(true)),
        ("basis", text(BASIS_ICE)),
        ("bin_capacity_kg", num(ir.bin_kg)),
        ("rating", object(rating)),
    ];
    let summer_air = if ir.outdoor {
        c.hottest.map(|h| h.t_k)
    } else {
        Some(c.kitchen.t_k)
    };
    match summer_air {
        Some(air_k) => {
            let (hot_kg, mut summer) = at(air_k, ir.summer_water_k)?;
            summer.push(("derating", num(round3(1.0 - hot_kg / rated_kg))));
            summer.push(("bin_fill_h", num(round3(ir.bin_kg / (hot_kg / 24.0)))));
            out.push(("summer", object(summer)));
        }
        None => not_computed.push(format!(
            "cold_rooms.ice_machine[{fixture_id}].summer: an outdoor condenser needs \
             operation.cold_rooms.climate"
        )),
    }
    Ok(object(out))
}

/// The `cold_rooms` section of a kitchen-run report: `None` when the request has no
/// `operation.cold_rooms`. `doors` are the request's `operation.walk_in_doors`.
///
/// # Errors
/// A malformed request, a room the assembly lacks, a step too long for a room, a `day_type`
/// without a tariff (or a tariff without a `day_type`), or a refusal of the door, food or
/// refrigeration models.
pub(crate) fn section(
    operation: Option<&JsonValue>,
    assembly: &KitchenAssembly,
    doors: &SmallMap<String, Door>,
    month: Option<&OperatingMonth>,
    dir: &Path,
) -> Result<Option<JsonValue>, String> {
    let Some(JsonValue::Object(op)) = operation else {
        return Ok(None);
    };
    let Some(v) = field(op, "cold_rooms") else {
        return Ok(None);
    };
    let request = parse_request(v, dir)?;
    let tariff = month.and_then(|m| m.tariff.as_ref());
    let priced = priced(month, request.day_type.as_deref())?;
    let kitchen = kitchen_of(assembly);
    let c = Context {
        kitchen,
        request: &request,
        priced,
        average: request.climate.as_ref().map(|(_, d)| average_day(d)),
        hottest: request.climate.as_ref().map(|(_, d)| hottest(d)),
    };
    let mut not_computed = Vec::new();
    if tariff.is_none() {
        not_computed.push("cold_rooms.door_discipline cost: needs operation.tariff".to_owned());
    }
    let mut rows = Vec::new();
    crate::kitchen_appliance::with_cx(SEED, |cx| -> Result<(), String> {
        for (id, rr) in &request.rooms {
            match resolve(id, rr, assembly, doors, kitchen.p_pa) {
                Ok(room) => rows.push(room_json(&room, rr, &c, &mut not_computed, cx)?),
                Err(Why::Skip(reason)) => {
                    not_computed.push(format!("cold_rooms[{id}]: {reason}"));
                    rows.push(object(vec![
                        ("room_id", text(id)),
                        ("computed", JsonValue::Bool(false)),
                        ("reason", text(&reason)),
                    ]));
                }
                Err(Why::Fail(e)) => return Err(e),
            }
        }
        Ok(())
    })?;
    let mut out = vec![
        ("step_s", num(request.step_s)),
        ("rooms", JsonValue::Array(rows)),
    ];
    if let Some((id, ir)) = &request.ice {
        if !assembly.fixtures.iter().any(|f| &f.fixture_id == id) {
            return Err(format!(
                "operation.cold_rooms.ice_machine.fixture_id {id} is not a fixture of the assembly"
            ));
        }
        out.push(("ice_machine", ice_json(id, ir, &c, &mut not_computed)?));
    }
    if let Some((file, days)) = &request.climate {
        out.push(("climate_file", text(file)));
        out.push(("climate_days", num(days.len() as f64)));
    }
    let mut assumptions: Vec<_> = ASSUMPTIONS.iter().map(|a| text(a)).collect();
    if request.rooms.values().any(|r| r.refrigeration.frosting) {
        assumptions[0] = text(
            "Room air, shelving and panel skins share one temperature. For steady rooms include the coil in structure heat capacity. For frosting rooms exclude it. Walk-in floors see the slab and reach-in floors see kitchen air.",
        );
        assumptions.push(text("For frosting door days the evaporator starts clean and switches at the band edges. Positive infiltration vapor goes to a freezing coil outside defrost. The heater warms the box directly by heat_to_box_fraction and the coil by the remainder. Melt drains on the following step."));
        assumptions.push(text("Air-side capacities are coil UA times the set-point to evaporating temperature difference. Metered operation uses actual air-port heat and full compressor draw when on. Summer capacities remain steady clean-cycle ratings."));
    }
    out.push(("assumptions", JsonValue::Array(assumptions)));
    out.push((
        "not_computed",
        JsonValue::Array(not_computed.iter().map(|s| text(s)).collect()),
    ));
    Ok(Some(object(out)))
}

/// The tariff and the day type the cold rooms are priced on: both or neither.
fn priced<'m, 'd>(
    month: Option<&'m OperatingMonth>,
    day_type: Option<&'d str>,
) -> Result<Option<(&'m Tariff, &'d str)>, String> {
    match (month.and_then(|m| m.tariff.as_ref()), day_type) {
        (Some(t), Some(d)) => {
            if !month.is_some_and(|m| m.schedule.day_types.contains_key(d)) {
                return Err(format!(
                    "operation.cold_rooms.day_type {d:?} is not a day type of operation.schedule"
                ));
            }
            Ok(Some((t, d)))
        }
        (Some(_), None) => Err(
            "operation.cold_rooms.day_type is required to price the door discipline on \
             operation.tariff"
                .to_owned(),
        ),
        (None, Some(_)) => Err("operation.cold_rooms.day_type needs operation.tariff".to_owned()),
        (None, None) => Ok(None),
    }
}

/// The kitchen every room of the assembly sits in.
fn kitchen_of(assembly: &KitchenAssembly) -> Kitchen {
    Kitchen {
        t_k: assembly.ambient.t_amb_k,
        rh: assembly.ambient.rh_amb,
        p_pa: assembly.ambient.barometric_pressure_pa,
        slab_k: assembly.shell.slab_temp_k,
    }
}

// ---------------------------------------------------------------------------------------------
// One room, for the cold-room watch
// ---------------------------------------------------------------------------------------------

/// What the cold-room watch (`kitchen_coldwatch`) reads off a room's model.
#[derive(Clone, Debug)]
pub(crate) struct RoomPhysics {
    /// Room air and structure heat capacity [J/K].
    pub(crate) c_j_k: f64,
    /// Conductance to the kitchen air from the panels [W/K].
    pub(crate) ua_kitchen_w_k: f64,
    /// Conductance to the slab [W/K].
    pub(crate) ua_slab_w_k: f64,
    /// Kitchen air [K].
    pub(crate) kitchen_k: f64,
    /// Slab [K].
    pub(crate) slab_k: f64,
    /// Set point [K].
    pub(crate) setpoint_k: f64,
    /// Thermostat band [K], centred on the set point.
    pub(crate) band_k: f64,
    /// Hold limit [K].
    pub(crate) hold_limit_k: f64,
    /// Evaporator fans' heat to the room while they run [W].
    pub(crate) fans_w: f64,
    /// Defrost start hours.
    pub(crate) defrost_starts_h: Vec<f64>,
    /// Defrost length [min].
    pub(crate) defrost_minutes: f64,
    /// The hours of the day with no planned openings.
    pub(crate) quiet_hours: [bool; 24],
    /// True when the condenser sees the outdoor air (and the plant is a cycle).
    pub(crate) outdoor_condenser: bool,
}

/// One cold room ready to evaluate, for the cold-room watch.
pub(crate) struct RoomModel<'a> {
    room: Room,
    rr: RoomRequest,
    kitchen: Kitchen,
    plant: Plant,
    basis: &'static str,
    step_s: f64,
    climate: Option<Vec<ClimateDay>>,
    priced: Option<(&'a Tariff, String)>,
}

/// The cold room `id` of `operation.cold_rooms`, resolved against the assembly.
///
/// # Errors
/// As [`section`], plus a room the request does not list or lacks an input for.
pub(crate) fn room_model<'a>(
    operation: Option<&JsonValue>,
    assembly: &KitchenAssembly,
    doors: &SmallMap<String, Door>,
    month: Option<&'a OperatingMonth>,
    dir: &Path,
    id: &str,
) -> Result<RoomModel<'a>, String> {
    let v = match operation {
        Some(JsonValue::Object(op)) => field(op, "cold_rooms"),
        _ => None,
    }
    .ok_or("operation.cold_rooms is required")?;
    let ColdRequest {
        step_s,
        day_type,
        climate,
        mut rooms,
        ..
    } = parse_request(v, dir)?;
    let priced = priced(month, day_type.as_deref())?.map(|(t, d)| (t, d.to_owned()));
    let rr = rooms
        .remove(id)
        .ok_or_else(|| format!("operation.cold_rooms.rooms has no room {id}"))?;
    if rr.refrigeration.frosting {
        return Err(format!(
            "cold room {id}: kitchen-coldwatch and pan cooling require the steady model. \
             Use frosting_evaporator for door-discipline days only."
        ));
    }
    let kitchen = kitchen_of(assembly);
    let room = match resolve(id, &rr, assembly, doors, kitchen.p_pa) {
        Ok(room) => room,
        Err(Why::Skip(reason) | Why::Fail(reason)) => {
            return Err(format!("cold room {id}: {reason}"));
        }
    };
    let (plant, basis) = plant_of(&room, &rr)?;
    Ok(RoomModel {
        priced,
        room,
        rr,
        kitchen,
        plant,
        basis,
        step_s,
        climate: climate.map(|(_, days)| days),
    })
}

impl RoomModel<'_> {
    /// The room's id, kind and fixture.
    pub(crate) fn ids(&self) -> (&str, &'static str, &str) {
        (&self.room.id, self.room.kind, &self.room.fixture_id)
    }

    /// The basis of the room's refrigeration numbers.
    pub(crate) fn basis(&self) -> &'static str {
        self.basis
    }

    /// What the watch reads off the room.
    pub(crate) fn physics(&self) -> RoomPhysics {
        let refr = &self.rr.refrigeration;
        let mut quiet_hours = [false; 24];
        for (q, n) in quiet_hours.iter_mut().zip(&self.rr.openings_by_hour) {
            *q = *n == 0.0;
        }
        RoomPhysics {
            c_j_k: self.room.c_j_k,
            ua_kitchen_w_k: self.room.ua_kitchen_w_k,
            ua_slab_w_k: self.room.ua_slab_w_k,
            kitchen_k: self.kitchen.t_k,
            slab_k: self.kitchen.slab_k,
            setpoint_k: self.room.setpoint_k,
            band_k: refr.band_k,
            hold_limit_k: self.rr.hold_limit_k,
            fans_w: refr.evaporator_fan_w,
            defrost_starts_h: refr.defrost.starts_h.clone(),
            defrost_minutes: refr.defrost.minutes,
            quiet_hours,
            outdoor_condenser: refr.outdoor && matches!(self.plant.machine, Machine::Cycle { .. }),
        }
    }

    /// The evaporator's capacity at a condenser ambient [W].
    pub(crate) fn capacity_w(&self, t_cond_k: f64) -> Result<f64, String> {
        self.plant.duty(t_cond_k).map(|d| d.capacity_w)
    }

    /// The climate file's dry bulb at `month`/`day`, `hour` [K], when the request names one
    /// with that day.
    pub(crate) fn climate_k(&self, month: u32, day: u32, hour: usize) -> Option<f64> {
        self.climate
            .as_ref()?
            .iter()
            .find(|d| d.month == month && d.day == day)
            .map(|d| d.t_k[hour % 24])
    }

    /// The climate file's mean dry bulb at each hour [K], when the request names one.
    pub(crate) fn climate_average_k(&self) -> Option<[f64; 24]> {
        self.climate.as_deref().map(average_day)
    }

    /// The currency the room's days are priced in, when they are.
    pub(crate) fn currency(&self) -> Option<&str> {
        self.priced.as_ref().map(|(t, _)| t.currency.as_str())
    }

    /// The planned day (see [`DAY_VARIANTS`]) with the panels' conductance and the
    /// evaporator's capacity scaled (the compressor draws what it did): its kWh, its cost on
    /// the priced day type when there is one, and the warmest room air [K].
    pub(crate) fn planned_day(
        &self,
        ambient_k: &[f64; 24],
        envelope_scale: f64,
        capacity_scale: f64,
    ) -> Result<(f64, Option<f64>, f64), String> {
        let mut room = self.room.clone();
        room.ua_kitchen_w_k *= envelope_scale;
        let mut duties = self.plant.duties(ambient_k)?;
        for d in &mut duties {
            d.capacity_w *= capacity_scale;
        }
        let run = crate::kitchen_appliance::with_cx(SEED, |cx| {
            day(
                &room,
                self.kitchen,
                &self.rr,
                &duties,
                "as_planned",
                self.step_s,
                cx,
            )
        })?;
        let cost = self
            .priced
            .as_ref()
            .map(|(t, d)| t.energy_cost(d, &run.kw, self.step_s));
        Ok((run.kwh, cost, run.peak_k))
    }

    /// The gasket gap [m^2] that lets `extra_w` into the room at its set point: the gasket
    /// leak's exchange through a slit over the door's height.
    pub(crate) fn gap_area_m2(&self, extra_w: f64) -> Result<f64, String> {
        let d = self.room.door;
        let per_m2 = exchange_w(
            self.kitchen,
            d,
            self.room.setpoint_k,
            1.0 / d.height_m,
            d.height_m,
            1.0,
        )?;
        Ok(if per_m2 > 0.0 { extra_w / per_m2 } else { 0.0 })
    }

    /// The evaporator's capacity at each hour of the planned day [W]: at the kitchen air for an
    /// indoor or rated condenser, at the climate file's mean day for an outdoor one.
    ///
    /// # Errors
    /// An outdoor condenser without a climate file, or the cycle refuses an ambient.
    pub(crate) fn planned_capacity_w(&self) -> Result<[f64; 24], String> {
        let ambient = self.planned_ambient_k()?;
        Ok(self.plant.duties(&ambient)?.map(|d| d.capacity_w))
    }

    /// The air at the condenser each hour of the day a run reports [K].
    ///
    /// # Errors
    /// An outdoor condenser without a climate file.
    pub(crate) fn planned_ambient_k(&self) -> Result<[f64; 24], String> {
        if matches!(self.plant.machine, Machine::Rated { .. }) || !self.rr.refrigeration.outdoor {
            Ok([self.kitchen.t_k; 24])
        } else {
            Ok(self
                .climate_average_k()
                .ok_or("an outdoor condenser needs operation.cold_rooms.climate")?)
        }
    }

    /// The heat the refrigeration delivers over what its cycle or rating says, as the request has it.
    pub(crate) fn capacity_fraction(&self) -> f64 {
        self.plant.delivered
    }

    /// The room air's relative humidity.
    pub(crate) fn interior_rh(&self) -> f64 {
        self.room.door.interior_rh
    }

    /// The room air at `t_k`, `dt_s` later in the planned day (door openings through the
    /// room's curtain, defrost, fans and the thermostat, as the `as_planned` day runs them)
    /// with `extra_w` more heat into it [K]. `capacity_w` is [`Self::planned_capacity_w`].
    ///
    /// # Errors
    /// The door model refuses the state.
    pub(crate) fn planned_step(
        &self,
        capacity_w: &[f64; 24],
        t_k: f64,
        time_of_day_s: f64,
        extra_w: f64,
        dt_s: f64,
    ) -> Result<f64, String> {
        let g = gains(
            &self.room,
            self.kitchen,
            &self.rr,
            t_k,
            time_of_day_s,
            Some(self.room.door.curtain_transmission),
            false,
        )?;
        let band = self.rr.refrigeration.band_k;
        let cap = if g.defrost { 0.0 } else { capacity_w[g.hour] };
        let lo = self.room.setpoint_k - 0.5 * band;
        Ok(thermostat(
            t_k,
            g.gain_w + extra_w,
            cap,
            self.room.c_j_k,
            lo,
            band,
            dt_s,
        )
        .0)
    }
}

/// What every cold-room result takes as given.
const ASSUMPTIONS: [&str; 7] = [
    "The room air, shelving, coil and panel skins are one well-mixed node; a walk-in's floor \
     sees the slab through the panel R-value, a reach-in's floor sees the kitchen air.",
    "Door and gasket infiltration count their sensible, latent and frost parts (Gosney-Olama, \
     doorway factor 1, as the steady walk-in screen); in an outage the moisture is taken to \
     condense on the room's cold surfaces.",
    "In an outage the refrigeration and its fans stop and the kitchen air stays at the \
     assembly's ambient; products start at the set point.",
    "Unpackaged products trade moisture with the room air at the door's interior humidity, which \
     stays at the request's value; only the heat they convect warms or cools the air.",
    "The door-discipline day is the second of two identical days; product mass, which only damps \
     the room's swing, is not in it.",
    "A year is 365 of the priced day.",
    "A null minute count means the temperature did not reach the hold limit within the horizon.",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kitchen_food::ClosureFamily;

    const CHICKEN: &str = include_str!(
        "../../../data/matdb/kitchen-v1/foods/chicken-breast-skinless/constitutive.tsv"
    );

    fn kitchen() -> Kitchen {
        Kitchen {
            t_k: 295.15,
            rh: 0.48,
            p_pa: 101_325.0,
            slab_k: 291.15,
        }
    }

    fn door() -> Door {
        Door {
            width_m: 0.965,
            height_m: 2.3,
            open_seconds: 12.0,
            curtain_transmission: 1.0,
            cfd_duration_closure: false,
            interior_rh: 0.85,
        }
    }

    fn room(ua: f64) -> Room {
        Room {
            id: "cooler".to_owned(),
            kind: "walk-in",
            fixture_id: "cooler".to_owned(),
            setpoint_k: 276.15,
            rated_capacity_w: 4_200.0,
            ua_kitchen_w_k: ua,
            ua_slab_w_k: 0.25 * ua,
            c_j_k: 250_000.0,
            door: door(),
        }
    }

    fn chicken(mass_kg: f64) -> Product {
        Product {
            class: "poultry".to_owned(),
            food: FoodSpec {
                card: FoodCard::parse("chicken-breast-skinless", CHICKEN).expect("card"),
                family: ClosureFamily::Muscle,
                geometry: FoodGeometry::Slab {
                    thickness_m: 0.04,
                    area_m2: 0.03,
                    both_faces: true,
                },
                n_cells: 4,
            },
            mass_kg,
            value_per_kg: 7.5,
            packaging_r: Some(0.05),
        }
    }

    fn request(openings: f64, products: Vec<Product>) -> RoomRequest {
        RoomRequest {
            measured: MeasuredRoom::NONE,
            box_spec: None,
            door: Some(door()),
            structure_j_k: 200_000.0,
            still_air_h: 5.0,
            hold_limit_k: 278.15,
            openings_by_hour: [openings; 24],
            strip_curtain_transmission: 0.2,
            gasket_leak_area_m2: 0.002,
            refrigeration: Refrigeration {
                outdoor: false,
                frosting: false,
                band_k: 1.5,
                evaporator_fan_w: 150.0,
                condenser_fan_w: 250.0,
                defrost: Defrost {
                    starts_h: vec![0.0, 6.0, 12.0, 18.0],
                    minutes: 30.0,
                    heater_w: 0.0,
                    to_box: 0.0,
                },
                plant: PlantSpec::Rated { cop: 2.0 },
            },
            products,
        }
    }

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        crate::kitchen_appliance::with_cx(SEED, f)
    }

    #[test]
    fn a_sealed_perfectly_insulated_room_does_not_drift() {
        let rr = request(0.0, vec![chicken(100.0)]);
        let room = room(0.0);
        let run = with_cx(|cx| outage(&room, kitchen(), &rr, 18.0, 6.0 * HOUR_S, 300.0, true, cx))
            .expect("outage");
        assert!(run.air_s.is_none() && run.core_s[0].is_none() && run.warmest_s[0].is_none());
        let mut body = FoodBody::new(&rr.products[0].food, room.setpoint_k, 100.0).expect("body");
        let surface = Surface::Contact {
            t_k: room.setpoint_k,
            h_c_w_m2_k: product_h(&rr, &rr.products[0]),
        };
        let h0 = body.enthalpy_j();
        let mut heat = 0.0;
        with_cx(|cx| {
            for _ in 0..72 {
                heat += body
                    .step(300.0, Boundary::all(surface, 101_325.0), cx)
                    .expect("step")
                    .heat_in_j;
            }
        });
        println!(
            "case=no-drift core_k={:.9} heat_in_j={heat:.3e} enthalpy_change_j={:.3e} \
             water_out_kg={:.3e}",
            body.core_k(),
            body.enthalpy_j() - h0,
            body.water_out_kg()
        );
        // Held at its own temperature the product neither warms nor cools. What moves is the
        // raw meat's purge, a few ppm of its water seeping out over the six hours (carrying its
        // formation enthalpy with it), and its pores settling: micro-kelvins on 100 kg.
        assert!(
            (body.core_k() - room.setpoint_k).abs() < 1e-3,
            "{}",
            body.core_k()
        );
        assert!(heat.abs() < 100.0, "{heat} J into 100 kg");
        assert!(
            body.water_out_kg() < 1e-5 * 100.0,
            "{} kg",
            body.water_out_kg()
        );
    }

    #[test]
    fn hold_time_grows_with_product_mass_and_shrinks_with_openings() {
        let room = room(17.5);
        let run = |mass: f64, doors: bool| {
            let rr = request(20.0, vec![chicken(mass)]);
            with_cx(|cx| outage(&room, kitchen(), &rr, 18.0, 24.0 * HOUR_S, 300.0, doors, cx))
                .expect("outage")
        };
        let (light, heavy, open) = (run(60.0, false), run(240.0, false), run(60.0, true));
        let air = |r: &OutageRun| r.air_s.expect("air crosses") / 60.0;
        let core = |r: &OutageRun| r.core_s[0].expect("core crosses") / 60.0;
        println!(
            "case=mass air_min {:.1} -> {:.1} core_min {:.1} -> {:.1}; with openings air_min \
             {:.1} core_min {:.1}; closures {:.2e} {:.2e} {:.2e}",
            air(&light),
            air(&heavy),
            core(&light),
            core(&heavy),
            air(&open),
            core(&open),
            light.closure,
            heavy.closure,
            open.closure
        );
        assert!(air(&heavy) > air(&light) && core(&heavy) > core(&light));
        assert!(air(&open) < air(&light) && core(&open) < core(&light));
        for r in [&light, &heavy, &open] {
            assert!(r.closure < 1e-3, "energy closure {}", r.closure);
            assert!(r.warmest_s[0].expect("warmest") <= r.core_s[0].expect("core") + 1e-9);
        }
    }

    #[test]
    fn a_curtain_cuts_infiltration_and_the_day_it_costs() {
        let k = kitchen();
        let d = door();
        let bare = exchange_w(k, d, 276.15, d.width_m, d.height_m, 1.0).expect("bare");
        let strip = exchange_w(k, d, 276.15, d.width_m, d.height_m, 0.2).expect("strip");
        assert!(
            bare > 0.0 && (strip - 0.2 * bare).abs() < 1e-6 * bare,
            "{bare} {strip}"
        );
        let room = room(17.5);
        let rr = request(20.0, Vec::new());
        let duties = [Duty {
            capacity_w: 4_200.0,
            compressor_w: 2_100.0,
            rejection_w: 6_300.0,
            cop: 2.0,
            ..Duty::default()
        }; 24];
        let kwh =
            |v: &str| with_cx(|cx| day(&room, k, &rr, &duties, v, 60.0, cx).expect("day").kwh);
        let (shut, without, with, leak, planned) = (
            kwh("doors_shut"),
            kwh("without_curtain"),
            kwh("with_strip_curtain"),
            kwh("gasket_leak"),
            kwh("as_planned"),
        );
        println!(
            "case=curtain door_w bare={bare:.1} strip={strip:.1}; kwh/day shut={shut:.3} \
             without={without:.3} with={with:.3} planned={planned:.3} leak={leak:.3}"
        );
        assert!(shut < with && with < without && planned < leak);
    }

    #[test]
    fn the_thermostat_balances_heat_and_holds_its_band() {
        let (c, lo, band, dt) = (250_000.0, 275.4, 1.5, 600.0);
        for &(t, gain, cap) in &[
            (276.15, 1_000.0, 4_200.0),
            (276.15, 9_000.0, 4_200.0),
            (274.0, -50.0, 4_200.0),
            (276.15, 1_000.0, 0.0),
        ] {
            let (t1, q) = thermostat(t, gain, cap, c, lo, band, dt);
            assert!(
                (c * (t1 - t) - (gain - q) * dt).abs() < 1e-6 * c,
                "{t} {gain} {cap}"
            );
            assert!((0.0..=cap).contains(&q));
        }
        let mut t = 276.15;
        for _ in 0..200 {
            t = thermostat(t, 1_000.0, 4_200.0, c, lo, band, dt).0;
        }
        assert!((t - (lo + band * 1_000.0 / 4_200.0)).abs() < 1e-6, "{t}");
    }

    #[test]
    fn runs_are_deterministic() {
        let room = room(17.5);
        let rr = request(20.0, vec![chicken(80.0)]);
        let go = || {
            with_cx(|cx| outage(&room, kitchen(), &rr, 18.0, 4.0 * HOUR_S, 300.0, true, cx))
                .expect("outage")
        };
        let (a, b) = (go(), go());
        assert_eq!(a.air_s.map(f64::to_bits), b.air_s.map(f64::to_bits));
        assert_eq!(
            a.core_s
                .iter()
                .map(|x| x.map(f64::to_bits))
                .collect::<Vec<_>>(),
            b.core_s
                .iter()
                .map(|x| x.map(f64::to_bits))
                .collect::<Vec<_>>()
        );
        assert_eq!(a.closure.to_bits(), b.closure.to_bits());
    }

    #[test]
    fn defrost_windows_wrap_midnight_and_species_names_parse() {
        let d = Defrost {
            starts_h: vec![23.5],
            minutes: 60.0,
            heater_w: 0.0,
            to_box: 0.0,
        };
        assert!(d.on(23.75 * HOUR_S) && d.on(0.25 * HOUR_S) && !d.on(0.5 * HOUR_S));
        assert!(species("R448A", "p").is_ok());
        let err = species("R22", "p").unwrap_err();
        assert!(err.contains("R290") && err.contains("R744"), "{err}");
    }
}
