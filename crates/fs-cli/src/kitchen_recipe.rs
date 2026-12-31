//! A recipe from prep to plate (bead `frankensim-rc-1109-root-3gc12.29.42`): the kitchen file's
//! own gestures, run on its own batches.
//!
//! A kitchen file already says what is cooked (`batches`) and what is done to it (`gestures`).
//! With `operation.recipe` in the request, `kitchen-run` follows the named batches through the
//! gestures, each gesture opening the next step. One food body ([`crate::kitchen_food`]) goes
//! from step to step with its temperature, water and oil as the step before left them; each step
//! is run by the model of the appliance the food is in ([`crate::kitchen_appliance`]) or, between
//! appliances, by still room air. A step no model here runs is refused by name.
//!
//! What runs: `CutOrComminute` on raw food, `LoadVessel`, `TransferStation`, `SetCavity` on a
//! fryer or a dry oven, and the doors of a holding cabinet. A fixture that heats or cools needs
//! an entry in `operation.recipe.models`, in the form of `operation.schedule.models`; on a
//! passive one (a table, a rack) food stands in the room's air. Fryers and ovens are cold and off
//! until their first `SetCavity`; a holding cabinet has no gesture of its own and runs at its
//! model's set point from time zero, so the file's clock is also its warm-up.
//!
//! When a gesture happens: at its `AtTime`; a `TimerElapsed` delay after another gesture is done;
//! or when food passes a `TemperatureThreshold` (its coldest point going up, its warmest going
//! down) or its surface a `MoistureActivityThreshold`. A threshold is watched from the end of the
//! gesture before it in the file, and one not reached within its `timeout_s` refuses the recipe.
//!
//! Dough rises wherever it stands: its yeast works in every step at the temperature it has there
//! (`fs-porous`), so proofing is a step in a warm cabinet, and an oven kills the yeast by itself.
//!
//! The books: every step reports the food's mass and enthalpy at both ends, the heat, vapour and
//! oil that crossed its surface, and what does not add up; the whole chain is summed the same
//! way. The appliances' own first-law residuals stand beside them.

use std::collections::BTreeMap;
use std::path::Path;

use fs_airflow::opening::MoistAirState;
use fs_convection::CorrelationId;
use fs_exec::Cx;
use fs_porous::solver1d::saturation_vapor_pressure_water_pa;
use fs_scenario::kitchen::{
    CulinaryGesture, CulinaryGestureKind, FixtureInstance, GestureTrigger, HeatingSourceKind,
    JsonValue, KitchenAssembly,
};

use crate::kitchen_appliance::{
    DayAppliance, FRY_DRAIN_S, FryerRun, HoldingCabinet, Oven, OvenMode, OvenSpec, natural_h,
    oven_food_surface, with_cx,
};
use crate::kitchen_cooling::air_props;
use crate::kitchen_delivery::{Piece, food_rad_h};
use crate::kitchen_food::{
    Boundary, ClosureFamily, FoodBody, FoodCard, FoodGeometry, FoodSpec, FoodStep, Surface,
    find_food_card,
};
use crate::kitchen_ops::{Session, parse_model, req, str_in, whole_in};
use crate::kitchen_run::{field, num, num_in, obj_of, object, round3, strings, text};

/// Basis of every number of the section: no measured chain of steps grades it.
pub(crate) const BASIS_RECIPE: &str = "ungraded; one food body carried through the gestures, each step run by the model of the \
     appliance the food is in; no measured chain of steps to hold it against";
/// What a baked dough prints beside its numbers.
const BREAD_GAP: &str = "bread bakes late and dries too much here: the middle of an 810 g loaf in a 200 C oven was \
     measured at 97-99 C after about 25 min and computes 95 C after 29; after 40 min it had lost 8.9 % of its \
     weight and computes 13 % (frankensim-vnvos)";
/// Seed of the deterministic execution context.
const SEED: u64 = 42;
/// Longest step [s], and the longest while a fryer is among the models: fries of 9.5 mm fried for
/// 180 s lose 47.3 % of their water in 0.5 s steps, 48.0 % in 1 s, 49.7 % in 2 s, 52.9 % in 5 s
/// and, wrongly, 35 % in 30 s.
const STEP_S: f64 = 10.0;
const FRYER_STEP_S: f64 = 2.0;
/// Slack on the clock [s].
const TICK_S: f64 = 1.0e-9;
/// Longest recipe [s].
const LONGEST_S: f64 = 48.0 * 3_600.0;
/// What the numbers leave out, printed with them.
const LIMITS: [&str; 8] = [
    "the frying time of fries does not yet match the standard fryer test, ASTM F1361 (frankensim-ndz3w)",
    "pieces lie apart, each with its whole surface in the air or oil; fries in a heap keep their heat and their steam longer",
    "pans, baskets and racks take no heat, and the food changes neither the room's air nor its humidity",
    "a holding cabinet's air moves past the food by natural convection alone; its blower's speed is not in its model",
    "cutting takes no work, loses no juice and no trimmings",
    "a square stick is run as the round bar of the same section, which has 11 % less surface",
    "food that rises or shrinks keeps the outside area it started with in the air's heat transfer",
    "initial_aw is not read: the food card's own sorption curve gives the water activity",
];

// ---------------------------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------------------------

/// What a piece looks like; its thickness comes from the batch or the cut.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape {
    /// A bar of square section, run as the round bar of the same section.
    Stick,
    /// A round bar, its thickness the diameter.
    Cylinder,
    /// A flat piece, both faces open.
    Slab,
    /// A ball, its thickness the diameter.
    Sphere,
    /// A round loaf or bun lying flat: a flattened spheroid, its thickness the height and its
    /// width what the volume needs.
    Loaf,
}

impl Shape {
    fn parse(m: &BTreeMap<String, JsonValue>, key: &str, p: &str) -> Result<Self, String> {
        match str_in(m, key, p)? {
            "stick" => Ok(Self::Stick),
            "cylinder" => Ok(Self::Cylinder),
            "slab" => Ok(Self::Slab),
            "sphere" => Ok(Self::Sphere),
            "loaf" => Ok(Self::Loaf),
            other => Err(format!(
                "{p}.{key} {other:?} is not stick, cylinder, slab, sphere or loaf"
            )),
        }
    }

    /// The piece `thickness_m` thick when `count` of them share `volume_m3`.
    fn piece(self, thickness_m: f64, volume_m3: f64, count: f64, p: &str) -> Result<Piece, String> {
        let t = thickness_m;
        let each_m3 = volume_m3 / count;
        let longer = |length: f64| {
            if length >= t * (1.0 - 1.0e-9) {
                return Ok(length);
            }
            Err(format!(
                "{p}: {count} pieces {:.1} mm thick would be only {:.1} mm long; more pieces than \
                 the batch holds, or another shape",
                t * 1e3,
                length * 1e3
            ))
        };
        let round = |radius_m: f64| -> Result<Piece, String> {
            let length_m = longer(each_m3 / (std::f64::consts::PI * radius_m * radius_m))?;
            Ok(Piece {
                geometry: FoodGeometry::Cylinder { radius_m, length_m },
                slab_face_m: None,
                volume_m3: each_m3,
            })
        };
        match self {
            Self::Stick => round(t / std::f64::consts::PI.sqrt()),
            Self::Cylinder => round(0.5 * t),
            Self::Slab => {
                let area_m2 = each_m3 / t;
                let side = longer(area_m2.sqrt())?;
                Ok(Piece {
                    geometry: FoodGeometry::Slab {
                        thickness_m: t,
                        area_m2,
                        both_faces: true,
                    },
                    slab_face_m: Some([side, side]),
                    volume_m3: each_m3,
                })
            }
            Self::Sphere => {
                let radius_m = 0.5 * t;
                let ball = 4.0 / 3.0 * std::f64::consts::PI * radius_m.powi(3);
                if (each_m3 / ball - 1.0).abs() > 0.1 {
                    return Err(format!(
                        "{p}: {count} balls {:.1} mm across hold {:.0} % of the batch's volume",
                        t * 1e3,
                        100.0 * ball / each_m3
                    ));
                }
                Ok(Piece {
                    geometry: FoodGeometry::Sphere { radius_m },
                    slab_face_m: None,
                    volume_m3: ball,
                })
            }
            Self::Loaf => {
                // V = (4/3) pi (t/2) b^2, b the half width.
                let half_width = (1.5 * each_m3 / (std::f64::consts::PI * t)).sqrt();
                let aspect = 0.5 * t / half_width;
                if !(0.2..=1.0).contains(&aspect) {
                    return Err(format!(
                        "{p}: {count} loaves {:.1} mm high would be {:.0} mm across; a loaf here is \
                         between as high as wide and a fifth of that",
                        t * 1e3,
                        2e3 * half_width
                    ));
                }
                Ok(Piece {
                    geometry: FoodGeometry::Spheroid {
                        radius_m: (0.5 * t * half_width * half_width).cbrt(),
                        aspect,
                    },
                    slab_face_m: None,
                    volume_m3: each_m3,
                })
            }
        }
    }
}

/// A batch the recipe follows, as it starts.
struct Food {
    batch_id: String,
    card_id: String,
    card: FoodCard,
    family: ClosureFamily,
    cells: usize,
    rho_kg_m3: f64,
    mass_kg: f64,
    start_k: f64,
    piece: Piece,
    pieces: f64,
    cut_shape: Option<Shape>,
}

impl Food {
    fn body(&self, piece: Piece) -> Result<FoodBody, String> {
        FoodBody::new(
            &FoodSpec {
                card: self.card.clone(),
                family: self.family,
                geometry: piece.geometry,
                n_cells: self.cells,
            },
            self.start_k,
            self.mass_kg,
        )
        .map_err(|e| format!("batch {}: {e}", self.batch_id))
    }
}

fn parse_foods(v: &JsonValue, assembly: &KitchenAssembly, dir: &Path) -> Result<Vec<Food>, String> {
    let p = "operation.recipe.batches";
    let named = obj_of(v, p)?;
    if named.is_empty() {
        return Err(format!("{p} names no batch to follow"));
    }
    let mut foods = Vec::new();
    for (id, entry) in named {
        let p = format!("{p}.{id}");
        let batch = assembly
            .batches
            .iter()
            .find(|b| b.batch_id == *id)
            .ok_or_else(|| format!("{p}: the kitchen has no batch {id:?}"))?;
        let m = obj_of(entry, &p)?;
        let card_id = batch
            .food_pack_id
            .strip_prefix("kitchen-food-")
            .unwrap_or(&batch.food_pack_id);
        let (_, source) = find_food_card(dir, card_id).map_err(|e| format!("{p}: {e}"))?;
        let card = FoodCard::parse(card_id, &source).map_err(|e| format!("{p}: {e}"))?;
        let rho_kg_m3 = card
            .get("proximate", "rho_ref_20c")
            .map_err(|e| format!("{p}: {e}"))?;
        let pieces = whole_in(m, "pieces", &p, 1.0, 1.0e6)?;
        let piece = Shape::parse(m, "shape", &p)?.piece(
            batch.thickness_mm / 1e3,
            batch.mass_kg / rho_kg_m3,
            pieces,
            &p,
        )?;
        let cut_shape = match field(m, "cut_shape") {
            Some(_) => Some(Shape::parse(m, "cut_shape", &p)?),
            None => None,
        };
        foods.push(Food {
            batch_id: id.clone(),
            card_id: card_id.to_owned(),
            card,
            family: ClosureFamily::parse(str_in(m, "family", &p)?)
                .map_err(|e| format!("{p}: {e}"))?,
            cells: whole_in(m, "cells", &p, 2.0, 200.0)? as usize,
            rho_kg_m3,
            mass_kg: batch.mass_kg,
            start_k: batch.initial_temp_k,
            piece,
            pieces,
            cut_shape,
        });
    }
    Ok(foods)
}

// ---------------------------------------------------------------------------------------------
// The appliances
// ---------------------------------------------------------------------------------------------

/// The room's air.
#[derive(Clone, Copy)]
struct Room {
    t_k: f64,
    rh: f64,
    p_pa: f64,
}

enum Machine {
    Fryer {
        run: Box<FryerRun>,
        setpoint_k: f64,
    },
    Oven {
        spec: Box<OvenSpec>,
        oven: Oven,
        /// `None` until its first `SetCavity`.
        setpoint_k: Option<f64>,
        /// Water vapour pressure its vent keeps in the cavity [Pa].
        vapour_pa: f64,
    },
    Cabinet {
        cabinet: Box<HoldingCabinet>,
        setpoint_k: f64,
        rh_set: Option<f64>,
        air: MoistAirState,
        door_open: f64,
    },
}

struct Station {
    fixture_id: String,
    machine: Machine,
    electric_j: f64,
    /// Heat its food took from it [J].
    food_j: f64,
    /// Worst first-law residual of a step, or of a fryer's whole run.
    residual: f64,
}

impl Station {
    fn new(fixture_id: &str, appliance: DayAppliance, room: Room, p: &str) -> Result<Self, String> {
        let machine = match appliance {
            DayAppliance::Fryer(spec) => Machine::Fryer {
                setpoint_k: spec.setpoint_k,
                run: Box::new(FryerRun::new(&spec, room.t_k, room.p_pa)?),
            },
            DayAppliance::Oven { spec, room_rh, .. } => Machine::Oven {
                oven: Oven::new(&spec, room.t_k, room.p_pa)?,
                spec: Box::new(spec),
                setpoint_k: None,
                vapour_pa: room_rh * saturation_vapor_pressure_water_pa(room.t_k),
            },
            DayAppliance::Cabinet {
                spec,
                setpoint_k,
                rh_set,
                room_rh,
            } => {
                let air = MoistAirState::new(room.t_k, room_rh);
                Machine::Cabinet {
                    cabinet: Box::new(HoldingCabinet::new(&spec, air, room.p_pa)?),
                    setpoint_k,
                    rh_set,
                    air,
                    door_open: 0.0,
                }
            }
            _ => {
                return Err(format!(
                    "{p}: a recipe runs food in a fryer, an oven or a cabinet; no solver here \
                     takes a batch through this kind of model"
                ));
            }
        };
        Ok(Self {
            fixture_id: fixture_id.to_owned(),
            machine,
            electric_j: 0.0,
            food_j: 0.0,
            residual: 0.0,
        })
    }

    const fn kind(&self) -> &'static str {
        match self.machine {
            Machine::Fryer { .. } => "fryer",
            Machine::Oven { .. } => "oven",
            Machine::Cabinet { .. } => "cabinet",
        }
    }

    /// Obey a `SetCavity`.
    fn set_cavity(&mut self, to_k: f64, rh: f64, fan: f64, room: Room) -> Result<(), String> {
        let id = &self.fixture_id;
        match &mut self.machine {
            Machine::Fryer { run, setpoint_k } => {
                if rh != 0.0 || fan != 0.0 {
                    return Err(format!(
                        "a fryer has neither steam nor a fan: rh_fraction and fan_speed_fraction \
                         must be 0 on {id}"
                    ));
                }
                *setpoint_k = to_k;
                run.switch(true);
            }
            Machine::Oven {
                spec, setpoint_k, ..
            } => {
                if rh != 0.0 {
                    return Err(format!(
                        "rh_fraction {rh} on {id}: the oven model here bakes in vented dry heat, \
                         and nothing here holds a humidity in its cavity; set 0"
                    ));
                }
                if fan != 1.0 {
                    return Err(format!(
                        "fan_speed_fraction {fan} on {id}: the oven's coefficient was measured \
                         with its fan at full speed, and no fan law scales it; set 1"
                    ));
                }
                if to_k <= room.t_k + spec.differential_k || to_k > 600.0 {
                    return Err(format!(
                        "oven set point {to_k} K on {id} must lie more than the thermostat's \
                         differential above the room and at most 600 K"
                    ));
                }
                spec.check_liner(to_k)?;
                *setpoint_k = Some(to_k);
            }
            Machine::Cabinet { .. } => {
                return Err(format!(
                    "{id} is a holding cabinet, which no cavity class names: it runs at its \
                     model's setpoint_k from time zero"
                ));
            }
        }
        Ok(())
    }

    /// Set how far the door stands open.
    fn door(&mut self, open: f64) -> Result<(), String> {
        let Machine::Cabinet { door_open, .. } = &mut self.machine else {
            return Err(format!(
                "the door of {}: a recipe opens a holding cabinet's doors only; food in an oven \
                 with its door open has no model here",
                self.fixture_id
            ));
        };
        *door_open = open;
        Ok(())
    }

    /// Step the appliance and the food in it by `dt`. A fryer's food lives in the fryer.
    fn step(
        &mut self,
        dt: f64,
        inside: &mut [&mut Batch<'_>],
        room: Room,
        cx: &Cx<'_>,
    ) -> Result<(), String> {
        let id = &self.fixture_id;
        let said = |e: String| format!("{id}: {e}");
        match &mut self.machine {
            Machine::Fryer { run, setpoint_k } => {
                run.step(dt, *setpoint_k, cx).map_err(said)?;
            }
            Machine::Oven {
                spec,
                oven,
                setpoint_k,
                vapour_pa,
            } => {
                let cavity_k = oven.cavity_k();
                let mut area_m2 = 0.0;
                for b in inside.iter_mut() {
                    area_m2 += b.body()?.outer_area_m2();
                }
                let mut food_j = 0.0;
                for b in inside.iter_mut() {
                    let geometry = b.piece.geometry;
                    let surface = oven_food_surface(
                        spec,
                        OvenMode::Convection,
                        geometry,
                        (b.body()?.surface_k(), cavity_k),
                        area_m2,
                        *vapour_pa,
                        room.p_pa,
                    )?;
                    food_j += b.advance(dt, surface, room.p_pa, cx)?.heat_in_j;
                }
                let target = setpoint_k.unwrap_or(f64::NEG_INFINITY);
                let st = oven
                    .step(
                        OvenMode::Convection,
                        dt,
                        target,
                        room.t_k,
                        food_j,
                        0.0,
                        0.0,
                        false,
                    )
                    .map_err(said)?;
                self.electric_j += st.electric_j;
                self.food_j += food_j;
                self.residual = self.residual.max(st.defect_rel);
            }
            Machine::Cabinet {
                cabinet,
                setpoint_k,
                rh_set,
                air,
                door_open,
            } => {
                let st = cabinet
                    .step(dt, *setpoint_k, *air, *door_open, *rh_set)
                    .map_err(said)?;
                self.electric_j += (st.element_w + st.humidity_w) * dt;
                self.residual = self.residual.max(st.defect_rel);
                for b in inside.iter_mut() {
                    let (t_k, rh) = (cabinet.inside_k(), cabinet.rh()?.min(1.0));
                    let surface = b.still_air(t_k, rh, room.p_pa)?;
                    let fs = b.advance(dt, surface, room.p_pa, cx)?;
                    self.food_j += fs.heat_in_j;
                    cabinet
                        .take_from_food(-fs.heat_in_j, fs.water_out_kg)
                        .map_err(said)?;
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// The food
// ---------------------------------------------------------------------------------------------

/// Where a batch is.
#[derive(Debug, Clone, PartialEq)]
enum Place {
    /// Untouched: as the file declares it until its first gesture.
    Waiting,
    /// In the room's air: on the board, a table, a rack or its way.
    Room(String),
    /// In the station of this index.
    Station(usize),
}

/// The food at one moment.
#[derive(Clone, Copy)]
struct Look {
    mass_kg: f64,
    enthalpy_j: f64,
    core_k: f64,
    mean_k: f64,
    coldest_k: f64,
    surface_k: f64,
    water_kg: f64,
    /// Volume over the volume of the raw piece: a dough's rise.
    volume_ratio: f64,
    crust_mm: f64,
    /// `None` for a card without a glass transition.
    crisp_k: Option<f64>,
}

impl Look {
    fn at(b: &FoodBody) -> Self {
        Self {
            mass_kg: b.mass_kg(),
            enthalpy_j: b.enthalpy_j(),
            core_k: b.core_k(),
            mean_k: b.volume_mean_k(),
            coldest_k: b.coldest_k(),
            surface_k: b.surface_k(),
            water_kg: b.water_kg(),
            volume_ratio: b.state().volume_ratio(),
            crust_mm: b.crust_mm(),
            crisp_k: b.crust_crispness_margin_k().ok(),
        }
    }

    fn report(&self) -> JsonValue {
        object(vec![
            ("mass_kg", num(round6(self.mass_kg))),
            ("water_kg", num(round6(self.water_kg))),
            ("enthalpy_kj", num(round3(self.enthalpy_j / 1e3))),
            ("core_k", num(round3(self.core_k))),
            ("mean_k", num(round3(self.mean_k))),
            ("coldest_k", num(round3(self.coldest_k))),
            ("surface_k", num(round3(self.surface_k))),
            ("volume_ratio", num(round3(self.volume_ratio))),
            ("crust_mm", num(round3(self.crust_mm))),
            (
                "crisp_margin_k",
                self.crisp_k.map_or(JsonValue::Null, |k| num(round3(k))),
            ),
        ])
    }
}

/// What crossed the food's surface.
#[derive(Clone, Copy, Default)]
struct Crossed {
    heat_j: f64,
    /// Heat in and heat out added up, not netted [J].
    gross_heat_j: f64,
    stream_j: f64,
    /// Everything but oil that left: water, air out of the pores, and from dough carbon dioxide
    /// and alcohol [kg].
    vapour_out_kg: f64,
    oil_in_kg: f64,
}

impl Crossed {
    fn add(&mut self, st: &FoodStep) {
        self.heat_j += st.heat_in_j;
        self.gross_heat_j += st.heat_in_j.abs();
        self.stream_j += st.stream_enthalpy_in_j;
        self.vapour_out_kg += st.water_out_kg + st.gas_out_kg;
        self.oil_in_kg += st.oil_in_kg;
    }

    fn plus(&mut self, other: &Self) {
        self.heat_j += other.heat_j;
        self.gross_heat_j += other.gross_heat_j;
        self.stream_j += other.stream_j;
        self.vapour_out_kg += other.vapour_out_kg;
        self.oil_in_kg += other.oil_in_kg;
    }

    /// What is missing between `from` and `to`: of the mass, over the mass at the start, and of
    /// the energy, over the heat that crossed (at least a joule).
    fn residuals(&self, from: &Look, to: &Look) -> (f64, f64) {
        let mass = (to.mass_kg - from.mass_kg) - self.oil_in_kg + self.vapour_out_kg;
        let energy = (to.enthalpy_j - from.enthalpy_j) - self.heat_j - self.stream_j;
        (
            mass.abs() / from.mass_kg,
            energy.abs() / self.gross_heat_j.max(1.0),
        )
    }
}

struct Step {
    what: String,
    from_s: f64,
    to_s: f64,
    before: Look,
    after: Look,
    crossed: Crossed,
}

struct Batch<'a> {
    food: &'a Food,
    vessel_id: String,
    piece: Piece,
    pieces: f64,
    /// `None` while a fryer holds it.
    body: Option<FoodBody>,
    place: Place,
    /// The step under way: when it began, the food then, and what crossed since.
    began: (f64, Look),
    crossed: Crossed,
    /// The food has already been stepped to this time (the drain after a lift) [s].
    ahead_to_s: f64,
    /// Oil left on the surface after the drain, outside the body's books [kg].
    film_kg: f64,
    /// It is dough and has been in an oven.
    baked_dough: bool,
    steps: Vec<Step>,
    /// The last gesture that touches it or waits for it, and when that was done.
    last: usize,
    served_s: Option<f64>,
}

impl<'a> Batch<'a> {
    fn new(food: &'a Food, vessel_id: &str, last: usize) -> Result<Self, String> {
        let body = food.body(food.piece)?;
        let look = Look::at(&body);
        Ok(Self {
            food,
            vessel_id: vessel_id.to_owned(),
            piece: food.piece,
            pieces: food.pieces,
            body: Some(body),
            place: Place::Waiting,
            began: (0.0, look),
            crossed: Crossed::default(),
            ahead_to_s: 0.0,
            film_kg: 0.0,
            baked_dough: false,
            steps: Vec::new(),
            last,
            served_s: None,
        })
    }

    fn body(&mut self) -> Result<&mut FoodBody, String> {
        self.body
            .as_mut()
            .ok_or_else(|| format!("batch {} is in the oil", self.food.batch_id))
    }

    fn advance(
        &mut self,
        dt: f64,
        surface: Surface,
        p_pa: f64,
        cx: &Cx<'_>,
    ) -> Result<FoodStep, String> {
        let id = &self.food.batch_id;
        let st = self
            .body
            .as_mut()
            .ok_or_else(|| format!("batch {id} is in the oil"))?
            .step(dt, Boundary::all(surface, p_pa), cx)
            .map_err(|e| format!("batch {id}: {e}"))?;
        self.crossed.add(&st);
        Ok(st)
    }

    /// Still air at `t_k` and `rh` around a piece, and surroundings at the same temperature. A
    /// loaf takes the film of the ball of its volume, as food in an oven does.
    fn still_air(&mut self, t_k: f64, rh: f64, p_pa: f64) -> Result<Surface, String> {
        let surface_k = self.body()?.surface_k();
        let h_conv = if let FoodGeometry::Sphere { radius_m }
        | FoodGeometry::Spheroid { radius_m, .. } = self.piece.geometry
        {
            let (k, pr, _, buoyancy) = air_props(0.5 * (surface_k + t_k), p_pa)?;
            let d = 2.0 * radius_m;
            let ra = buoyancy * (surface_k - t_k).abs() * d.powi(3);
            // The ball law is printed for Pr >= 0.7, air's rounded value. The air around food just
            // out of the oven has 0.69, where reading the law at 0.7 changes its result by 0.2 %.
            let pr = if (0.68..0.7).contains(&pr) { 0.7 } else { pr };
            natural_h(&[CorrelationId::ChurchillSphere], ra, pr, k, d)?.unwrap_or(2.0 * k / d)
        } else {
            self.piece.natural_h(surface_k, t_k, p_pa)?
        };
        Ok(Surface::AirWithRadiation {
            t_k,
            rh,
            h_conv_w_m2_k: h_conv,
            h_rad_w_m2_k: food_rad_h(surface_k, t_k),
        })
    }

    /// End the step under way at `t` as `what` and begin the next. A step in which no time
    /// passed is not one.
    fn close(&mut self, t: f64, what: String) -> Result<(), String> {
        let look = Look::at(self.body()?);
        let crossed = std::mem::take(&mut self.crossed);
        if t > self.began.0 + TICK_S {
            self.steps.push(Step {
                what,
                from_s: self.began.0,
                to_s: t,
                before: self.began.1,
                after: look,
                crossed,
            });
        }
        self.began = (t, look);
        Ok(())
    }

    /// Touched for the first time at `t`: from now on it is in the room.
    fn start(&mut self, t: f64) {
        if self.place == Place::Waiting {
            self.began.0 = t;
            self.ahead_to_s = t;
            self.place = Place::Room("standing in the kitchen".to_owned());
        }
    }

    /// Cut the raw batch into `count` pieces `thickness_m` thick at `t`.
    fn cut(&mut self, t: f64, thickness_m: f64, count: f64) -> Result<(), String> {
        let id = &self.food.batch_id;
        if self.place != Place::Waiting {
            return Err(format!(
                "batch {id} was already cut or cooked: cutting it again needs its temperature and \
                 water laid out over the new pieces, which no model here does"
            ));
        }
        let p = format!("operation.recipe.batches.{id}");
        let shape = self.food.cut_shape.ok_or_else(|| {
            format!("{p}.cut_shape is required: the kitchen file cuts this batch")
        })?;
        if thickness_m > thickness_of(&self.piece) * (1.0 + 1.0e-9) {
            return Err(format!(
                "batch {id}: pieces {:.1} mm thick cannot be cut from food {:.1} mm thick",
                thickness_m * 1e3,
                thickness_of(&self.piece) * 1e3
            ));
        }
        self.piece = shape.piece(
            thickness_m,
            self.food.mass_kg / self.food.rho_kg_m3,
            count,
            &p,
        )?;
        self.pieces = count;
        let before = self.began.1;
        let body = self.food.body(self.piece)?;
        let after = Look::at(&body);
        self.body = Some(body);
        self.start(t);
        self.steps.push(Step {
            what: format!("cut into {count} pieces"),
            from_s: t,
            to_s: t,
            before,
            after,
            crossed: Crossed::default(),
        });
        self.began = (t, after);
        Ok(())
    }
}

/// The thickness a piece was given [m]: a stick's side is not kept, so its round bar's diameter;
/// a loaf's height.
fn thickness_of(piece: &Piece) -> f64 {
    match piece.geometry {
        FoodGeometry::Slab { thickness_m, .. } => thickness_m,
        FoodGeometry::Cylinder { radius_m, .. } | FoodGeometry::Sphere { radius_m } => {
            2.0 * radius_m
        }
        FoodGeometry::Spheroid { radius_m, aspect } => 2.0 * radius_m * (aspect * aspect).cbrt(),
    }
}

// ---------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------

/// A gesture's progress.
#[derive(Clone, Copy, PartialEq)]
enum Progress {
    Pending,
    /// Under way until this time [s].
    Until(f64, f64),
    /// Begun and done [s].
    Done(f64, f64),
}

struct Kitchen<'a> {
    assembly: &'a KitchenAssembly,
    room: Room,
    stations: Vec<Station>,
    batches: Vec<Batch<'a>>,
    progress: Vec<Progress>,
    /// The followed batch each gesture acts on.
    acts_on: Vec<Option<usize>>,
    /// Gestures that touch nothing the recipe follows.
    skipped: Vec<String>,
    t: f64,
}

fn at_gesture(g: &CulinaryGesture, e: &str) -> String {
    format!("gesture {}: {e}", g.gesture_id)
}

/// The batch every gesture acts on, by the vessel it is in, read down the file.
fn follow(assembly: &KitchenAssembly, foods: &[Food]) -> Result<Vec<Option<usize>>, String> {
    let mut vessel_of: Vec<String> = foods
        .iter()
        .map(|f| {
            assembly
                .batches
                .iter()
                .find(|b| b.batch_id == f.batch_id)
                .map_or_else(String::new, |b| b.vessel_id.clone())
        })
        .collect();
    let of_batch = |id: &str| foods.iter().position(|f| f.batch_id == id);
    let mut out = Vec::with_capacity(assembly.gestures.len());
    for g in &assembly.gestures {
        let in_vessel = |v: &str, vessel_of: &[String]| vessel_of.iter().position(|x| x == v);
        out.push(match &g.kind {
            CulinaryGestureKind::LoadVessel {
                vessel_id,
                batch_id: Some(batch),
                ..
            } => {
                let b = of_batch(batch);
                if let Some(b) = b {
                    vessel_of[b].clone_from(vessel_id);
                }
                b
            }
            CulinaryGestureKind::LoadVessel { vessel_id, .. }
            | CulinaryGestureKind::TransferStation { vessel_id, .. }
            | CulinaryGestureKind::Stir { vessel_id, .. }
            | CulinaryGestureKind::HoldInCarrier { vessel_id, .. } => {
                in_vessel(vessel_id, &vessel_of)
            }
            CulinaryGestureKind::PourStream {
                source_vessel_id,
                target_vessel_id,
                ..
            } => in_vessel(source_vessel_id, &vessel_of)
                .or_else(|| in_vessel(target_vessel_id, &vessel_of)),
            CulinaryGestureKind::Flip { batch_id, .. }
            | CulinaryGestureKind::CutOrComminute { batch_id, .. } => of_batch(batch_id),
            CulinaryGestureKind::SetBurner { .. }
            | CulinaryGestureKind::SetCavity { .. }
            | CulinaryGestureKind::OpenDoor { .. }
            | CulinaryGestureKind::CloseDoor { .. } => None,
        });
        for (i, v) in vessel_of.iter().enumerate() {
            if let Some(j) = vessel_of[..i].iter().position(|x| x == v) {
                return Err(at_gesture(
                    g,
                    &format!(
                        "batches {} and {} are both in vessel {v}; mixed food has no model here",
                        foods[j].batch_id, foods[i].batch_id
                    ),
                ));
            }
        }
    }
    Ok(out)
}

impl<'a> Kitchen<'a> {
    fn new(
        assembly: &'a KitchenAssembly,
        foods: &'a [Food],
        stations: Vec<Station>,
        room: Room,
    ) -> Result<Self, String> {
        let gestures = &assembly.gestures;
        let acts_on = follow(assembly, foods)?;
        let mut timed = 0.0_f64;
        for (i, g) in gestures.iter().enumerate() {
            match &g.trigger {
                GestureTrigger::AtTime { time_s } => {
                    if *time_s < timed {
                        return Err(at_gesture(
                            g,
                            &format!(
                                "it is due at {time_s} s, before the gesture above it at {timed} \
                                 s; a recipe reads down the file, so put them in order"
                            ),
                        ));
                    }
                    timed = *time_s;
                }
                GestureTrigger::TimerElapsed {
                    after_gesture_id, ..
                } => {
                    if !gestures[..i]
                        .iter()
                        .any(|x| x.gesture_id == *after_gesture_id)
                    {
                        return Err(at_gesture(
                            g,
                            &format!("it waits for {after_gesture_id:?}, which is not above it"),
                        ));
                    }
                }
                GestureTrigger::TemperatureThreshold { .. }
                | GestureTrigger::MoistureActivityThreshold { .. } => {}
            }
        }
        let mut batches = Vec::new();
        for (b, food) in foods.iter().enumerate() {
            let waits = |g: &CulinaryGesture| match &g.trigger {
                GestureTrigger::TemperatureThreshold { target_id, .. }
                | GestureTrigger::MoistureActivityThreshold { target_id, .. } => {
                    *target_id == food.batch_id
                }
                _ => false,
            };
            let last = (0..gestures.len())
                .rev()
                .find(|&i| acts_on[i] == Some(b) || waits(&gestures[i]))
                .ok_or_else(|| {
                    format!(
                        "operation.recipe.batches.{0}: no gesture of the kitchen touches {0}",
                        food.batch_id
                    )
                })?;
            let vessel = assembly
                .batches
                .iter()
                .find(|x| x.batch_id == food.batch_id)
                .map_or("", |x| x.vessel_id.as_str());
            batches.push(Batch::new(food, vessel, last)?);
        }
        Ok(Self {
            assembly,
            room,
            stations,
            batches,
            progress: vec![Progress::Pending; gestures.len()],
            acts_on,
            skipped: Vec::new(),
            t: 0.0,
        })
    }

    fn fixture(&self, id: &str) -> Result<&'a FixtureInstance, String> {
        self.assembly
            .fixtures
            .iter()
            .find(|f| f.fixture_id == id)
            .ok_or_else(|| format!("the kitchen has no fixture {id:?}"))
    }

    fn station(&self, fixture_id: &str) -> Option<usize> {
        self.stations
            .iter()
            .position(|s| s.fixture_id == fixture_id)
    }

    fn done(&self, i: usize) -> Option<f64> {
        match self.progress[i] {
            Progress::Done(_, end) => Some(end),
            _ => None,
        }
    }

    /// The food a threshold watches: a batch, or the batch in a vessel.
    fn watched(&self, id: &str) -> Result<&FoodBody, String> {
        let b = self
            .batches
            .iter()
            .find(|b| b.food.batch_id == id || b.vessel_id == id)
            .ok_or_else(|| {
                format!("it watches {id:?}, which is no batch of operation.recipe.batches")
            })?;
        match (&b.body, &b.place) {
            (Some(body), _) => Ok(body),
            (None, Place::Station(s)) => match &self.stations[*s].machine {
                Machine::Fryer { run, .. } => run.body(self.load(b)),
                _ => None,
            }
            .ok_or_else(|| format!("batch {} is lost", b.food.batch_id)),
            _ => Err(format!("batch {} is lost", b.food.batch_id)),
        }
    }

    /// The number a fryer knows `b` by.
    fn load(&self, b: &Batch<'_>) -> usize {
        self.batches
            .iter()
            .position(|x| x.food.batch_id == b.food.batch_id)
            .unwrap_or(usize::MAX)
    }

    /// Whether gesture `i` is due now.
    fn due(&self, i: usize) -> Result<bool, String> {
        let g = &self.assembly.gestures[i];
        let armed = if i == 0 { Some(0.0) } else { self.done(i - 1) };
        let late = |since: f64, timeout_s: f64, found: String| {
            if self.t >= since + timeout_s - TICK_S {
                return Err(at_gesture(
                    g,
                    &format!("not reached within its {timeout_s} s: {found}"),
                ));
            }
            Ok(false)
        };
        match &g.trigger {
            GestureTrigger::AtTime { time_s } => Ok(self.t >= time_s - TICK_S),
            GestureTrigger::TimerElapsed {
                after_gesture_id,
                delay_s,
            } => Ok(self
                .assembly
                .gestures
                .iter()
                .position(|x| x.gesture_id == *after_gesture_id)
                .and_then(|j| self.done(j))
                .is_some_and(|end| self.t >= end + delay_s - TICK_S)),
            GestureTrigger::TemperatureThreshold {
                target_id,
                threshold_k,
                rising,
                timeout_s,
            } => {
                let Some(since) = armed else {
                    return Ok(false);
                };
                let body = self.watched(target_id).map_err(|e| at_gesture(g, &e))?;
                let (name, k) = if *rising {
                    ("coldest", body.coldest_k())
                } else {
                    ("warmest", body.warmest_k())
                };
                if (*rising && k >= *threshold_k) || (!*rising && k <= *threshold_k) {
                    return Ok(true);
                }
                late(
                    since,
                    *timeout_s,
                    format!("the {name} point of {target_id} is at {k:.2} K, not {threshold_k} K"),
                )
            }
            GestureTrigger::MoistureActivityThreshold {
                target_id,
                threshold_aw,
                falling,
                timeout_s,
            } => {
                let Some(since) = armed else {
                    return Ok(false);
                };
                let body = self.watched(target_id).map_err(|e| at_gesture(g, &e))?;
                let aw = body.surface_water_activity();
                if (*falling && aw <= *threshold_aw) || (!*falling && aw >= *threshold_aw) {
                    return Ok(true);
                }
                late(
                    since,
                    *timeout_s,
                    format!(
                        "the surface of {target_id} is at a water activity of {aw:.3}, not \
                         {threshold_aw}"
                    ),
                )
            }
        }
    }

    /// Take batch `b` out of where it is, at `t`. Out of the oil it hangs for [`FRY_DRAIN_S`].
    fn take(&mut self, b: usize, cx: &Cx<'_>) -> Result<(), String> {
        let t = self.t;
        let batch = &mut self.batches[b];
        batch.start(t);
        match batch.place.clone() {
            Place::Waiting => {}
            Place::Room(what) => batch.close(t, what)?,
            Place::Station(s) => {
                let station = &mut self.stations[s];
                if let Machine::Fryer { run, .. } = &mut station.machine {
                    let lifted = run.lift(b, cx)?.ok_or_else(|| {
                        format!("batch {} is not in the oil", batch.food.batch_id)
                    })?;
                    let a = &lifted.account;
                    batch.crossed = Crossed {
                        heat_j: a.heat_in_j,
                        gross_heat_j: a.heat_in_j.abs(),
                        stream_j: a.stream_enthalpy_in_j,
                        vapour_out_kg: a.water_out_kg + a.gas_out_kg,
                        oil_in_kg: a.oil_in_kg,
                    };
                    station.food_j += a.heat_in_j;
                    batch.film_kg += a.oil_film_kg;
                    batch.body = Some(lifted.body);
                    batch.ahead_to_s = t + FRY_DRAIN_S;
                    batch.close(
                        t + FRY_DRAIN_S,
                        format!("in {}, then drained", station.fixture_id),
                    )?;
                } else {
                    batch.close(t, format!("in {}", station.fixture_id))?;
                }
            }
        }
        Ok(())
    }

    /// Put batch `b` into fixture `id` now.
    fn put(&mut self, b: usize, id: &str) -> Result<(), String> {
        let batch = &mut self.batches[b];
        if let Some(s) = self.stations.iter().position(|s| s.fixture_id == id) {
            if let Machine::Fryer { run, .. } = &mut self.stations[s].machine {
                let body = batch.body.take().ok_or_else(|| {
                    format!("batch {} is already in the oil", batch.food.batch_id)
                })?;
                run.drop_body(b, body)?;
            }
            batch.baked_dough |= batch.food.family == ClosureFamily::Dough
                && matches!(self.stations[s].machine, Machine::Oven { .. });
            batch.place = Place::Station(s);
            return Ok(());
        }
        let fx = self.fixture(id)?;
        if fx.heating_source != HeatingSourceKind::PassiveInsulated {
            return Err(format!(
                "{id} is heated or cooled by {:?} and operation.recipe.models has no model of it: \
                 a fryer, an oven or a cabinet",
                fx.heating_source
            ));
        }
        self.batches[b].place = Place::Room(format!("on {id}"));
        Ok(())
    }

    /// Begin gesture `i`; returns when it is done.
    fn begin(&mut self, i: usize, cx: &Cx<'_>) -> Result<f64, String> {
        let gesture = &self.assembly.gestures[i];
        let t = self.t;
        let on = self.acts_on[i];
        if let Some(b) = on {
            let batch = &self.batches[b];
            let busy = self.assembly.gestures.iter().enumerate().find(|(j, _)| {
                self.acts_on[*j] == on && matches!(self.progress[*j], Progress::Until(..))
            });
            if let Some((_, g)) = busy {
                return Err(format!(
                    "batch {} is still busy with {}",
                    batch.food.batch_id, g.gesture_id
                ));
            }
        }
        match (&gesture.kind, on) {
            (
                CulinaryGestureKind::CutOrComminute {
                    piece_thickness_mm,
                    piece_count,
                    ..
                },
                Some(b),
            ) => {
                self.batches[b].cut(t, piece_thickness_mm / 1e3, f64::from(*piece_count))?;
            }
            (
                CulinaryGestureKind::LoadVessel {
                    vessel_id,
                    fixture_id,
                    ..
                },
                Some(b),
            ) => {
                if let Place::Station(s) = self.batches[b].place {
                    return Err(format!(
                        "batch {} is in {}: take it out with a TransferStation, which says how \
                         long it is on its way",
                        self.batches[b].food.batch_id, self.stations[s].fixture_id
                    ));
                }
                self.take(b, cx)?;
                self.batches[b].vessel_id.clone_from(vessel_id);
                self.put(b, fixture_id)?;
            }
            (
                CulinaryGestureKind::TransferStation {
                    from_fixture_id,
                    to_fixture_id,
                    transfer_duration_s,
                    ..
                },
                Some(b),
            ) => {
                if let Place::Station(s) = self.batches[b].place {
                    let station = &self.stations[s];
                    if station.fixture_id != *from_fixture_id {
                        return Err(format!(
                            "batch {} is in {}, not in {from_fixture_id}",
                            self.batches[b].food.batch_id, station.fixture_id
                        ));
                    }
                    if matches!(station.machine, Machine::Fryer { .. })
                        && *transfer_duration_s < FRY_DRAIN_S
                    {
                        return Err(format!(
                            "a transfer out of the oil takes at least the {FRY_DRAIN_S} s the \
                             basket hangs to drain, not {transfer_duration_s} s"
                        ));
                    }
                }
                self.take(b, cx)?;
                self.batches[b].place = Place::Room(format!("on its way to {to_fixture_id}"));
                return Ok(t + transfer_duration_s);
            }
            (
                CulinaryGestureKind::SetCavity {
                    fixture_id,
                    setpoint_k,
                    rh_fraction,
                    fan_speed_fraction,
                    ..
                },
                _,
            ) => match self.station(fixture_id) {
                Some(s) => self.stations[s].set_cavity(
                    *setpoint_k,
                    *rh_fraction,
                    *fan_speed_fraction,
                    self.room,
                )?,
                None => self.skipped.push(gesture.gesture_id.clone()),
            },
            (CulinaryGestureKind::OpenDoor { fixture_id, .. }, _)
            | (CulinaryGestureKind::CloseDoor { fixture_id }, _) => {
                let open = match &gesture.kind {
                    CulinaryGestureKind::OpenDoor { open_fraction, .. } => *open_fraction,
                    _ => 0.0,
                };
                match self.station(fixture_id) {
                    Some(s) => self.stations[s].door(open)?,
                    None => self.skipped.push(gesture.gesture_id.clone()),
                }
            }
            (kind, Some(b)) => {
                let (op, missing) = match kind {
                    CulinaryGestureKind::Flip { .. } => (
                        "Flip",
                        "a piece here has the same surroundings on both sides, so it has no side \
                         to turn",
                    ),
                    CulinaryGestureKind::Stir { .. } => {
                        ("Stir", "a food body that mixes is missing")
                    }
                    CulinaryGestureKind::PourStream { .. } => {
                        ("PourStream", "a food body that splits or flows is missing")
                    }
                    CulinaryGestureKind::HoldInCarrier { .. } => (
                        "HoldInCarrier",
                        "a carrier that takes food as an earlier step left it is missing \
                         (kitchen-delivery packs food it has fried itself)",
                    ),
                    _ => ("this", "a solver is missing"),
                };
                return Err(format!(
                    "{op} on batch {}: {missing}",
                    self.batches[b].food.batch_id
                ));
            }
            (_, None) => self.skipped.push(gesture.gesture_id.clone()),
        }
        Ok(t)
    }

    /// End gesture `i` at `t`: what was on its way arrives, and food whose last gesture this was
    /// is served.
    fn end(&mut self, i: usize, began: f64) -> Result<(), String> {
        let t = self.t;
        if let (Some(b), CulinaryGestureKind::TransferStation { to_fixture_id, .. }) =
            (self.acts_on[i], &self.assembly.gestures[i].kind)
        {
            let what = format!("on its way to {to_fixture_id}");
            self.batches[b].close(t, what)?;
            self.put(b, to_fixture_id)?;
        }
        self.progress[i] = Progress::Done(began, t);
        for b in 0..self.batches.len() {
            let batch = &mut self.batches[b];
            if batch.last != i {
                continue;
            }
            match batch.place.clone() {
                Place::Station(s) => {
                    return Err(format!(
                        "batch {} ends in {}: add the gesture that takes it out, which is when it \
                         is served",
                        batch.food.batch_id, self.stations[s].fixture_id
                    ));
                }
                Place::Room(what) => batch.close(t, what)?,
                Place::Waiting => {}
            }
            batch.served_s = Some(t);
        }
        Ok(())
    }

    /// Everything due now, in the file's order, until nothing more is.
    fn act(&mut self, cx: &Cx<'_>) -> Result<(), String> {
        loop {
            let mut moved = false;
            for i in 0..self.progress.len() {
                let g = &self.assembly.gestures[i];
                match self.progress[i] {
                    Progress::Pending if self.due(i)? => {
                        let until = self.begin(i, cx).map_err(|e| at_gesture(g, &e))?;
                        self.progress[i] = Progress::Until(self.t, until);
                        moved = true;
                    }
                    _ => {}
                }
                if let Progress::Until(began, until) = self.progress[i]
                    && self.t >= until - TICK_S
                {
                    self.end(i, began).map_err(|e| at_gesture(g, &e))?;
                    moved = true;
                }
            }
            if !moved {
                return Ok(());
            }
        }
    }

    /// The next time something is certain to happen.
    fn next_event_s(&self) -> f64 {
        let mut next = f64::INFINITY;
        for (i, g) in self.assembly.gestures.iter().enumerate() {
            let at = match (self.progress[i], &g.trigger) {
                (Progress::Done(..), _) => continue,
                (Progress::Until(_, until), _) => until,
                (Progress::Pending, GestureTrigger::AtTime { time_s }) => *time_s,
                (
                    Progress::Pending,
                    GestureTrigger::TimerElapsed {
                        after_gesture_id,
                        delay_s,
                    },
                ) => self
                    .assembly
                    .gestures
                    .iter()
                    .position(|x| x.gesture_id == *after_gesture_id)
                    .and_then(|j| self.done(j))
                    .map_or(f64::INFINITY, |end| end + delay_s),
                // Watched at the end of every step.
                (Progress::Pending, _) => continue,
            };
            next = next.min(at);
        }
        for b in self.batches.iter().filter(|b| b.served_s.is_none()) {
            if b.ahead_to_s > self.t + TICK_S {
                next = next.min(b.ahead_to_s);
            }
        }
        next
    }

    fn step(&mut self, dt: f64, cx: &Cx<'_>) -> Result<(), String> {
        let (t, room) = (self.t, self.room);
        for (s, station) in self.stations.iter_mut().enumerate() {
            let mut inside: Vec<&mut Batch<'_>> = self
                .batches
                .iter_mut()
                .filter(|b| b.place == Place::Station(s))
                .collect();
            station.step(dt, &mut inside, room, cx)?;
        }
        for b in &mut self.batches {
            if matches!(b.place, Place::Room(_))
                && b.served_s.is_none()
                && b.ahead_to_s <= t + TICK_S
            {
                let air = b.still_air(room.t_k, room.rh, room.p_pa)?;
                b.advance(dt, air, room.p_pa, cx)?;
            }
        }
        self.t += dt;
        Ok(())
    }

    fn run(&mut self, step_s: f64, cx: &Cx<'_>) -> Result<(), String> {
        loop {
            self.act(cx)?;
            if self
                .progress
                .iter()
                .all(|p| matches!(p, Progress::Done(..)))
            {
                return Ok(());
            }
            if self.t >= LONGEST_S {
                return Err(format!(
                    "the recipe is still running after {:.0} h",
                    LONGEST_S / 3_600.0
                ));
            }
            // Steps end on the grid of `step_s`, so an event off it changes no other step's.
            let grid = ((self.t / step_s + 1.0e-6).floor() + 1.0) * step_s;
            let end = grid.min(self.next_event_s());
            self.step((end - self.t).max(TICK_S), cx)?;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------------------------

fn round6(v: f64) -> f64 {
    (v * 1.0e6).round() / 1.0e6
}

/// Three significant digits, for a residual.
fn small(v: f64) -> JsonValue {
    num(format!("{v:.2e}").parse().unwrap_or(v))
}

fn crossed_report(c: &Crossed) -> Vec<(&'static str, JsonValue)> {
    vec![
        ("heat_in_kj", num(round3(c.heat_j / 1e3))),
        ("vapour_out_kg", num(round6(c.vapour_out_kg))),
        ("oil_in_kg", num(round6(c.oil_in_kg))),
    ]
}

fn batch_report(b: &Batch<'_>) -> Result<JsonValue, String> {
    let (Some(first), Some(last), Some(served_s)) = (b.steps.first(), b.steps.last(), b.served_s)
    else {
        return Err(format!(
            "operation.recipe: batch {}: nothing happens to it in the kitchen's gestures",
            b.food.batch_id
        ));
    };
    let mut total = Crossed::default();
    let steps = b
        .steps
        .iter()
        .map(|s| {
            total.plus(&s.crossed);
            let (mass, energy) = s.crossed.residuals(&s.before, &s.after);
            let mut row = vec![
                ("step", text(&s.what)),
                ("from_s", num(round3(s.from_s))),
                ("to_s", num(round3(s.to_s))),
                ("before", s.before.report()),
                ("after", s.after.report()),
                ("mass_residual_rel", small(mass)),
                ("energy_residual_rel", small(energy)),
            ];
            row.extend(crossed_report(&s.crossed));
            object(row)
        })
        .collect();
    let (mass, energy) = total.residuals(&first.before, &last.after);
    let mut chain = crossed_report(&total);
    chain.push(("mass_residual_rel", small(mass)));
    chain.push(("energy_residual_rel", small(energy)));
    let end = &last.after;
    let start = &first.before;
    Ok(object(vec![
        ("batch_id", text(&b.food.batch_id)),
        ("food", text(&b.food.card_id)),
        ("pieces", num(b.pieces)),
        ("basis", text(BASIS_RECIPE)),
        (
            "known_gap",
            if b.baked_dough {
                text(BREAD_GAP)
            } else {
                JsonValue::Null
            },
        ),
        ("steps", JsonValue::Array(steps)),
        ("chain", object(chain)),
        (
            "served",
            object(vec![
                ("at_s", num(round3(served_s))),
                ("took_s", num(round3(served_s - first.from_s))),
                ("core_k", num(round3(end.core_k))),
                ("mean_k", num(round3(end.mean_k))),
                ("coldest_k", num(round3(end.coldest_k))),
                ("surface_k", num(round3(end.surface_k))),
                // The oil left on the surface is eaten too.
                ("weight_kg", num(round6(end.mass_kg + b.film_kg))),
                ("surface_oil_kg", num(round6(b.film_kg))),
                (
                    "yield_fraction",
                    num(round6((end.mass_kg + b.film_kg) / start.mass_kg)),
                ),
                (
                    "water_lost_fraction",
                    num(round6(1.0 - end.water_kg / start.water_kg)),
                ),
                (
                    "crisp_margin_k",
                    end.crisp_k.map_or(JsonValue::Null, |k| num(round3(k))),
                ),
            ]),
        ),
    ]))
}

fn station_report(s: Station) -> Result<JsonValue, String> {
    let kind = s.kind();
    let (mut electric_j, mut residual) = (s.electric_j, s.residual);
    if let Machine::Fryer { run, .. } = s.machine {
        let trace = run.finish()?;
        let mut from_s = 0.0;
        for (to_s, w) in trace.t_s.iter().zip(&trace.electric_w) {
            electric_j += w * (to_s - from_s);
            from_s = *to_s;
        }
        residual = trace.totals.energy_residual_rel;
    }
    Ok(object(vec![
        ("fixture_id", text(&s.fixture_id)),
        ("kind", text(kind)),
        ("electric_kwh", num(round3(electric_j / 3.6e6))),
        ("heat_to_food_kwh", num(round3(s.food_j / 3.6e6))),
        ("energy_residual_rel", small(residual)),
    ]))
}

/// The report's `recipe` section, when the request has `operation.recipe`.
///
/// # Errors
/// A malformed recipe, a step no model here runs, a threshold not reached in its time, or a
/// model that refuses a state.
pub(crate) fn section(
    operation: Option<&JsonValue>,
    assembly: &KitchenAssembly,
    dir: &Path,
    session: &mut Session<'_>,
) -> Result<Option<JsonValue>, String> {
    let Some(JsonValue::Object(op)) = operation else {
        return Ok(None);
    };
    let Some(v) = field(op, "recipe") else {
        return Ok(None);
    };
    let p = "operation.recipe";
    let m = obj_of(v, p)?;
    let step_s = num_in(m, "step_s", p, 0.05, STEP_S)?;
    let foods = parse_foods(req(m, "batches", p)?, assembly, dir)?;
    let room = Room {
        t_k: assembly.ambient.t_amb_k,
        rh: assembly.ambient.rh_amb,
        p_pa: assembly.ambient.barometric_pressure_pa,
    };
    let mut stations = Vec::new();
    if let Some(models) = field(m, "models") {
        let mp = format!("{p}.models");
        for (id, entry) in obj_of(models, &mp)? {
            let ep = format!("{mp}.{id}");
            let fx = assembly
                .fixtures
                .iter()
                .find(|f| f.fixture_id == *id)
                .ok_or_else(|| format!("{ep}: the kitchen has no fixture {id:?}"))?;
            let model = parse_model(&ep, id, entry, fx, session)?;
            if matches!(model.appliance, DayAppliance::Fryer(_)) && step_s > FRYER_STEP_S {
                return Err(format!(
                    "{p}.step_s must be at most {FRYER_STEP_S} with a fryer among the models: longer \
                     steps misjudge how fast the food boils"
                ));
            }
            if model.units != 1.0 {
                return Err(format!(
                    "{ep}.units must be 1: a recipe follows the food through one unit"
                ));
            }
            stations.push(Station::new(id, model.appliance, room, &ep)?);
        }
    }
    let mut kitchen =
        Kitchen::new(assembly, &foods, stations, room).map_err(|e| format!("{p}: {e}"))?;
    with_cx(SEED, |cx| kitchen.run(step_s, cx)).map_err(|e| format!("{p}: {e}"))?;

    let batches = kitchen
        .batches
        .iter()
        .map(batch_report)
        .collect::<Result<Vec<_>, _>>()?;
    let gestures = assembly
        .gestures
        .iter()
        .zip(&kitchen.progress)
        .map(|(gesture, progress)| {
            let (began, done) = match *progress {
                Progress::Done(a, b) | Progress::Until(a, b) => (a, b),
                Progress::Pending => (0.0, 0.0),
            };
            object(vec![
                ("gesture_id", text(&gesture.gesture_id)),
                ("at_s", num(round3(began))),
                ("done_s", num(round3(done))),
            ])
        })
        .collect();
    let skipped = strings(kitchen.skipped.iter().map(String::as_str));
    let took_s = kitchen.t;
    let appliances = kitchen
        .stations
        .into_iter()
        .map(station_report)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(object(vec![
        ("basis", text(BASIS_RECIPE)),
        ("step_s", num(step_s)),
        ("took_s", num(round3(took_s))),
        ("batches", JsonValue::Array(batches)),
        ("gestures", JsonValue::Array(gestures)),
        ("gestures_without_followed_food", skipped),
        ("appliances", JsonValue::Array(appliances)),
        ("limits", strings(LIMITS)),
    ])))
}
