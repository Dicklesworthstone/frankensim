//! A floor of reciprocating slats that walks a load off itself.
//!
//! The slats lie side by side in three interleaved groups. Each group is bolted
//! to its own double-acting cylinder, and one pump feeds all three through a
//! relief valve. Check valves let the groups draw back under the load one after
//! another. A switching valve then sends all three forward together. The cycle
//! is KEITH's: a third of the floor cannot drag the load back while the other
//! two thirds hold it, and the whole floor carries it.
//!
//! Everything between the parts is dry friction: load on slats, slats on their
//! bearings, load on the side walls. Each step solves the friction forces, the
//! oil pressure and the velocities together, with velocities at the end of the
//! step, so sticking needs no regularised slope. The oil has the stiffness of
//! its bulk modulus.
//!
//! How far the load moves per cycle, its speed, the pressure in each phase and
//! whether the drive stalls are therefore results.
//!
//! The load is one rigid block that rests evenly on all the slats and loses
//! what passes the end of the floor. One coefficient serves for sticking and
//! sliding. Cylinders whose oil is shut in hold still. Only the unloading
//! direction is modelled.

use core::fmt;

/// Slat groups, each with its own cylinder.
pub const SLAT_GROUPS: usize = 3;

const GRAVITY_M_S2: f64 = 9.806_65;
/// Longest admitted step [s]. A stroke lasts seconds.
const MAX_STEP_S: f64 = 0.02;
/// Largest change of any velocity in the last sweep of a solved step [m/s].
const SETTLED_M_S: f64 = 1.0e-10;
const MAX_SWEEPS: usize = 20_000;
/// Less load than this on the floor counts as none [m].
const LAST_OF_LOAD_M: f64 = 1.0e-3;

/// The floor and its drive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlatFloorCard {
    /// Moving mass of one group: slats, cross-drive and rod [kg].
    pub group_mass_kg: f64,
    /// Friction coefficient of each group on the bearings under it.
    pub bearing_friction: [f64; SLAT_GROUPS],
    /// Friction coefficient of the load on the slats.
    pub load_friction: f64,
    /// Travel of each cylinder [m].
    pub stroke_m: f64,
    /// Piston area that draws a group back under the load [m^2].
    pub draw_area_m2: f64,
    /// Piston area that carries a group forward with the load [m^2].
    pub carry_area_m2: f64,
    /// Oil delivered by the pump [m^3/s].
    pub pump_flow_m3_s: f64,
    /// Pressure at which the relief valve opens [Pa].
    pub relief_pressure_pa: f64,
    /// Oil between the pump and the pistons [m^3].
    pub oil_volume_m3: f64,
    /// Bulk modulus of that oil [Pa].
    pub oil_bulk_modulus_pa: f64,
}

/// The load as it stands between the walls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlatFloorLoad {
    /// Bulk density [kg/m^3].
    pub density_kg_m3: f64,
    /// Length along the floor [m].
    pub length_m: f64,
    /// Width between the side walls [m].
    pub width_m: f64,
    /// Height [m].
    pub height_m: f64,
    /// Horizontal stress on the walls as a fraction of the vertical stress.
    pub lateral_ratio: f64,
    /// Friction coefficient of the load on the walls.
    pub wall_friction: f64,
}

/// What the valves are doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlatPhase {
    /// One group draws back under the load. The others hold it.
    Draw(usize),
    /// All groups go forward together.
    Carry,
}

/// The floor at the end of a step. Forward is the way the load leaves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlatFloorReading {
    /// How far each group is drawn back from the forward end of its stroke [m].
    pub drawn_m: [f64; SLAT_GROUPS],
    /// Forward velocity of each group [m/s].
    pub group_m_s: [f64; SLAT_GROUPS],
    /// How far the load has moved forward [m].
    pub carried_m: f64,
    /// Forward velocity of the load [m/s].
    pub load_m_s: f64,
    /// Load still on the floor [kg].
    pub load_kg: f64,
    /// Oil pressure at the working pistons [Pa].
    pub pressure_pa: f64,
    /// What the valves do next.
    pub phase: SlatPhase,
}

/// Where the pump's work has gone since the start [J].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SlatFloorWork {
    /// Delivered by the pump.
    pub pump_j: f64,
    /// Heat in the bearings under the slats.
    pub bearing_j: f64,
    /// Heat where slats slip under the load.
    pub slip_j: f64,
    /// Heat where the load rubs the walls.
    pub wall_j: f64,
    /// Heat in the oil that went over the relief valve.
    pub relief_j: f64,
}

/// Typed refusal of a floor, a load or a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlatFloorError {
    /// A property of the floor or drive is outside its physical range.
    InvalidCard(&'static str),
    /// A property of the load is outside its physical range.
    InvalidLoad(&'static str),
    /// The step is not positive, or too long to resolve a stroke.
    InvalidStep,
    /// The friction forces did not settle. The state is unchanged.
    Unsettled,
}

impl fmt::Display for SlatFloorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCard(what) => write!(f, "slat floor refused: {what}"),
            Self::InvalidLoad(what) => write!(f, "load refused: {what}"),
            Self::InvalidStep => write!(f, "step must lie in (0, {MAX_STEP_S}] s"),
            Self::Unsettled => write!(f, "friction did not settle within {MAX_SWEEPS} sweeps"),
        }
    }
}

impl std::error::Error for SlatFloorError {}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn coefficient(value: f64) -> bool {
    value.is_finite() && (0.0..=2.0).contains(&value)
}

impl SlatFloorCard {
    /// Check every property against its physical range.
    pub fn validate(&self) -> Result<(), SlatFloorError> {
        use SlatFloorError::InvalidCard;
        for (value, what) in [
            (self.group_mass_kg, "group mass must be positive"),
            (self.stroke_m, "stroke must be positive"),
            (self.draw_area_m2, "draw area must be positive"),
            (self.carry_area_m2, "carry area must be positive"),
            (self.pump_flow_m3_s, "pump flow must be positive"),
            (self.relief_pressure_pa, "relief pressure must be positive"),
            (self.oil_volume_m3, "oil volume must be positive"),
            (self.oil_bulk_modulus_pa, "bulk modulus must be positive"),
        ] {
            if !positive(value) {
                return Err(InvalidCard(what));
            }
        }
        if !coefficient(self.load_friction)
            || !self.bearing_friction.iter().copied().all(coefficient)
        {
            return Err(InvalidCard("friction coefficients must lie in [0, 2]"));
        }
        Ok(())
    }
}

impl SlatFloorLoad {
    /// Check every property against its physical range.
    pub fn validate(&self) -> Result<(), SlatFloorError> {
        use SlatFloorError::InvalidLoad;
        for (value, what) in [
            (self.density_kg_m3, "density must be positive"),
            (self.length_m, "length must be positive"),
            (self.width_m, "width must be positive"),
            (self.height_m, "height must be positive"),
        ] {
            if !positive(value) {
                return Err(InvalidLoad(what));
            }
        }
        if !self.lateral_ratio.is_finite() || !(0.0..=1.0).contains(&self.lateral_ratio) {
            return Err(InvalidLoad("lateral stress ratio must lie in [0, 1]"));
        }
        if !coefficient(self.wall_friction) {
            return Err(InvalidLoad("wall friction must lie in [0, 2]"));
        }
        Ok(())
    }

    /// Friction both walls can put up, as a fraction of the load's weight. The
    /// horizontal stress grows with depth, so each wall carries half of
    /// `ratio * weight density * height^2` per metre.
    #[must_use]
    pub fn wall_share(&self) -> f64 {
        self.wall_friction * self.lateral_ratio * self.height_m / self.width_m
    }
}

/// Friction forces held from step to step, so each solve starts from the last.
#[derive(Debug, Clone, Copy, Default)]
struct Held {
    /// Forward force of each group on the load [N].
    load: [f64; SLAT_GROUPS],
    /// Forward force of the bearings on each group [N].
    bearing: [f64; SLAT_GROUPS],
    /// Forward force of the walls on the load [N].
    wall: f64,
}

/// A walking floor with a load on it.
#[derive(Debug, Clone)]
pub struct SlatFloor {
    card: SlatFloorCard,
    load: SlatFloorLoad,
    held: Held,
    now: SlatFloorReading,
    work: SlatFloorWork,
}

impl SlatFloor {
    /// A loaded floor at rest, every group forward, about to draw the first back.
    pub fn new(card: SlatFloorCard, load: SlatFloorLoad) -> Result<Self, SlatFloorError> {
        card.validate()?;
        load.validate()?;
        let mut floor = Self {
            card,
            load,
            held: Held::default(),
            now: SlatFloorReading {
                drawn_m: [0.0; SLAT_GROUPS],
                group_m_s: [0.0; SLAT_GROUPS],
                carried_m: 0.0,
                load_m_s: 0.0,
                load_kg: 0.0,
                pressure_pa: 0.0,
                phase: SlatPhase::Draw(0),
            },
            work: SlatFloorWork::default(),
        };
        floor.now.load_kg = floor.mass_at(0.0);
        Ok(floor)
    }

    /// The floor as it stands.
    #[must_use]
    pub fn reading(&self) -> SlatFloorReading {
        self.now
    }

    /// Where the pump's work has gone.
    #[must_use]
    pub fn work(&self) -> SlatFloorWork {
        self.work
    }

    fn mass_at(&self, carried_m: f64) -> f64 {
        let left = self.load.length_m - carried_m;
        if left < LAST_OF_LOAD_M {
            return 0.0;
        }
        self.load.density_kg_m3 * self.load.width_m * self.load.height_m * left
    }

    /// Whether the oil can move a group in this phase. The rest hold still.
    fn driven(&self, group: usize) -> bool {
        match self.now.phase {
            SlatPhase::Draw(k) => k == group,
            SlatPhase::Carry => self.now.drawn_m[group] > 0.0,
        }
    }

    /// Advance by `dt_s` and return the floor at the end of it.
    pub fn step(&mut self, dt_s: f64) -> Result<SlatFloorReading, SlatFloorError> {
        if !positive(dt_s) || dt_s > MAX_STEP_S {
            return Err(SlatFloorError::InvalidStep);
        }
        let card = &self.card;
        let old = self.now;
        let (side, area) = match old.phase {
            SlatPhase::Draw(_) => (-1.0, card.draw_area_m2),
            SlatPhase::Carry => (1.0, card.carry_area_m2),
        };
        // Velocity gained per newton over the step. A held part gains none.
        let give: [f64; SLAT_GROUPS] = core::array::from_fn(|k| {
            if self.driven(k) {
                dt_s / card.group_mass_kg
            } else {
                0.0
            }
        });
        let weight = old.load_kg * GRAVITY_M_S2;
        let loaded = weight > 0.0;
        let load_give = if loaded { dt_s / old.load_kg } else { 0.0 };
        let share = weight / SLAT_GROUPS as f64;
        let load_limit = card.load_friction * share;
        let wall_limit = self.load.wall_share() * weight;
        let bearing_limit: [f64; SLAT_GROUPS] = core::array::from_fn(|k| {
            card.bearing_friction[k] * (share + card.group_mass_kg * GRAVITY_M_S2)
        });

        // Start from the last step's forces, cut to this step's limits.
        let mut held = Held {
            load: self.held.load.map(|f| f.clamp(-load_limit, load_limit)),
            bearing: core::array::from_fn(|k| {
                self.held.bearing[k].clamp(-bearing_limit[k], bearing_limit[k])
            }),
            wall: self.held.wall.clamp(-wall_limit, wall_limit),
        };
        let mut pressure = old.pressure_pa;
        let mut group: [f64; SLAT_GROUPS] = core::array::from_fn(|k| {
            if give[k] == 0.0 {
                return 0.0;
            }
            let force = side * area * pressure - held.load[k] + held.bearing[k];
            old.group_m_s[k] + give[k] * force
        });
        let mut load = if loaded {
            old.load_m_s + load_give * (held.load.iter().sum::<f64>() + held.wall)
        } else {
            0.0
        };

        // Pressure gained by a cubic metre of oil that has nowhere to go.
        let stiffness = card.oil_bulk_modulus_pa / card.oil_volume_m3;
        let oil_give = 1.0 + stiffness * dt_s * area * area * give.iter().sum::<f64>();
        let mut settled = false;
        for _ in 0..MAX_SWEEPS {
            let mut moved = 0.0_f64;

            let swept = side * area * group.iter().sum::<f64>();
            let wanted =
                old.pressure_pa + stiffness * dt_s * (card.pump_flow_m3_s - swept) - pressure;
            let next = (pressure + wanted / oil_give).clamp(0.0, card.relief_pressure_pa);
            for k in 0..SLAT_GROUPS {
                let change = give[k] * side * area * (next - pressure);
                group[k] += change;
                moved = moved.max(change.abs());
            }
            pressure = next;

            for k in 0..SLAT_GROUPS {
                if loaded {
                    let both = give[k] + load_give;
                    let force =
                        (held.load[k] + (group[k] - load) / both).clamp(-load_limit, load_limit);
                    let change = force - held.load[k];
                    held.load[k] = force;
                    group[k] -= give[k] * change;
                    load += load_give * change;
                    moved = moved.max((both * change).abs());
                }
                if give[k] > 0.0 {
                    let force = (held.bearing[k] - group[k] / give[k])
                        .clamp(-bearing_limit[k], bearing_limit[k]);
                    let change = force - held.bearing[k];
                    held.bearing[k] = force;
                    group[k] += give[k] * change;
                    moved = moved.max((give[k] * change).abs());
                }
            }
            if loaded {
                let force = (held.wall - load / load_give).clamp(-wall_limit, wall_limit);
                let change = force - held.wall;
                held.wall = force;
                load += load_give * change;
                moved = moved.max((load_give * change).abs());
            }
            if moved < SETTLED_M_S {
                settled = true;
                break;
            }
        }
        if !settled {
            return Err(SlatFloorError::Unsettled);
        }

        self.work.pump_j += pressure * card.pump_flow_m3_s * dt_s;
        let swept = side * area * group.iter().sum::<f64>();
        let squeezed = (pressure - old.pressure_pa) / stiffness;
        let spilled = (card.pump_flow_m3_s - swept) * dt_s - squeezed;
        self.work.relief_j += pressure * spilled.max(0.0);
        for k in 0..SLAT_GROUPS {
            self.work.bearing_j -= held.bearing[k] * group[k] * dt_s;
            self.work.slip_j += held.load[k] * (group[k] - load) * dt_s;
        }
        self.work.wall_j -= held.wall * load * dt_s;

        self.held = held;
        self.now.pressure_pa = pressure;
        self.now.load_m_s = load;
        self.now.carried_m = (old.carried_m + load * dt_s).min(self.load.length_m);
        self.now.load_kg = self.mass_at(self.now.carried_m);
        if self.now.load_kg == 0.0 {
            self.now.carried_m = self.load.length_m;
            self.now.load_m_s = 0.0;
        }
        for k in 0..SLAT_GROUPS {
            let to = old.drawn_m[k] - group[k] * dt_s;
            self.now.drawn_m[k] = to.clamp(0.0, card.stroke_m);
            // A piston stops dead on its end cover.
            let stopped = to <= 0.0 || to >= card.stroke_m;
            self.now.group_m_s[k] = if stopped { 0.0 } else { group[k] };
        }
        self.switch();
        Ok(self.now)
    }

    /// Work the valves once the moving group, or all of them, reach their ends.
    fn switch(&mut self) {
        match self.now.phase {
            SlatPhase::Draw(k) if self.now.drawn_m[k] >= self.card.stroke_m => {
                // The check valve at the end of the stroke opens the next
                // cylinder to the same oil. The last one trips the switch,
                // which lets that side of the pistons go to the tank.
                if k + 1 < SLAT_GROUPS {
                    self.now.phase = SlatPhase::Draw(k + 1);
                } else {
                    self.now.phase = SlatPhase::Carry;
                    self.now.pressure_pa = 0.0;
                }
            }
            SlatPhase::Carry if self.now.drawn_m.iter().all(|d| *d <= 0.0) => {
                self.now.phase = SlatPhase::Draw(0);
                self.now.pressure_pa = 0.0;
            }
            _ => {}
        }
    }
}
