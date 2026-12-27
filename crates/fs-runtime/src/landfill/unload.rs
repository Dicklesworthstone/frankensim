//! A walking-floor trailer putting out its load at the working face.
//!
//! `fs_mbd::slat_floor` moves the slats, the oil and the load. This module says
//! what the trailer is: the cylinders of the drive as drawn, the load as heaped,
//! and the friction between them.

use fs_mbd::slat_floor::{SlatFloor, SlatFloorCard, SlatFloorLoad, SlatFloorReading};

/// The trailer and its load as drawn. SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trailer {
    /// Drive cylinder bore [m].
    pub bore_m: f64,
    /// Piston rod diameter [m].
    pub rod_m: f64,
    /// Full slat travel [m].
    pub stroke_m: f64,
    /// Slats, cross-drive and rod of one group.
    pub group_kg: f64,
    /// Initial length of the load along the slats [m].
    pub load_length_m: f64,
    /// Distance between the side walls [m].
    pub load_width_m: f64,
    /// Average depth of material on the floor [m].
    pub load_height_m: f64,
    /// Initial bulk density [kg/m³].
    pub load_kg_m3: f64,
}

/// Oil from the truck's pump [m^3/s]: the most KEITH's manual allows, 110 L/min.
const PUMP_M3_S: f64 = 0.110 / 60.0;
/// The relief valve of the same manual, 210 bar.
const RELIEF_PA: f64 = 21.0e6;
/// Assumed: aluminium slats on oiled plastic bearings.
const BEARING_FRICTION: f64 = 0.15;
/// Assumed: refuse on aluminium, on the floor and on the walls.
const FLOOR_FRICTION: f64 = 0.4;
const WALL_FRICTION: f64 = 0.3;
/// Assumed: sideways push of refuse for each unit of weight above it.
const LATERAL: f64 = 0.4;
/// Assumed: oil in hoses and cylinders, and its stiffness with a little air.
const OIL_M3: f64 = 0.004;
const OIL_PA: f64 = 1.4e9;
/// The step of the floor [s].
const TICK: f64 = 0.01;

/// A trailer with its doors open and its pump running.
pub struct Unload {
    floor: SlatFloor,
    owed_s: f64,
}

impl Unload {
    /// # Errors
    /// FrankenSim's own refusal, in words.
    pub fn new(t: Trailer) -> Result<Self, String> {
        let bore = core::f64::consts::PI * t.bore_m * t.bore_m / 4.0;
        let rod = core::f64::consts::PI * t.rod_m * t.rod_m / 4.0;
        let card = SlatFloorCard {
            group_mass_kg: t.group_kg,
            bearing_friction: [BEARING_FRICTION; 3],
            load_friction: FLOOR_FRICTION,
            stroke_m: t.stroke_m,
            // The barrels sit behind the pistons, so the rod is on the side
            // that carries.
            draw_area_m2: bore,
            carry_area_m2: bore - rod,
            pump_flow_m3_s: PUMP_M3_S,
            relief_pressure_pa: RELIEF_PA,
            oil_volume_m3: OIL_M3,
            oil_bulk_modulus_pa: OIL_PA,
        };
        let load = SlatFloorLoad {
            density_kg_m3: t.load_kg_m3,
            length_m: t.load_length_m,
            width_m: t.load_width_m,
            height_m: t.load_height_m,
            lateral_ratio: LATERAL,
            wall_friction: WALL_FRICTION,
        };
        Ok(Self {
            floor: SlatFloor::new(card, load).map_err(|e| e.to_string())?,
            owed_s: 0.0,
        })
    }

    /// Advance by `dt` seconds, at most a minute at a time.
    ///
    /// # Errors
    /// FrankenSim's own refusal, in words.
    pub fn step(&mut self, dt: f64) -> Result<SlatFloorReading, String> {
        super::check_elapsed(dt)?;
        // A tick rounded up on the preceding call leaves a small credit.
        self.owed_s = (self.owed_s + dt).min(60.0);
        // Half a tick of grace, so that rounding never leaves one owed.
        while self.owed_s > 0.5 * TICK {
            self.floor.step(TICK).map_err(|e| e.to_string())?;
            self.owed_s -= TICK;
        }
        Ok(self.floor.reading())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// KEITH gives 2.6 m/min as the most its floor should run at. How long the
    /// trailer takes is not given to the model.
    #[test]
    fn a_full_trailer_empties_in_about_the_makers_time() {
        let length = 14.49;
        let spec = Trailer {
            bore_m: 0.102,
            rod_m: 0.045,
            stroke_m: 0.2,
            group_kg: 400.0,
            load_length_m: length,
            load_width_m: 2.47,
            load_height_m: 2.4,
            load_kg_m3: 260.0,
        };
        let mut trailer = Unload::new(spec).unwrap();
        for dt in [-TICK, f64::NAN, f64::INFINITY] {
            assert!(trailer.step(dt).is_err());
        }
        // A read between fractions must not give the floor an extra tick.
        trailer.step(0.75 * TICK).unwrap();
        trailer.step(0.0).unwrap();
        trailer.step(0.25 * TICK).unwrap();
        assert!(trailer.owed_s.abs() < 1e-16);
        let mut trailer = Unload::new(spec).unwrap();
        let mut seconds = 0.0;
        while trailer.step(0.1).unwrap().load_kg > 0.0 {
            seconds += 0.1;
            assert!(seconds < 900.0);
        }
        let best = 60.0 * length / 2.6;
        println!("empties in {seconds:.1} s; at the maker's most, {best:.1} s");
        assert!(seconds > 0.98 * best && seconds < 1.12 * best);
    }
}
