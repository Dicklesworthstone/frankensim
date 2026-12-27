//! The gulls over the working face.
//!
//! `fs_wing::flapping` finds the beat that holds a bird's speed and climb, and
//! the rate at which it sinks on still wings. This module says what a gull is:
//! the size it is drawn at, and the properties its wing sections are given.

use fs_wing::flapping::{Beat, Bird, Cruise};

/// A gull as drawn. SI units.
#[derive(Debug, Clone, PartialEq)]
pub struct Gull {
    /// Total flying mass, including both wings [kg].
    pub mass_kg: f64,
    /// Extended span, tip to tip [m].
    pub span_m: f64,
    /// Combined planform area of both wings [m²].
    pub area_m2: f64,
    /// Share of its span the wing keeps in the middle of the upstroke.
    pub upstroke_span: f64,
    /// Chords along one wing, shoulder to tip, in any one unit.
    pub outline: Vec<f64>,
}

const AIR_KG_M3: f64 = 1.225;

impl Gull {
    fn bird(&self) -> Bird {
        let strips = self.outline.len().max(1) as f64;
        let sum: f64 = self.outline.iter().sum();
        let scale = self.area_m2 * strips / (self.span_m * sum);
        Bird {
            mass_kg: self.mass_kg,
            // Assumed: about an eighth of a gull is wing.
            wings_kg: 0.13 * self.mass_kg,
            span_m: self.span_m,
            upstroke_span: self.upstroke_span,
            chords_m: self.outline.iter().map(|c| c * scale).collect(),
            // Pennycuick, Akesson and Hedenstrom, J. R. Soc. Interface 10
            // (2013): drag coefficient 0.1 on a front of 0.00813 m^0.666.
            body_drag_area_m2: 0.1 * 0.008_13 * self.mass_kg.powf(0.666),
            // Assumed: a cambered section at a chord Reynolds number near
            // 100,000.
            lift_slope_per_rad: 5.7,
            max_lift: 1.5,
            drag_at_no_lift: 0.02,
            drag_with_lift: 0.01,
            span_efficiency: 0.9,
        }
    }

    /// The beat that holds a climb, and the sink [m/s] of the glide between
    /// beats, at the same speed and in the same turn.
    ///
    /// # Errors
    /// FrankenSim's own refusal, in words.
    pub fn flight(
        &self,
        airspeed_m_s: f64,
        beat_hz: f64,
        load_factor: f64,
        climb_m_s: f64,
    ) -> Result<(Beat, f64), String> {
        let cruise = Cruise {
            airspeed_m_s,
            air_kg_m3: AIR_KG_M3,
            load_factor,
            climb_m_s,
            beat_hz,
        };
        let bird = self.bird();
        let words = |r: fs_wing::Refusal| format!("{}: {}", r.code, r.message);
        let beat = bird.cruise(&cruise).map_err(words)?;
        let glide = bird.glide(&cruise).map_err(words)?;
        Ok((beat, glide.sink_m_s))
    }
}
