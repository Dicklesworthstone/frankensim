//! A weight returned against a retracting support. Examples include a roller
//! following a falling cam, a gravity brake shoe, and a check-valve poppet
//! on a guided lifter. Lengths are measured from the fully seated position.
//!
//! The guide carries the weight up without throwing it. On the way down
//! the support can push, never pull. Between contacts the normal coordinate
//! advances ballistically. A closing impact sticks to the prescribed support
//! (zero restitution). This reduced, one-way boundary omits the reaction
//! back on the driver and rebound of the compressible facing.

/// Geometry and acceleration of a normally closed, padded stop.
#[derive(Clone, Copy, Debug)]
pub struct Guide {
    stroke: f64,
    facing: f64,
    acceleration: f64,
}

impl Guide {
    /// The facing unloads over the first `compression_m` of lift.
    pub fn new(stroke_m: f64, compression_m: f64, acceleration_m_s2: f64) -> Result<Self, String> {
        if ![stroke_m, compression_m, acceleration_m_s2]
            .into_iter()
            .all(|v| v.is_finite() && v > 0.0)
            || compression_m >= stroke_m
        {
            return Err("expected 0 < compression < stroke and positive closing acceleration".into());
        }
        Ok(Self { stroke: stroke_m, facing: compression_m, acceleration: acceleration_m_s2 })
    }

    pub fn stroke_m(self) -> f64 { self.stroke }
    pub fn compression_m(self) -> f64 { self.facing }
    pub fn acceleration_m_s2(self) -> f64 { self.acceleration }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Follower {
    pub(crate) height: f64,
    pub(crate) support: f64,
    pub(crate) closing_speed: f64,
}

impl Follower {
    pub fn height_m(self) -> f64 { self.height }

    pub(crate) fn is_moving(self) -> bool {
        self.height > self.support || self.closing_speed > 0.0
    }

    /// Squared remaining compression, relative to a fully seated pad.
    /// This preserves the assembly's existing quadratic drag law.
    pub fn engagement(self, guide: Guide) -> f64 {
        (1.0 - self.height / guide.facing).max(0.0).powi(2)
    }

    /// Advance to the end of a linear support segment. The hard seat is
    /// always present. Gravity is projected along the sliding axis.
    pub fn step(&mut self, guide: Guide, support_m: f64, dt_s: f64) -> Result<(), String> {
        if !(0.0..=guide.stroke).contains(&support_m) || !dt_s.is_finite() || dt_s <= 0.0 {
            return Err("support outside guide or invalid time step".into());
        }
        self.advance(guide, support_m, dt_s);
        Ok(())
    }

    pub(crate) fn advance(&mut self, guide: Guide, support: f64, dt: f64) {
        if self.height == support && self.support == support && self.closing_speed == 0.0 {
            return;
        }
        let dv = guide.acceleration * dt;
        let free = self.height - (self.closing_speed + 0.5 * dv) * dt;
        if free > support {
            self.height = free;
            self.closing_speed += dv;
        } else {
            self.height = support;
            // At a moving catch retain the speed of the support, not the
            // incoming speed. An abrupt drop cannot impart downward momentum.
            self.closing_speed = if support == 0.0 {
                0.0
            } else {
                ((self.support - support) / dt).clamp(0.0, self.closing_speed + dv)
            };
        }
        self.support = support;
    }
}
