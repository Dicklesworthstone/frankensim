//! Finite vital capacity and inverse dynamics of a pressure-controlled
//! respiratory pump. SI units. Pressure is the requested mean oral pressure,
//! not the acoustic fluctuation (the tract already solves that).
use fs_biomech::airway::{AdultAirway, Thorax};
use fs_biomech::pinch::Pinch;

const H: f64 = 1. / super::SAMPLE_RATE as f64;

pub(super) struct Pump {
    pub thorax: Thorax,
    capacity: f64,
    resting_descent: f64,
    quiet: f64,
}

impl Pump {
    pub fn full(anatomy: &AdultAirway) -> Option<Self> {
        let mut chest = anatomy.chest;
        // The player takes a full breath before the opening phrase.
        chest.initial = chest.capacity;
        Some(Self {
            thorax: Thorax::new(chest)?,
            capacity: chest.capacity,
            resting_descent: chest.resting * chest.diaphragm_fraction / chest.diaphragm_area,
            quiet: 0.,
        })
    }

    pub fn missing(&self) -> f64 {
        (self.capacity - (self.thorax.left + self.thorax.right)).max(0.)
    }

    pub fn ceiling(&self) -> f64 {
        self.thorax.limit()
    }

    pub fn advance(
        &mut self,
        outflow: f64,
        inflow: f64,
        pressure: f64,
        rest: bool,
        row: &mut [f32],
    ) {
        // Quiet recovery uses a separate inlet. Neither the reed nor
        // the scored intake receiver emits that flow.
        self.quiet = if rest && pressure == 0. && inflow == 0. {
            (self.quiet + H).min(0.5)
        } else {
            0.
        };
        let missing = self.missing();
        let recovery = ((self.quiet - 0.15) / 0.35).max(0.) * (missing / 0.24).min(0.0018);
        let l = &mut self.thorax;
        let net = (outflow - inflow - recovery).clamp(-missing / H, (l.left + l.right) / H);
        l.advance(H, net + inflow, inflow, pressure, super::intake::AREA);
        // The display measures descent from residual, not resting volume.
        row.copy_from_slice(&[
            (l.left + l.right) as f32,
            l.net as f32,
            l.recoil as f32,
            l.muscle as f32,
            (l.descent() + self.resting_descent) as f32,
        ]);
    }
}

/// Motor control at a single yielding surface opposite a rigid bite.
/// The fast reed support already carries the static preload. The deep
/// tissue transmits only increments about the seated pose.
pub(super) struct Articulator {
    pub mouth: Pinch,
    pub gauge_pa: f64,
    lever: f64,
    aim: f64,
}

// Assumed active posture at the bite, in SI. A shorter reach than the
// relaxed free-blowing pose keeps the tip prepared for another touch.
const REACH: f64 = 0.002;
const BACKING: f64 = 0.0012;
const NEUTRAL: f64 = 0.00047;
const TONIC: f64 = 0.36;
const SPRING: f64 = 950.;

impl Articulator {
    pub fn seated(adult: &AdultAirway, opening: f64) -> Option<Self> {
        let lever = adult.mandible_lever_m;
        let mut player = Self {
            mouth: Pinch::new(lever, REACH, BACKING)?,
            gauge_pa: 0.,
            lever,
            aim: 0.,
        };
        // Seat the lip and teeth before starting the air column.
        for _ in 0..800 {
            player.step(0.00025, opening, 0., [0.; 2]);
        }
        Some(player)
    }

    pub fn step(&mut self, dt: f64, opening: f64, demand: f64, [tip, lip]: [f64; 2]) {
        // Estimate the unloaded landing position only while the tongue
        // is away. Hold that aim through the stroke. Instantaneous motion
        // at the patch still changes contact and can break it entirely.
        if demand == 0. && self.mouth.load == 0. {
            self.aim += dt / 0.012 * (tip - self.aim);
        }
        let closure = NEUTRAL - opening;
        let (angle, active) = self
            .mouth
            .preload(closure / self.lever, [0.24, TONIC + SPRING * closure]);
        let air = self.mouth.brace(dt, self.gauge_pa);
        self.mouth.advance(
            dt,
            angle,
            active.map(|f| f + air),
            demand,
            [0., lip, tip - self.aim],
        );
    }

    pub fn support(&self, rest: f64) -> f64 {
        SPRING * (NEUTRAL - rest) + TONIC - self.mouth.lower.force
    }
}
