//! Respiratory pump and opposed, mobile valve. The muscle commands carry
//! no timing, fingering or pitch. A bite-activated hydration valve,
//! respiratory resistance trainer or pressure-operated speaking aid can
//! use the same recoil, contact and swept volume coupling.
use super::{Drive, Refusal, SAMPLE_RATE, STEPS, Sample, Voice};
use fs_biomech::{
    airway::{AdultAirway, Thorax},
    pinch::Pinch,
};

pub(super) const SENSORS: usize = 16;
const DT: f64 = 1. / SAMPLE_RATE as f64;

pub(super) struct Grip {
    pub upper: f64,
    pub lower: f64,
    pub arm: f64,
    pub backing: f64,
    pub travel: f64,
}

pub(super) struct Boundary {
    grip: Grip,
    mouth: Pinch,
    lungs: Thorax,
    inhalation_area: f64,
    reserve: f64,
    lever: f64,
    free: f64,
    rest: f64,
    k: f64,
    touch: f64,
    mean: f64,
    opening: f64,
}

impl Boundary {
    pub fn new(v: &Voice, grip: Grip) -> Option<Self> {
        let adult = AdultAirway::load()?;
        let reserve = adult.chest.initial;
        let lungs = Thorax::new(adult.chest)?;
        let lever = adult.mandible_lever_m;
        let mouth = Pinch::new(lever, adult.tongue_rest_gap_m, grip.backing)?;
        let [rest, _, _, _, k, ..] = v.geometry.reed;
        let free = rest + 0.5 * grip.arm * (grip.upper + grip.lower) / k;
        let mut b = Self {
            grip,
            mouth,
            lungs,
            reserve,
            lever,
            free,
            rest,
            k,
            // Two 3 mm corner openings while drawing breath at rest.
            inhalation_area: 2. * adult.corner_width_m * 0.003,
            touch: 0.,
            mean: rest,
            opening: rest,
        };
        // Take up the grip against a static surface. No acoustic pre-roll.
        for _ in 0..800 {
            b.seat(0.00025, rest, rest);
        }
        Some(b)
    }

    pub fn command(&mut self, tongue_n: f64) {
        self.touch = tongue_n;
    }

    // Keep the rapid inertia and damping of the tissue on the acoustic
    // card. Here the lips respond to slow deflection and return only the
    // preload. Half of the relative motion occurs on either blade.
    fn seat(&mut self, dt: f64, opening: f64, gap: f64) {
        let grip = &self.grip;
        self.mean += dt / 0.005 * (gap - self.mean);
        let tip = 0.5 * (self.free - self.mean);
        let surface = tip * grip.arm;
        let demand = self.k * (self.free - opening).max(0.) / grip.arm;
        let share = 2. * demand / (grip.upper + grip.lower);
        let angle = grip.travel * (self.rest - opening) / self.lever;
        self.mouth.advance(
            dt,
            angle,
            [share * grip.upper, share * grip.lower],
            self.touch,
            [surface, surface, tip],
        );
        let force = 0.5 * (self.mouth.upper.force + self.mouth.lower.force);
        self.opening = self.free - grip.arm * force / self.k;
    }

    // The audio thread can sleep between gestures. Charge the elapsed
    // interval once on waking. Inspiration slows as the resting supply
    // returns. There is no instantaneous reset, even after exhaustion.
    pub fn inhale(&mut self, frames: u32) {
        let mut left = frames.min(4 * SAMPLE_RATE as u32);
        while left > 0 {
            let n = left.min(48);
            let dt = n as f64 * DT;
            let l = &mut self.lungs;
            let missing = self.reserve - (l.left + l.right);
            let area = self.inhalation_area;
            let flow = l.inspiration(800., area).min(missing.max(0.) / dt);
            l.advance(dt, 0., flow, 0., area);
            left -= n;
        }
    }

    /// Advance one audio sample. Charge both the jet and displaced gas
    /// at every internal step to the respiratory reservoir.
    pub fn sample(&mut self, v: &mut Voice, drive: Drive, frame: u32) -> Result<Sample, Refusal> {
        let (_, opening) = drive.at(frame, STEPS / 2);
        self.seat(DT, opening, v.reed.gap);
        // The speed of the actual moving tip replaces a prescribed
        // force ramp. Do not delay it by a second 5 ms slew.
        v.tongue = self.mouth.load;
        v.tongue_target = v.tongue;
        let line = Drive {
            period: drive.period,
            pressure: drive.pressure.map(|p| p.min(self.lungs.limit())),
            opening: [self.opening; 2],
        };
        let mut flow = 0.;
        let s = v.propagate::<false>(Some((line, frame)), |_, r, _| {
            flow += r.jet + r.swept;
        })?;
        self.lungs
            .advance(DT, flow / STEPS as f64, 0., s.breath, 0.);
        Ok(s)
    }

    pub fn observe(&self, v: &Voice, out: &mut [f32]) {
        let m = &self.mouth;
        let l = &self.lungs;
        out.copy_from_slice(
            &[
                v.tongue,
                m.clearance,
                m.tongue.x,
                m.jaw.x,
                m.upper.force,
                m.lower.force,
                m.upper.compression,
                m.lower.compression,
                m.teeth[0],
                m.teeth[1],
                l.left,
                l.right,
                l.descent(),
                l.muscle,
                l.limit(),
                v.opening,
            ]
            .map(|x| x as f32),
        );
    }
}

// G1/G3. A respiratory trainer held on a fixed bite plate. Start with
// the adult card, displace 250 mL and inhale through the two corners.
#[cfg(test)]
#[test]
fn fixed_surface_and_reservoir_recovery() {
    use super::{Setup, profile, respiratory};
    let mut v = Voice::build::<false>(Setup {
        description: profile::CONSERVATOIRE_SOAKED,
        tapered_reed: false,
        ..Setup::default()
    })
    .unwrap();
    let mut b = Boundary::new(
        &v,
        include!("../../../data/instruments/descriptions/oboe/embouchure.rs"),
    )
    .unwrap();
    // The working rest includes active support. Only the passive
    // reaction at the teeth should close the tips any further.
    let backing = b.mouth.teeth.iter().sum::<f64>() / 2.;
    assert!((b.k * (b.rest - b.opening) - b.grip.arm * backing).abs() < 1e-8);
    assert!(b.mouth.clearance > 0. && b.mouth.load == 0.);
    for force in [0.5, 0.] {
        b.command(force);
        for _ in 0..2400 {
            b.seat(DT, b.rest, b.rest);
        }
        assert_eq!(b.mouth.load > 0., force > 0.);
        assert_eq!(b.mouth.clearance > 0., force == 0.);
    }
    let volume = |b: &Boundary| b.lungs.left + b.lungs.right;
    for _ in 0..1000 {
        b.lungs.advance(0.001, 0.00025, 0., 0., 0.);
    }
    let low = volume(&b);
    assert!((b.reserve - low - 0.00025).abs() < 1e-12);
    b.inhale(SAMPLE_RATE as u32 / 40);
    let q = (volume(&b) - low) / 0.025;
    let pressure_drop =
        q / (1. / 300000. + 1. / 250000.) + 0.5 * 1.204 * (q / (0.65 * 2. * 0.012 * 0.003)).powi(2);
    assert!((pressure_drop - 800.).abs() < 1e-6);
    b.inhale(4 * SAMPLE_RATE as u32);
    assert!((volume(&b) - b.reserve).abs() < 1e-12);
    let ramp = Drive {
        period: 960,
        pressure: [0., 3000.],
        opening: [b.rest; 2],
    };
    for frame in 0..ramp.period {
        b.sample(&mut v, ramp, frame).unwrap();
    }
    let mut probes = [0.; SENSORS];
    b.observe(&v, &mut probes);
    assert!(probes.iter().all(|p| p.is_finite()));
    assert!(probes[10] + probes[11] < b.reserve as f32);
    assert!(probes[14] >= v.pressure as f32);
}
