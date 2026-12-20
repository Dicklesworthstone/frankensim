//! Air drawn beside the mouthpiece while the player rests. The tongue
//! isolates this path from the bore. Only the two exterior receivers sum
//! their pressures. No recorded sample or prescribed acoustic envelope.

use crate::{SAMPLE_RATE, jet::Jet, profile::Gas};
use std::f64::consts::PI;

const H: f64 = 1. / SAMPLE_RATE as f64;
// Player assumptions, not measurements of the soloist. Two 10 × 5 mm
// openings beside the beak, sharp-edge contraction, 5 mm through the lip.
#[cfg(any(not(feature = "fine-grid"), test))]
const AREA: f64 = 2. * 0.010 * 0.005;
#[cfg(any(not(feature = "fine-grid"), test))]
const JET: f64 = 0.65 * AREA;
const ORAL: f64 = 0.00035; // m²
#[cfg(any(not(feature = "fine-grid"), test))]
const SUCTION: f64 = 1500.; // Pa, maximum effort for a quick breath
const HISTORY: usize = 768; // over 5 m of flight at room temperature

pub(crate) struct Intake {
    jet: Jet,
    air: Gas,
    #[cfg(any(not(feature = "fine-grid"), test))]
    gesture: Gesture,
    pub flow: f64,
    perturbation: f64,
    pressure: f64,
    history: [f64; HISTORY],
    cursor: usize,
    paths: [(f64, f64); 2],
}

#[cfg(any(not(feature = "fine-grid"), test))]
#[derive(Default)]
struct Gesture {
    spent: f64,
    peak: f64,
    duration: usize,
    elapsed: usize,
}

impl Intake {
    pub fn new() -> Self {
        let air = Gas::room();
        Self {
            jet: Jet::duct(0x616972, (ORAL / PI).sqrt(), air.density),
            air,
            #[cfg(any(not(feature = "fine-grid"), test))]
            gesture: Gesture::default(),
            flow: 0.,
            perturbation: 0.,
            pressure: 0.,
            history: [0.; HISTORY],
            cursor: 0,
            paths: [(0., 0.); 2],
        }
    }

    pub fn position(&mut self, distances: [f64; 2]) {
        // Compact source in the facial half-space, at the mouth.
        self.paths = distances.map(|r| (r / (self.air.c() * H), self.air.density / (2. * PI * r)));
    }

    #[cfg(any(not(feature = "fine-grid"), test))]
    pub fn start(&mut self, frames: usize, distances: [f64; 2]) -> bool {
        if frames == 0 {
            self.gesture = Gesture::default();
            self.flow = 0.;
            self.perturbation = 0.;
            self.pressure = 0.;
            self.history.fill(0.);
            return true;
        }
        if !(SAMPLE_RATE / 40..=SAMPLE_RATE * 2).contains(&frames)
            || self.gesture.elapsed < self.gesture.duration
            || !distances.iter().all(|d| (0.1..=5.).contains(d))
        {
            return false;
        }
        // A smooth opening and closing gesture. The sum of the squared
        // sines at midpoints is N/2. Don't replace more than was spent.
        let capacity = JET * (2. * SUCTION / self.air.density).sqrt();
        self.gesture.peak = capacity.min(2. * self.gesture.spent / (frames as f64 * H));
        self.gesture.elapsed = 0;
        self.gesture.duration = frames;
        self.position(distances);
        true
    }

    #[cfg(any(not(feature = "fine-grid"), test))]
    pub fn step(&mut self, outgoing: f64) -> [f64; 2] {
        let g = &mut self.gesture;
        g.spent = (g.spent + H * outgoing).max(0.);
        if g.duration == 0 {
            return [0.; 2];
        }
        let flow = if g.elapsed < g.duration {
            let phase = PI * (g.elapsed as f64 + 0.5) / g.duration as f64;
            g.peak * phase.sin().powi(2)
        } else {
            0.
        };
        g.spent = (g.spent - H * flow).max(0.);
        g.elapsed += 1;
        let done = g.elapsed == g.duration + 2 * HISTORY;
        let samples = self.radiate(flow, AREA, false);
        if done {
            self.gesture.duration = 0;
            self.perturbation = 0.;
            self.pressure = 0.;
        }
        samples
    }

    /// Prescribed mean flow from the respiratory solve (m³/s inward),
    /// combined open area of the two corners (m²). Advance through closure
    /// too, so sound already in flight can reach the listener.
    pub fn radiate(&mut self, flow: f64, area: f64, expanding_reservoir: bool) -> [f64; 2] {
        let old = self.flow;
        self.flow = flow;
        let jet = 0.65 * area;
        // Small acoustic motion about the incoming jet. The lip neck
        // has inertance M and the local slope of the Bernoulli loss R.
        // A 45 mm oral cavity vents into a matched posterior airway Y.
        // Midpoint solve of M du/dt = jet - R u - p, C dp/dt = u - Y p.
        let rho = self.air.density;
        let m = rho * (0.005 + 1.7 * (area / (2. * PI)).sqrt()) / area;
        let r = rho * self.flow / jet.powi(2);
        let c = ORAL * 0.045 / self.air.bulk;
        let y = ORAL / (rho * self.air.c());
        let source = self.jet.pressure(self.flow / jet, jet);
        let z = 1. / (2. * c / H + y);
        let u = (source + 2. * m / H * self.perturbation - z * 2. * c / H * self.pressure)
            / (2. * m / H + r + z);
        let p = z * (u + 2. * c / H * self.pressure);
        // A compact bellows expands by the mean volume drawn through its
        // inlet. At wavelengths long compared to the body these monopoles
        // cancel. The fast acoustic motion in the neck does not displace
        // the chest wall. A fixed inlet has no such return displacement.
        let mean = if expanding_reservoir { 0. } else { old - self.flow };
        self.history[self.cursor] = (mean - 2. * (u - self.perturbation)) / H;
        self.perturbation = 2. * u - self.perturbation;
        self.pressure = 2. * p - self.pressure;
        let samples = self.paths.map(|(delay, factor)| {
            let j = (self.cursor + HISTORY - delay as usize) % HISTORY;
            let a = self.history[j];
            factor * (a + delay.fract() * (self.history[(j + HISTORY - 1) % HISTORY] - a))
        });
        self.cursor = (self.cursor + 1) % HISTORY;
        samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_compact_bellows_has_no_net_monopole() {
        // With the duct no wider than the jet there is no expansion loss or
        // turbulence. Compare a breathing bellows to a fixed suction port.
        let mut moving = Intake::new();
        let mut fixed = Intake::new();
        let r = 32. * H * moving.air.c();
        moving.position([r; 2]);
        fixed.position([r; 2]);
        let rate = 0.0003;
        for i in 0..128 {
            let q = i as f64 * rate * H;
            assert_eq!(moving.radiate(q, 2. * ORAL, true), [0.; 2]);
            let p = fixed.radiate(q, 2. * ORAL, false)[0];
            if i > 32 {
                assert!((p + rate * fixed.air.density / (2. * PI * r)).abs() < 1.0e-13);
            }
        }
    }

    #[test]
    fn g0_replaces_only_spent_air_and_refuses_overlap() {
        let mut b = Intake::new();
        let mics = [1., 0.5];
        assert!(!b.start(1, mics));
        assert!(!b.start(4800, [f64::NAN, 1.]));
        for _ in 0..4800 {
            assert_eq!(b.step(0.0005), [0.; 2]);
        }
        assert!(b.start(4800, mics));
        let mut volume = 0.;
        for i in 0..4800 {
            if i == 700 {
                assert!(!b.start(9600, mics));
            }
            assert!(b.step(0.).iter().all(|x| x.is_finite()));
            volume += b.flow * H;
        }
        assert!((volume - 0.00005).abs() < 1e-16);
        assert!(b.gesture.spent < 1e-16);
        assert!(b.start(0, mics));
        assert!(b.start(4800, mics));
        for _ in 0..4800 {
            assert_eq!(b.step(0.), [0.; 2]);
        }
    }

    #[test]
    fn g1_flight_time_spreading_and_effort_limit() {
        let mut b = Intake::new();
        b.gesture.spent = 0.001;
        let near = 64. * H * b.air.c();
        assert!(b.start(4800, [near, near * 2.]));
        let mut peak = 0.0_f64;
        let mut previous = [0.; 64];
        for i in 0..7000 {
            let [close, far] = b.step(0.);
            if i < 64 {
                assert!(close.abs() < 1e-14);
            }
            assert!((previous[i % 64] - 2. * far).abs() < 1e-12);
            previous[i % 64] = close;
            peak = peak.max(close.abs());
            assert!(0.5 * b.air.density * (b.flow / JET).powi(2) <= SUCTION);
        }
        assert!(peak > 0. && b.gesture.spent > 0. && b.gesture.spent < 0.001);
        assert_eq!(b.step(0.), [0.; 2]);
    }
}
