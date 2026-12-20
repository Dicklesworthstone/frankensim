//! Finite compliant surface laid across a span, e.g. the ulnar side
//! of the hand. Two contact areas can touch and leave separately. A
//! prescribed trajectory acts on the string, never on the microphone.
use super::{
    DT,
    span::{Patch, Span},
};

pub(super) const STATE: usize = 6;
const DESCENT: usize = 1728; // 36 ms
const LIFT: usize = 5760; // 120 ms, ease off before the next stroke
const CLEAR: f64 = 0.0035;
const HALF: f64 = 0.00325;

// Same assumed 100 kPa tissue and parallel relaxing branch as a pad.
// Local half-space impedances A sqrt(rho E), A sqrt(rho G) approximate
// unresolved waves leaving the macroscopic compression coordinate.
const DEPTH: f64 = 0.0065;
const AREA: f64 = 2. * HALF * 0.004;
const E: f64 = 100_000.;
const K: f64 = AREA * E / DEPTH;
const DENSITY: f64 = 1000.;

#[derive(Default)]
pub(super) struct Cushion {
    station: f64,
    height: f64, // above the extended line of the fret crowns
    age: usize,
    duration: usize,
    creep: [f64; 2],
    patches: [Patch; 2],
    overlap: [f64; 2],
    pub load: f64,
}

fn ease(x: f64) -> f64 {
    x * x * x * (10. + x * (-15. + 6. * x))
}

impl Cushion {
    pub fn locate(&mut self, span: &Span) {
        if self.duration > 0 {
            for (i, x) in self.stations().into_iter().enumerate() {
                self.patches[i] = span.patch(x, HALF);
                self.overlap[i] = span.clearance(span.fret, x) + span.card[7] - self.height;
            }
        }
    }

    fn stations(&self) -> [f64; 2] {
        [self.station - HALF, self.station + HALF]
    }

    fn valid(station: f64, height: f64, duration: usize) -> bool {
        (0.018..=0.18).contains(&station)
            && (0.003..=0.011).contains(&height)
            && (DESCENT + LIFT..=480_000).contains(&duration)
    }

    pub fn lower(&mut self, span: &Span, station: f64, height: f64, duration: usize) -> bool {
        if !Self::valid(station, height, duration) || station + 2. * HALF >= span.length {
            return false;
        }
        self.station = station;
        self.height = height;
        self.age = 0;
        self.duration = duration;
        self.creep = [0.; 2];
        self.load = 0.;
        self.locate(span);
        true
    }

    pub fn lift(&mut self) {
        self.duration = 0;
        self.age = 0;
        self.load = 0.;
    }

    pub fn checkpoint(&mut self, data: &mut [f64], restore: bool) -> bool {
        if restore {
            if data[3] != 0.
                && (!Self::valid(data[0], data[1], data[3] as usize) || data[2] >= data[3])
                || data[2] < 0.
                || data[2] > data[3]
                || data[2].fract() != 0.
                || data[3].fract() != 0.
                || data[4..].iter().any(|x| !(0.0..=0.02).contains(x))
            {
                return false;
            }
            self.station = data[0];
            self.height = data[1];
            self.age = data[2] as usize;
            self.duration = data[3] as usize;
            self.creep.copy_from_slice(&data[4..]);
        } else {
            data.copy_from_slice(&[
                self.station,
                self.height,
                self.age as f64,
                self.duration as f64,
                self.creep[0],
                self.creep[1],
            ]);
        }
        true
    }

    pub fn clearance(&self) -> f64 {
        self.gap(self.age)
    }

    fn gap(&self, t: usize) -> f64 {
        if t < DESCENT {
            CLEAR * ease(1. - t as f64 / DESCENT as f64)
        } else if self.duration - t < LIFT {
            CLEAR * ease(1. - (self.duration - t) as f64 / LIFT as f64)
        } else {
            0.
        }
    }

    /// Static deflection at the old fret once its support lets go.
    /// For a taut span of length L, load F at x < a, the depression
    /// at a is F x (1-a/L) / tension. Only the relaxed spring load
    /// follows this slow motion. Vibrations transfer in Span::restop.
    pub fn sag(&self, span: &Span, fret: f64) -> f64 {
        if self.duration == 0 || span.length >= span.length_at(fret) {
            return 0.;
        }
        let moment: f64 = self
            .stations()
            .into_iter()
            .zip(self.creep)
            .map(|(x, q)| x * K * q * (1. + 10. * (q / DEPTH).powi(2)))
            .sum();
        moment * (1. - span.length / span.length_at(fret)) / span.card[1]
    }

    pub fn press(&mut self, span: &mut Span, rise: f64, velocity: f64) {
        self.load = 0.;
        if self.age >= self.duration {
            return;
        }
        let gap = self.gap(self.age);
        self.age += 1;
        let speed = (self.gap(self.age) - gap) / DT;
        for (i, at) in self.stations().into_iter().enumerate() {
            let p = &self.patches[i];
            let q = &mut self.creep[i];
            let x = (self.overlap[i] + rise * at / span.length - gap + span.observe(p)[0]).max(0.);
            let spring = K * (x * (1. + 10. * (x / DEPTH).powi(2)) + 0.85 * (x - *q));
            *q += DT / (0.009 + DT) * (x - *q);
            if x > 0. {
                // Finite contact line grows continuously on first touch.
                let area = AREA * (x / (0.5 * span.card[7])).min(1.).sqrt();
                let z = area * (DENSITY * E).sqrt();
                let relative = speed - velocity * at / span.length;
                self.load += span.compress(p, spring, relative, [z, z / 3f64.sqrt()], 0.62);
            }
        }
        if self.age == self.duration {
            self.duration = 0;
            self.age = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_held_patch_balances_the_saddle_and_lifts_clear() {
        let mut s = Span::new([0.65, 60., 0.001, 0., 0., 0., 1., 0.0008, 0.0003, 0.006]);
        assert!(s.tune(0.));
        let mut pad = Cushion::default();
        assert!(!pad.lower(&s, f64::NAN, 0.005, 48000));
        assert!(!pad.lower(&s, 0.1, 0.005, DESCENT + LIFT - 1));
        assert!(pad.lower(&s, 0.1, 0.005, 48000));
        for t in 0..48000 {
            pad.press(&mut s, 0., 0.);
            if t == 0 || t == 47999 {
                assert_eq!(pad.load, 0.);
            }
            if t == 40000 {
                // Moments about the far support. The centre of pressure
                // lies within one patch of the centre of the hand.
                let saddle: f64 = s.terms.iter().map(|h| -h.beta * h.motion[0][0]).sum();
                assert!(pad.load > 0.);
                assert!((saddle / pad.load - (1. - 0.1 / s.length)).abs() < 0.01);
            }
            for h in &mut s.terms[..s.count] {
                h.pole.advance(&mut h.motion[0]);
            }
        }
        assert_eq!(pad.clearance(), CLEAR);
        let mut bad = [0.1, 0.005, 48000., 48000., 0., 0.];
        assert!(!pad.checkpoint(&mut bad, true));
    }
}
