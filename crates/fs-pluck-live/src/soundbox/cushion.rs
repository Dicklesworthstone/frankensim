//! Finite compliant surface laid across a span, e.g. the ulnar side
//! of the hand. Two contact areas can touch and leave separately.
//! Several spans can push back on a single moving support, as when
//! seating a cable loom, pressing a wire rack or holding down a warp.
use super::{
    DT,
    span::{Patch, Span},
};
use fs_biomech::limb::{Arm, STUDY_ARM, Travel};
use fs_biomech::pulp::Relaxing;

pub(super) const STATE: usize = 6;
const DESCENT: usize = 1728; // 36 ms
const LIFT: usize = 5760; // 120 ms, ease off before the next stroke
pub(super) const CLEAR: f64 = 0.0035;
pub(super) const HALF: f64 = 0.00325;

// Same assumed 100 kPa tissue and parallel relaxing branch as a pad.
// Local half-space impedances A sqrt(rho E), A sqrt(rho G) approximate
// unresolved waves leaving the macroscopic compression coordinate.
const DEPTH: f64 = 0.0065;
const AREA: f64 = 2. * HALF * 0.004;
const E: f64 = 100_000.;
const K: f64 = AREA * E / DEPTH;
const DENSITY: f64 = 1000.;

/// Finite contact line grows continuously on first touch. The
/// stationary pad and a single palm patch use the same footprint.
pub(super) fn impedance(x: f64, radius: f64) -> [f64; 2] {
    let area = AREA * (x / radius).min(1.).sqrt();
    let z = area * (DENSITY * E).sqrt();
    [z, z / 3f64.sqrt()]
}

// The same lumped tissue law throughout the contact and the slow
// release of a backing support. Rate loss is handled by the two
// impedances at the post-impulse velocity in Span::compress.
const TISSUE: Relaxing = Relaxing {
    relaxed: K,
    transient: 0.85 * K,
    cubic: 10. * K / (DEPTH * DEPTH),
    limit_m: f64::INFINITY,
    floor: 1.,
    relax_s: 0.009,
    rate_s_m: 0.,
};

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

fn command(t: usize, duration: usize) -> f64 {
    if t < DESCENT {
        CLEAR * ease(1. - t as f64 / DESCENT as f64)
    } else if duration.saturating_sub(t) < LIFT {
        CLEAR * ease(1. - duration.saturating_sub(t) as f64 / LIFT as f64)
    } else {
        0.
    }
}

pub(super) const GUIDE: usize = 11;

/// Projection of a fixed-orientation approach on the plane through
/// the shoulder and guide. The perpendicular distance is constant.
/// Inertias, rate limits and velocity servo are the shared study arm's.
#[derive(Default)]
pub(super) struct Guide {
    geometry: [f64; 5],
    travel: Travel,
    age: usize,
    duration: usize,
    departure: usize,
}

impl Guide {
    pub fn start(geometry: [f64; 5], duration: usize, departure: usize) -> Option<Self> {
        if !(DESCENT + LIFT..=480_000).contains(&duration) || departure > 48_000 {
            return None;
        }
        let mut g = Self {
            geometry,
            duration,
            departure,
            ..Self::default()
        };
        g.reach()?;
        g.travel.position = CLEAR;
        g.reach()?;
        Some(g)
    }

    fn reach(&self) -> Option<fs_biomech::limb::Reach> {
        let [x, y, upper, forearm, mass] = self.geometry;
        let arm = Arm {
            upper,
            forearm,
            ..STUDY_ARM
        };
        arm.reach(x + self.travel.position, y, 0., mass)
    }

    pub fn motion(&self) -> Option<[f64; 2]> {
        (self.duration > 0).then_some([self.travel.position, self.travel.speed])
    }

    pub fn advance(&mut self, force: f64) -> bool {
        if self.duration == 0 {
            return true;
        }
        let Some(reach) = self.reach() else {
            return false;
        };
        self.travel
            .track(reach, command(self.age, self.duration), force * DT, DT);
        self.age += 1;
        if self.age >= self.duration + self.departure {
            *self = Self::default();
        }
        true
    }

    pub fn checkpoint(&mut self, data: &mut [f64], restore: bool) -> bool {
        if restore {
            if data.iter().all(|&v| v == 0.) {
                *self = Self::default();
                return true;
            }
            let [position, speed, correction, age, duration, departure] =
                data[5..].try_into().unwrap();
            if [age, duration, departure]
                .iter()
                .any(|v| *v < 0. || v.fract() != 0.)
                || age >= duration + departure
            {
                return false;
            }
            let Some(mut g) = Self::start(
                data[..5].try_into().unwrap(),
                duration as usize,
                departure as usize,
            ) else {
                return false;
            };
            g.age = age as usize;
            g.travel = Travel {
                position,
                speed,
                correction,
            };
            if g.reach().is_none() {
                return false;
            }
            *self = g;
        } else {
            data[..5].copy_from_slice(&self.geometry);
            data[5..].copy_from_slice(&[
                self.travel.position,
                self.travel.speed,
                self.travel.correction,
                self.age as f64,
                self.duration as f64,
                self.departure as f64,
            ]);
        }
        true
    }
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
        command(self.age, self.duration)
    }

    /// Static deflection and downward preload at the releasing support.
    /// For a taut span of length L, load F at x < a, the depression
    /// at a is F x (1-a/L) / tension. Only the relaxed spring load
    /// follows this slow motion. Vibrations transfer in Span::restop.
    pub fn release(&self, span: &Span, fret: f64) -> (f64, f64) {
        if self.duration == 0 || span.length >= span.length_at(fret) {
            return (0., 0.);
        }
        let mut moment = 0.;
        let mut preload = 0.;
        for (i, x) in self.stations().into_iter().enumerate() {
            let q = self.creep[i];
            let load = TISSUE.force(q, q, 0.);
            moment += x * load;
            preload += span.far_share(&self.patches[i]) * load;
        }
        let sag = moment * (1. - span.length / span.length_at(fret)) / span.card[1];
        (sag, preload)
    }

    pub fn press(&mut self, span: &mut Span, rise: f64, velocity: f64, motion: Option<[f64; 2]>) {
        self.load = 0.;
        if self.age >= self.duration {
            return;
        }
        let [gap, speed] = motion.unwrap_or_else(|| {
            let gap = self.clearance();
            [gap, (command(self.age + 1, self.duration) - gap) / DT]
        });
        self.age += 1;
        for (i, at) in self.stations().into_iter().enumerate() {
            let p = &self.patches[i];
            let q = &mut self.creep[i];
            let x = (self.overlap[i] + rise * at / span.length - gap + span.observe(p)[0]).max(0.);
            let spring = TISSUE.force(x, *q, 0.);
            *q = TISSUE.relax(*q, x, DT);
            if x > 0. {
                let z = impedance(x, 0.5 * span.card[7]);
                let relative = speed - velocity * at / span.length;
                self.load += span.compress(p, spring, [relative, 0.], z, 0.62)[0];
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
            pad.press(&mut s, 0., 0., None);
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
