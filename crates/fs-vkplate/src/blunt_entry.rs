//! The load of a blunt body landing on matter that must get out of its way: a
//! float or a hull on water, a raindrop on a leaf or a roof, a wave on a pile,
//! soft tissue on a hard or a taut surface.
//!
//! At first touch the wetted width of a round body grows infinitely faster
//! than the body moves, so a finite mass is set moving at once and the load
//! starts at its peak (Wagner 1932). Only the curvature of the gap between the
//! two bodies counts there, so it does not matter which of them is the soft
//! one. For a cylinder of radius `R` and length `L` at the depth `s`
//!
//! `F = C(s) rho R L v^2`, `C(s) = 5.15 (R / (R + 9.5 s) + 0.0535 s / R)`,
//!
//! which is the hyperbola with a linear correction that Campbell and Weynberg
//! (1980) put through their measured forces and pressures (printed by the U.S.
//! Bureau of Safety and Environmental Enforcement, report 776AA, table 5.2;
//! theory gives 2 pi at first touch, von Karman's flat surface pi).
//!
//! The load is written as momentum given to the mass that is set moving,
//! `F = v dM/dt` with `M(s) = rho R L int_0^s C`, and stepped over the same two
//! intervals as the contact's elastic force: the step's gain in `M` times the
//! step's mean speed. So the impulse does not depend on where between two
//! samples the bodies met, and the work is never negative: that energy leaves
//! with the matter pushed aside. On the way out there is no load, since the
//! matter cannot pull.
//!
//! A body whose axis comes down at an angle to the surface wets one end first
//! and the rest of its length in turn: a bow going into a wave, a pile that a
//! wave crosses aslant, a pad that rolls on. Each slice across the axis then
//! carries the load of its own depth `s - x tan(pitch)` (strip theory, as for
//! a slender hull), and `M` is the mean of `M` over the length. The load
//! starts at zero and has no peak before the far end is wet.
//!
//! An underside that curves along its length too, a keel with rocker, a tyre, a
//! finger pad, touches at one point and wets both ways from there. The slice at
//! the station `x` from the point that is level lands when the body is
//! `x^2 / (2 Q)` in, for a curve of radius `Q`, and the mean over the length has
//! a closed form. The load then grows as the root of the depth. At any angle
//! such a body lands on its curve, not on its end, as long as the curve goes on
//! that far.
//!
//! What is left out: air trapped under the body, the inertia `M dv/dt` of the
//! mass already moving (it belongs to the body's own mass if that is given
//! whole), flow along the axis of a pitched or curved body, the turning moment that its
//! one-sided load has, and, for tissue, its shear stiffness, which is the
//! contact's elastic law beside this one.

use fs_math::det;

/// First-touch coefficient, the depth over which it falls and its late rise
/// (Campbell and Weynberg 1980).
const PEAK: f64 = 5.15;
const FALL: f64 = 9.5;
const RISE: f64 = 0.0535;

/// A round body of `radius` [m] and `length` [m] landing side on; `density`
/// [kg/m^3] is that of the matter that has to move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BluntEntry {
    density: f64,
    radius: f64,
    length: f64,
    /// How much deeper the end that lands first is than the other, in radii.
    lead: f64,
    /// Set where the underside is curved along its length; `lead` is then zero.
    keel: Option<Keel>,
}

/// An underside that runs as the parabola `bend x^2` along its length, all in radii of its section: `x` is the station
/// from where the parabola is level, `from` and `to` are the body's ends.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Keel {
    bend: f64,
    from: f64,
    to: f64,
}

impl Keel {
    /// With the body's lowest point `u` deep: the depth of the level point, whether the body has it or not, and the
    /// stations between which the underside is wet.
    fn wet(&self, u: f64) -> (f64, f64, f64) {
        let lowest = self.from.max(0.0);
        let level = u + self.bend * lowest * lowest;
        let reach = det::sqrt(level / self.bend);
        (level, self.from.max(-reach), self.to.min(reach))
    }

    /// `c = 1 + FALL level`, and for `t = x sqrt(FALL bend / c)`, which stays inside -1..1, `artanh(t) / t * x`.
    fn drawn_out(&self, level: f64, x: f64) -> (f64, f64) {
        let c = 1.0 + FALL * level;
        let scale = det::sqrt(FALL * self.bend / c);
        let t = scale * x;
        (c, 0.5 * (t.ln_1p() - (-t).ln_1p()) / scale)
    }

    /// The mean over the length of `1 / (1 + FALL w) + RISE w`, `w = level - bend x^2` being a slice's own depth.
    fn load(&self, u: f64) -> f64 {
        let (level, from, to) = self.wet(u);
        let upto = |x: f64| {
            let (c, drawn_out) = self.drawn_out(level, x);
            drawn_out / c + RISE * x * (level - self.bend * x * x / 3.0)
        };
        (upto(to) - upto(from)) / (self.to - self.from)
    }

    /// The mean over the length of `ln(1 + FALL w) / FALL + RISE w^2 / 2`: `load` added up over the depth.
    fn mass(&self, u: f64) -> f64 {
        let (level, from, to) = self.wet(u);
        let upto = |x: f64| {
            let y = self.bend * x * x;
            let (_, drawn_out) = self.drawn_out(level, x);
            (x * (FALL * (level - y)).ln_1p() + 2.0 * (drawn_out - x)) / FALL
                + 0.5 * RISE * x * (level * level - 2.0 * level * y / 3.0 + y * y / 5.0)
        };
        (upto(to) - upto(from)) / (self.to - self.from)
    }
}

/// `int_0^u (ln(1 + FALL w) / FALL + RISE w^2 / 2) dw`: the entrained mass of a slice, added up over slices whose
/// depths in radii run from 0 to `u`.
fn slices(u: f64) -> f64 {
    let x = FALL * u;
    ((1.0 + x) * x.ln_1p() - x) / (FALL * FALL) + RISE * u * u * u / 6.0
}

impl BluntEntry {
    /// # Errors
    /// Refuses a density, radius or length that is not positive and finite.
    pub fn new(density: f64, radius: f64, length: f64) -> Result<BluntEntry, String> {
        if [density, radius, length].iter().all(|v| v.is_finite() && *v > 0.0) {
            Ok(BluntEntry { density, radius, length, lead: 0.0, keel: None })
        } else {
            Err(format!(
                "a blunt entry needs a positive density, radius and length, got {density} kg/m^3, {radius} m and {length} m"
            ))
        }
    }

    /// The same body coming down with its axis at `pitch` [rad] to the surface; depths are then those of the end that
    /// lands first.
    ///
    /// # Errors
    /// Refuses an angle below zero or above 45 degrees, where the end and not the side lands.
    pub fn pitched(self, pitch: f64) -> Result<BluntEntry, String> {
        if (0.0..=std::f64::consts::FRAC_PI_4).contains(&pitch) {
            Ok(BluntEntry { lead: self.length * det::tan(pitch) / self.radius, keel: None, ..self })
        } else {
            Err(format!("a body lands on its side at 0 to {:.4} rad to the surface, not at {pitch}", std::f64::consts::FRAC_PI_4))
        }
    }

    /// The same body with its underside curved along its length too, `along` [m] being that curve's radius, and the
    /// underside's middle at `pitch` [rad] to the surface. Depths are those of its lowest point.
    ///
    /// # Errors
    /// Refuses a radius that is not positive and finite, and the angles that [`BluntEntry::pitched`] refuses.
    pub fn curved(self, along: f64, pitch: f64) -> Result<BluntEntry, String> {
        if !(along.is_finite() && along > 0.0) {
            return Err(format!("an underside curved along its length needs a positive radius, not {along} m"));
        }
        self.pitched(pitch)?;
        let (middle, half) = (along * det::tan(pitch) / self.radius, 0.5 * self.length / self.radius);
        let keel = Keel { bend: 0.5 * self.radius / along, from: middle - half, to: middle + half };
        Ok(BluntEntry { lead: 0.0, keel: Some(keel), ..self })
    }

    /// Below this lead the slices land together, to a part in a million of the load.
    fn is_level(&self) -> bool {
        self.lead < 1e-6
    }

    /// The load's coefficient `F / (rho R L v^2)` at `depth` [m].
    #[must_use]
    pub fn coefficient(&self, depth: f64) -> f64 {
        let s = depth.max(0.0) / self.radius;
        if let Some(keel) = &self.keel {
            PEAK * keel.load(s)
        } else if self.is_level() {
            PEAK * (1.0 / (1.0 + FALL * s) + RISE * s)
        } else {
            let slice = |u: f64| (FALL * u).ln_1p() / FALL + 0.5 * RISE * u * u;
            PEAK * (slice(s) - slice((s - self.lead).max(0.0))) / self.lead
        }
    }

    /// The mass [kg] set moving by the time the body is `depth` [m] in.
    #[must_use]
    pub fn mass(&self, depth: f64) -> f64 {
        self.gain(0.0, depth.max(0.0))
    }

    /// `mass(to) - mass(from)` for `0 <= from <= to`; without cancellation for a level body.
    fn gain(&self, from: f64, to: f64) -> f64 {
        let (a, b) = (from / self.radius, to / self.radius);
        let whole = self.density * self.radius * self.radius * self.length * PEAK;
        if let Some(keel) = &self.keel {
            whole * (keel.mass(b) - keel.mass(a))
        } else if self.is_level() {
            let fallen = (FALL * (b - a) / (1.0 + FALL * a)).ln_1p() / FALL;
            whole * (fallen + 0.5 * RISE * (b - a) * (b + a))
        } else {
            let wet = |u: f64| slices(u) - slices((u - self.lead).max(0.0));
            whole * (wet(b) - wet(a)) / self.lead
        }
    }

    /// The load [N] of the two steps of `k` [s] from the depth `previous` to
    /// `d`, and its derivative by `d`. It rises with `d`, so an implicit
    /// contact solve has one root.
    pub(crate) fn load(&self, d: f64, previous: f64, k: f64) -> (f64, f64) {
        let from = previous.max(0.0);
        if d <= from {
            return (0.0, 0.0);
        }
        let (time, gain) = (2.0 * k, self.gain(from, d));
        let speed = (d - previous) / time;
        let slope = self.coefficient(d) * self.density * self.radius * self.length;
        (speed * gain / time, (gain / time + speed * slope) / time)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, Contact, Instrument, Law};

    /// A free body of `mass` [kg] meeting the entry at `speed`, with nothing
    /// else acting on it: (depth, speed) at every step until `seconds`.
    fn drop(entry: BluntEntry, mass: f64, speed: f64, rate: f64, offset: f64, seconds: f64) -> Vec<(f64, f64)> {
        let mut ins = Instrument::new(rate);
        let k = 1.0 / rate;
        let body = ins.add(Body::point("float", mass));
        ins.bodies[body].w[0] = -offset * speed * k;
        ins.bodies[body].wp[0] = -(1.0 + offset) * speed * k;
        let mut surface = Contact::new(vec![(body, 0, 1.0)], vec![], 0.0, Law::Power { k: 0.0, alpha: 1.5, mu: 0.0 });
        surface.entry = Some(entry);
        ins.contacts.push(surface);
        let mut last = ins.bodies[body].w[0];
        (0..(seconds * rate) as usize)
            .map(|_| {
                ins.try_step(&mut []).unwrap();
                let now = ins.bodies[body].w[0];
                let row = (0.5 * (now + last), (now - last) * rate);
                last = now;
                row
            })
            .collect()
    }

    #[test]
    fn a_float_dropped_on_water_slows_as_its_entrained_mass_grows() {
        // A 20 kg pipe, 0.1 m in radius and 1 m long, meets calm water at 4 m/s. With no other force
        // m dv = -v dM, so v = V exp(-M(s) / m) at every depth. M is integrated here from the printed
        // coefficient by Simpson's rule, not by the closed form that is stepped.
        let water = BluntEntry::new(1000.0, 0.1, 1.0).unwrap();
        let printed = |s: f64| 5.15 * (0.1 / (0.1 + 9.5 * s) + 0.0535 * s / 0.1);
        let mass = |s: f64| {
            let n = 400;
            let h = s / f64::from(n);
            let sum: f64 = (0..=n)
                .map(|i| printed(f64::from(i) * h) * if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 })
                .sum();
            1000.0 * 0.1 * sum * h / 3.0
        };
        assert!((water.mass(0.05) / mass(0.05) - 1.0).abs() < 1e-7);
        for offset in [0.0, 0.3, 0.9] {
            let path = drop(water, 20.0, 4.0, 48_000.0, offset, 0.02);
            let (depth, speed) = *path.last().unwrap();
            assert!(depth > 0.03 && speed < 0.7 * 4.0, "{depth} m at {speed} m/s");
            for &(s, v) in path.iter().filter(|(s, _)| *s > 1e-3) {
                let expected = 4.0 * (-mass(s) / 20.0).exp();
                assert!((v / expected - 1.0).abs() < 2e-3, "{s} m: {v} against {expected} m/s");
            }
        }
        // a lighter pipe is stopped sooner, a wrong density is noticed
        let (s, v) = *drop(BluntEntry::new(1100.0, 0.1, 1.0).unwrap(), 20.0, 4.0, 48_000.0, 0.0, 0.02).last().unwrap();
        assert!((v / (4.0 * (-mass(s) / 20.0).exp()) - 1.0).abs() > 0.02);
    }

    #[test]
    fn the_load_starts_at_the_measured_peak_and_never_drives_or_pulls() {
        // A finger's last joint: 1100 kg/m^3, 8 mm, 30 mm, at 5 m/s. C = 5.15 at first touch.
        let finger = BluntEntry::new(1100.0, 0.008, 0.03).unwrap();
        let k = 1.0 / 768_000.0;
        let step = 2.0 * 5.0 * k;
        let (force, _) = finger.load(step, 0.0, k);
        let peak = 5.15 * 1100.0 * 0.008 * 0.03 * 25.0;
        assert!((force / peak - 1.0).abs() < 0.02, "{force} against {peak} N");
        assert!(finger.coefficient(0.0) == 5.15 && finger.coefficient(0.008 / 9.5) < 0.51 * 5.15);
        // half the step in the air gives half the momentum
        let (half, _) = finger.load(0.5 * step, -0.5 * step, k);
        assert!((half / peak - 0.5).abs() < 0.01);
        // out of contact, at rest and on the way out there is no load
        for (d, previous) in [(-1e-4, -2e-4), (1e-3, 1e-3), (1e-3, 2e-3), (-1e-4, 1e-3)] {
            assert_eq!(finger.load(d, previous, k), (0.0, 0.0));
        }
        // the slope is the load's own, and positive
        for (d, previous) in [(2e-5, -3e-5), (1e-3, 0.99e-3), (4e-3, 3.98e-3)] {
            let h = 1e-6 * (d - previous);
            let numeric = (finger.load(d + h, previous, k).0 - finger.load(d - h, previous, k).0) / (2.0 * h);
            let (_, slope) = finger.load(d, previous, k);
            assert!(slope > 0.0 && (slope / numeric - 1.0).abs() < 1e-5, "{slope} against {numeric}");
        }
        for bad in [(0.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, f64::NAN)] {
            assert!(BluntEntry::new(bad.0, bad.1, bad.2).is_err());
        }
    }

    #[test]
    fn a_pitched_float_wets_from_one_end_and_loads_no_harder_than_its_wet_part() {
        // The pipe of the first test with its axis 0.06 rad to the water: one end is 60 mm deeper than the other.
        let level = BluntEntry::new(1000.0, 0.1, 1.0).unwrap();
        let pitched = level.pitched(0.06).unwrap();
        let lead = 0.06f64.tan();
        for depth in [0.004, 0.5 * lead, lead, 0.09] {
            // its mass is that of 1000 level slices, each as deep as its own place
            let summed: f64 = (0..1000).map(|i| level.mass(depth - (f64::from(i) + 0.5) * 1e-3 * lead)).sum::<f64>() / 1000.0;
            assert!((pitched.mass(depth) / summed - 1.0).abs() < 1e-3, "{depth} m: {} against {summed} kg", pitched.mass(depth));
        }
        // at a steady speed the load starts at zero, grows until the far end is wet and falls from there
        assert_eq!(pitched.coefficient(0.0), 0.0);
        let most = (1..=300).map(|i| f64::from(i) * 0.01 * lead).max_by(|&a, &b| pitched.coefficient(a).total_cmp(&pitched.coefficient(b))).unwrap();
        assert!((most / lead - 1.0).abs() < 1e-9 && pitched.coefficient(most) < 0.4 * level.coefficient(0.0), "at {most} m, {}", pitched.coefficient(most));
        // the momentum law holds whatever the angle: m dv = -v dM
        for offset in [0.0, 0.7] {
            for (s, v) in drop(pitched, 20.0, 4.0, 48_000.0, offset, 0.03).into_iter().filter(|(s, _)| *s > 1e-3) {
                let expected = 4.0 * (-pitched.mass(s) / 20.0).exp();
                assert!((v / expected - 1.0).abs() < 2e-3, "{s} m: {v} against {expected} m/s");
            }
        }
        // a level body is the limit, the slope is the load's own, and the end does not land for the side
        assert_eq!(level.pitched(0.0).unwrap(), level);
        assert!((level.pitched(1e-5).unwrap().mass(0.03) / level.mass(0.03) - 1.0).abs() < 1e-3);
        let k = 1.0 / 48_000.0;
        for (d, previous) in [(2e-5, -3e-5), (0.03, 0.0299), (lead + 1e-5, lead - 1e-5), (0.09, 0.0899)] {
            let h = 1e-4 * (d - previous);
            let numeric = (pitched.load(d + h, previous, k).0 - pitched.load(d - h, previous, k).0) / (2.0 * h);
            let (_, slope) = pitched.load(d, previous, k);
            assert!(slope > 0.0 && (slope / numeric - 1.0).abs() < 1e-4, "{slope} against {numeric} at {d} m");
        }
        for bad in [-0.01, 0.8, f64::NAN] {
            assert!(level.pitched(bad).is_err());
        }
    }

    #[test]
    fn a_keel_with_rocker_touches_at_a_point_and_wets_both_ways() {
        // The pipe of the first test bent to a radius of 4 m: its ends stand 31 mm higher than its middle. Then the same
        // keel trimmed so far that its end lands first.
        let level = BluntEntry::new(1000.0, 0.1, 1.0).unwrap();
        for pitch in [0.0, 0.05, 0.3] {
            let keel = level.curved(4.0, pitch).unwrap();
            let (middle, lowest) = (4.0 * pitch.tan(), (4.0 * pitch.tan() - 0.5).max(0.0));
            for depth in [0.002, 0.02, 0.04, 0.2] {
                // its mass is that of 4000 level slices, each landing when the curve says
                let summed: f64 = (0..4000)
                    .map(|i| middle - 0.5 + (f64::from(i) + 0.5) / 4000.0)
                    .map(|x| level.mass(depth - (x * x - lowest * lowest) / 8.0))
                    .sum::<f64>()
                    / 4000.0;
                assert!((keel.mass(depth) / summed - 1.0).abs() < 1e-3, "{pitch} rad, {depth} m: {} against {summed} kg", keel.mass(depth));
            }
            // the momentum law holds here too: m dv = -v dM
            for (s, v) in drop(keel, 20.0, 4.0, 48_000.0, 0.7, 0.03).into_iter().filter(|(s, _)| *s > 1e-3) {
                let expected = 4.0 * (-keel.mass(s) / 20.0).exp();
                assert!((v / expected - 1.0).abs() < 2e-3, "{s} m: {v} against {expected} m/s");
            }
            // the slope is the load's own, and positive
            let k = 1.0 / 48_000.0;
            for (d, previous) in [(2e-5, -3e-5), (0.03, 0.0299), (0.09, 0.0899)] {
                let h = 1e-4 * (d - previous);
                let numeric = (keel.load(d + h, previous, k).0 - keel.load(d - h, previous, k).0) / (2.0 * h);
                let (_, slope) = keel.load(d, previous, k);
                assert!(slope > 0.0 && (slope / numeric - 1.0).abs() < 1e-4, "{slope} against {numeric} at {d} m");
            }
        }
        // Barely in, only 2 sqrt(2 Q s) of its length is wet, each slice still at its first load.
        let keel = level.curved(4.0, 0.0).unwrap();
        let s = 1e-6;
        assert!((keel.coefficient(s) / (5.15 * 2.0 * (8.0 * s).sqrt()) - 1.0).abs() < 1e-3, "{}", keel.coefficient(s));
        // A keel that is all but straight is the straight one, level or not.
        assert!((level.curved(1e5, 0.0).unwrap().mass(0.03) / level.mass(0.03) - 1.0).abs() < 1e-3);
        assert!((level.curved(1e4, 0.06).unwrap().mass(0.03) / level.pitched(0.06).unwrap().mass(0.03) - 1.0).abs() < 1e-2);
        assert!(level.curved(0.0, 0.0).is_err() && level.curved(f64::INFINITY, 0.0).is_err() && level.curved(4.0, -0.1).is_err());
    }
}
