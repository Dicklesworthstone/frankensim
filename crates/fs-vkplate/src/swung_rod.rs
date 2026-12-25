//! A slender elastic rod in free flight that meets one thing or several at
//! once: a pipe dropped across a kerb, a door that swings against its stop, a
//! ladder falling on a ledge, a stick that lands on a film and on the ring
//! that holds it.
//!
//! The rod is a round bar whose radius varies along it, cut into short rigid
//! links with a spring `E I / dx` in every joint and the mass of each cell in
//! its joint (Hencky's chain). Its motion is the sum of its own free shapes:
//! two rigid ones, then the bending ones up to a chosen frequency. Each shape
//! is one degree of freedom of a [`Body`], so every contact law of this crate
//! acts on it through [`FreeRod::at`], and contacts that act together are
//! solved together.
//!
//! In flight nothing holds it. No claim for what does: a hinge, or a hand,
//! whose flesh is so soft that it answers long after a short blow is over.
//! Left out: shear and rotary inertia (the wave must be long against the
//! thickness), the rod's own sound, and any motion but the one across it in
//! the plane of the blow.

use crate::{Body, Instrument};
use fs_la::eigen::householder_eigh;
use std::f64::consts::PI;

/// Links of the chain. The second bending line of a uniform bar is then right to 0.1 %.
const LINKS: usize = 120;

/// A round bar.
#[derive(Clone, Copy, Debug)]
pub struct Rod<'a> {
    /// Stations along it and the radius there [m], linear in between.
    pub profile: &'a [(f64, f64)],
    /// Young's modulus along it [Pa].
    pub young: f64,
    /// Density [kg/m^3].
    pub density: f64,
    /// The share of its strain energy a bending wave loses per radian.
    pub loss_factor: f64,
}

/// A rod's free shapes as one body.
#[derive(Clone)]
pub struct FreeRod {
    /// One degree of freedom per shape, each of unit mass.
    pub body: Body,
    /// Their frequencies [Hz]; the two rigid ones are zero.
    pub hz: Vec<f64>,
    joints: Vec<f64>,
    masses: Vec<f64>,
    /// Displacement of every joint, shape by shape.
    shapes: Vec<Vec<f64>>,
}

impl Rod<'_> {
    fn radius(&self, x: f64) -> f64 {
        self.profile.windows(2).find(|w| x <= w[1].0).map_or(0.0, |w| w[0].1 + (x - w[0].0) / (w[1].0 - w[0].0) * (w[1].1 - w[0].1))
    }

    /// The free shapes up to `up_to_hz`.
    pub fn free(&self, name: &str, up_to_hz: f64) -> Result<FreeRod, String> {
        let ordered = self.profile.len() >= 2 && self.profile.windows(2).all(|w| w[1].0 > w[0].0);
        let solid = self.profile.iter().all(|p| p.0.is_finite() && p.1.is_finite() && p.1 >= 0.0);
        let positive = [self.young, self.density, up_to_hz].iter().all(|v| v.is_finite() && *v > 0.0);
        if !ordered || !solid || !positive || !(0.0..1.0).contains(&self.loss_factor) {
            return Err("a rod needs ordered stations with radii, a stiffness, a density, a loss factor below one and a band".into());
        }
        let (from, to) = (self.profile[0].0, self.profile[self.profile.len() - 1].0);
        let dx = (to - from) / LINKS as f64;
        let n = LINKS + 1;
        let joints: Vec<f64> = (0..n).map(|i| from + dx * i as f64).collect();
        // Each joint carries the bar within half a link of it, by Simpson's rule on eight slices.
        let masses: Vec<f64> = joints
            .iter()
            .map(|&x| {
                let (a, b) = ((x - 0.5 * dx).max(from), (x + 0.5 * dx).min(to));
                let area = |i: usize| PI * self.radius(a + (b - a) * i as f64 / 8.0).powi(2);
                let sum: f64 = (0..=8).map(|i| area(i) * if i % 8 == 0 { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 }).sum();
                self.density * sum * (b - a) / 24.0
            })
            .collect();
        if masses.iter().any(|m| !(*m > 0.0)) {
            return Err("a rod may not be cut through".into());
        }
        // (E I / dx^3) (w[i-1] - 2 w[i] + w[i+1])^2 / 2 is the energy of joint i.
        let mut stiff = vec![0.0; n * n];
        for i in 1..LINKS {
            let bend = self.young * PI * self.radius(joints[i]).powi(4) / (4.0 * dx.powi(3));
            for (a, u) in [(i - 1, 1.0), (i, -2.0), (i + 1, 1.0)] {
                for (b, v) in [(i - 1, 1.0), (i, -2.0), (i + 1, 1.0)] {
                    stiff[a * n + b] += bend * u * v / (masses[a] * masses[b]).sqrt();
                }
            }
        }
        let (values, vectors) = householder_eigh(&stiff, n);
        if values[1].abs() > 1e-4 * values[2] {
            return Err(format!("the rod's rigid motions are not free of its bending: {:e} against {:e}", values[1], values[2]));
        }
        let kept = (0..n).take_while(|&e| e < 2 || values[e].sqrt() <= 2.0 * PI * up_to_hz).count();
        let omega: Vec<f64> = (0..kept).map(|e| if e < 2 { 0.0 } else { values[e].sqrt() }).collect();
        let shapes = (0..kept).map(|e| (0..n).map(|i| vectors[i * n + e] / masses[i].sqrt()).collect()).collect();
        let springs: Vec<f64> = omega.iter().map(|w| w * w).collect();
        let losses: Vec<f64> = omega.iter().map(|w| 0.5 * self.loss_factor * w).collect();
        let body = Body::oscillators(name, &springs, &losses);
        Ok(FreeRod { body, hz: omega.iter().map(|w| w / (2.0 * PI)).collect(), joints, masses, shapes })
    }
}

impl FreeRod {
    /// How much each shape moves the rod at `x`: a contact's weights there.
    pub fn at(&self, x: f64) -> Result<Vec<(usize, f64)>, String> {
        let (from, dx) = (self.joints[0], self.joints[1] - self.joints[0]);
        let place = (x - from) / dx;
        if !(0.0..=LINKS as f64).contains(&place) {
            return Err(format!("{x} m is not on the rod"));
        }
        let i = (place as usize).min(LINKS - 1);
        let u = place - i as f64;
        Ok(self.shapes.iter().enumerate().map(|(e, s)| (e, s[i] * (1.0 - u) + s[i + 1] * u)).collect())
    }

    /// The rod as a rigid bar turned about `pivot` until `point` has moved by
    /// one metre, as amounts of its shapes.
    pub fn turned(&self, pivot: f64, point: f64) -> Result<Vec<f64>, String> {
        if !(pivot.is_finite() && point.is_finite()) || pivot == point {
            return Err("a turn needs a pivot and another point".into());
        }
        Ok(self.shapes.iter().map(|s| {
            self.joints.iter().zip(&self.masses).zip(s).map(|((x, m), w)| m * w * (x - pivot) / (point - pivot)).sum()
        }).collect())
    }

    /// Mass [kg] and centre of mass [m].
    #[must_use]
    pub fn mass(&self) -> (f64, f64) {
        let mass: f64 = self.masses.iter().sum();
        (mass, self.joints.iter().zip(&self.masses).map(|(x, m)| x * m).sum::<f64>() / mass)
    }
}

/// Something a swung rod meets.
#[derive(Clone, Debug)]
pub struct Touch {
    /// The rod's contact with it.
    pub contact: usize,
    /// Where on the rod [m].
    pub station: f64,
    /// Its points `(body, node, weight)`; none for something that does not move.
    pub surface: Vec<(usize, usize, f64)>,
    /// How far the straight rod still stands off it when it reaches the first one [m].
    pub gap: f64,
}

impl Launch {
    /// The flight that is waiting, out or in (`suspended`).
    pub(crate) fn pass_on(&mut self, c: &mut crate::suspended::Carry) -> Result<(), String> {
        let mut meets = self.contacts.len();
        c.count(&mut meets)?;
        c.bounded(meets)?;
        self.contacts.resize(meets, 0);
        self.contacts.iter_mut().try_for_each(|contact| c.count(contact))?;
        c.list(&mut self.shape)?;
        c.real(&mut self.speed)?;
        c.real(&mut self.clear)
    }
}

/// A body has one place and one speed: a second launch before the step that begins the first would replace it unheard.
const ONE_AT_A_TIME: &str = "a body is let go once in a step; its last launch has not begun yet";

/// A body about to be let go.
#[derive(Clone, Debug, Default)]
pub(crate) struct Launch {
    contacts: Vec<usize>,
    shape: Vec<f64>,
    speed: f64,
    clear: f64,
}

impl Launch {
    /// Whether it is for a body of `n` degrees of freedom and wakes only the first `contacts` contacts.
    pub(crate) fn fits(&self, n: usize, contacts: usize) -> bool {
        self.shape.len() == n && !self.contacts.is_empty() && self.contacts.iter().all(|&c| c < contacts)
    }
}

impl Instrument {
    /// Swing `rod`, which is `body` here, about `pivot` onto everything in
    /// `touches`; it reaches the first at `speed`, from `clear` metres away.
    ///
    /// # Errors
    /// Refuses a rod whose last swing has not begun, and what [`Instrument::launch`] refuses.
    pub fn swing(&mut self, rod: &FreeRod, body: usize, pivot: f64, speed: f64, clear: f64, touches: &[Touch]) -> Result<(), String> {
        if self.launches.iter().any(|l| l.0 == body) { return Err(ONE_AT_A_TIME.into()); }
        let first = touches.first().ok_or("a swing needs something to meet")?;
        let contacts: Vec<usize> = touches.iter().map(|t| t.contact).collect();
        for touch in touches {
            let side = rod.at(touch.station)?.into_iter().map(|(e, w)| (body, e, w)).collect();
            if touch.surface.iter().any(|t| t.0 == body || self.bodies.get(t.0).is_none_or(|b| t.1 >= b.n)) || !touch.gap.is_finite() {
                return Err("a swing meets points of other bodies, at a known distance".into());
            }
            let contact = self.contacts.get_mut(touch.contact).ok_or("a swing needs its contacts")?;
            (contact.a, contact.b, contact.gap) = (touch.surface.clone(), side, touch.gap);
        }
        self.launch(body, &rod.turned(pivot, first.station)?, speed, clear, &contacts)
    }

    /// Let `body` go at the next step. Its first contact starts `clear`
    /// metres open and closes at `speed`; every degree of freedom is placed
    /// and moves in proportion to `shape`, which moves that contact by one.
    /// All `contacts` wake together, and the body's others are retired.
    pub fn launch(&mut self, body: usize, shape: &[f64], speed: f64, clear: f64, contacts: &[usize]) -> Result<(), String> {
        let fits = self.bodies.get(body).is_some_and(|b| b.n == shape.len());
        let first = contacts.first().and_then(|&c| self.contacts.get(c));
        let moved: f64 = first.map_or(0.0, |c| c.b.iter().filter(|t| t.0 == body && t.1 < shape.len()).map(|t| t.2 * shape[t.1]).sum());
        if !fits || !((moved - 1.0).abs() <= 1e-6) {
            return Err(format!("a launch needs one value per degree of freedom that moves its first contact by one, not {moved}"));
        }
        if !(speed.is_finite() && speed > 0.0 && clear.is_finite() && clear >= 0.0)
            || contacts.iter().any(|&c| self.contacts.get(c).is_none_or(|c| c.b.is_empty() || c.b.iter().any(|t| t.0 != body)))
        {
            return Err("a launch needs a speed, a clearance and contacts whose second side is the body alone".into());
        }
        if self.launches.iter().any(|l| l.0 == body) { return Err(ONE_AT_A_TIME.into()); }
        self.launches.push((body, Launch { contacts: contacts.to_vec(), shape: shape.to_vec(), speed, clear }));
        Ok(())
    }

    pub(crate) fn let_go(&mut self, k: f64) {
        for (body, launch) in std::mem::take(&mut self.launches) {
            for (j, c) in self.contacts.iter_mut().enumerate() {
                if !launch.contacts.contains(&j) && c.a.iter().chain(&c.b).any(|t| t.0 == body) {
                    c.active = false;
                }
            }
            let c = &self.contacts[launch.contacts[0]];
            let surface: f64 = c.a.iter().map(|&(b, i, w)| w * self.bodies[b].w[i]).sum();
            let start = surface - c.gap + launch.clear;
            let b = &mut self.bodies[body];
            for (i, share) in launch.shape.iter().enumerate() {
                b.w[i] = start * share;
                b.wp[i] = (start + launch.speed * k) * share;
                b.wn[i] = (start - launch.speed * k) * share;
            }
            for &j in &launch.contacts {
                let c = &mut self.contacts[j];
                let side = |list: &[(usize, usize, f64)]| list.iter().map(|&(b, i, w)| w * self.bodies[b].w[i]).sum::<f64>();
                c.d_now = side(&c.a) - side(&c.b) - c.gap;
                c.active = true;
                if let Some(crush) = &mut c.crush {
                    crush.deepest = 0.0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Contact, Law};

    /// A steel scaffolding bar, 1.2 m long and 24 mm thick.
    const BAR: Rod<'static> = Rod { profile: &[(0.0, 0.012), (1.2, 0.012)], young: 2.05e11, density: 7850.0, loss_factor: 0.0 };

    /// The free bar's lines are `(beta L)^2 / (2 pi L^2) sqrt(E I / rho A)` with `cos cosh = 1`.
    #[test]
    fn a_free_bar_has_its_textbook_lines_and_weight() {
        let rod = BAR.free("bar", 500.0).unwrap();
        let unit = (2.05e11 * 0.012f64.powi(2) / 4.0 / 7850.0).sqrt() / (2.0 * PI * 1.44);
        assert_eq!(rod.hz.len(), 5);
        assert_eq!(rod.hz[..2], [0.0, 0.0]);
        for (hz, beta) in rod.hz[2..].iter().zip([4.730_040_7f64, 7.853_204_6, 10.995_607_8]) {
            assert!((hz / (beta * beta * unit) - 1.0).abs() < 2e-3, "{hz} Hz against {}", beta * beta * unit);
        }
        let (mass, centre) = rod.mass();
        assert!((mass / (7850.0 * PI * 0.012f64.powi(2) * 1.2) - 1.0).abs() < 1e-9 && (centre - 0.6).abs() < 1e-9);
        // A rigid turn is made of the rigid shapes alone, and moves every point as a lever does.
        let turn = rod.turned(0.0, 1.2).unwrap();
        assert!(turn[2..].iter().all(|q| q.abs() < 1e-6), "{turn:?}");
        for x in [0.0, 0.31, 0.9, 1.2] {
            let moved: f64 = rod.at(x).unwrap().iter().map(|&(e, w)| w * turn[e]).sum();
            assert!((moved - x / 1.2).abs() < 1e-9, "{x}: {moved}");
        }
    }

    /// Swing a bar about `pivot` against stops, and return the speeds
    /// of both its ends afterwards, its energy then over its energy before,
    /// and its bending energy over the same.
    fn swing(stops: &[(f64, f64)], pivot: f64, k: f64) -> ([f64; 2], f64, f64) {
        let rod = BAR.free("bar", 900.0).unwrap();
        let mut ins = Instrument::new(48_000.0);
        let body = ins.add(rod.body.clone());
        let touches: Vec<Touch> = stops.iter().enumerate().map(|(contact, &(station, gap))| Touch { contact, station, surface: vec![], gap }).collect();
        for _ in stops {
            let mut stop = Contact::new(vec![], vec![(body, 0, 1.0)], 0.0, Law::Power { k, alpha: 1.5, mu: 0.0 });
            stop.active = false;
            ins.contacts.push(stop);
        }
        assert!(ins.stability().0 < 0.1);
        let q = rod.turned(pivot, stops[0].0).unwrap();
        ins.swing(&rod, body, pivot, 2.0, 1e-4, &touches).unwrap();
        for _ in 0..4800 {
            ins.step(&mut []);
        }
        assert!(ins.contacts.iter().all(|c| c.force == 0.0 && c.peak_force > 0.0), "it is still there, or missed");
        let b = &ins.bodies[body];
        let speed: Vec<f64> = b.w.iter().zip(&b.wp).map(|(w, p)| (w - p) * 48_000.0).collect();
        let bending: f64 = (2..b.n).map(|e| 0.5 * speed[e].powi(2) + 0.5 * (2.0 * PI * rod.hz[e] * 0.5 * (b.w[e] + b.wp[e])).powi(2)).sum();
        let rigid: f64 = speed[..2].iter().map(|v| 0.5 * v * v).sum();
        let before: f64 = q.iter().map(|a| 0.5 * (2.0 * a).powi(2)).sum();
        let end = |x: f64| rod.at(x).unwrap().iter().take(2).map(|&(e, w)| w * speed[e]).sum::<f64>();
        ([end(0.0), end(1.2)], (rigid + bending) / before, bending / before)
    }

    /// Oracle: a door stopped at two thirds of its width leaves its hinge at
    /// rest, because that is the bar's centre of percussion. It swings back as
    /// fast as it came. Stopped at its edge, the hinge would be kicked with
    /// `J (1/m - (L/2)^2 / I)`, where `J = 2 v / (1/m + (L/2)^2 / I)`: that is -v.
    /// The stop is soft against the bar's bending, so the bar stays straight.
    #[test]
    fn a_door_stopped_at_two_thirds_of_its_width_spares_its_hinge() {
        let ([hinge, edge], energy, bending) = swing(&[(0.8, 0.0)], 0.0, 2e5);
        assert!(bending < 0.02 && (energy - 1.0).abs() < 0.02, "energy {energy}, of it bending {bending}");
        assert!(hinge.abs() < 0.05 && (edge / 3.0 - 1.0).abs() < 0.02, "hinge {hinge}, edge {edge} m/s");
        let ([hinge, edge], energy, _) = swing(&[(1.2, 0.0)], 0.0, 2e5);
        assert!((energy - 1.0).abs() < 0.02 && (edge / 2.0 - 1.0).abs() < 0.03, "energy {energy}, edge {edge}");
        assert!((hinge / -2.0 - 1.0).abs() < 0.05, "hinge {hinge} m/s against -2");
    }

    /// Two stops struck in one moment: the bar that falls flat on both keeps
    /// all its energy and rises level; one further away tilts it.
    #[test]
    fn a_bar_that_falls_on_two_stops_keeps_its_energy() {
        let level = -1e9;
        let ([left, right], energy, bending) = swing(&[(0.3, 0.0), (0.9, 0.0)], level, 1e9);
        assert!((energy - 1.0).abs() < 0.02 && bending > 0.02, "energy {energy}, of it bending {bending}");
        assert!((left - right).abs() < 0.02 && left > 0.0, "{left} and {right} m/s");
        let ([left, right], energy, _) = swing(&[(0.3, 0.0), (0.9, 2e-3)], level, 1e9);
        assert!((energy - 1.0).abs() < 0.02 && (left - right).abs() > 0.1, "energy {energy}: {left} and {right} m/s");
    }

    #[test]
    fn a_rod_without_a_shape_and_a_launch_without_a_target_are_refused() {
        assert!(Rod { profile: &[(0.0, 0.01)], ..BAR }.free("bar", 900.0).is_err());
        assert!(Rod { profile: &[(0.0, 0.01), (0.5, 0.0), (0.6, 0.0), (1.0, 0.01)], ..BAR }.free("bar", 900.0).is_err());
        assert!(Rod { loss_factor: 1.0, ..BAR }.free("bar", 900.0).is_err());
        let rod = BAR.free("bar", 900.0).unwrap();
        assert!(rod.at(1.3).is_err() && rod.at(-0.1).is_err() && rod.turned(0.4, 0.4).is_err());
        let mut ins = Instrument::new(48_000.0);
        let body = ins.add(rod.body.clone());
        let q = rod.turned(0.0, 0.8).unwrap();
        assert!(ins.launch(body, &q, 1.0, 0.0, &[]).is_err());
        ins.contacts.push(Contact::new(vec![], rod.at(0.8).unwrap().into_iter().map(|(e, w)| (body, e, w)).collect(), 0.0, Law::Power { k: 1e6, alpha: 1.5, mu: 0.0 }));
        assert!(ins.launch(body, &q[1..], 1.0, 0.0, &[0]).is_err());
        assert!(ins.launch(body, &rod.turned(0.0, 1.2).unwrap(), 1.0, 0.0, &[0]).is_err());
        assert!(ins.launch(body, &q, 0.0, 0.0, &[0]).is_err());
        assert!(ins.launch(body, &q, 1.0, 0.0, &[0]).is_ok());
        assert!(ins.launch(body, &q, 2.0, 0.0, &[0]).unwrap_err().contains("once in a step"));
        ins.step(&mut []);
        assert!(ins.launch(body, &q, 2.0, 0.0, &[0]).is_ok());
        ins.step(&mut []);
        let onto = |contact, node| [Touch { contact, station: 0.8, surface: vec![(node, 0, 1.0)], gap: 0.0 }];
        assert!(ins.swing(&rod, body, 0.0, 1.0, 0.0, &onto(1, 1)).is_err());
        assert!(ins.swing(&rod, body, 0.0, 1.0, 0.0, &onto(0, body)).is_err());
        assert!(ins.swing(&rod, body, 0.0, 1.0, 0.0, &[]).is_err());
    }
}
