//! Sheets and strings held by their edges on one stiff frame that is itself
//! free to move: a sieve in its shaker, a trampoline on a lorry, a window in
//! a swinging door, the two heads of a shell on a soft stand.
//!
//! Each body's `w` is then its place relative to the frame, so its stretch,
//! its bending, its losses and the air enclosed with it stay what they are on
//! a frame that stands still. The frame has three motions, one along its axis
//! and a tilt about each of the two axes across it, the tilts measured as the
//! travel of a point one radius of gyration out, so that all three have the
//! frame's mass. With `s` a node's share in them and `F` what pushes on the
//! node from inside the assembly,
//!
//! ```text
//! m u'' = F + F_outside - m s . q''        M q'' = push - K q - C q' - sum s F
//! ```
//!
//! which is one symmetric positive mass matrix: the leapfrog step keeps its
//! energy, and total momentum and spin to the last digits. (A loss per mass that
//! a sheet has against its frame reaches the frame half a step late: the total
//! then sways by what the loss takes in that time and does not drift.) The edge's
//! pull is never computed on its own; it is the sum of everything inside. The gas
//! outside loads what a sheet really does, its own motion and the frame's
//! together, both with its weight and with the sound it takes away.
//!
//! Left out: the frame's own bending and ringing, its slide across its axis,
//! its spin about it, gravity, and the enclosed air's own weight. What strikes
//! a sheet or the frame meets it as if the frame stood still for the length of
//! the blow, and the frame takes up a blow one step of the solver late.

use crate::{Body, Contact, Instrument};
use std::f64::consts::PI;

/// A stiff frame and what it stands on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StiffFrame {
    /// Everything that moves with it but the sheets [kg].
    pub mass_kg: f64,
    /// Radius of gyration about an axis across it [m].
    pub gyration_m: f64,
    /// Its three motions' frequency on the supports [Hz]; 0 for a frame that floats.
    pub support_hz: f64,
    /// The supports' damping, as a share of the critical one.
    pub support_damping: f64,
}

impl StiffFrame {
    fn admit(&self) -> Result<(), String> {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        let not_negative = |v: f64| v.is_finite() && v >= 0.0;
        if positive(self.mass_kg) && positive(self.gyration_m) && not_negative(self.support_hz) && not_negative(self.support_damping) {
            Ok(())
        } else {
            Err(format!("no such frame: {self:?}"))
        }
    }
}

type Motions = [f64; 3];

fn dot3(a: &Motions, b: &Motions) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[derive(Clone)]
struct Held {
    body: usize,
    /// Each node's share in the frame's three motions, along the body's own outward direction.
    shares: Vec<Motions>,
    /// The volume the body sweeps outward per unit of each motion [m^2].
    area: Motions,
}

/// A frame in motion with the bodies it carries.
#[derive(Clone)]
pub struct CarriedFrame {
    frame: StiffFrame,
    held: Vec<Held>,
    /// Contacts whose force pushes on it: which, and what each newton gives the three motions.
    pushes: Vec<(usize, Motions)>,
    now: Motions,
    last: Motions,
    next: Motions,
    /// What the inside of the assembly pushes the bodies with, summed by share.
    inside: Motions,
}

impl CarriedFrame {
    /// Where it is and was, out or in (`suspended`).
    pub(crate) fn pass_on(&mut self, c: &mut crate::suspended::Carry) -> Result<(), String> {
        for motion in [&mut self.now, &mut self.last, &mut self.next, &mut self.inside] { c.reals("a frame's motions", motion)?; }
        let mut pushes = self.pushes.len();
        c.count(&mut pushes)?;
        c.bounded(pushes)?;
        self.pushes.resize(pushes, (0, [0.0; 3]));
        for (contact, share) in &mut self.pushes {
            c.count(contact)?;
            for x in share { c.real(x)?; }
        }
        Ok(())
    }

    /// Along its axis and, one radius of gyration out, its two tilts [m].
    pub fn place(&self) -> [f64; 3] {
        self.now
    }

    /// Momentum of the frame alone in its three motions over the last step [kg m/s].
    pub fn momentum(&self, k: f64) -> [f64; 3] {
        std::array::from_fn(|d| self.frame.mass_kg * (self.now[d] - self.last[d]) / k)
    }

    fn sum_forces(&mut self, bodies: &[Body], sign: f64) {
        for held in &self.held {
            for (share, f) in held.shares.iter().zip(&bodies[held.body].f) {
                for d in 0..3 {
                    self.inside[d] += sign * share[d] * f;
                }
            }
        }
    }

    /// The bodies' linear forces are in `f`, nothing else.
    pub(crate) fn after_linear(&mut self, bodies: &[Body]) {
        self.inside = [0.0; 3];
        self.sum_forces(bodies, 1.0);
    }

    /// Everything from here until `inside_ends` comes from what is enclosed with the bodies.
    pub(crate) fn inside_begins(&mut self, bodies: &[Body]) {
        self.sum_forces(bodies, -1.0);
    }

    pub(crate) fn inside_ends(&mut self, bodies: &[Body]) {
        self.sum_forces(bodies, 1.0);
    }

    /// The bodies' losses and stretch are now known (`Body::internal_forces`): step the frame and give every node the
    /// force of being carried along.
    pub(crate) fn carry(&mut self, bodies: &mut [Body], contacts: &[Contact], k: f64) {
        for held in &self.held {
            let b = &bodies[held.body];
            let stretch = if b.sav {
                b.psi + 0.5 * b.g.iter().zip(&b.w).zip(&b.wp).map(|((g, w), wp)| g * (w - wp)).sum::<f64>()
            } else {
                0.0
            };
            for (i, share) in held.shares.iter().enumerate() {
                // The sheet's own step loses 2 m s0 v; v is the last step's here, half a step behind the centred one.
                let mut f = b.f[i] - 2.0 * b.mass[i] * b.s0[i] * (b.w[i] - b.wp[i]) / k;
                if b.s1 > 0.0 { f += b.cf[i][3] * b.tmp[i]; }
                if b.sav { f -= b.g[i] * stretch; }
                for d in 0..3 {
                    self.inside[d] += share[d] * f;
                }
            }
        }
        let omega = 2.0 * PI * self.frame.support_hz;
        let mut push = [0.0; 3];
        for (contact, share) in &self.pushes {
            let c = &contacts[*contact];
            if c.active {
                for d in 0..3 { push[d] += share[d] * c.force; }
            }
        }
        let acceleration: Motions = std::array::from_fn(|d| {
            (push[d] - self.inside[d]) / self.frame.mass_kg - omega * omega * self.now[d]
                - 2.0 * self.frame.support_damping * omega * (self.now[d] - self.last[d]) / k
        });
        self.next = std::array::from_fn(|d| 2.0 * self.now[d] - self.last[d] + k * k * acceleration[d]);
        for held in &self.held {
            let b = &mut bodies[held.body];
            // The air that rides on the body's volume motion outside weighs on it too.
            let air = if b.air_mass > 0.0 { b.air_mass / (b.area * b.area) * dot3(&held.area, &acceleration) * b.h * b.h } else { 0.0 };
            for ((f, share), m) in b.f.iter_mut().zip(&held.shares).zip(&b.mass) {
                *f -= m * dot3(share, &acceleration) + air;
            }
            if let Some(load) = b.head_radiation.as_deref_mut() {
                let travel = std::array::from_fn(|d| self.next[d] - self.last[d]);
                load.rim_moves(&acceleration, &travel, k);
            }
        }
    }

    /// The volume a carried body sweeps outward because the frame moves [m^3/s]: over the last step, or centred on now.
    pub(crate) fn sweeps(&self, body: usize, k: f64, centred: bool) -> f64 {
        let velocity: Motions = std::array::from_fn(|d| {
            if centred { (self.next[d] - self.last[d]) / (2.0 * k) } else { (self.now[d] - self.last[d]) / k }
        });
        self.held.iter().filter(|h| h.body == body).map(|h| dot3(&h.area, &velocity)).sum()
    }

    /// The nodes' shares, their acceleration times `k^2` and their velocity times `2 k`, if it carries this body.
    pub(crate) fn motion(&self, body: usize) -> Option<(&[[f64; 3]], [f64; 3], [f64; 3])> {
        self.held.iter().find(|h| h.body == body).map(|h| (
            h.shares.as_slice(),
            std::array::from_fn(|d| self.next[d] - 2.0 * self.now[d] + self.last[d]),
            std::array::from_fn(|d| self.next[d] - self.last[d]),
        ))
    }

    /// Tell the gas on the carried sheets that their rim moves, where it has not heard.
    pub(crate) fn free_the_rims(&self, bodies: &mut [Body]) {
        for held in &self.held {
            if let Some(load) = bodies[held.body].head_radiation.as_deref_mut().filter(|load| !load.rim_is_free()) {
                load.free_the_rim(&held.shares);
            }
        }
    }

    pub(crate) fn rotate(&mut self) {
        self.last = self.now;
        self.now = self.next;
    }

    /// What its support adds to the squared rate that the clock must follow [1/s^2]: the spring, and the dashpot, which
    /// acts on the last step's speed.
    pub(crate) fn support_rate2(&self, rate: f64) -> f64 {
        let omega = 2.0 * PI * self.frame.support_hz;
        omega * omega + 4.0 * self.frame.support_damping * omega * rate
    }

    /// Whether every contact that pushes on it is among the first `contacts`.
    pub(crate) fn pushed_by_known(&self, contacts: usize) -> bool {
        self.pushes.iter().all(|p| p.0 < contacts)
    }

    /// How much faster the assembly's fastest shape can move on it than on one that stands still: the inverse mass of
    /// the bodies grows by a matrix whose largest eigenvalue is at most its trace.
    pub(crate) fn quickening(&self, bodies: &[Body]) -> f64 {
        let weight = |h: &Held| {
            let b = &bodies[h.body];
            let own: f64 = h.shares.iter().zip(&b.mass).map(|(s, m)| m * dot3(s, s)).sum();
            let volume = if b.air_mass > 0.0 { b.air_mass / (b.area * b.area) * dot3(&h.area, &h.area) } else { 0.0 };
            own + volume + b.head_radiation.as_deref().map_or(0.0, |load| load.rim_mass(&h.shares))
        };
        1.0 + self.held.iter().map(weight).sum::<f64>() / self.frame.mass_kg
    }
}

/// The nodes' share in the frame's motions.
pub(crate) fn share(at: &[[f64; 3]], motion: &[f64; 3], node: usize) -> f64 {
    dot3(&at[node], motion)
}

impl Instrument {
    /// Hold these bodies' edges on a frame that moves. Each comes with the direction its `w` counts outward in: 1 along
    /// the frame's axis, -1 against it. Returns the frame's number.
    pub fn carry(&mut self, frame: &StiffFrame, held: &[(usize, f64)]) -> Result<usize, String> {
        frame.admit()?;
        if self.step_index != 0 { return Err("a frame cannot be set free in the middle of a motion".into()); }
        if held.is_empty() { return Err("a frame that carries nothing".into()); }
        if self.mics.iter().any(|m| m.closed_body().is_some()) || !self.mutual_radiation.is_empty() || !self.paired_radiation.is_empty() {
            return Err("a moving frame is not in the closed-body, mutual or paired radiation of what it carries".into());
        }
        let mut list: Vec<Held> = Vec::new();
        for &(body, facing) in held {
            let taken = list.iter().any(|h| h.body == body) || self.frames.iter().any(|f| f.held.iter().any(|h| h.body == body));
            let b = self.bodies.get(body).ok_or_else(|| format!("no body {body} to carry"))?;
            if taken || facing.abs() != 1.0 || b.n < 2 || b.support_springs {
                return Err(format!("{}: a frame carries a sheet or a string once, by its edge, facing 1 or -1, without supports of its own", b.name));
            }
            let shares: Vec<Motions> = b.xy.iter().map(|&[x, y]| [facing, facing * x / frame.gyration_m, facing * y / frame.gyration_m]).collect();
            let area = if b.radiates { std::array::from_fn(|d| shares.iter().map(|s| s[d]).sum::<f64>() * b.h * b.h) } else { [0.0; 3] };
            list.push(Held { body, shares, area });
        }
        self.frames.push(CarriedFrame { frame: *frame, held: list, pushes: Vec::new(), now: [0.0; 3], last: [0.0; 3], next: [0.0; 3], inside: [0.0; 3] });
        let k = self.k();
        let (rate2, what) = self.admission_rate2();
        let steps = k * k * rate2 < 4.0;
        if !steps {
            self.frames.pop();
            return Err(format!("{what}: unstable at this clock on a frame of {} kg", frame.mass_kg));
        }
        Ok(self.frames.len() - 1)
    }

    /// The force of this contact also pushes on the frame, at that place across it: along its axis for `facing` 1,
    /// against it for -1. A contact named again pushes at its new place.
    pub fn push_frame(&mut self, frame: usize, contact: usize, at: [f64; 2], facing: f64) -> Result<(), String> {
        let count = self.contacts.len();
        let f = self.frames.get_mut(frame).ok_or_else(|| format!("no frame {frame}"))?;
        if contact >= count || facing.abs() != 1.0 || !at.iter().all(|x| x.is_finite()) {
            return Err(format!("contact {contact} cannot push a frame at {at:?} facing {facing}"));
        }
        let share = [facing, facing * at[0] / f.frame.gyration_m, facing * at[1] / f.frame.gyration_m];
        f.pushes.retain(|p| p.0 != contact);
        f.pushes.push((contact, share));
        Ok(())
    }

    /// The frames that carry bodies, in the order they were set free.
    pub fn frames(&self) -> &[CarriedFrame] {
        &self.frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radiation::bessel_j;
    use crate::{Edge, Law, Nonlinear, PlateSpec, Strike};

    /// The 0.1 mm steel foil of a pressure gauge, 60 mm across.
    const RADIUS: f64 = 0.03;
    const TENSION: f64 = 4000.0;
    const RATE: f64 = 768_000.0;
    const FLOATING: StiffFrame = StiffFrame { mass_kg: 0.02, gyration_m: 0.02, support_hz: 0.0, support_damping: 0.0 };

    fn foil() -> Body {
        foil_on(24.0)
    }

    /// The foil on a square grid of so many spacings to its radius.
    fn foil_on(spacings: f64) -> Body {
        let (thickness, rest) = (|_: f64| 1e-4, |_: f64| 0.0);
        Body::plate_without_surface_loss(
            "foil",
            &PlateSpec {
                radius: RADIUS,
                hole: 0.0,
                grid: RADIUS / spacings,
                edge: Edge::Clamped,
                thickness: &thickness,
                rest_height: &rest,
                young: 200e9,
                poisson: 0.3,
                density: 7800.0,
                tension: TENSION,
                bending: false,
                nonlinear: Nonlinear::None,
                t60: [(100.0, 1.0), (1000.0, 1.0)],
                support: None,
                muffle: None,
            },
        )
        .unwrap()
    }

    /// Seconds between the first and the last upward zero crossing of a record, over their number.
    fn period(record: &[f64], k: f64) -> f64 {
        let ups: Vec<f64> = record.windows(2).enumerate().filter(|(_, p)| p[0] < 0.0 && p[1] >= 0.0).map(|(i, p)| i as f64 - p[0] / (p[1] - p[0])).collect();
        (ups[ups.len() - 1] - ups[0]) / (ups.len() - 1) as f64 * k
    }

    /// Momentum and spin of everything that moves, one share after another.
    fn momentum(ins: &Instrument) -> [f64; 3] {
        let k = ins.k();
        let f = &ins.frames[0];
        let mut total = f.momentum(k);
        let carried: [f64; 3] = std::array::from_fn(|d| f.now[d] - f.last[d]);
        for h in &f.held {
            let b = &ins.bodies[h.body];
            for (i, s) in h.shares.iter().enumerate() {
                let v = (b.w[i] - b.wp[i] + dot3(s, &carried)) / k;
                for d in 0..3 { total[d] += b.mass[i] * s[d] * v; }
            }
        }
        total
    }

    /// A round sheet on a ring that floats rings at the root of `-(M/m) z J0(z) = 2 J1(z)`: the sheet's edge moves by
    /// `J0(z)` against its middle, and the ring by the pull of the edge. On a ring that stands still the root is 2.4048.
    #[test]
    fn a_sheet_on_a_floating_ring_rings_at_the_root_of_the_pair() {
        for ratio in [0.5, 2.0] {
            let equation = |z: f64| ratio * z * bessel_j(0, z) + 2.0 * bessel_j(1, z);
            let (mut lo, mut hi) = (2.404_825_557_695_773, 3.83);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if equation(mid) > 0.0 { lo = mid } else { hi = mid }
            }
            let hz = |spacings: f64, z: f64, frame: Option<StiffFrame>| {
                let mut ins = Instrument::new(RATE);
                let body = ins.add(foil_on(spacings));
                let rim = bessel_j(0, z);
                if let Some(frame) = frame {
                    ins.carry(&frame, &[(body, 1.0)]).unwrap();
                    ins.frames[0].now = [1e-6 * rim, 0.0, 0.0];
                    ins.frames[0].last = ins.frames[0].now;
                }
                let b = &mut ins.bodies[body];
                for i in 0..b.n {
                    let r = b.xy[i][0].hypot(b.xy[i][1]) / RADIUS;
                    b.w[i] = 1e-6 * (bessel_j(0, z * r) - rim);
                    b.wp[i] = b.w[i];
                }
                b.sync();
                let middle = b.node_at(0.0, 0.0).unwrap();
                let record: Vec<f64> = (0..12_000).map(|_| { ins.step(&mut []); ins.bodies[body].w[middle] }).collect();
                1.0 / period(&record, ins.k())
            };
            let raised = |spacings: f64| {
                let mass: f64 = foil_on(spacings).mass.iter().sum();
                hz(spacings, lo, Some(StiffFrame { mass_kg: ratio * mass, ..FLOATING })) / hz(spacings, 2.404_825_557_695_773, None)
            };
            // The rim of a round sheet is a staircase on a square grid: an error in proportion to the spacing (1.11 % at
            // 24 spacings and 0.73 % at 36 for the lighter ring, found the same by an eigenvalue solve outside this crate).
            let (coarse, fine, due) = (raised(24.0), raised(36.0), lo / 2.404_825_557_695_773);
            let got = fine - 2.0 * (coarse - fine);
            assert!((got / due - 1.0).abs() < 0.002, "ring {ratio} times the sheet: {coarse}, {fine}, so {got} against {due}");
            assert!(due > 1.08, "the case must tell a floating ring from a still one: {due}");
        }
    }

    /// Two foils back to back and a wire along one of them, one foil set off away from its middle, nothing outside:
    /// what the ring gains in momentum and spin the rest loses.
    #[test]
    fn what_floats_keeps_its_momentum_and_its_spin() {
        let mut ins = Instrument::new(RATE);
        let (front, back) = (ins.add(foil()), ins.add(foil()));
        let wire = ins.add(Body::string("wire", 21, 2.5e-3, 1e-3, 5.0, f64::INFINITY, -0.025, 0.004));
        ins.carry(&FLOATING, &[(front, 1.0), (back, -1.0), (wire, -1.0)]).unwrap();
        let k = ins.k();
        let b = &mut ins.bodies[front];
        for i in 0..b.n {
            let [x, y] = b.xy[i];
            b.wp[i] = -k * (-((x - 0.009).powi(2) + (y + 0.005).powi(2)) / 1e-5).exp();
        }
        b.sync();
        let before = momentum(&ins);
        assert!(before[0] > 1e-5 && before[1] > 1e-6 && before[2] < -1e-6, "{before:?}");
        let mut reached = 0.0f64;
        for _ in 0..8000 {
            ins.step(&mut []);
            reached = reached.max(ins.bodies[back].w.iter().fold(0.0, |m, w| m.max(w.abs())));
        }
        let after = momentum(&ins);
        for d in 0..3 {
            assert!((after[d] - before[d]).abs() < 1e-9 * before[0], "motion {d}: {} after {}", after[d], before[d]);
        }
        assert!(reached > 1e-9, "the far foil never felt the ring: {reached}");
    }

    /// A foil that rubs along the ring's own damping lining: what the rubbing takes from the foil the ring must gain.
    #[test]
    fn what_a_sheet_loses_to_its_frame_the_frame_gains() {
        let loss = 700.0;
        let mut film = foil();
        film.s0.fill(loss);
        let mut ins = Instrument::new(RATE);
        let sheet = ins.add(film);
        ins.carry(&FLOATING, &[(sheet, 1.0)]).unwrap();
        let k = ins.k();
        let b = &mut ins.bodies[sheet];
        for i in 0..b.n {
            let [x, y] = b.xy[i];
            b.wp[i] = -k * (-((x - 0.009).powi(2) + (y + 0.005).powi(2)) / 1e-5).exp();
        }
        b.sync();
        let before = momentum(&ins);
        let (mut astray, mut taken) = (0.0f64, 0.0f64);
        for _ in 0..8000 {
            ins.step(&mut []);
            let now = momentum(&ins);
            for d in 0..3 { astray = astray.max((now[d] - before[d]).abs()); }
            let b = &ins.bodies[sheet];
            taken = taken.max(2.0 * loss * b.w.iter().zip(&b.mass).map(|(w, m)| w * m).sum::<f64>().abs());
        }
        let late = 3.0 * loss * k * before[0];
        assert!(taken > 20.0 * late, "the case must lose enough to tell: {taken} against {late}");
        assert!(astray < late, "{astray} of {} went astray, more than half a step of the loss, {late}", before[0]);
    }

    /// A hammer on a sieve's ring, off its middle: the whole takes the hammer's momentum and its moment, and the mesh
    /// shakes though nothing touched it. On a ring of a thousand times the mass it all but stands still.
    #[test]
    fn a_blow_on_the_ring_shakes_the_sheet_and_spins_the_whole() {
        let shaken = |mass_kg: f64| {
            let mut ins = Instrument::new(RATE);
            let sheet = ins.add(foil());
            let hammer = ins.add(Body::point("hammer", 0.005));
            let mut contact = Contact::new(vec![], vec![(hammer, 0, 1.0)], 0.0, Law::Power { k: 1e9, alpha: 1.5, mu: 0.0 });
            contact.active = false;
            ins.contacts.push(contact);
            ins.strikes.push(Strike { time: 0.0, striker: hammer, contact: 0, speed: 2.0, clear: 1e-6, done: false });
            let ring = ins.carry(&StiffFrame { mass_kg, ..FLOATING }, &[(sheet, 1.0)]).unwrap();
            ins.push_frame(ring, 0, [RADIUS, 0.0], -1.0).unwrap();
            for _ in 0..1500 { ins.step(&mut []); }
            let k = ins.k();
            let h = &ins.bodies[hammer];
            let given = 0.005 * ((h.w[0] - h.wp[0]) / k + 2.0);
            let swing = ins.bodies[sheet].w.iter().fold(0.0f64, |m, w| m.max(w.abs()));
            (given, momentum(&ins), swing)
        };
        let (given, got, swing) = shaken(0.02);
        assert!((given / 0.02 - 1.0).abs() < 1e-3, "an elastic blow turns the hammer round: {given}");
        assert!((got[0] / -given - 1.0).abs() < 1e-6, "{got:?} from {given}");
        assert!((got[1] / (-given * RADIUS / FLOATING.gyration_m) - 1.0).abs() < 1e-6 && got[2].abs() < 1e-12, "{got:?} from {given}");
        let (_, _, heavy) = shaken(20.0);
        assert!(swing > 5e-6 && heavy < swing / 500.0, "{swing} on a light ring, {heavy} on a heavy one");
    }

    /// A sheet of packaging film.
    fn film() -> Body {
        let (thickness, rest) = (|_: f64| 25e-6, |_: f64| 0.0);
        Body::plate_without_surface_loss(
            "film",
            &PlateSpec {
                radius: RADIUS, hole: 0.0, grid: RADIUS / 24.0, edge: Edge::Clamped, thickness: &thickness, rest_height: &rest,
                young: 4e9, poisson: 0.38, density: 1390.0, tension: 200.0, bending: true, nonlinear: Nonlinear::None,
                t60: [(100.0, 1.0), (1000.0, 1.0)], support: None, muffle: None,
            },
        )
        .unwrap()
    }

    /// Put down while the hammer still lies on the ring: the assembly that takes the solve up was never told where the
    /// blow pushes, and must learn it from the record.
    #[test]
    fn a_blow_on_the_ring_goes_on_after_a_pause() {
        let build = |told: bool| {
            let mut ins = Instrument::new(RATE);
            let sheet = ins.add(foil());
            let hammer = ins.add(Body::point("hammer", 0.005));
            let mut contact = Contact::new(vec![], vec![(hammer, 0, 1.0)], 0.0, Law::Power { k: 1e6, alpha: 1.5, mu: 0.0 });
            contact.active = false;
            ins.contacts.push(contact);
            let ring = ins.carry(&FLOATING, &[(sheet, 1.0)]).unwrap();
            if told {
                ins.strikes.push(Strike { time: 0.0, striker: hammer, contact: 0, speed: 2.0, clear: 1e-6, done: false });
                ins.push_frame(ring, 0, [RADIUS, 0.0], -1.0).unwrap();
            }
            ins
        };
        let (mut whole, mut first) = (build(true), build(true));
        for _ in 0..100 {
            whole.step(&mut []);
            first.step(&mut []);
            if first.contacts[0].force > 0.0 { break; }
        }
        assert!(first.contacts[0].force > 0.0, "the hammer must lie on the ring when it is put down");
        let mut record = crate::suspended::Carry::out();
        first.pass_on(&mut record).unwrap();
        let bytes = record.done().unwrap();
        let mut second = build(false);
        second.pass_on(&mut crate::suspended::Carry::back(bytes).unwrap()).unwrap();
        for _ in 0..500 {
            whole.step(&mut []);
            second.step(&mut []);
        }
        assert!(whole.frames()[0].place()[0] != 0.0);
        assert_eq!(whole.frames()[0].place(), second.frames()[0].place());
        assert_eq!(whole.bodies[0].w, second.bodies[0].w);
    }

    fn outdoors(film: &mut Body) {
        film.attach_head_radiation(&crate::radiation::RadiationTable::shipped().unwrap(), RADIUS, &crate::standard_gas(), None).unwrap();
    }

    /// The air may be told of the film before the ring is set free or after it.
    #[test]
    fn the_air_hears_of_a_free_ring_whichever_came_first() {
        let run = |late: bool| {
            let mut ins = Instrument::new(RATE);
            let body = ins.add(film());
            if !late { outdoors(&mut ins.bodies[body]); }
            ins.carry(&StiffFrame { mass_kg: 1e-3, ..FLOATING }, &[(body, 1.0)]).unwrap();
            if late { outdoors(&mut ins.bodies[body]); }
            let middle = ins.bodies[body].node_at(0.0, 0.0).unwrap();
            ins.bodies[body].wp[middle] = -1e-7;
            ins.bodies[body].sync();
            for _ in 0..200 { ins.step(&mut []); }
            assert!(ins.bodies[body].head_radiation.as_deref().unwrap().rim_is_free());
            (ins.bodies[body].w.clone(), ins.frames()[0].place())
        };
        assert_eq!(run(false), run(true));
    }

    /// On a light ring a sheet answers every force faster, a spring's under its middle as much as its own: the bound on
    /// the clock rises by the weight of a disc and of its two tilts against the ring's.
    #[test]
    fn a_light_ring_quickens_a_spring_on_the_sheet_too() {
        let mut ins = Instrument::new(RATE);
        let sheet = ins.add(foil());
        let middle = ins.bodies[sheet].node_at(0.0, 0.0).unwrap();
        ins.links.push(crate::Link { a: (sheet, middle), b: None, k: 1e6, c: 0.0 });
        let still = ins.admission_rate2().0;
        ins.carry(&FLOATING, &[(sheet, 1.0)]).unwrap();
        let disc: f64 = 7800.0 * 1e-4 * PI * RADIUS * RADIUS;
        let due = 1.0 + disc * (1.0 + 0.5 * (RADIUS / FLOATING.gyration_m).powi(2)) / FLOATING.mass_kg;
        let got = ins.admission_rate2().0 / still;
        assert!((got / due - 1.0).abs() < 0.03, "{got} against {due}");
    }

    /// A sheet of packaging film on a light ring in air that weighs as much as the film does. What the ring and the film
    /// lose in momentum and spin is what the air's resistance took, and what they lose in energy is what was radiated.
    #[test]
    fn the_air_outside_feels_the_ring_move() {
        let mut film = film();
        outdoors(&mut film);
        let own: f64 = film.mass.iter().sum();
        let mut ins = Instrument::new(RATE);
        let body = ins.add(film);
        ins.carry(&StiffFrame { mass_kg: own, ..FLOATING }, &[(body, 1.0)]).unwrap();
        let k = ins.k();
        let b = &mut ins.bodies[body];
        for i in 0..b.n {
            let [x, y] = b.xy[i];
            b.wp[i] = -k * (-((x - 0.009).powi(2) + (y + 0.005).powi(2)) / 1e-5).exp();
        }
        b.sync();
        let shares = ins.frames[0].held[0].shares.clone();
        // On each shape: the film's own motion between two places, and with the ring's.
        let met = |ins: &Instrument, w: &[f64], q: &[f64; 3]| -> Vec<f64> {
            ins.bodies[body].head_radiation.as_deref().unwrap().cols.iter()
                .map(|col| (0..w.len()).map(|i| col[i] * (w[i] + dot3(&shares[i], q))).sum()).collect()
        };
        let through = |matrix: &[f64], v: &[f64]| { let mut out = vec![0.0; v.len()]; crate::radiation::ModalAirLoad::apply(matrix, v, &mut out); out };
        let difference = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a - b).collect() };
        // Momentum with the air's share, and energy: the film's own books are for a ring that stands still.
        let books = |ins: &Instrument| {
            let (b, f) = (&ins.bodies[body], &ins.frames[0]);
            let load = b.head_radiation.as_deref().unwrap();
            let own: Vec<f64> = difference(&b.w, &b.wp).iter().map(|v| v / k).collect();
            let q: Motions = std::array::from_fn(|d| (f.now[d] - f.last[d]) / k);
            let (still, moving) = (met(ins, &own, &[0.0; 3]), met(ins, &own, &q));
            let on: [Vec<f64>; 3] = std::array::from_fn(|d| met(ins, &vec![0.0; b.n], &std::array::from_fn(|e| f64::from(u8::from(e == d)))));
            let air = through(&load.mass, &moving);
            let mut momentum = momentum(ins);
            for d in 0..3 { momentum[d] += crate::dot(&on[d], &air); }
            let kinetic: f64 = (0..b.n).map(|i| 0.5 * b.mass[i] * ((own[i] + dot3(&shares[i], &q)).powi(2) - own[i] * own[i])).sum();
            let energy = b.discrete_energy(k) + kinetic + 0.5 * (crate::dot(&moving, &air) - crate::dot(&still, &through(&load.mass, &still)))
                + 0.5 * f.frame.mass_kg * dot3(&q, &q);
            (momentum, energy, on)
        };
        let (first, energy, on) = books(&ins);
        let mut taken = [0.0; 3];
        for _ in 0..4000 {
            let (w, q) = (ins.bodies[body].wp.clone(), ins.frames[0].last);
            ins.step(&mut []);
            let (b, f) = (&ins.bodies[body], &ins.frames[0]);
            let travel: Motions = std::array::from_fn(|d| f.now[d] - q[d]);
            let lost = through(&b.head_radiation.as_deref().unwrap().damping, &met(&ins, &difference(&b.w, &w), &travel));
            for d in 0..3 { taken[d] += 0.5 * crate::dot(&on[d], &lost); }
        }
        let (last, left, _) = books(&ins);
        let radiated = ins.bodies[body].head_radiated_j();
        assert!(first[0] > 0.0 && radiated > 1e-3 * energy, "the case must radiate: {radiated} of {energy}");
        assert!((left + radiated - energy).abs() < 1e-9 * energy, "{left} left and {radiated} radiated of {energy}");
        for d in 0..3 {
            assert!((last[d] + taken[d] - first[d]).abs() < 1e-9 * first[0], "motion {d}: {} and {} of {}", last[d], taken[d], first[d]);
        }
        // This film has no loss law of its own, so the load holds only shapes that move no net volume: a push along
        // the axis meets none of them, a tilt does.
        assert!(taken[1..].iter().all(|t| t.abs() > 1e-6 * first[0]), "the air's resistance must show in both tilts: {taken:?}");
    }

    /// The supports: a frame let go off its place swings at their frequency and loses what their damping takes.
    #[test]
    fn it_swings_on_its_supports_as_a_damped_weight() {
        let mut ins = Instrument::new(48_000.0 * 8.0);
        let sheet = ins.add(foil());
        let frame = StiffFrame { mass_kg: 5.0, gyration_m: 0.02, support_hz: 40.0, support_damping: 0.05 };
        ins.carry(&frame, &[(sheet, 1.0)]).unwrap();
        ins.frames[0].now = [1e-4, 0.0, 0.0];
        ins.frames[0].last = ins.frames[0].now;
        let record: Vec<f64> = (0..44_000).map(|_| { ins.step(&mut []); ins.frames()[0].place()[0] }).collect();
        let hz = 1.0 / period(&record, ins.k());
        let damped = 40.0 * (1.0 - 0.05f64 * 0.05).sqrt();
        assert!((hz / damped - 1.0).abs() < 2e-3, "{hz} against {damped}");
        let peak = |from: f64| { let a = (from / 40.0 / ins.k()) as usize; record[a..a + (1.0 / 40.0 / ins.k()) as usize].iter().fold(0.0f64, |m, x| m.max(*x)) };
        let (got, due) = (peak(3.5) / peak(0.5), (-2.0 * PI * 0.05 * 3.0 / (1.0 - 0.0025f64).sqrt()).exp());
        assert!((got / due - 1.0).abs() < 0.02, "{got} against {due}");
    }

    #[test]
    fn it_refuses_what_it_cannot_hold() {
        let mut ins = Instrument::new(RATE);
        let (sheet, weight) = (ins.add(foil()), ins.add(Body::point("weight", 1.0)));
        for wrong in [StiffFrame { mass_kg: 0.0, ..FLOATING }, StiffFrame { gyration_m: -1.0, ..FLOATING }, StiffFrame { support_hz: f64::NAN, ..FLOATING }, StiffFrame { support_hz: RATE, ..FLOATING }, StiffFrame { mass_kg: 1e-9, ..FLOATING }] {
            assert!(ins.carry(&wrong, &[(sheet, 1.0)]).is_err(), "{wrong:?}");
        }
        let wrong: [&[(usize, f64)]; 5] = [&[], &[(sheet, 0.5)], &[(weight, 1.0)], &[(sheet, 1.0), (sheet, 1.0)], &[(9, 1.0)]];
        for wrong in wrong {
            assert!(ins.carry(&FLOATING, wrong).is_err(), "{wrong:?}");
        }
        let ring = ins.carry(&FLOATING, &[(sheet, 1.0)]).unwrap();
        assert!(ins.push_frame(ring, 0, [0.0, 0.0], 1.0).is_err(), "no such contact");
        assert!(ins.carry(&FLOATING, &[(sheet, 1.0)]).is_err(), "carried twice");
        assert!(ins.attach_paired_radiation(sheet, 0, 0.1).unwrap_err().contains("frame"));
        assert!(ins.try_image().is_err(), "an exported stepper does not know the frame");
    }
}
