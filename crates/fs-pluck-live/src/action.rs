//! Packet adapter for a bank of human-operated rockers. Each pair of
//! followers shares a single finger and pivot, even in solo operation.
use super::{BLOCK, DAMPER_LIFT, RATE, WIDTH, WIRES, Wire};
use fs_biomech::{
    digit::{DIM, Digit},
    rocker::{Follower, Pivot, Reach, Rocker, Touch},
};

const DT: f64 = 1. / RATE;
pub(super) const CARDS: usize = 5 * DIM;
pub(super) const TABLE: usize = CARDS + 1 + WIRES / 2 * 5;
pub(super) const POSE: usize = 8;
pub(super) const PROBES: usize = 12;

pub(super) struct Manual {
    pub cards: [f64; CARDS],
    pub keys: Vec<Action>,
}

impl Manual {
    pub fn read(data: &[f64], geometry: &[f64]) -> Option<Self> {
        let cards: [f64; CARDS] = data[..CARDS].try_into().ok()?;
        let allowance = data[CARDS];
        if !cards.chunks_exact(DIM).all(Digit::admit) || !(0.0..=0.003).contains(&allowance) {
            return None;
        }
        let mut keys = Vec::with_capacity(WIRES / 2);
        for (row, pair) in data[CARDS + 1..TABLE]
            .chunks_exact(5)
            .zip(geometry.chunks_exact(2 * WIDTH))
        {
            let [balance, inertia, weight, drag, mass] = *row.first_chunk::<5>()?;
            let arms = [balance + pair[4], balance + pair[WIDTH + 4]];
            let limit_rad = pair[7] / arms[0];
            if !(0.05..=0.20).contains(&balance)
                || !(1e-5..=0.005).contains(&inertia)
                || !(0.0..=0.05).contains(&weight)
                || !(0.0..=0.02).contains(&drag)
                || !(0.001..=0.02).contains(&mass)
                || !(0.01..=0.09).contains(&limit_rad)
                || !arms.iter().all(|r| (0.06..=0.35).contains(r))
                || (arms[1] * limit_rad - pair[WIDTH + 7]).abs() > 1e-9
            {
                return None;
            }
            keys.push(Action {
                bar: Rocker {
                    inertia_kg_m2: inertia,
                    return_nm: weight,
                    drag_nm_s: drag,
                    limit_rad: limit_rad + allowance / arms[0],
                },
                top: pair[7],
                arms,
                mass,
                pivot: Pivot::default(),
                followers: [Follower::default(); 2],
                touch: Touch::default(),
                current: None,
                pending: None,
                age: 0,
                lift: None,
                pressure: 0.,
                probes: [0.; PROBES],
            });
        }
        Some(Self { cards, keys })
    }

    pub fn strike(&mut self, k: usize, v: f64, ranks: u32, pose: &[f64], pressure: f64) {
        let Some(key) = self.keys.get_mut(k) else {
            return;
        };
        let &[id, arm, a, b, c, yaw, tone, roll] = pose.first_chunk::<POSE>().unwrap();
        if !(0.0..10.).contains(&id)
            || id.fract() != 0.
            || !(0.04..=0.16).contains(&arm)
            || !(1..=3).contains(&ranks)
            || !v.is_finite()
            || !pressure.is_finite()
        {
            return;
        }
        let d = id as usize % 5;
        let Some(digit) = Digit::new(
            &self.cards[d * DIM..(d + 1) * DIM],
            [a, b, c, yaw, tone, roll],
            d == 0,
            false,
        ) else {
            return;
        };
        let v = v.clamp(0., 1.);
        let mut reach = Reach::prepare(
            digit,
            arm,
            key.top / key.arms[0],
            1.16 + 0.46 * v,
            0.056 - 0.023 * v,
            0.021,
        );
        reach.settle(0.55, 0.068);
        let next = Stroke {
            id,
            reach,
            ranks,
            down: true,
            extra: 0.,
        };
        key.pending = Some(next);
        key.pressure(pressure);
        if let Some(old) = key.current.as_mut() {
            old.down = false;
        }
    }
}

#[derive(Clone, Copy)]
struct Stroke {
    id: f64,
    reach: Reach,
    ranks: u32,
    down: bool,
    extra: f64,
}

pub(super) struct Action {
    bar: Rocker,
    top: f64,
    arms: [f64; 2],
    mass: f64,
    pivot: Pivot,
    followers: [Follower; 2],
    touch: Touch,
    current: Option<Stroke>,
    pending: Option<Stroke>,
    age: usize,
    lift: Option<usize>,
    pressure: f64,
    pub probes: [f32; PROBES],
}

impl Action {
    pub fn busy(&self) -> bool {
        self.current.is_some() || self.pending.is_some()
    }

    pub fn release(&mut self, velocity: f64, all: bool) {
        if all {
            self.pending = None;
        }
        let opening = self.lift.is_none() || self.pending.is_some();
        if let Some(stroke) = self.pending.as_mut().or(self.current.as_mut()) {
            stroke.down = false;
            if velocity.is_finite() && opening {
                stroke.reach.lift_s = 0.032 - 0.020 * velocity.clamp(0., 1.);
            }
        }
    }

    pub fn pressure(&mut self, p: f64) {
        if p.is_finite()
            && let Some(s) = self.pending.as_mut().or(self.current.as_mut())
        {
            let digit = s.reach.digit;
            s.extra = digit.travel(0.55 + p.clamp(0., 1.)) - digit.travel(0.55);
        }
    }

    // Reserve the first attack as soon as it arrives. Two short taps can
    // have the same delivery frame. The second still needs a return.
    pub fn prime(&mut self, pair: &mut [Wire]) {
        if self.current.is_none() {
            self.start(pair);
        }
    }

    fn start(&mut self, pair: &mut [Wire]) {
        let Some(s) = self.pending.take() else { return };
        if self.current.is_none_or(|prev| prev.id != s.id) {
            self.touch = Touch::default();
        }
        self.current = Some(s);
        self.age = 0;
        self.lift = None;
        self.pressure = 0.;
        self.touch.digit = s.reach.digit;
        for (i, w) in pair.iter_mut().enumerate() {
            w.loaded = s.ranks & (1 << i) != 0;
            w.held = w.loaded;
            w.force = 0.;
            if w.loaded {
                w.active = true;
                w.age = 0;
            }
        }
    }

    pub fn render(
        &mut self,
        pair: &mut [Wire],
        out: &mut [[f64; 2]],
        pull: &mut [[[f64; 2]; BLOCK]; 2],
    ) {
        for (t, p) in out.iter_mut().enumerate() {
            // A new finger can rearm only below both leaves. Never
            // teleport a lifted follower back to the lower stop.
            if self.pending.is_some()
                && (self.current.is_none()
                    || self.lift.is_some()
                        && self.pivot.angle == 0.
                        && self.followers.iter().all(|q| q.height < DAMPER_LIFT))
            {
                self.start(pair);
            }
            let Some(s) = self.current.as_ref() else {
                for (j, w) in pair.iter_mut().enumerate() {
                    if w.active {
                        pull[j][t] = w.step(p);
                    }
                }
                continue;
            };
            let age = self.age as f64 * DT;
            if !s.down && age >= s.reach.rise_s && self.lift.is_none() {
                self.lift = Some(self.age);
            }
            let up = self.lift.map_or(0., |i| (self.age - i) as f64 * DT);
            let mut load = 0.;
            for (j, w) in pair.iter_mut().enumerate() {
                let f = &mut self.followers[j];
                // Sliding the register sideways takes the detent out
                // of line. The bar still raises both followers and
                // both dampers, including over a previously struck span.
                let h = f.height;
                w.travel = (h / w.lift).clamp(0., 1.);
                if w.active {
                    w.age += 1;
                    pull[j][t] = w.contact(h, (1. - h / DAMPER_LIFT).clamp(0., 1.).powi(2), p);
                    w.retire();
                }
                let arm = self.arms[j];
                let push = f.advance(
                    self.pivot.at(arm),
                    [self.top, 0.],
                    w.force,
                    self.mass,
                    [6000., 6.],
                    DT,
                );
                load += push[0] * arm;
            }
            // Pressure acts on the resting finger. Smooth controller
            // changes and unload with the same extension as the reach.
            self.pressure += (s.extra - self.pressure) * (DT / 0.012);
            let command = s.reach.command(age, up)
                + self.pressure
                    * ((age - s.reach.rise_s) / 0.068).clamp(0., 1.)
                    * (1. - up / s.reach.lift_s).max(0.);
            let q = self.touch.state;
            let finger = self
                .touch
                .advance(command, self.pivot.angle * s.reach.arm_m, DT);
            self.probes = [
                self.pivot.angle,
                load,
                command,
                q[0],
                q[1],
                q[2],
                finger.indent_m,
                finger.normal_n,
                finger.deep_n,
                finger.shallow_n,
                finger.ligament_nm,
                s.id + 1.,
            ]
            .map(|v| v as f32);
            self.pivot
                .advance(self.bar, finger.normal_n * s.reach.arm_m, load, DT);
            self.age += 1;
            if up > 0.064
                && self.pivot.angle == 0.
                && self
                    .followers
                    .iter()
                    .all(|f| f.height.abs() < 1e-10 && f.speed.abs() < 1e-7)
            {
                self.current = None;
                self.probes.fill(0.);
                for w in &mut *pair {
                    w.travel = 0.;
                    w.loaded = false;
                    w.held = false;
                }
            }
        }
    }
}
