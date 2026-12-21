//! Packet adapter for a bank of human-operated rockers. Each pair of
//! followers shares a single finger and pivot, even in solo operation.
use super::{BLOCK, DAMPER_LIFT, PlateMode, RATE, WIDTH, WIRES, Wire};
use fs_biomech::{
    digit::{DIM, Digit},
    limb::{Arm, Reach as Guide, STUDY_ARM, Travel},
    rocker::{Follower, Pivot, Reach, Rocker, Touch},
};

const DT: f64 = 1. / RATE;
pub(super) const CARDS: usize = 5 * DIM;
pub(super) const TABLE: usize = CARDS + 1 + WIRES / 2 * 5;
pub(super) const POSE: usize = 8;
pub(super) const PROBES: usize = 12;
pub(super) const SUPPORT: usize = BLOCK * 2 + WIRES * 3 + WIRES / 2 * PROBES;

// A common beam under unilateral contacts. The same mass-normalized
// shape samples project its motion out and all contact forces back in.
#[derive(Default)]
pub(super) struct Stop(Vec<(PlateMode, [f64; WIRES], f64)>);

impl Stop {
    pub fn read(data: &[f32]) -> Option<Self> {
        const STRIDE: usize = 6 + WIRES;
        if !data.len().is_multiple_of(STRIDE)
            || data.len() > 127 * STRIDE
            || !data.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let mut modes = Vec::new();
        for row in data.chunks_exact(STRIDE) {
            let mode = PlateMode::read(row)?;
            modes.push((mode, std::array::from_fn(|i| f64::from(row[6 + i])), 0.));
        }
        Some(Self(modes))
    }

    fn at(&self, i: usize, top: f64) -> [f64; 2] {
        let mut p = [top, 0.];
        for (mode, shape, _) in &self.0 {
            p[0] += shape[i] * mode.motion.u / mode.w;
            p[1] += shape[i] * mode.motion.v;
        }
        p
    }
    fn apply(&mut self, i: usize, force: f64) {
        if force > 0. {
            for (_, shape, load) in &mut self.0 {
                *load += shape[i] * force;
            }
        }
    }
    fn advance(&mut self, p: &mut [f64; 2]) {
        for (mode, _, load) in &mut self.0 {
            mode.step(std::mem::take(load), p);
        }
    }
    pub fn moving(&self) -> bool {
        self.0.iter().any(|(mode, _, _)| {
            let a = &mode.motion;
            a.u * a.u + a.v * a.v > 1e-17
        })
    }
}

pub(super) struct Manual {
    pub cards: [f64; CARDS],
    pub keys: Vec<Action>,
    arms: Option<(Arm, f64)>,
    guide: [Option<Guide>; 2],
    travel: [Travel; 2],
    pub stop: Stop,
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
                driven: false,
                pulls: [[[0.; 2]; BLOCK]; 2],
            });
        }
        Some(Self {
            cards,
            keys,
            arms: None,
            guide: [None; 2],
            travel: [Travel::default(); 2],
            stop: Stop::default(),
        })
    }

    pub fn support(&mut self, upper: f64, forearm: f64, mass: f64) -> bool {
        if self.arms.is_some()
            || self.keys.iter().any(Action::busy)
            || !(0.18..=0.45).contains(&upper)
            || !(0.15..=0.40).contains(&forearm)
            || !(0.18..=1.).contains(&mass)
        {
            return false;
        }
        self.arms = Some((
            Arm {
                upper,
                forearm,
                ..STUDY_ARM
            },
            mass,
        ));
        true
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
        // Velocity requests a pressing moment. The ordinary landing is
        // 36 mm behind a front 141 mm from its pin. A shorter reach,
        // especially over a raised key, calls for more finger effort.
        // Keep the earlier fixed-support packet's force mapping.
        let leverage = if self.arms.is_some() { 0.105 / arm } else { 1. };
        let mut reach = Reach::prepare(
            digit,
            arm,
            key.top / key.arms[0],
            (1.16 + 0.46 * v) * leverage,
            0.056 - 0.023 * v,
            0.021,
        );
        reach.settle(0.55, 0.068);
        // A host may explicitly request independent contact (zero
        // section) for a chord that cannot fit two human hands.
        let mut side = None;
        if let Some((model, mass)) = self.arms {
            let [down, radius] = pose[POSE..] else { return };
            if down != 0. || radius != 0. {
                let Some(guide) = model.reach(down, radius, std::f64::consts::FRAC_PI_2, mass)
                else {
                    return;
                };
                let index = id as usize / 5;
                self.guide[index] = Some(guide);
                side = Some(index);
            }
        }
        let next = Stroke {
            id,
            reach,
            ranks,
            down: true,
            extra: 0.,
            side,
        };
        key.pending = Some(next);
        key.pressure(pressure);
        if let Some(old) = key.current.as_mut() {
            old.down = false;
        }
    }

    // All fingers see the same wrist position at a given sample. Advance
    // the support once, after summing their reactions in physical order.
    // Retain the forces for the block projection onto the board below.
    pub fn operate(
        &mut self,
        wires: &mut [Wire],
        out: &mut [[f64; 2]],
        probe: &mut [f32],
        mut coupling: Option<super::Coupling<'_>>,
    ) {
        let mut indices = [0; WIRES / 2];
        let mut n = 0;
        for (k, key) in self.keys.iter_mut().enumerate() {
            key.driven = key.busy() || wires[2 * k].active || wires[2 * k + 1].active;
            if key.driven {
                indices[n] = k;
                n += 1;
            }
        }
        for (t, p) in out.iter_mut().enumerate() {
            if let Some(c) = &coupling {
                c.read(wires, &indices[..n]);
            }
            let mut loads = [0.; 2];
            let mut effort = [0.; 2];
            for &k in &indices[..n] {
                let pair = &mut wires[2 * k..2 * k + 2];
                self.keys[k].step(
                    pair,
                    p,
                    t,
                    &self.travel,
                    &mut loads,
                    &mut effort,
                    &mut self.stop,
                    2 * k,
                );
            }
            self.stop.advance(p);
            for (i, load) in loads.into_iter().enumerate() {
                if let Some(guide) = self.guide[i] {
                    let wrist = &mut self.travel[i];
                    probe[2 * i] = wrist.position as f32;
                    probe[2 * i + 1] = load as f32;
                    wrist.bear(guide, 0., effort[i], -load * DT, DT);
                }
            }
            if let Some(c) = &mut coupling {
                c.advance(&self.keys, &indices[..n], t, p);
            }
        }
    }

    pub fn busy(&self) -> bool {
        self.keys.iter().any(Action::busy)
            || self.travel.iter().any(|p| {
                p.position.abs() > 1e-10 || p.speed.abs() > 1e-8 || p.correction.abs() > 1e-8
            })
    }
}

#[derive(Clone, Copy)]
struct Stroke {
    id: f64,
    reach: Reach,
    ranks: u32,
    down: bool,
    extra: f64,
    side: Option<usize>,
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
    pub driven: bool,
    pub pulls: [[[f64; 2]; BLOCK]; 2],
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
            w.held = w.loaded || w.end.is_some();
            w.force = 0.;
            if w.held {
                w.active = true;
                w.age = 0;
            }
        }
    }

    fn step(
        &mut self,
        pair: &mut [Wire],
        p: &mut [f64; 2],
        t: usize,
        travel: &[Travel; 2],
        loads: &mut [f64; 2],
        effort: &mut [f64; 2],
        stop: &mut Stop,
        first: usize,
    ) {
        for pull in &mut self.pulls {
            pull[t] = [0.; 2];
        }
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
                    self.pulls[j][t] = w.step(p);
                }
            }
            return;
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
                self.pulls[j][t] = w.contact(h, (1. - h / DAMPER_LIFT).clamp(0., 1.).powi(2), p);
                w.retire();
            }
            let arm = self.arms[j];
            let push = f.advance(
                self.pivot.at(arm),
                stop.at(first + j, self.top),
                w.force,
                self.mass,
                [6000., 6.],
                DT,
            );
            load += push[0] * arm;
            stop.apply(first + j, push[1]);
        }
        // Pressure acts on the resting finger. Smooth controller
        // changes and unload with the same extension as the reach.
        self.pressure += (s.extra - self.pressure) * (DT / 0.012);
        let mut command = s.reach.command(age, up)
            + self.pressure
                * ((age - s.reach.rise_s) / 0.068).clamp(0., 1.)
                * (1. - up / s.reach.lift_s).max(0.);
        if let Some(side) = s.side {
            command = if up < s.reach.lift_s {
                command + travel[side].position
            } else {
                // The unloaded finger has left the key surface.
                -0.02
            };
        }
        let q = self.touch.state;
        let finger = self
            .touch
            .advance(command, self.pivot.angle * s.reach.arm_m, DT);
        if let Some(side) = s.side {
            loads[side] += finger.normal_n;
            effort[side] += s.reach.effort(age, up);
        }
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
                // After the lever settles, let the seated damper drain
                // the residual motion without exciting it from the
                // board again. Keep the elastic coordinates continuous.
                if let Some(end) = &mut w.end {
                    end.position = [0.; 2];
                }
            }
        }
    }
}
