//! Bidirectional finite-leaf and modal soundbox ports. All quantities SI.
//! The two polarisations see different columns of the *same* power map.
//! A string coordinate is relative to the affine lift of its moving end.
use super::{Axis, BLOCK, Leaf, PI, RATE};
#[path = "../../../tools/digit.rs"]
mod digit;
mod span;

const N: usize = 6;
const M: usize = 96;
const H: usize = 48;
const CHANNELS: usize = 22 + N * 10 + 2;
const END: usize = 8 * N + 22 * M;
const CARD: usize = END + 96;
const DELAY: usize = 2816;
const STATE: usize = N * (6 + H * 4) + 2 * M + DELAY + 1;
const DT: f64 = 1. / RATE;

#[derive(Default, Clone, Copy)]
struct Pole {
    a: f64,
    b: f64,
    d: f64,
}
impl Pole {
    fn new(w: f64, loss: f64) -> Self {
        let p = Axis::new(w, loss, 0., &[0.; 6]);
        Self {
            a: p.a,
            b: p.b,
            d: p.d,
        }
    }
    #[inline]
    fn advance(self, [x, v]: &mut [f64; 2]) {
        (*x, *v) = (self.a * *x + self.b * *v, self.d * *v - self.b * *x);
    }
}
#[derive(Default, Clone, Copy)]
struct Harmonic {
    pole: Pole,
    beta: f64,
    at: f64,
    observe: f64,
    pad_shape: f64,
    motion: [[f64; 2]; 2],
}
struct StringPort {
    terms: [Harmonic; H],
    count: usize,
    // fret, point from bridge, stroke depth, age, damping time left, finger
    hand: [f64; 6],
}
impl StringPort {
    fn set(&mut self, card: &[f64], hand: [f64; 6]) -> bool {
        let [fret, point, depth, age, mute, finger] = hand;
        if !(0.0..=19.).contains(&fret)
            || !(0.020..=0.19).contains(&point)
            || !(0.0..=0.0025).contains(&depth)
            || !(0.0..=750.).contains(&age)
            || !(0.0..=1024.).contains(&mute)
            || !(0.0..=3.).contains(&finger)
        {
            return false;
        }
        let [scale, t, mu, ei, b, f, drag, diameter] = card[..8].try_into().unwrap();
        let l = scale * 2f64.powf(-fret / 12.);
        if l <= point {
            return false;
        }
        self.hand = hand;
        self.count = 0;
        for (i, h) in self.terms.iter_mut().enumerate() {
            let k = (i + 1) as f64 * PI / l;
            let flex = ei * k * k;
            let w = k * ((t + flex) / mu).sqrt();
            if w > 2. * PI * 16500. {
                *h = Harmonic::default();
                continue;
            }
            let air = if drag > 0. {
                drag
            } else {
                PI * diameter * (2. * 1.81e-5 * 1.204 * w).sqrt() / mu
            };
            let loss = air + w * (f + b * flex / (t + flex));
            if !w.is_finite() || !(0.0..2. * w).contains(&loss) {
                return false;
            }
            h.pole = Pole::new(w, loss);
            // ∫ mu phi_n (1-x/L) dx, multiplied by omega_n.
            h.beta = w * (2. * mu / l).sqrt() / k;
            let patch = k * 0.0015;
            h.at = (2. / (mu * l)).sqrt() * (k * point).sin() * patch.sin() / patch;
            h.observe = h.at / w;
            // A left-hand stroke about one semitone from the stop.
            h.pad_shape = (2. / (mu * l)).sqrt() * (k * l * 2f64.powf(-1. / 12.)).sin();
            self.count += 1;
        }
        self.count > 0
    }
    fn load(&mut self, trace: &mut [f32]) -> Option<[f64; 2]> {
        let mut pos = [0., 0.];
        let mut reaction = [0., 0.];
        let mut energy = 0.;
        for h in &self.terms[..self.count] {
            for a in 0..2 {
                let [u, v] = h.motion[a];
                pos[a] += h.observe * u;
                reaction[a] += h.beta * u;
                energy += 0.5 * (u * u + v * v);
            }
        }
        let [_, _, depth, age, mute, finger] = self.hand;
        let mut force = [0., 0.];
        let mut edge = 0.;
        let mut bend = 0.;
        if age < 750. && depth > 0. {
            // Approach then sweep the edge across the string. A thumb
            // drives towards the trebles, the other fingers towards bass.
            let a = if finger == 0. { 0.68_f64 } else { -0.90 };
            let (s, c) = a.sin_cos();
            let leaf = Leaf::rectangular(0.009, 0.001, 0.005, 0.00055, 3.0e9);
            let t = age / 600.;
            let travel = depth * (1. - (PI * t.min(1.)).cos()) * 0.5;
            let x = c * pos[0] + s * pos[1];
            let y = c * pos[1] - s * pos[0] + 0.003 * (t - 0.64).max(0.);
            if (travel - x).max(0.) >= 0.55 * (leaf.length - leaf.overlap + y) {
                return None;
            }
            let contact = leaf.touch(travel, [x, y]);
            edge = contact.station - leaf.length;
            bend = contact.bend;
            let [u, v] = contact.force;
            force = [c * u - s * v, s * u + c * v];
            if contact.released {
                self.hand[3] = 750.;
                trace[9] = 1.;
            } else {
                self.hand[3] += 1.;
            }
        }
        // A slur changes the active length without a new right-hand
        // attack. Prescribe a brief fingertip force at the neck. Motion
        // at corresponding mode numbers survives the idealised restop.
        let tap = if depth == 0. && age < 64. {
            self.hand[3] += 1.;
            0.28 * (PI * age / 64.).sin()
        } else {
            0.
        };
        let pad = if mute > 0. {
            self.hand[4] -= 1.;
            (-DT * 600.).exp()
        } else {
            1.
        };
        for h in &mut self.terms[..self.count] {
            h.motion[0][1] -= DT * h.pad_shape * tap;
            for (motion, f) in h.motion.iter_mut().zip(force) {
                motion[1] = motion[1] * pad + DT * h.at * f;
            }
        }
        for (slot, x) in trace.iter_mut().zip([
            pos[0],
            pos[1],
            force[0].hypot(force[1]),
            edge,
            bend,
            reaction[0],
            reaction[1],
            energy,
        ]) {
            *slot = x as f32;
        }
        Some(reaction)
    }
}

struct BoxBank {
    card: Vec<f64>,
    state: Vec<f64>,
    output: Vec<f32>,
    strings: Vec<StringPort>,
    body: [(Pole, [f64; 2]); M],
    emission: Vec<f64>,
    now: usize,
    ready: bool,
}
impl BoxBank {
    fn new() -> Self {
        Self {
            card: vec![0.; CARD],
            state: vec![0.; STATE],
            output: vec![0.; CHANNELS * BLOCK],
            strings: (0..N)
                .map(|_| StringPort {
                    hand: [0.; 6],
                    count: 0,
                    terms: [Harmonic::default(); H],
                })
                .collect(),
            body: [(Pole::default(), [0.; 2]); M],
            emission: vec![0.; DELAY],
            now: 0,
            ready: false,
        }
    }
    fn prepare(&mut self) -> bool {
        self.ready = false;
        if self.card.iter().any(|x| !x.is_finite()) {
            return false;
        }
        self.now = 0;
        self.emission.fill(0.);
        if self.card[END..]
            .chunks_exact(2)
            .any(|p| !(1.0..(DELAY - 1) as f64).contains(&p[0]))
        {
            return false;
        }
        for (s, r) in self.strings.iter_mut().zip(self.card.chunks_exact(8)) {
            s.terms.fill(Harmonic::default());
            if r.iter().any(|v| *v < 0.) || !s.set(r, [0., 0.12, 0., 750., 0., 0.]) {
                return false;
            }
        }
        for (m, r) in self
            .body
            .iter_mut()
            .zip(self.card[N * 8..].chunks_exact(22))
        {
            if !(1.0..PI * RATE).contains(&r[0]) || !(0.0..2. * r[0]).contains(&r[1]) {
                return false;
            }
            *m = (Pole::new(r[0], r[1]), [0.; 2]);
        }
        self.ready = true;
        true
    }
    // Only numbers cross this boundary. Restore the propagators from
    // the card and the active frets. No host pointers or allocator state.
    fn checkpoint(&mut self, restore: bool) -> bool {
        if !self.ready || (restore && self.state.iter().any(|v| !v.is_finite())) {
            return false;
        }
        self.ready = false;
        let mut i = 0;
        let mut transfer = |x: &mut [f64]| {
            let r = &mut self.state[i..i + x.len()];
            if restore {
                x.copy_from_slice(r);
            } else {
                r.copy_from_slice(x);
            }
            i += x.len();
        };
        for (s, r) in self.strings.iter_mut().zip(self.card.chunks_exact(8)) {
            transfer(&mut s.hand);
            if restore && !s.set(r, s.hand) {
                return false;
            }
            for h in &mut s.terms {
                for p in &mut h.motion {
                    transfer(p);
                }
            }
        }
        for (_, p) in &mut self.body {
            transfer(p);
        }
        transfer(&mut self.emission);
        let mut t = [self.now as f64];
        transfer(&mut t);
        if !(0.0..DELAY as f64).contains(&t[0]) {
            return false;
        }
        self.now = t[0] as usize;
        self.ready = true;
        true
    }
    fn render(&mut self, frames: usize) -> bool {
        if !self.ready || frames > BLOCK {
            return false;
        }
        for row in self.output.chunks_exact_mut(CHANNELS).take(frames) {
            row.fill(0.);
            let mut force = [0.; 2 * N];
            let mut velocity = [0.; 2 * N];
            for (i, s) in self.strings.iter_mut().enumerate() {
                let Some([x, y]) = s.load(&mut row[22 + i * 10..]) else {
                    self.ready = false;
                    return false;
                };
                force[i] = x;
                force[N + i] = y;
            }
            // Kick, drift, kick for the skew-symmetric interconnection.
            // Evaluate the common bridge speed at the half step.
            let mut pa = [0.; 3];
            let mut cavity = 0.;
            let mut monopole = 0.;
            let mut flow = 0.;
            let mut energy = 0.;
            let mut before = [0.; M];
            for (i, ((_, p), r)) in self
                .body
                .iter_mut()
                .zip(self.card[N * 8..].chunks_exact(22))
                .enumerate()
            {
                before[i] = p[1];
                let kick = DT * 0.5 * dot(&force, &r[2..14]);
                let half = p[1] + kick;
                for (v, b) in velocity.iter_mut().zip(&r[2..14]) {
                    *v += half * b;
                }
                p[1] = half;
            }
            // The second kick must see the changed string coordinates.
            // Reusing the first reaction here creates energy on light losses.
            for (i, s) in self.strings.iter_mut().enumerate() {
                let normal = velocity[i];
                let lateral = velocity[N + i];
                row[22 + i * 10 + 8] = (force[i] * normal + force[N + i] * lateral) as f32;
                force[i] = 0.;
                force[N + i] = 0.;
                for h in &mut s.terms[..s.count] {
                    h.motion[0][0] -= DT * h.beta * normal;
                    h.motion[1][0] -= DT * h.beta * lateral;
                    force[i] += h.beta * h.motion[0][0];
                    force[N + i] += h.beta * h.motion[1][0];
                    for m in &mut h.motion {
                        h.pole.advance(m);
                    }
                }
            }
            for (i, ((pole, p), r)) in self
                .body
                .iter_mut()
                .zip(self.card[N * 8..].chunks_exact(22))
                .enumerate()
            {
                let previous = before[i];
                p[1] += DT * 0.5 * dot(&force, &r[2..14]);
                pole.advance(p);
                let [u, v] = *p;
                for (a, f) in pa.iter_mut().zip(r[14..20].chunks_exact(2)) {
                    // The radiator sees acceleration, including the force
                    // term. A static bridge load cannot radiate pressure.
                    *a += f[0] * (v - previous) * RATE - f[1] * r[0] * (previous + v) * 0.5;
                }
                cavity += r[20] * u;
                monopole += r[20] * r[0] * (v - previous) * RATE;
                flow += r[21] * v;
                energy += 0.5 * (u * u + v * v);
                if i < 16 {
                    row[6 + i] = (u / r[0]) as f32;
                }
            }
            // Compact outgoing volume acceleration times the cavity
            // stiffness. Image paths include its reciprocal and rho/4pi.
            self.emission[self.now] = monopole;
            for (out, room) in row[82..].iter_mut().zip(self.card[END..].chunks_exact(48)) {
                let mut pressure = pa[1];
                for p in room.chunks_exact(2) {
                    let n = p[0] as usize;
                    let f = p[0] - n as f64;
                    let k = self.now + DELAY - n;
                    pressure += p[1]
                        * ((1. - f) * self.emission[k % DELAY]
                            + f * self.emission[(k - 1) % DELAY]);
                }
                *out = pressure as f32;
            }
            self.now = (self.now + 1) % DELAY;
            for (a, x) in row
                .iter_mut()
                .zip([pa[0], pa[1], pa[2], cavity, flow, energy])
            {
                *a = x as f32;
            }
            if row[..6].iter().any(|v| !v.is_finite()) {
                self.ready = false;
                return false;
            }
        }
        true
    }
}
#[inline]
fn dot(a: &[f64; 2 * N], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// Stable owned arrays for the standalone cdylib, following pluck_geometry.
#[allow(unsafe_code)]
mod abi {
    use super::*;
    use std::cell::RefCell;
    thread_local! {static BOX: RefCell<BoxBank> = RefCell::new(BoxBank::new());}
    #[unsafe(no_mangle)]
    pub extern "C" fn box_card() -> *const f64 {
        BOX.with_borrow(|b| b.card.as_ptr())
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn box_state() -> *const f64 {
        BOX.with_borrow(|b| b.state.as_ptr())
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn box_count() -> usize {
        STATE
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn box_channels() -> usize {
        CHANNELS
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn box_checkpoint(restore: bool) -> bool {
        BOX.with_borrow_mut(|b| b.checkpoint(restore))
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn box_output() -> *const f32 {
        BOX.with_borrow(|b| b.output.as_ptr())
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn box_prepare() -> bool {
        BOX.with_borrow_mut(|b| b.prepare())
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn box_render(n: usize) -> bool {
        BOX.with_borrow_mut(|b| b.render(n))
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn box_stop(i: usize) {
        BOX.with_borrow_mut(|b| {
            if let Some(s) = b.strings.get_mut(i) {
                s.hand[4] = 1024.;
                s.hand[3] = 750.;
            }
        });
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn box_play(i: usize, fret: f64, point: f64, depth: f64, finger: f64) -> bool {
        BOX.with_borrow_mut(|b| {
            b.ready
                && i < N
                && b.strings[i].set(&b.card[8 * i..], [fret, point, depth, 0., 0., finger])
        })
    }
}
