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
const DETAIL: usize = 22 + N * 10 + 2;
const CHANNELS: usize = DETAIL + 10 * finger::PROBES + 2 * N;
const END: usize = 10 * N + 22 * M;
const HAND: usize = END + 96;
const CARD: usize = HAND + 5 * digit::DIM;
const DELAY: usize = 2816;
const STATE: usize = N * port::STATE + 2 * M + DELAY + 1;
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
mod finger;
mod port;
use port::StringPort;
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
            strings: (0..N).map(|_| StringPort::new()).collect(),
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
        if self.card[HAND..]
            .chunks_exact(digit::DIM)
            .any(|c| !digit::Digit::admit(c))
        {
            return false;
        }
        if self.card[END..HAND]
            .chunks_exact(2)
            .any(|p| !(1.0..(DELAY - 1) as f64).contains(&p[0]))
        {
            return false;
        }
        for (s, r) in self.strings.iter_mut().zip(self.card.chunks_exact(10)) {
            if !s.prepare(r) {
                return false;
            }
        }
        for (m, r) in self
            .body
            .iter_mut()
            .zip(self.card[N * 10..END].chunks_exact(22))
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
        for (s, page) in self
            .strings
            .iter_mut()
            .zip(self.state.chunks_exact_mut(port::STATE))
        {
            if !s.checkpoint(&self.card[HAND..], page, restore) {
                return false;
            }
        }
        let mut i = N * port::STATE;
        let mut transfer = |x: &mut [f64]| {
            let r = &mut self.state[i..i + x.len()];
            if restore {
                x.copy_from_slice(r);
            } else {
                r.copy_from_slice(x);
            }
            i += x.len();
        };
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
                let (audio, hand) = row.split_at_mut(DETAIL);
                let Some([x, y]) = s.load(&mut audio[22 + i * 10..], hand) else {
                    self.ready = false;
                    return false;
                };
                force[i] = x;
                force[N + i] = y;
                hand[10 * finger::PROBES + i] = s.span.fret as f32;
                hand[10 * finger::PROBES + N + i] = s.span.fret_load() as f32;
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
                .zip(self.card[N * 10..END].chunks_exact(22))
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
                for h in &mut s.span.terms[..s.span.count] {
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
                .zip(self.card[N * 10..END].chunks_exact(22))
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
            for (out, room) in row[DETAIL - 2..DETAIL]
                .iter_mut()
                .zip(self.card[END..HAND].chunks_exact(48))
            {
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
                s.mute();
            }
        });
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn box_touch(
        i: usize,
        kind: usize,
        d: f64,
        a: f64,
        b: f64,
        c: f64,
        y: f64,
        tone: f64,
        depth: f64,
        angle: f64,
        point: f64,
        fret: f64,
    ) -> bool {
        BOX.with_borrow_mut(|bank| {
            if !bank.ready || i >= N {
                return false;
            }
            let port = &mut bank.strings[i];
            let hand = &bank.card[HAND..];
            let pose = [d, a, b, c, y, tone, depth, angle, point, fret];
            match kind {
                0 => port.attack(hand, pose, false),
                1 | 2 => port.place(hand, pose, kind == 2),
                3 => port.draw(d as usize, depth),
                4 => port.lift(d as usize),
                5 => port.attack(hand, pose, true),
                _ => false,
            }
        })
    }
}
