//! Bidirectional finite-leaf and modal soundbox ports. All quantities SI.
//! The two polarisations see different columns of the *same* power map.
//! A string coordinate is relative to the affine lift of its moving end.
use super::{Axis, BLOCK, Leaf, PI, RATE};
use fs_biomech::digit;
mod cushion;
mod span;

// Reserve a fixed, seekable ABI. Inactive columns have no dynamics,
// energy, or saddle load. The six primary ports keep the same IDs.
const N: usize = 10;
const M: usize = 96;
const H: usize = 48;
const RADIATOR: usize = 2 + 2 * N;
const MODE: usize = RADIATOR + 8;
const DETAIL: usize = 22 + N * 10 + 2;
const SWEEP: usize = DETAIL + 10 * finger::PROBES + 2 * N;
const COVER: usize = SWEEP + 3;
const CHANNELS: usize = COVER + N;
const END: usize = 10 * N + MODE * M;
const HAND: usize = END + 96;
const CARD: usize = HAND + 5 * digit::DIM;
const DELAY: usize = 2816;
const STATE: usize = N * port::STATE + finger::SUPPORT + 2 * M + DELAY + 1;
const PIN: usize = N * 2 * H + 10 * finger::PROBES;
const PALM: usize = PIN + N;
const SECTION: usize = PALM + 1;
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

/// A single wrist translation. Joint inertia and tendon tensions carry
/// through the gaps. Only the wire which is under the pad changes.
struct Sweep {
    digit: finger::Finger,
    spacing: f64,
    mid: f64,
    speed: f64,
    y: f64,
    string: usize,
    last: usize,
}

impl Sweep {
    // Physical order across the bridge is ... 9,8,7,6,0,1,2,3,4,5.
    fn lane(i: usize) -> i32 {
        if i < 6 { i as i32 } else { 5 - i as i32 }
    }
    fn index(lane: i32) -> usize {
        if lane < 0 {
            (5 - lane) as usize
        } else {
            lane as usize
        }
    }
    fn step(&mut self, ports: &mut [StringPort], row: &mut [f32]) -> Option<bool> {
        let s = self.string;
        let lane = Self::lane(s);
        let across = (self.y - (f64::from(lane) - self.mid) * self.spacing) * self.speed.signum();
        row[SWEEP] = self.y as f32;
        row[SWEEP + 1] = self.speed as f32;
        row[SWEEP + 2] = s as f32;
        let (audio, hand) = row.split_at_mut(DETAIL);
        let at = (5 + self.digit.id()) * finger::PROBES;
        if !ports[s].brush(
            &mut self.digit,
            across,
            &mut audio[22 + 10 * s..],
            &mut hand[at..at + finger::PROBES],
        ) || across > self.spacing
        {
            return None;
        }
        self.y += self.speed * DT;
        if self.digit.action == finger::Action::Clear {
            if s == self.last {
                return Some(true);
            }
            self.string = Self::index(lane + self.speed.signum() as i32);
            self.digit.action = finger::Action::Stroke;
        }
        Some(false)
    }
}

struct BoxBank {
    card: Vec<f64>,
    state: Vec<f64>,
    output: Vec<f32>,
    section: Vec<f32>,
    watch: usize,
    strings: Vec<StringPort>,
    sweep: Option<Sweep>,
    opposition: finger::Opposition,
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
            section: vec![0.; SECTION],
            watch: BLOCK,
            strings: (0..N).map(|_| StringPort::new()).collect(),
            sweep: None,
            opposition: finger::Opposition::default(),
            body: [(Pole::default(), [0.; 2]); M],
            emission: vec![0.; DELAY],
            now: 0,
            ready: false,
        }
    }
    fn prepare(&mut self, count: usize) -> bool {
        self.ready = false;
        if !(6..=N).contains(&count) || self.card.iter().any(|x| !x.is_finite()) {
            return false;
        }
        self.now = 0;
        self.watch = BLOCK;
        self.sweep = None;
        self.opposition = finger::Opposition::default();
        self.emission.fill(0.);
        self.state.fill(0.);
        self.strings.resize_with(count, StringPort::new);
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
            .zip(self.card[N * 10..END].chunks_exact(MODE))
        {
            if !(1.0..PI * RATE).contains(&r[0]) || !(0.0..2. * r[0]).contains(&r[1]) {
                return false;
            }
            *m = (Pole::new(r[0], r[1]), [0.; 2]);
        }
        self.ready = true;
        true
    }
    fn sweep(&mut self, first: usize, last: usize, speed: f64, pose: [f64; finger::WIDTH]) -> bool {
        if !self.ready
            || first >= self.strings.len()
            || last >= self.strings.len()
            || first == last
            || !(0.18..=2.1).contains(&speed)
            || !(0.0002..=0.0022).contains(&pose[6])
        {
            return false;
        }
        let a = Sweep::lane(first);
        let b = Sweep::lane(last);
        let sign = if a < b { 1. } else { -1. };
        let mut digit = finger::Finger::default();
        if !(0.3..=1.).contains(&(pose[7] * sign))
            || !digit.setup(
                &self.card[HAND..],
                finger::Action::Stroke,
                pose,
                &self.strings[first].span,
            )
        {
            return false;
        }
        let spacing = 0.0117 - 0.0029 * pose[8] / self.strings[first].span.card[0];
        for lane in a.min(b)..=a.max(b) {
            let port = &mut self.strings[Sweep::index(lane)];
            port.right.action = finger::Action::Clear;
            port.arm(pose[8]);
        }
        let mid = 2.5 - 0.5 * (self.strings.len() - 6) as f64;
        let y = (f64::from(a) - mid) * spacing - sign * 0.004;
        self.sweep = Some(Sweep {
            digit,
            spacing,
            mid,
            speed: sign * speed,
            y,
            string: first,
            last,
        });
        true
    }
    // Only numbers cross this boundary. Restore the propagators from
    // the card and the active frets. No host pointers or allocator state.
    fn checkpoint(&mut self, restore: bool) -> bool {
        // Sweeps belong to interactive playing and aren't score checkpoints.
        if !self.ready
            || self.sweep.is_some()
            || (restore && self.state.iter().any(|v| !v.is_finite()))
        {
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
        if !self.opposition.checkpoint(
            &self.card[HAND..],
            &mut self.state[i..i + finger::SUPPORT],
            restore,
        ) {
            return false;
        }
        i += finger::SUPPORT;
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
        let watch = std::mem::replace(&mut self.watch, BLOCK);
        for (j, row) in self
            .output
            .chunks_exact_mut(CHANNELS)
            .take(frames)
            .enumerate()
        {
            row.fill(0.);
            if j == watch {
                self.section.fill(0.);
                // The common trajectory precedes this sample's contact
                // solve. Individual wires may or may not carry a load.
                self.section[PALM] = self.strings[0].cover.clearance() as f32;
            }
            let brushing = self.sweep.is_some();
            if let Some(sweep) = &mut self.sweep {
                let active = sweep.string;
                let result = sweep.step(&mut self.strings, row);
                if j == watch {
                    sweep
                        .digit
                        .snapshot(active, true, &mut self.section[2 * H * N..]);
                }
                match result {
                    Some(true) => self.sweep = None,
                    Some(false) => (),
                    None => {
                        self.ready = false;
                        return false;
                    }
                }
            }
            let mut force = [0.; 2 * N];
            let mut velocity = [0.; 2 * N];
            let mut pinch = 0.;
            for (i, s) in self.strings.iter_mut().enumerate() {
                let (audio, hand) = row.split_at_mut(DETAIL);
                let Some([x, y]) = s.load(&mut audio[22 + i * 10..], hand) else {
                    self.ready = false;
                    return false;
                };
                force[i] = x;
                force[N + i] = y;
                pinch += s.pressure();
                if j == watch {
                    self.section[PIN + i] = s.rise as f32;
                    s.snapshot(
                        i,
                        &mut self.section,
                        !brushing && audio[22 + i * 10 + 9] != 0.,
                    );
                }
                hand[10 * finger::PROBES + i] = s.span.fret as f32;
                hand[10 * finger::PROBES + N + i] = s.span.fret_load() as f32;
                hand[COVER - DETAIL + i] = s.cover.load as f32;
            }
            self.opposition
                .support(pinch, &mut row[DETAIL..DETAIL + finger::PROBES]);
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
                .zip(self.card[N * 10..END].chunks_exact(MODE))
                .enumerate()
            {
                before[i] = p[1];
                let kick = DT * 0.5 * dot(&force, &r[2..RADIATOR]);
                let half = p[1] + kick;
                for (v, b) in velocity.iter_mut().zip(&r[2..RADIATOR]) {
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
                // The moving pin supplies the same quasi-static reaction
                // on both half kicks. Only the modal part has drifted.
                force[i] = s.pin_reaction[0];
                force[N + i] = s.pin_reaction[1];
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
                .zip(self.card[N * 10..END].chunks_exact(MODE))
                .enumerate()
            {
                let previous = before[i];
                let position = p[0];
                p[1] += DT * 0.5 * dot(&force, &r[2..RADIATOR]);
                pole.advance(p);
                let [u, v] = *p;
                // The stored velocity precedes the bridge kicks. Its
                // mean has a half-kick bias under static load. Integrate
                // the quadrature term over this actual displacement.
                let rate = (u - position) * RATE;
                let output = &r[RADIATOR..];
                for (a, f) in pa.iter_mut().zip(output[..6].chunks_exact(2)) {
                    // The radiator sees acceleration, including the force
                    // term. A static bridge load cannot radiate pressure.
                    *a += f[0] * (v - previous) * RATE - f[1] * rate;
                }
                // The card stores outward swept volume times the bulk
                // stiffness. Expansion lowers the pressure inside but
                // drives a positive outward volume source outside.
                cavity -= output[6] * u;
                monopole += output[6] * r[0] * (v - previous) * RATE;
                flow += output[7] * rate / r[0];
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
    pub extern "C" fn box_section(frame: usize) -> *const f32 {
        BOX.with_borrow_mut(|b| {
            b.watch = frame;
            b.section.as_ptr()
        })
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn box_section_size() -> usize {
        SECTION
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn box_prepare(count: usize) -> bool {
        BOX.with_borrow_mut(|b| b.prepare(count))
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn box_brace(
        a: f64,
        b: f64,
        c: f64,
        yaw: f64,
        tone: f64,
        roll: f64,
        slope: f64,
    ) -> bool {
        BOX.with_borrow_mut(|bank| {
            bank.ready
                && bank
                    .opposition
                    .mount(&bank.card[HAND..], [a, b, c, yaw, tone, roll, slope])
        })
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
    pub extern "C" fn box_pull(i: usize, tension: f64, squeeze: f64) -> bool {
        BOX.with_borrow_mut(|b| {
            b.ready
                && b.strings
                    .get_mut(i)
                    .is_some_and(|s| s.pull(tension, squeeze))
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn box_cover(i: usize, station: f64, height: f64, samples: usize) -> bool {
        BOX.with_borrow_mut(|b| {
            b.ready
                && b.strings
                    .get_mut(i)
                    .is_some_and(|s| s.cover.lower(&s.span, station, height, samples))
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn box_sweep(
        first: usize,
        last: usize,
        speed: f64,
        d: f64,
        a: f64,
        b: f64,
        c: f64,
        y: f64,
        tone: f64,
        depth: f64,
        angle: f64,
        point: f64,
        roll: f64,
    ) -> bool {
        BOX.with_borrow_mut(|bank| {
            bank.sweep(
                first,
                last,
                speed,
                [d, a, b, c, y, tone, depth, angle, point, 0., roll],
            )
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn box_lift_wrist() {
        BOX.with_borrow_mut(|bank| bank.sweep = None);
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
        roll: f64,
    ) -> bool {
        BOX.with_borrow_mut(|bank| {
            if !bank.ready || i >= bank.strings.len() {
                return false;
            }
            let port = &mut bank.strings[i];
            let hand = &bank.card[HAND..];
            let pose = [d, a, b, c, y, tone, depth, angle, point, fret, roll];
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
