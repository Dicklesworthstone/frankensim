//! Bidirectional finite-leaf and modal soundbox ports. All quantities SI.
//! The two polarisations see different columns of the *same* power map.
//! A string coordinate is relative to the affine lift of its moving end.
use super::flexural_detent::rounded;
use super::{Axis, BLOCK, Leaf, PI, RATE};
use fs_biomech::digit;
mod arrival;
mod cushion;
mod span;

// Reserve a fixed, seekable ABI. Inactive columns have no dynamics,
// energy, or saddle load. The six primary ports keep the same IDs.
const N: usize = 10;
const M: usize = 96;
const H: usize = 48;
const LOADS: usize = 3 * N;
const RADIATOR: usize = 2 + LOADS;
const MODE: usize = RADIATOR + 2;
const DETAIL: usize = 22 + N * 10 + 2;
const SWEEP: usize = DETAIL + 10 * finger::PROBES + 2 * N;
const COVER: usize = SWEEP + 3;
const PULL: usize = COVER + N;
const SHIFT: usize = PULL + N;
const CHANNELS: usize = SHIFT + N;
const HAND: usize = 10 * N + MODE * M;
const DENSITY: usize = HAND + 5 * digit::DIM;
const FRICTION: usize = DENSITY + 1;
const FRONT: usize = FRICTION + 1;
const TWIST: usize = FRONT + arrival::CARD;
const AXIAL: usize = TWIST + N;
const WAVE: usize = AXIAL + N;
const TEXTURE: usize = WAVE + N;
const RUNNING: usize = TEXTURE + N;
const ROUTED: usize = RUNNING + 1;
const SETBACK: usize = ROUTED + 1;
const OPPOSE: usize = SETBACK + N;
const APPROACH: usize = OPPOSE + 1;
const CARD: usize = APPROACH + 1;
const MEMORY: usize = 9 * finger::LAST;
const STATE: usize =
    N * port::STATE + finger::SUPPORT + 2 * M + arrival::STATE + MEMORY + cushion::GUIDE;
const PIN: usize = N * 2 * H + 10 * finger::PROBES;
const PALM: usize = PIN + N;
const RECOIL: usize = PALM + 1 + 9 * finger::PROBES;
const SECTION: usize = RECOIL + 5;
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
    fn step(
        &mut self,
        ports: &mut [StringPort],
        row: &mut [f32],
        approach: &[f64; N],
    ) -> Option<bool> {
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
            approach[s],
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
    // Last sampled contact per movable digit. Observer only. Keep it
    // across a seek so free motion can start at the actual separation.
    departure: [[f64; finger::LAST]; 9],
    watch: usize,
    strings: Vec<StringPort>,
    sweep: Option<Sweep>,
    opposition: finger::Opposition,
    guide: cushion::Guide,
    body: [(Pole, [f64; 2]); M],
    arrivals: arrival::Bank,
    ready: bool,
}
impl BoxBank {
    fn new() -> Self {
        Self {
            card: vec![0.; CARD],
            state: vec![0.; STATE],
            output: vec![0.; CHANNELS * BLOCK],
            section: vec![0.; SECTION],
            departure: [[0.; finger::LAST]; 9],
            watch: BLOCK,
            strings: (0..N).map(|_| StringPort::new()).collect(),
            sweep: None,
            opposition: finger::Opposition::default(),
            guide: cushion::Guide::default(),
            body: [(Pole::default(), [0.; 2]); M],
            arrivals: arrival::Bank::new(),
            ready: false,
        }
    }
    fn prepare(&mut self, count: usize) -> bool {
        self.ready = false;
        if !(6..=N).contains(&count) || self.card.iter().any(|x| !x.is_finite()) {
            return false;
        }
        self.watch = BLOCK;
        self.sweep = None;
        self.opposition = finger::Opposition::default();
        self.guide = cushion::Guide::default();
        self.state.fill(0.);
        self.departure.fill([0.; finger::LAST]);
        self.strings.resize_with(count, StringPort::new);
        if !(0.0..=30000.).contains(&self.card[DENSITY])
            || !(0.0..=1.).contains(&self.card[FRICTION])
            || self.card[HAND..DENSITY]
                .chunks_exact(digit::DIM)
                .any(|c| !digit::Digit::admit(c))
        {
            return false;
        }
        if !matches!(self.card[ROUTED], 0. | 1.)
            || !(0.0..=3.).contains(&self.card[OPPOSE])
            || !(0.0..=0.003).contains(&self.card[APPROACH])
            || self.arrivals.prepare(&self.card[FRONT..TWIST]).is_none()
        {
            return false;
        }
        for (i, (s, r)) in self
            .strings
            .iter_mut()
            .zip(self.card.chunks_exact(10))
            .enumerate()
        {
            if !s.prepare(r, self.card[ROUTED] == 1., self.card[SETBACK + i])
                || !s.span.torsion(self.card[TWIST + i])
                || !s.span.axial(self.card[AXIAL + i])
                || !s.span.waves(
                    self.card[WAVE + i],
                    self.card[TEXTURE + i],
                    self.card[RUNNING],
                )
            {
                return false;
            }
        }
        for (m, r) in self
            .body
            .iter_mut()
            .zip(self.card[N * 10..HAND].chunks_exact(MODE))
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
                &self.card[HAND..FRONT],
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
            if !s.checkpoint(&self.card[HAND..FRONT], page, restore) {
                return false;
            }
        }
        let mut i = N * port::STATE;
        if !self.opposition.checkpoint(
            &self.card[HAND..FRONT],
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
        if !self.arrivals.checkpoint(transfer) {
            return false;
        }
        for x in &mut self.departure {
            let page = &mut self.state[i..i + finger::LAST];
            if restore {
                if !(0.0..=RATE).contains(&page[0])
                    || page[0].fract() != 0.
                    || !(0.0..=self.strings.len() as f64).contains(&page[1])
                    || page[1].fract() != 0.
                {
                    return false;
                }
                x.copy_from_slice(page);
            } else {
                page.copy_from_slice(x);
            }
            i += finger::LAST;
        }
        debug_assert_eq!(i + cushion::GUIDE, STATE);
        if !self.guide.checkpoint(&mut self.state[i..], restore) {
            return false;
        }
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
            for contact in &mut self.departure {
                contact[0] = (contact[0] + 1.).min(RATE);
            }
            let motion = self.guide.motion();
            if j == watch {
                self.section.fill(0.);
                // The common trajectory precedes this sample's contact
                // solve. Individual wires may or may not carry a load.
                self.section[PALM] =
                    motion.map_or_else(|| self.strings[0].cover.clearance(), |v| v[0]) as f32;
            }
            let brushing = self.sweep.is_some();
            // The displacement seen by each axial spring is the transpose
            // of the force map, including its moment arm above the panel.
            let mut approach = [0.; N];
            for ((_, p), r) in self
                .body
                .iter()
                .zip(self.card[N * 10..HAND].chunks_exact(MODE))
            {
                let q = p[0] / r[0];
                for (x, b) in approach.iter_mut().zip(&r[2 + 2 * N..RADIATOR]) {
                    *x += q * b;
                }
            }
            if let Some(sweep) = &mut self.sweep {
                let active = sweep.string;
                let result = sweep.step(&mut self.strings, row, &approach);
                sweep.digit.remember(
                    active,
                    true,
                    self.strings[active].span.fret,
                    &row[DETAIL..],
                    &mut self.departure,
                );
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
            let mut force = [0.; LOADS];
            let mut velocity = [0.; LOADS];
            let mut pinch = 0.;
            let mut reaction = 0.;
            for (i, s) in self.strings.iter_mut().enumerate() {
                let (audio, hand) = row.split_at_mut(DETAIL);
                let Some([x, y, pull]) =
                    s.load(&mut audio[22 + i * 10..], hand, motion, approach[i])
                else {
                    self.ready = false;
                    return false;
                };
                force[i] = x;
                force[N + i] = y;
                force[2 * N + i] = pull;
                hand[PULL - DETAIL + i] = pull as f32;
                hand[SHIFT - DETAIL + i] = s.travel() as f32;
                let released = !brushing && audio[31 + i * 10] != 0.;
                s.remember(i, hand, &mut self.departure, released);
                pinch += s.pressure();
                if j == watch {
                    self.section[PIN + i] = s.rise as f32;
                    s.snapshot(i, &mut self.section, released);
                }
                hand[10 * finger::PROBES + i] = s.span.fret as f32;
                hand[10 * finger::PROBES + N + i] = s.span.fret_load() as f32;
                hand[COVER - DETAIL + i] = s.cover.load as f32;
                reaction += s.cover.load;
            }
            if j == watch {
                let (slots, _) =
                    self.section[PALM + 1..RECOIL].as_chunks_mut::<{ finger::PROBES }>();
                for (slot, last) in slots.iter_mut().zip(&self.departure) {
                    for (to, x) in slot.iter_mut().zip(last) {
                        *to = *x as f32;
                    }
                }
                for (d, last) in self.departure[4..].iter().enumerate() {
                    self.section[RECOIL + d] = finger::free_bend(
                        &self.card[HAND + d * digit::DIM..],
                        self.card[DENSITY],
                        last[0] as u32,
                        [last[12], last[13]],
                    ) as f32;
                }
            }
            if motion.is_some() && !self.guide.advance(reaction) {
                self.ready = false;
                return false;
            }
            self.opposition.support(
                pinch,
                self.card[OPPOSE],
                &mut row[DETAIL..DETAIL + finger::PROBES],
            );
            // Kick, drift, kick for the skew-symmetric interconnection.
            // Evaluate the common bridge speed at the half step.
            let first = force;
            let mut cavity = 0.;
            let mut flow = 0.;
            let mut energy = 0.;
            let mut before = [0.; M];
            for (i, ((_, p), r)) in self
                .body
                .iter_mut()
                .zip(self.card[N * 10..HAND].chunks_exact(MODE))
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
                let pull = force[2 * N + i];
                row[22 + i * 10 + 8] = (force[i] * normal
                    + force[N + i] * lateral
                    + pull * velocity[2 * N + i]) as f32;
                [force[i], force[N + i]] =
                    s.span
                        .drift(s.pin_reaction, [normal, lateral], s.span.mean_pull);
                force[2 * N + i] += s.span.propagate(velocity[2 * N + i]);
            }
            // Both half kicks precede the same free evolution. Their
            // sum is the driving impulse of the wavefront at the shell.
            let drive = std::array::from_fn(|i| 0.5 * (first[i] + force[i]));
            self.arrivals.drive(j, &self.card[FRONT..TWIST], &drive);
            for (i, ((pole, p), r)) in self
                .body
                .iter_mut()
                .zip(self.card[N * 10..HAND].chunks_exact(MODE))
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
                self.arrivals.observe(j, i, (v - previous) * RATE, rate);
                // The card stores outward swept volume times the bulk
                // stiffness. Expansion lowers the pressure inside.
                cavity -= output[0] * u;
                flow += output[1] * rate / r[0];
                energy += 0.5 * (u * u + v * v);
                if i < 16 {
                    row[6 + i] = (u / r[0]) as f32;
                }
            }
            row[3] = cavity as f32;
            row[4] = flow as f32;
            row[5] = energy as f32;
        }
        self.ready = self
            .arrivals
            .listen(&mut self.output, frames, &self.card[FRONT..TWIST]);
        self.ready
    }
}
#[inline]
fn dot(a: &[f64; LOADS], b: &[f64]) -> f64 {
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
    pub extern "C" fn box_card_length() -> usize {
        CARD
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
                    .mount(&bank.card[HAND..FRONT], [a, b, c, yaw, tone, roll, slope])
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
    pub extern "C" fn box_glide(i: usize, target: f64, steps: usize) -> bool {
        BOX.with_borrow_mut(|b| {
            b.ready && b.strings.get_mut(i).is_some_and(|s| s.glide(target, steps))
        })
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
    pub extern "C" fn box_reach(
        x: f64,
        y: f64,
        upper: f64,
        forearm: f64,
        mass: f64,
        samples: usize,
        departure: usize,
    ) -> bool {
        BOX.with_borrow_mut(|b| {
            if !b.ready || b.guide.motion().is_some() {
                return false;
            }
            let Some(guide) =
                cushion::Guide::start([x, y, upper, forearm, mass], samples, departure)
            else {
                return false;
            };
            b.guide = guide;
            true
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
        inclination: f64,
    ) -> bool {
        BOX.with_borrow_mut(|bank| {
            if !bank.ready || i >= bank.strings.len() {
                return false;
            }
            let port = &mut bank.strings[i];
            let hand = &bank.card[HAND..FRONT];
            let pose = [d, a, b, c, y, tone, depth, angle, point, fret, roll];
            match kind {
                0 => port.attack(hand, pose, false, bank.card[APPROACH]),
                1 | 2 => port.place(hand, pose, kind == 2),
                3 => port.draw(d as usize, depth),
                4 => port.lift(d as usize, None),
                5 => port.attack(hand, pose, true, bank.card[APPROACH]),
                6 => port.rest(hand, pose, 0.),
                8 => port.rest(hand, pose, inclination),
                9 => port.touch(hand, pose),
                // Deliberate quiet return. 'a' is the travel time in
                // samples, including the motion after contact is lost.
                7 if d.fract() == 0. && a.fract() == 0. => port.lift(d as usize, Some(a as usize)),
                _ => false,
            }
        })
    }
}
