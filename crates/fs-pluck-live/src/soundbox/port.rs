//! One moving termination, load and reaction at its shared saddle.
use super::{
    DT, H,
    cushion::{self, Cushion},
    finger::{self, Action, Finger, PROBES},
    span::{Guide, LONG, Patch, Run, Span},
};

const GLIDE: usize = 5;
const AXIAL: usize = 2 * LONG + 1;
pub const STATE: usize = H * 4 + 5 + finger::STATE * 5 + cushion::STATE + 2 + GLIDE + AXIAL;
const RETURN: usize = 480;
const MAX_RETURN: usize = 4800;
const TRAVEL: f64 = 0.006;

#[derive(Default)]
struct Glide {
    position: f64,
    target: f64,
    steps: usize,
    seat: f64,
    slip: Option<f64>,
}

impl Glide {
    fn checkpoint(&mut self, data: &mut [f64], restore: bool) -> bool {
        if restore {
            let [position, target, steps, seat, slip]: [f64; GLIDE] = data.try_into().unwrap();
            if position.abs() > TRAVEL
                || target.abs() > TRAVEL
                || !(0.0..=48000.).contains(&steps)
                || steps.fract() != 0.
                || !(0.0..=19.).contains(&seat)
                || seat.fract() != 0.
                || slip.abs() > 0.02
            {
                return false;
            }
            *self = Self {
                position,
                target,
                steps: steps as usize,
                seat,
                slip: (seat != 0.).then_some(slip),
            };
        } else {
            data.copy_from_slice(&[
                self.position,
                self.target,
                self.steps as f64,
                self.seat,
                self.slip.unwrap_or(0.),
            ]);
        }
        true
    }
}

pub struct StringPort {
    pub span: Span,
    pub cover: Cushion,
    pub rise: f64,
    pub pin_reaction: [f64; 2],
    point: f64,
    squeeze: f64,
    glide: Glide,
    damping: usize,
    return_at: usize,
    return_steps: usize,
    pluck: Patch,
    rest: Patch,
    blot: [Patch; 2],
    pub right: Finger,
    left: [Finger; 4],
    pad: [Patch; 4],
    crown: [Patch; 4],
    guides: Vec<Guide>,
    routed: bool,
}

impl StringPort {
    pub fn new() -> Self {
        Self {
            span: Span::new([0.; 10]),
            cover: Cushion::default(),
            rise: 0.,
            pin_reaction: [0.; 2],
            point: 0.11,
            squeeze: 0.,
            glide: Glide::default(),
            damping: 0,
            return_at: 0,
            return_steps: RETURN,
            pluck: Patch::default(),
            rest: Patch::default(),
            blot: [Patch::default(); 2],
            right: Finger::default(),
            left: [Finger::default(); 4],
            pad: [Patch::default(); 4],
            crown: [Patch::default(); 4],
            guides: Vec::with_capacity(19),
            routed: false,
        }
    }

    pub fn prepare(&mut self, card: &[f64], routed: bool, setback: f64) -> bool {
        self.routed = routed;
        self.span = Span::new(card[..10].try_into().unwrap());
        self.right = Finger::default();
        self.cover = Cushion::default();
        self.left = [Finger::default(); 4];
        self.damping = 0;
        self.return_at = 0;
        self.return_steps = RETURN;
        self.point = 0.11;
        self.squeeze = 0.;
        self.glide = Glide::default();
        if !self.span.offset(setback) || !self.span.tune(0.) {
            return false;
        }
        self.locate();
        true
    }

    fn locate(&mut self) {
        // Only crowns on the speaking length can intercept a wave.
        // The pinned one is already accounted for by the modal basis.
        self.guides.clear();
        for j in self.span.fret as usize + 1..=19 {
            let x = self.span.length_at(j as f64);
            self.guides
                .push(self.span.guide(x, self.span.clearance(self.span.fret, x)));
        }
        self.cover.locate(&self.span);
        self.pluck = self.span.patch(self.point, 0.00115);
        if self.right.action == Action::Rest {
            self.rest = self.span.patch(self.point, cushion::HALF);
        }
        self.blot = [
            self.span.patch(self.point - 0.004, 0.0016),
            self.span.patch(self.point + 0.0035, 0.0016),
        ];
        for (d, f) in self.left.iter().enumerate() {
            if f.action == Action::Touch {
                self.pad[d] = f.prepare(&self.span);
            } else if matches!(f.action, Action::Seat | Action::Hammer | Action::Peel) {
                self.pad[d] = f.prepare(&self.span);
                self.crown[d] = self.span.patch(self.span.length_at(f.fret()), 0.);
            }
        }
    }

    pub fn arm(&mut self, point: f64) {
        self.cover.lift();
        self.point = point;
        self.damping = 0;
        self.finish_lift();
        self.locate();
    }

    pub fn glide(&mut self, target: f64, steps: usize) -> bool {
        if !(-TRAVEL..=TRAVEL).contains(&target) || !(1..=48000).contains(&steps) {
            return false;
        }
        self.glide.target = target;
        self.glide.steps = steps;
        true
    }

    pub fn travel(&self) -> f64 {
        if self.glide.seat == 0. && self.return_at == 0 {
            0.
        } else {
            self.glide.position
        }
    }

    pub fn pull(&mut self, tension: f64, squeeze: f64) -> bool {
        if !(0.0..=0.001).contains(&squeeze) {
            return false;
        }
        if tension != self.span.card[1] {
            if !self.span.retension(tension) {
                return false;
            }
            self.locate();
            // A bend during descent changes the load required to reach
            // the crown. Keep the motion clock and raise the target if
            // the player's existing stroke is no longer deep enough.
            for d in 0..self.left.len() {
                if matches!(self.left[d].action, Action::Seat | Action::Hammer) {
                    self.plan(d);
                }
            }
        }
        self.squeeze = squeeze;
        true
    }

    pub fn attack(
        &mut self,
        hand: &[f64],
        pose: [f64; finger::WIDTH],
        free: bool,
        clearance: f64,
    ) -> bool {
        let mut finger = Finger::default();
        if !finger.setup(hand, Action::Stroke, pose, &self.span) {
            return false;
        }
        if self.span.fret != pose[9]
            && (!free || self.touching() || !self.span.restop(pose[9], [0.; 2]))
        {
            return false;
        }
        finger.start = -clearance;
        self.right = finger;
        self.arm(pose[8]);
        true
    }

    pub fn rest(&mut self, hand: &[f64], pose: [f64; finger::WIDTH], tilt: f64) -> bool {
        if !(-std::f64::consts::FRAC_PI_2..=std::f64::consts::FRAC_PI_2).contains(&tilt)
            || self.span.fret != pose[9]
            || self.right.action != Action::Clear
            || self.return_at != 0
            || !self.right.setup(hand, Action::Rest, pose, &self.span)
        {
            return false;
        }
        self.right.landing = tilt;
        self.point = pose[8];
        self.damping = 0;
        self.locate();
        true
    }

    fn touching(&self) -> bool {
        self.left.iter().any(|f| f.action == Action::Touch)
    }

    /// Load a free line without changing either support or excluding
    /// a simultaneous drive elsewhere along it. Station in metres.
    pub fn touch(&mut self, hand: &[f64], pose: [f64; finger::WIDTH]) -> bool {
        if self.return_at != 0
            || self.left.iter().any(|f| f.action != Action::Clear)
            || !(1.0..=4.0).contains(&pose[0])
        {
            return false;
        }
        let d = pose[0] as usize - 1;
        if !self.left[d].setup(hand, Action::Touch, pose, &self.span) {
            return false;
        }
        self.pad[d] = self.left[d].prepare(&self.span);
        true
    }

    fn lateral_end(&self) -> f64 {
        self.left
            .iter()
            .find(|f| {
                matches!(f.action, Action::Pressed | Action::Draw) && f.fret() == self.span.fret
            })
            .map_or(0., |f| f.side)
    }

    fn at_pluck(&self, side: f64) -> [f64; 2] {
        let mut pos = self.span.observe(&self.pluck);
        // The modal coordinates follow the line between the two ends.
        // The approaching finger is in the stationary frame.
        pos[1] += side * (self.point / self.span.length);
        pos
    }

    pub fn brush(
        &mut self,
        finger: &mut Finger,
        across: f64,
        approach: f64,
        trace: &mut [f32],
        probe: &mut [f32],
    ) -> bool {
        let pos = self.at_pluck(self.lateral_end());
        let prediction = self.span.predict(&self.pluck, self.point);
        let contact = self.span.contact(self.point, approach);
        let Some(force) = finger.strike(pos, trace, probe, Some(across), contact, prediction)
        else {
            return false;
        };
        self.span.push(&self.pluck, force);
        true
    }

    pub fn place(&mut self, hand: &[f64], pose: [f64; finger::WIDTH], hammer: bool) -> bool {
        if !(1.0..=4.0).contains(&pose[0]) || self.touching() {
            return false;
        }
        let d = pose[0] as usize - 1;
        let action = if hammer { Action::Hammer } else { Action::Seat };
        if !matches!(self.left[d].action, Action::Clear | Action::Rising)
            || !self.left[d].setup(hand, action, pose, &self.span)
        {
            return false;
        }
        self.finish_lift();
        self.pad[d] = self.left[d].prepare(&self.span);
        self.crown[d] = self.span.patch(self.span.length_at(pose[9]), 0.);
        self.plan(d);
        if hammer {
            self.damping = 0;
        }
        true
    }

    fn plan(&mut self, d: usize) {
        let previous = (self.left[d].fret() as usize)
            .checked_sub(self.span.fret as usize + 2)
            .and_then(|i| self.guides.get(i));
        self.left[d].plan(&self.span, &self.pad[d], &self.crown[d], previous);
    }

    pub fn draw(&mut self, d: usize, distance: f64) -> bool {
        if !(1..=4).contains(&d) || self.left[d - 1].fret() != self.span.fret {
            return false;
        }
        if !self.left[d - 1].draw(distance, self.squeeze) {
            return false;
        }
        self.damping = 0;
        true
    }

    fn highest(&self, below: f64) -> f64 {
        self.left
            .iter()
            .filter(|f| matches!(f.action, Action::Pressed | Action::Draw) && f.fret() < below)
            .map(Finger::fret)
            .fold(0., f64::max)
    }

    fn finish_lift(&mut self) {
        if self.return_at != 0 {
            self.return_at = 0;
            for f in &mut self.left {
                if f.action == Action::Rising {
                    f.action = Action::Clear;
                }
            }
        }
    }

    pub fn lift(&mut self, d: usize, steps: Option<usize>) -> bool {
        let duration = steps.unwrap_or(RETURN);
        if !(1..=4).contains(&d) || !(RETURN..=MAX_RETURN).contains(&duration) {
            return false;
        }
        let f = &mut self.left[d - 1];
        if f.action == Action::Draw {
            return false;
        }
        if f.action == Action::Rising {
            return true;
        }
        if f.action == Action::Touch {
            f.withdraw();
            return true;
        }
        if f.action != Action::Clear && f.fret() == self.span.fret {
            // Quiet lift. Let the relaxed pad absorb the moving part of
            // the old length before opening the span under the next finger.
            self.return_steps = duration;
            self.return_at = duration;
            if f.action == Action::Pressed && self.span.longitudinal() {
                f.lift(self.squeeze);
                return true;
            }
        }
        f.action = Action::Clear;
        true
    }

    pub fn mute(&mut self) {
        self.damping = 1280;
        self.right.action = Action::Clear;
        for f in &mut self.left {
            if f.action == Action::Touch {
                f.action = Action::Clear;
            }
        }
    }

    pub fn pressure(&self) -> f64 {
        self.left
            .iter()
            .filter(|f| f.action != Action::Clear)
            .map(|f| f.pressure)
            .sum()
    }

    pub fn remember(
        &self,
        i: usize,
        hand: &[f32],
        last: &mut [[f64; finger::LAST]; 9],
        released: bool,
    ) {
        if self.right.action != Action::Clear || released {
            self.right.remember(i, true, self.span.fret, hand, last);
        }
        for f in &self.left {
            if f.action != Action::Clear {
                let shift = if f.fret() == self.span.fret {
                    self.travel()
                } else {
                    0.
                };
                f.remember(i, false, shift, hand, last);
            }
        }
    }

    /// Coefficients of the physical displacement in sin(m pi x/L),
    /// after any fret transfer, before propagating over the sample.
    pub fn snapshot(&self, i: usize, buf: &mut [f32], released: bool) {
        let (waves, hand) = buf.split_at_mut(super::N * 2 * H);
        let norm = (2. / (self.span.card[2] * self.span.length)).sqrt();
        let base = i * 2 * H;
        for (j, h) in self.span.terms[..self.span.count].iter().enumerate() {
            waves[base + j] = (h.motion[0][0] * norm / h.w) as f32;
            waves[base + j + H] = (h.motion[1][0] * norm / h.w) as f32;
        }
        if self.right.action != Action::Clear || released {
            self.right.snapshot(i, true, hand);
        }
        for f in &self.left {
            if f.action != Action::Clear {
                f.snapshot(i, false, hand);
            }
        }
    }

    pub fn checkpoint(&mut self, hand: &[f64], data: &mut [f64], restore: bool) -> bool {
        let (data, duration) = data.split_at_mut(STATE - 1);
        if restore {
            if !(RETURN as f64..=MAX_RETURN as f64).contains(&duration[0])
                || duration[0].fract() != 0.
            {
                return false;
            }
            self.return_steps = duration[0] as usize;
        } else {
            duration[0] = self.return_steps as f64;
        }
        let (data, axial) = data.split_at_mut(data.len() - AXIAL);
        self.span.axial_state(axial, restore);
        let (data, glide) = data.split_at_mut(data.len() - GLIDE);
        if !self.glide.checkpoint(glide, restore) {
            return false;
        }
        let (data, pull) = data.split_at_mut(data.len() - 2);
        if restore {
            if !self.pull(pull[0], pull[1]) {
                return false;
            }
        } else {
            pull.copy_from_slice(&[self.span.card[1], self.squeeze]);
        }
        let (data, cushion) = data.split_at_mut(data.len() - cushion::STATE);
        if !self.cover.checkpoint(cushion, restore) {
            return false;
        }
        if restore {
            if !(0.01..=0.20).contains(&data[1])
                || !(0.0..=1280.).contains(&data[2])
                || !(0.0..=self.return_steps as f64).contains(&data[3])
                || data[3].fract() != 0.
                || !self.span.tune(data[0])
            {
                return false;
            }
            self.point = data[1];
            self.damping = data[2] as usize;
            self.return_at = data[3] as usize;
        } else {
            data[..4].copy_from_slice(&[
                self.span.fret,
                self.point,
                self.damping as f64,
                self.return_at as f64,
            ]);
        }
        for (h, z) in self
            .span
            .terms
            .iter_mut()
            .zip(data[4..].chunks_exact_mut(4))
        {
            for (x, y) in h.motion.iter_mut().zip(z.chunks_exact_mut(2)) {
                if restore {
                    x.copy_from_slice(y);
                } else {
                    y.copy_from_slice(x);
                }
            }
        }
        for (f, b) in self
            .left
            .iter_mut()
            .chain([&mut self.right])
            .zip(data[4 + 4 * H..].chunks_exact_mut(finger::STATE))
        {
            if !f.checkpoint(hand, &self.span, b, restore) {
                return false;
            }
        }
        if restore {
            if self.right.action == Action::Touch {
                return false;
            }
            if let Some(j) = self.left.iter().position(|f| f.action == Action::Touch) {
                let active = self.left.iter().filter(|f| f.action != Action::Clear);
                if self.return_at != 0 || self.left[j].id() != j + 1 || active.count() != 1 {
                    return false;
                }
            }
            self.locate();
        }
        true
    }

    pub fn load(
        &mut self,
        trace: &mut [f32],
        probe: &mut [f32],
        motion: Option<[f64; 2]>,
        approach: f64,
    ) -> Option<[f64; 3]> {
        let before = self.span.fret;
        let mut rise = 0.;
        let mut lift = 0.;
        let mut velocity = 0.;
        let mut preload = 0.;
        if self.return_at > 0 {
            self.return_at -= 1;
            let next = self.highest(20.);
            let (sag, steady) = self.cover.release(&self.span, next);
            preload = steady;
            if self.return_at == 0 {
                if !self.span.restop(next, [-sag, 0.]) {
                    return None;
                }
            } else if !self.left.iter().any(|f| {
                matches!(f.action, Action::Hammer | Action::Seat) && f.fret() > self.span.fret
            }) {
                // A pad landing on the speaking leg still bears against
                // this guide. Hold the pin during that overlap, even if
                // a controller has already requested its release. A
                // yielding end cannot also take the static seating load.
                // During a quiet release the relaxed finger carries the
                // pin up to the next straight line, quasi-statically.
                // Another pad already touching the wire must see this
                // change of height throughout the lift, not as a step
                // when the longer modal basis takes over.
                let t = 1. - self.return_at as f64 / self.return_steps as f64;
                let full = self.span.clearance(next, self.span.length) - sag;
                let weight = t * t * (3. - 2. * t);
                lift = weight;
                rise = full * weight;
                velocity = full * 6. * t * (1. - t) / (self.return_steps as f64 * DT);
            }
        }
        let mut held = None;
        let mut legs = [None; 4];
        for j in 0..4 {
            let p = &mut probe[(j + 1) * PROBES..][..PROBES];
            match self.left[j].action {
                Action::Clear => (),
                Action::Touch => {
                    self.left[j].rest(&mut self.span, &self.pad[j], p);
                }
                Action::Rising if self.return_at == 0 || self.left[j].fret() != self.span.fret => {
                    self.left[j].action = Action::Clear;
                }
                Action::Seat | Action::Hammer if self.left[j].fret() > self.span.fret => {
                    if !self.left[j].land(
                        &mut self.span,
                        &self.pad[j],
                        &self.crown[j],
                        self.squeeze,
                        p,
                    ) {
                        return None;
                    }
                }
                Action::Seat | Action::Hammer | Action::Pressed | Action::Draw | Action::Rising => {
                    let next = self.highest(self.left[j].fret());
                    let pending = self.left[j].action == Action::Rising
                        || (self.span.longitudinal()
                            && self.left[j].action == Action::Pressed
                            && self.left[j].fret() == self.span.fret
                            && held.is_none());
                    if pending {
                        held = Some(j);
                    }
                    let mut leg = Run::default();
                    if !self.left[j].bear(
                        &mut self.span,
                        next,
                        self.squeeze,
                        [lift, rise, preload],
                        (!pending).then_some(p),
                        self.routed.then_some(&mut leg),
                    ) {
                        return None;
                    }
                    if self.routed {
                        legs[j] = Some((self.left[j].fret(), next, leg));
                    }
                }
                Action::Peel => self.left[j].peel(&mut self.span, &self.pad[j], p),
                Action::Stroke | Action::Rest => return None,
            }
        }
        if self.span.fret != before {
            self.locate();
        }
        self.span.guard(&self.guides, rise, velocity);
        let side = self.lateral_end();
        let pos = self.at_pluck(side);
        if self.right.action == Action::Stroke {
            let at = (5 + self.right.id()) * PROBES;
            let prediction = self.span.predict(&self.pluck, self.point);
            let contact = self.span.contact(self.point, approach);
            let force = self.right.strike(
                pos,
                trace,
                &mut probe[at..at + PROBES],
                None,
                contact,
                prediction,
            )?;
            self.span.push(&self.pluck, force);
        } else if self.right.action == Action::Rest {
            let at = (5 + self.right.id()) * PROBES;
            trace[2] = self
                .right
                .rest(&mut self.span, &self.rest, &mut probe[at..at + PROBES])
                as f32;
        }
        self.rise = rise;
        // restop removes the endpoint ramp from the modal displacement.
        // Its slope still transmits load, also during a quiet lift.
        self.pin_reaction = self.span.end_force(rise, side);
        self.cover.press(&mut self.span, rise, velocity, motion);
        if self.damping > 0 {
            let visc = 1.7 * ((1280 - self.damping) as f64 / 320.).min(1.);
            for p in &self.blot {
                self.span.damp(p, visc);
            }
            self.damping -= 1;
        }
        let g = &mut self.glide;
        if g.steps > 0 {
            g.position += (g.target - g.position) / g.steps as f64;
            g.steps -= 1;
        }
        let finger = self.left.iter().find(|f| {
            matches!(f.action, Action::Pressed | Action::Rising)
                && f.fret() == self.span.fret
                && f.pressure > 0.
        });
        let seat = finger.map_or(0., Finger::fret);
        if seat != g.seat {
            g.seat = seat;
            g.slip = None;
        }
        let grip = finger.map(|f| f.grip(g.position, self.span.longitudinal(), &mut g.slip));
        // Follow the occupied guides after all landings and releases.
        // A newly exposed leg belongs to the vibrating span already.
        let path = if self.routed && self.span.fret > 0. {
            let mut at = self.span.fret;
            let mut run = Run::default();
            while let Some(&(_, next, leg)) = legs.iter().flatten().find(|&&(f, ..)| f == at) {
                if at == self.span.fret {
                    run.prefix = leg.prefix;
                }
                run.total += leg.total;
                at = next;
            }
            // During a change of support the previous path can be
            // incomplete for one sample. Retain the straight return.
            (at == 0.).then_some(run)
        } else {
            None
        };
        let (reaction, energy) = self.span.reaction(self.pin_reaction, approach, grip, path);
        if let Some(j) = held {
            let p = &mut probe[(j + 1) * PROBES..][..PROBES];
            let shear = if seat == self.left[j].fret() {
                self.span.jaw_load()
            } else {
                0.
            };
            self.left[j].carry(shear, rise, p);
        }
        trace[0] = pos[0] as f32;
        trace[1] = pos[1] as f32;
        trace[5] = reaction[0] as f32;
        trace[6] = reaction[1] as f32;
        trace[7] = energy as f32;
        Some(reaction)
    }
}
