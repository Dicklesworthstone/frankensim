//! One moving termination, load and reaction at its shared saddle.
use super::{
    H,
    finger::{self, Action, Finger, PROBES},
    span::{Patch, Span},
};

pub const STATE: usize = H * 4 + 4 + finger::STATE * 5;
pub struct StringPort {
    pub span: Span,
    point: f64,
    damping: usize,
    return_at: usize,
    pluck: Patch,
    blot: [Patch; 2],
    pub right: Finger,
    left: [Finger; 4],
    pad: [Patch; 4],
    crown: [Patch; 4],
}

impl StringPort {
    pub fn new() -> Self {
        Self {
            span: Span::new([0.; 10]),
            point: 0.11,
            damping: 0,
            return_at: 0,
            pluck: Patch::default(),
            blot: [Patch::default(); 2],
            right: Finger::default(),
            left: [Finger::default(); 4],
            pad: [Patch::default(); 4],
            crown: [Patch::default(); 4],
        }
    }

    pub fn prepare(&mut self, card: &[f64]) -> bool {
        self.span = Span::new(card[..10].try_into().unwrap());
        self.right = Finger::default();
        self.left = [Finger::default(); 4];
        self.damping = 0;
        self.return_at = 0;
        self.point = 0.11;
        if !self.span.tune(0.) {
            return false;
        }
        self.locate();
        true
    }

    fn locate(&mut self) {
        self.pluck = self.span.patch(self.point, 0.00115);
        self.blot = [
            self.span.patch(self.point - 0.004, 0.0016),
            self.span.patch(self.point + 0.0035, 0.0016),
        ];
        for (d, f) in self.left.iter().enumerate() {
            if matches!(f.action, Action::Seat | Action::Hammer) {
                self.pad[d] = f.prepare(&self.span);
                self.crown[d] = self.span.patch(self.span.length_at(f.fret()), 0.);
            }
        }
    }

    pub fn attack(&mut self, hand: &[f64], pose: [f64; finger::WIDTH], free: bool) -> bool {
        if !self.right.setup(hand, Action::Stroke, pose, &self.span) {
            return false;
        }
        if self.span.fret != pose[9] && (!free || !self.span.restop(pose[9], [0.; 2])) {
            return false;
        }
        self.point = pose[8];
        self.damping = 0;
        self.return_at = 0;
        self.locate();
        true
    }

    pub fn place(&mut self, hand: &[f64], pose: [f64; finger::WIDTH], hammer: bool) -> bool {
        if !(1.0..=4.0).contains(&pose[0]) {
            return false;
        }
        let d = pose[0] as usize - 1;
        let action = if hammer { Action::Hammer } else { Action::Seat };
        if self.left[d].action != Action::Clear
            || !self.left[d].setup(hand, action, pose, &self.span)
        {
            return false;
        }
        self.return_at = 0;
        self.pad[d] = self.left[d].prepare(&self.span);
        self.crown[d] = self.span.patch(self.span.length_at(pose[9]), 0.);
        self.left[d].plan(&self.span, &self.pad[d], &self.crown[d]);
        if hammer {
            self.damping = 0;
        }
        true
    }

    pub fn draw(&mut self, d: usize, distance: f64) -> bool {
        if !(1..=4).contains(&d) || self.left[d - 1].fret() != self.span.fret {
            return false;
        }
        self.damping = 0;
        self.left[d - 1].draw(distance)
    }

    fn highest(&self, below: f64) -> f64 {
        self.left
            .iter()
            .filter(|f| f.action != Action::Clear && f.fret() < below)
            .map(Finger::fret)
            .fold(0., f64::max)
    }

    pub fn lift(&mut self, d: usize) -> bool {
        if !(1..=4).contains(&d) {
            return false;
        }
        let f = &mut self.left[d - 1];
        if f.action == Action::Draw {
            return false;
        }
        if f.action != Action::Clear && f.fret() == self.span.fret {
            // Quiet lift. Let the relaxed pad absorb the moving part of
            // the old length before opening the span under the next finger.
            self.return_at = 480;
        }
        f.action = Action::Clear;
        true
    }

    pub fn mute(&mut self) {
        self.damping = 1280;
        self.right.action = Action::Clear;
    }

    pub fn checkpoint(&mut self, hand: &[f64], data: &mut [f64], restore: bool) -> bool {
        if restore {
            if !(0.01..=0.20).contains(&data[1])
                || !(0.0..=1280.).contains(&data[2])
                || !(0.0..=480.).contains(&data[3])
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
            self.locate();
        }
        true
    }

    pub fn load(&mut self, trace: &mut [f32], probe: &mut [f32]) -> Option<[f64; 2]> {
        let before = self.span.fret;
        if self.return_at > 0 {
            self.return_at -= 1;
            if self.return_at == 0 && !self.span.restop(self.highest(20.), [0.; 2]) {
                return None;
            }
        }
        for j in 0..4 {
            let p = &mut probe[(j + 1) * PROBES..][..PROBES];
            match self.left[j].action {
                Action::Clear => (),
                Action::Seat | Action::Hammer => {
                    if !self.left[j].land(&mut self.span, &self.pad[j], &self.crown[j], p) {
                        return None;
                    }
                }
                Action::Pressed | Action::Draw => {
                    let next = if self.left[j].action == Action::Draw {
                        self.highest(self.span.fret)
                    } else {
                        0.
                    };
                    if !self.left[j].bear(&mut self.span, next, p) {
                        return None;
                    }
                }
                Action::Stroke => return None,
            }
        }
        if self.span.fret != before {
            self.locate();
        }
        let pos = self.span.observe(&self.pluck);
        if self.right.action == Action::Stroke {
            let at = (5 + self.right.id()) * PROBES;
            let force = self.right.strike(pos, trace, &mut probe[at..at + PROBES])?;
            self.span.push(&self.pluck, force);
        }
        if self.damping > 0 {
            let visc = 1.7 * ((1280 - self.damping) as f64 / 320.).min(1.);
            for p in &self.blot {
                self.span.damp(p, visc);
            }
            self.damping -= 1;
        }
        let mut reaction = [0.; 2];
        let mut energy = 0.;
        for h in &self.span.terms[..self.span.count] {
            for (r, [u, v]) in reaction.iter_mut().zip(h.motion) {
                *r += h.beta * u;
                energy += 0.5 * (u * u + v * v);
            }
        }
        trace[0] = pos[0] as f32;
        trace[1] = pos[1] as f32;
        trace[5] = reaction[0] as f32;
        trace[6] = reaction[1] as f32;
        trace[7] = energy as f32;
        Some(reaction)
    }
}
