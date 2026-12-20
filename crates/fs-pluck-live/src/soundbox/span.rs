//! Stiff, damped, pinned span. Two transverse axes. z points away
//! from the board and y across the bridge toward the treble side.
use super::{DT, H, PI, Pole};

#[derive(Default, Clone, Copy)]
pub(super) struct Harmonic {
    pub pole: Pole,
    pub beta: f64,
    pub motion: [[f64; 2]; 2],
    pub w: f64,
    k: f64,
}

#[derive(Clone, Copy)]
pub(super) struct Patch {
    q: [f64; H],
    v: [f64; H],
    mobility: f64,
}

impl Default for Patch {
    fn default() -> Self {
        Self {
            q: [0.; H],
            v: [0.; H],
            mobility: 0.,
        }
    }
}

#[derive(Clone)]
pub(super) struct Span {
    pub card: [f64; 10],
    pub fret: f64,
    pub length: f64,
    pub terms: [Harmonic; H],
    pub count: usize,
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-8 { 1. } else { x.sin() / x }
}

impl Span {
    pub fn new(card: [f64; 10]) -> Self {
        Self {
            card,
            fret: 0.,
            length: card[0],
            terms: [Harmonic::default(); H],
            count: 0,
        }
    }

    pub fn length_at(&self, fret: f64) -> f64 {
        self.card[0] * 2f64.powf(-fret / 12.)
    }

    /// Height of the underside above the fret crown. The saddle and
    /// nut dimensions also define the geometry of the unfretted line.
    pub fn clearance(&self, fret: f64, x: f64) -> f64 {
        let bridge = self.card[9];
        let end = if fret == 0. { self.card[8] } else { 0. };
        bridge + (end - bridge) * x / self.length_at(fret)
    }

    pub fn fret_load(&self) -> f64 {
        let [scale, t, ..] = self.card;
        if self.fret == 0. {
            return 0.;
        }
        t * (self.clearance(0., self.length)) * (1. / self.length + 1. / (scale - self.length))
    }

    pub fn tune(&mut self, fret: f64) -> bool {
        let [scale, t, mu, ei, b, f, drag, diameter, ..] = self.card;
        if scale <= 0.
            || t <= 0.
            || mu <= 0.
            || !(0.0..=19.).contains(&fret)
            || self.card.iter().any(|&x| !x.is_finite() || x < 0.)
        {
            return false;
        }
        let l = self.length_at(fret);
        self.fret = fret;
        self.length = l;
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
            h.w = w;
            h.k = k;
            h.beta = w * (2. * mu / l).sqrt() / k;
            self.count += 1;
        }
        self.count > 0
    }

    /// A uniform force patch. Use its transpose to observe motion.
    pub fn patch(&self, x: f64, half_width: f64) -> Patch {
        let mut p = Patch::default();
        let root = (2. / (self.card[2] * self.length)).sqrt();
        for (i, h) in self.terms[..self.count].iter().enumerate() {
            p.v[i] = root * (h.k * x).sin() * sinc(h.k * half_width);
            p.q[i] = p.v[i] / h.w;
            p.mobility += p.v[i] * p.v[i];
        }
        p
    }

    pub fn observe(&self, p: &Patch) -> [f64; 2] {
        let mut x = [0.; 2];
        for (i, h) in self.terms[..self.count].iter().enumerate() {
            x[0] += p.q[i] * h.motion[0][0];
            x[1] += p.q[i] * h.motion[1][0];
        }
        x
    }

    /// Static compliance at one patch to a unit load on another.
    pub fn flexibility(&self, load: &Patch, sense: &Patch) -> f64 {
        (0..self.count).map(|i| load.q[i] * sense.q[i]).sum()
    }

    pub fn push(&mut self, p: &Patch, force: [f64; 2]) {
        for (i, h) in self.terms[..self.count].iter_mut().enumerate() {
            h.motion[0][1] += DT * p.v[i] * force[0];
            h.motion[1][1] += DT * p.v[i] * force[1];
        }
    }

    /// Viscous contact against an arrested object. Implicit in velocity.
    /// This removes work, including across a modal node when the neighbouring
    /// patch of the fingertip touches the span.
    pub fn damp(&mut self, p: &Patch, viscosity: f64) {
        let mut v = [0.; 2];
        for (i, h) in self.terms[..self.count].iter().enumerate() {
            v[0] += h.motion[0][1] * p.v[i];
            v[1] += h.motion[1][1] * p.v[i];
        }
        self.push(
            p,
            v.map(|x| -x * viscosity / (1. + DT * viscosity * p.mobility)),
        );
    }

    /// Galerkin restriction/extension with exact overlaps and the
    /// instantaneous piecewise-affine lift of the changing endpoint.
    /// Motion stores (omega*q, qdot), not displacement in metres.
    /// 'apex' on extension is the actual displacement at the old support
    /// relative to the newly exposed longer span. On restriction that
    /// displacement is read from the vibrating string itself.
    pub fn restop(&mut self, fret: f64, apex: [f64; 2]) -> bool {
        if self.fret == fret {
            return true;
        }
        let old = self.terms;
        let n = self.count;
        let prev = self.length;
        if !self.tune(fret) {
            return false;
        }
        let l = self.length;
        let mu = self.card[2];
        let cut = l.min(prev);
        let jac = cut / (prev * l).sqrt();
        let mut drop = [0.; 2];
        let root = (2. / (mu * prev)).sqrt();
        if l < prev {
            for r in &old[..n] {
                let a = root * (r.k * l).sin() / r.w;
                drop[0] += a * r.motion[0][0];
                drop[1] += a * r.motion[1][0];
            }
        }
        let norm = (2. * mu / l).sqrt();
        for (j, h) in self.terms[..self.count].iter_mut().enumerate() {
            let mut q = [0.; 2];
            let mut v = [0.; 2];
            for r in &old[..n] {
                let m = jac * (sinc((r.k - h.k) * cut) - sinc((r.k + h.k) * cut));
                for a in 0..2 {
                    q[a] += m * r.motion[a][0] / r.w;
                    v[a] += m * r.motion[a][1];
                }
            }
            for a in 0..2 {
                if l < prev {
                    // Remove the linear displacement between the two pins.
                    q[a] += if j % 2 == 0 { -1. } else { 1. } * drop[a] * norm / h.k;
                } else {
                    // Integral of the two linear spans meeting at the pin.
                    q[a] += apex[a] * norm * (prev * h.k).sin() * (1. / prev + 1. / (l - prev))
                        / h.k.powi(2);
                }
                h.motion[a] = [h.w * q[a], v[a]];
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line() -> Span {
        let mut s = Span::new([0.65, 60., 0.001, 0., 0., 0., 1., 0.0008, 0.0003, 0.006]);
        assert!(s.tune(0.));
        s
    }
    fn energy(s: &Span) -> f64 {
        s.terms
            .iter()
            .flat_map(|p| p.motion)
            .flatten()
            .map(|x| x * x * 0.5)
            .sum()
    }
    #[test]
    fn g1_half_span_maps_second_mode_to_fundamental() {
        let mut s = line();
        s.terms[1].motion[0] = [0.07, 0.13];
        let before = energy(&s);
        assert!(s.restop(12., [0.; 2]));
        let [q, v] = s.terms[0].motion[0];
        assert!((q * 2f64.sqrt() - 0.07).abs() < 1e-12);
        assert!((v * 2f64.sqrt() - 0.13).abs() < 1e-12);
        assert!((2. * energy(&s) - before).abs() < 1e-12);
    }
    #[test]
    fn g1_released_kink_stores_the_work_of_the_two_lengths() {
        let mut s = line();
        assert!(s.tune(5.));
        let held = s.length;
        let y = 0.0012;
        assert!(s.restop(0., [0., y]));
        let work = 0.5 * s.card[1] * y * y * (1. / held + 1. / (s.length - held));
        let e = energy(&s);
        assert!(e < work && e > 0.98 * work);
        let pad = s.patch(0.1, 0.003);
        for h in &mut s.terms {
            h.pole.advance(&mut h.motion[1]);
        }
        s.damp(&pad, 0.5);
        assert!(energy(&s) < e);
    }
}
