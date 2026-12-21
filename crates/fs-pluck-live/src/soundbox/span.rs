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

/// A fixed, frictionless obstacle on one side of a taut span. Also
/// describes cable stops, a loom guide or a backup rail under a belt.
pub(super) struct Guide {
    patch: Patch,
    fraction: f64,
    gap: f64,
    compliance: f64,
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
    nominal: f64,
    twist: f64,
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
            nominal: card[1],
            twist: 0.,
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

    /// Force at the near end of a tensioned span from the straight line
    /// joining its supports, relative to the unloaded line. A sliding
    /// guide on a belt, a stay with an intermediate clamp, and a cable
    /// redirected over a roller all have this static reaction in addition
    /// to the waves. The sine modes alone vanish on a straight ramp.
    pub fn end_force(&self, rise: f64, side: f64) -> [f64; 2] {
        let depression = if self.fret == 0. {
            0.
        } else {
            self.clearance(0., self.length)
        };
        let k = self.card[1] / self.length;
        [k * (rise - depression), k * side]
    }

    /// Change axial load without moving the string. Preserve q and its
    /// velocity on both axes. The change in strain energy is work by
    /// the tensioner. Rebuild the contact patches after a load change.
    pub fn retension(&mut self, tension: f64) -> bool {
        if !(0.78 * self.nominal..=1.28 * self.nominal).contains(&tension) {
            return false;
        }
        let mut next = self.clone();
        next.card[1] = tension;
        if !next.tune(self.fret) {
            return false;
        }
        for (h, old) in next.terms[..self.count].iter_mut().zip(&self.terms) {
            for motion in &mut h.motion {
                motion[0] *= h.w / old.w;
            }
        }
        *self = next;
        true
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
            // Hold the modal basis fixed through a bend. Even at 128%
            // of nominal tension the last mode stays below Nyquist.
            let rest = k * ((self.nominal + flex) / mu).sqrt();
            if rest > 2. * PI * 16500. {
                *h = Harmonic::default();
                continue;
            }
            let w = k * ((t + flex) / mu).sqrt();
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

    pub fn guide(&self, x: f64, gap: f64) -> Guide {
        let patch = self.patch(x, 0.);
        let compliance = self.flexibility(&patch, &patch);
        Guide {
            patch,
            fraction: x / self.length,
            gap,
            compliance,
        }
    }

    /// Downward load at one patch to deflect another by `drop`. A backup
    /// guide only carries force once its gap closes. Eliminate its upward
    /// reaction from the two static flexibility equations in that case.
    pub fn seating_load(
        &self,
        pad: &Patch,
        target: &Patch,
        drop: f64,
        guide: Option<&Guide>,
    ) -> f64 {
        let free = self.flexibility(pad, target);
        let Some(g) = guide else { return drop / free };
        let coupling = self.flexibility(pad, &g.patch);
        if coupling * drop <= g.gap * free || g.compliance <= 0. {
            return drop / free;
        }
        let ratio = self.flexibility(target, &g.patch) / g.compliance;
        // As leverage vanishes the actuator will reach its travel stop.
        (drop - ratio * g.gap) / (free - ratio * coupling).max(f64::EPSILON)
    }

    /// Inelastic normal impact at a fixed guide. Project the sampled
    /// displacement onto the allowed half space in the elastic energy
    /// norm, then remove only closing normal velocity in the mass norm.
    /// Both projections shorten their respective energy vectors when
    /// the straight span clears the guide and the far end is stationary.
    /// Neither can change the along-guide polarization.
    pub fn guard(&mut self, guides: &[Guide], rise: f64, speed: f64) {
        let active = &mut self.terms[..self.count];
        let mut potential = active.iter().map(|h| h.motion[0][0].powi(2)).sum::<f64>();
        for guide in guides {
            let gap = guide.gap + rise * guide.fraction;
            // Cauchy-Schwarz bounds deflection at each guide from the
            // current stored energy, even with all modes in phase.
            if gap >= 0. && gap * gap > potential * guide.compliance {
                continue;
            }
            let p = &guide.patch;
            let mut distance = gap;
            for (i, h) in active.iter().enumerate() {
                distance += h.motion[0][0] * p.q[i];
            }
            if distance > 0. || guide.compliance == 0. {
                continue;
            }
            let mut closing = -speed * guide.fraction;
            for (i, h) in active.iter().enumerate() {
                closing -= h.motion[0][1] * p.v[i];
            }
            let load = -distance / guide.compliance;
            let impulse = closing.max(0.) / p.mobility;
            potential = 0.;
            for (i, h) in active.iter_mut().enumerate() {
                let [q, v] = &mut h.motion[0];
                *q += load * p.q[i];
                *v += impulse * p.v[i];
                potential += *q * *q;
            }
        }
    }

    pub fn push(&mut self, p: &Patch, force: [f64; 2]) {
        for (i, h) in self.terms[..self.count].iter_mut().enumerate() {
            h.motion[0][1] += DT * p.v[i] * force[0];
            h.motion[1][1] += DT * p.v[i] * force[1];
        }
    }

    /// Moving viscoelastic surface, normal toward the board. The load
    /// cannot pull. Solve the viscous part at the post-impulse velocity
    /// using the actual inverse mass seen by this area of contact. Bound
    /// the tangential impulse by the load, even on the last step of slip.
    pub fn compress(
        &mut self,
        p: &Patch,
        elastic: f64,
        speed: f64,
        impedance: [f64; 2],
        friction: f64,
    ) -> f64 {
        let mut v = [-speed, 0.];
        for (i, h) in self.terms[..self.count].iter().enumerate() {
            v[0] += p.v[i] * h.motion[0][1];
            v[1] += p.v[i] * h.motion[1][1];
        }
        let [normal, shear] = impedance;
        let load = ((elastic + v[0] * normal) / (1. + normal * DT * p.mobility)).max(0.);
        let resist = v[1] * shear / (1. + shear * DT * p.mobility);
        let limit = friction * load;
        self.push(p, [-load, -resist.clamp(-limit, limit)]);
        load
    }

    /// A round cable can roll across a narrow support between two
    /// clamps. A tensioned belt cord, textile filament over a guide
    /// or wire at a drawing die has the same tangential freedom.
    /// For rolling without slip, theta = y/r. Each segment stores
    /// GJ theta²/(2 L) in twist. Zero selects the fixed guide.
    pub fn torsion(&mut self, gj: f64) -> bool {
        if gj == 0. {
            self.twist = 0.;
            return true;
        }
        let factor = gj / (0.5 * self.card[7]).powi(2);
        if factor <= 0. || !(factor * 1e3).is_finite() {
            return false;
        }
        self.twist = factor;
        true
    }

    /// Quasi-static twist. Lateral tension and the arriving wave are
    /// already in slide(). The spring acts at the *new* end position.
    pub fn roll(&mut self, gap: f64, side: &mut f64) {
        if self.twist > 0. {
            let k = self.twist * (self.length.recip() + gap.recip());
            self.slide(gap, side, k, -k * *side, f64::INFINITY);
        }
    }

    /// Slide the far support along a fret. Both lengths contribute
    /// static tension. On the sounding side the instantaneous force
    /// also includes the vibration arriving at this end. The projection
    /// of x/L has alternating sign (the bridge uses 1-x/L).
    ///
    /// The sticking trial puts skin and string in series. Projection on
    /// the friction interval gives the sliding solution. Use the end of
    /// the increment for the traction so contact cannot create energy.
    pub fn slide(&mut self, gap: f64, side: &mut f64, skin: f64, demand: f64, limit: f64) -> f64 {
        let terms = &mut self.terms[..self.count];
        let spring = self.card[1] * (1. / self.length + 1. / gap);
        let mut resisting = spring * *side;
        let mut tangent = spring;
        for (i, h) in terms.iter().enumerate() {
            let arm = if i % 2 == 0 { h.beta } else { -h.beta };
            resisting -= arm * h.motion[1][0];
            tangent += arm * arm;
        }
        let trial = (tangent * demand + skin * resisting) / (tangent + skin);
        let force = trial.clamp(-limit, limit);
        let step = (force - resisting) / tangent;
        *side += step;
        for (i, h) in terms.iter_mut().enumerate() {
            let arm = if i % 2 == 0 { h.beta } else { -h.beta };
            h.motion[1][0] -= arm * step;
        }
        force
    }

    /// Upward force on the pin, including the incoming wave. Treat
    /// the other length as straight until the wire leaves the crown.
    pub fn support(&self, gap: f64, depression: f64) -> f64 {
        let mut force = self.card[1] * (1. / self.length + 1. / gap) * depression;
        for (i, h) in self.terms[..self.count].iter().enumerate() {
            let arm = if i % 2 == 0 { h.beta } else { -h.beta };
            force += arm * h.motion[0][0];
        }
        force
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
    fn g1_tensioner_changes_pitch_and_strain_without_a_position_jump() {
        let mut s = line();
        assert!(s.tune(19.));
        let count = s.count;
        let w = s.terms[0].w;
        for i in [0, count - 1] {
            s.terms[i].motion = [[0.003, 0.02], [-0.002, -0.05]];
        }
        let probe = |s: &Span| s.observe(&s.patch(0.063, 0.001));
        let before = probe(&s);
        let e = energy(&s);
        assert!(!s.retension(80.));
        assert!(s.retension(72.));
        assert_eq!(s.count, count);
        assert!((s.terms[0].w / w - 1.2f64.sqrt()).abs() < 1e-13);
        for (v, b) in probe(&s).into_iter().zip(before) {
            assert!((v - b).abs() < 1e-15);
        }
        assert!((energy(&s) - e - 0.2 * (0.003f64.powi(2) + 0.002f64.powi(2))).abs() < 1e-15);
        assert!(s.retension(60.));
        assert!((energy(&s) - e).abs() < 1e-15);
    }

    #[test]
    fn g0_guide_stops_closure_but_permits_separation_and_sliding() {
        for speed in [-0.1, 0.1] {
            let mut s = line();
            let guide = s.guide(0.39, 0.0005);
            let p = guide.patch;
            s.terms[0].motion = [[-0.001 / p.q[0], speed / p.v[0]], [0.001, 0.003]];
            let before = energy(&s);
            let slide = s.observe(&p)[1];
            s.guard(&[guide], 0., 0.);
            assert!((s.observe(&p)[0] + 0.0005).abs() < 1e-12);
            let velocity: f64 = s
                .terms
                .iter()
                .zip(p.v)
                .map(|(h, v)| v * h.motion[0][1])
                .sum();
            assert!((velocity - speed.max(0.)).abs() < 1e-12);
            assert_eq!(s.observe(&p)[1], slide);
            assert_eq!(s.terms[0].motion[1][1], 0.003);
            assert!(energy(&s) < before);
        }
    }

    #[test]
    fn g1_seating_load_agrees_with_taut_cable_over_a_backup_guide() {
        let s = line();
        let pad = s.patch(0.40625, 0.);
        let eye = s.patch(0.325, 0.);
        let free = s.seating_load(&pad, &eye, 0.0012, None);
        let clear = s.guide(0.4875, 0.002);
        assert_eq!(s.seating_load(&pad, &eye, 0.0012, Some(&clear)), free);
        let stop = s.guide(0.4875, 0.0003);
        let seated = s.seating_load(&pad, &eye, 0.0012, Some(&stop));
        // At the eye, the new chord accounts for 2/3 of the guide
        // offset. The remaining 1 mm requires the triangle of slopes
        // on either side of the point load. Allow for modal truncation.
        let expected = 60. * 0.001 * 0.4875 / (0.325 * (0.4875 - 0.40625));
        assert!(
            seated > free && (seated / expected - 1.).abs() < 0.02,
            "{seated}"
        );
    }

    #[test]
    fn g1_offset_cable_guide_splits_the_load_between_anchors() {
        let mut s = line();
        assert_eq!(s.end_force(0., 0.), [0.; 2]);
        assert!(s.tune(12.));
        // A guide at midspan drops (0.3 + 6)/2 mm and slides 1 mm.
        // Each anchor takes half the applied transverse load.
        let [normal, side] = s.end_force(0., 0.001);
        assert!((normal + 60. * 0.00315 / 0.325).abs() < 1e-12);
        assert!((side - 60. * 0.001 / 0.325).abs() < 1e-12);
        assert!((2. * normal + s.fret_load()).abs() < 1e-12);
        assert!(s.end_force(0.00315, 0.)[0].abs() < 1e-12);
    }

    #[test]
    fn g0_viscous_contact_slips_without_pulling_or_adding_energy() {
        let mut s = line();
        let p = s.patch(0.105, 0.00325);
        s.terms[0].motion[0][1] = 0.01;
        s.terms[0].motion[1][1] = -0.1;
        let before = energy(&s);
        let v = s.terms[0].motion[1][1];
        let load = s.compress(&p, 0., 0., [0.26, 0.15], 0.62);
        let friction = (s.terms[0].motion[1][1] - v) / (DT * p.v[0]);
        assert!(load > 0. && energy(&s) < before);
        assert!((friction - 0.62 * load).abs() < 1e-12);
        let after = energy(&s);
        assert_eq!(s.compress(&p, 0., 2., [0.26, 0.15], 0.62), 0.);
        assert_eq!(energy(&s), after);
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
    fn g1_round_cord_rolling_on_a_guide_balances_torque_and_dissipates_the_projection() {
        let mut s = line();
        let gap = 0.012;
        let mut y = 0.;
        s.terms[1].motion[1][0] = 0.013;
        s.terms[0].motion[0][0] = 0.022;
        let before = energy(&s);
        s.roll(gap, &mut y);
        assert_eq!(y, 0.);
        assert!(!s.torsion(-1.));
        let r: f64 = 0.0004;
        let gj = 1.2e9 * PI * r.powi(4) / 2.;
        assert!(s.torsion(gj));
        s.roll(gap, &mut y);
        assert!(y < 0.);
        let inverse = s.length.recip() + gap.recip();
        let k = 60. * inverse;
        let torque = gj * (y / r) * inverse;
        let wave: f64 = s
            .terms
            .iter()
            .enumerate()
            .map(|(i, h)| {
                let sign = if i % 2 == 0 { 1. } else { -1. };
                sign * h.motion[1][0] * (120. / s.length).sqrt()
            })
            .sum();
        assert!(((wave - k * y) * r - torque).abs() < 1e-16);
        assert_eq!(s.terms[0].motion[0][0], 0.022);
        let stored = energy(&s) + 0.5 * (k * y + torque / r) * y;
        let removed =
            0.5 * (k + gj * inverse / r.powi(2) + s.count as f64 * 120. / s.length) * y * y;
        assert!(removed > 0. && (before - stored - removed).abs() < 1e-16);
        let held = y;
        s.roll(gap, &mut y);
        assert!((y - held).abs() < 1e-18);
    }

    #[test]
    fn g1_moving_stop_accounts_for_returning_wave_and_contact_work() {
        let mut s = line();
        assert!(s.tune(5.));
        let gap = s.card[0] - s.length;
        let k = s.card[1] * (s.length.recip() + gap.recip());
        let mut side = 0.00031;
        s.terms[1].motion[1][0] = 0.013;
        let before = energy(&s) + 0.5 * k * side * side;
        let y = side;
        let grip = s.slide(gap, &mut side, 500., 3., 0.65);
        let after = energy(&s) + 0.5 * k * side * side;
        assert_eq!(grip, 0.65);
        let change = side - y;
        let slope = k + s.terms.iter().map(|h| h.beta * h.beta).sum::<f64>();
        let work = grip * change - 0.5 * slope * change * change;
        assert!((after - before - work).abs() < 1e-15);
        let _ = s.slide(gap, &mut side, 500., 0., 0.);
        assert!(energy(&s) + 0.5 * k * side * side <= after);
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
