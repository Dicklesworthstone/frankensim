//! Stiff, damped, pinned span. Two transverse axes. z points away
//! from the board and y across the bridge toward the treble side.
use super::{DT, H, PI, Pole};

#[derive(Default, Clone, Copy)]
pub(super) struct Harmonic {
    pub pole: Pole,
    pub beta: f64,
    compliance: f64,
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

/// Quasistatic part of a tensioned line behind a sliding stop. A jaw
/// acts between that stop and the following guide. Intermediate guides
/// on the same plane transmit only compression, never lateral force.
#[derive(Clone, Copy)]
pub(super) struct Tail {
    pub gap: f64,
    pub inset: f64,
    pub width: f64,
    pub share: f64,
    pub compliance: f64,
    pub height: f64,
    backup: f64,
    threshold: f64,
}

/// Excess arc length in metres relative to the unloaded line, through
/// the whole return path and between the first pin and the jaw centre.
#[derive(Clone, Copy, Default)]
pub(super) struct Run {
    pub total: f64,
    pub prefix: f64,
}

impl Tail {
    /// Uniform patch of half-width a centred a distance u along a span
    /// of length L. Averaging min(x,y) - x y / L over both the load and
    /// observation gives u(1-u/L) - a/3. Units m/N after division by T.
    pub fn new(gap: f64, near: f64, inset: f64, width: f64, ends: [f64; 2], tension: f64) -> Self {
        let [rise, end] = ends;
        let share = 1. - inset / gap;
        let width = width.min(inset).min(near - inset);
        Self {
            gap,
            inset,
            width,
            share,
            compliance: (inset * share - width / 3.) / tension,
            height: (end - rise) * (inset / gap),
            backup: near,
            threshold: if near < gap {
                tension * (end / (gap - near) + rise / near)
            } else {
                f64::INFINITY
            },
        }
    }

    /// Reaction at a nearer guide if the line bears on it. This guide
    /// carries the jaw's share less the uplift from the far anchor.
    pub fn reaction(self, load: f64) -> f64 {
        (load * (self.inset / self.backup) - self.threshold).max(0.)
    }

    pub fn supported(self, rise: f64, tension: f64) -> Self {
        Self::new(
            self.backup,
            self.backup,
            self.inset,
            self.width,
            [rise, 0.],
            tension,
        )
    }

    /// Integrate |slope|²/2. The slope is constant outside the uniform
    /// pressure patch, linear within it and jumps at a supporting rail.
    /// A stay under a saddle clamp, a belt over a platen and a loom
    /// warp through a heddle all draw this length from the axial port.
    /// chord is relative to the unloaded slope, load and tension in N.
    pub fn path(self, chord: [f64; 2], load: [f64; 2], tension: f64) -> Run {
        let mut run = Run::default();
        let a = self.width;
        let reaction = self.reaction(-load[0]) / tension;
        for (slope, force, support) in [(chord[0], load[0], reaction), (chord[1], load[1], 0.)] {
            let jump = force / tension;
            let left = slope + self.share * jump + (1. - self.backup / self.gap) * support;
            let centre = left - 0.5 * jump;
            let right = left - jump;
            let end = right - support;
            let near = 0.5 * (self.inset - a) * left * left;
            run.prefix += near + a * (left * left + left * centre + centre * centre) / 6.;
            run.total += near
                + a * (left * left + left * right + right * right) / 3.
                + 0.5 * (self.backup - self.inset - a) * right * right
                + 0.5 * (self.gap - self.backup) * end * end;
        }
        run
    }
}

/// Axial grip on the far side of a smooth guide. A tow passing a
/// sheave, a belt feeding a drum or a hand hauling a line. The jaw
/// moves toward the far pin for positive travel. Slip stays in metres.
pub(super) struct Grip<'a> {
    pub inset: f64,
    pub travel: f64,
    pub stiffness: f64,
    pub limit: f64,
    pub normal: f64,
    pub slip: &'a mut Option<f64>,
}

impl Grip<'_> {
    /// The two lengths act in parallel against the jaw, in series with
    /// its soft lining. Seat without shear and project to Coulomb slip.
    fn shear(self, free: f64, compliance: f64, pitch: f64, running: f64) -> (f64, f64) {
        let relative = self.travel - free;
        let slip = self.slip.get_or_insert(relative);
        let c = 1. / self.stiffness + compliance;
        let demand = (relative - *slip) / c;
        let mut force = demand.clamp(-self.limit, self.limit);
        if force != demand {
            if pitch > 0. {
                // The jaw breaks free. A slip d releases work
                // d (|F| - d/(2c)). Catch at the furthest groove
                // reachable against kinetic friction, without reversing
                // the load. Sub-pitch motions remain continuous.
                let step = pitch / c;
                let load = demand.abs();
                let drag = (running * self.normal).min(self.limit);
                let span = (2. * (load - drag)).min(load);
                let drop = (span / step).floor() * step;
                force = (load - drop).clamp(0., self.limit).copysign(demand);
            }
            *slip = relative - c * force;
        }
        (force, 0.5 * force * force * c)
    }
}

/// Longitudinal vibration of a belt, a suspended conduit or a tow
/// line. U = omega q and V = qdot for mass-normalised axial modes
/// sin(n pi x/L). Stress has cosine shape. Only the mean strain
/// includes geometric stretch of the bowed centreline. The line
/// slides lengthwise through transverse guides.
pub(super) const LONG: usize = 12;

#[derive(Clone, Default)]
struct Station {
    fraction: f64,
    arm: [f64; LONG],
    tail: f64,
}

impl Station {
    fn sample(&mut self, fraction: f64, k: f64, motion: &[[f64; 2]]) -> f64 {
        let n = motion.len();
        if fraction != self.fraction {
            self.fraction = fraction;
            // c = sqrt(2/(mu L)) sin(n pi x/L) / omega.
            // Keep the omitted series as static compliance. Otherwise
            // the contact nearest an end becomes too stiff.
            self.tail = fraction * (1. - fraction) / k;
            for (i, c) in self.arm[..n].iter_mut().enumerate() {
                let a = (i + 1) as f64 * PI;
                *c = (2. / k).sqrt() * (a * fraction).sin() / a;
                self.tail -= *c * *c;
            }
        }
        motion
            .iter()
            .zip(self.arm.iter())
            .map(|(m, c)| m[0] * c)
            .sum()
    }
}

#[derive(Default, Clone)]
pub(super) struct Traction {
    pub position: f64,
    pub slip: f64,
    pub force: f64,
}

#[derive(Clone, Default)]
struct Extension {
    count: usize,
    pitch: f64,
    running: f64,
    end: f64,
    pole: [Pole; LONG],
    motion: [[f64; 2]; LONG],
    grip: Station,
    shear: f64,
    contact: Station,
    drag: Traction,
}

impl Extension {
    fn prepare(&mut self, length: f64, mu: f64, k: f64, loss: f64) -> bool {
        *self = Self::default();
        if loss == 0. {
            return true;
        }
        if !(0.0..1.).contains(&loss) || k <= 0. {
            return false;
        }
        let fundamental = PI * (k / (length * mu)).sqrt();
        self.end = (2. * k).sqrt();
        for (i, pole) in self.pole.iter_mut().enumerate() {
            let w = (i + 1) as f64 * fundamental;
            if w > 2. * PI * 16500. {
                break;
            }
            *pole = Pole::new(w, w * loss);
            self.count += 1;
        }
        self.count != 0
    }

    fn load(&self, i: usize) -> f64 {
        self.grip.arm[i] * self.shear + self.contact.arm[i] * self.drag.force
    }

    /// Axial force in addition to the static partition of grip force.
    /// At equilibrium U = c F and the correction vanishes. At the near
    /// support every stress mode has the same value sqrt(2 EA/L).
    fn reaction(&self, energy: &mut f64) -> f64 {
        let mut sum = 0.;
        for (i, [u, v]) in self.motion[..self.count].iter().enumerate() {
            sum += u - self.load(i);
            *energy += 0.5 * (u * u + v * v);
        }
        self.end * sum + (1. - self.contact.fraction) * self.drag.force
    }

    fn drift(&mut self, velocity: f64) -> f64 {
        let shift = DT * self.end * velocity;
        for i in 0..self.count {
            let load = self.load(i);
            let m = &mut self.motion[i];
            m[0] -= shift + load;
            self.pole[i].advance(m);
            m[0] += load;
        }
        self.drag.force = 0.;
        // Second half kick sees the changed strain, before free evolution.
        -self.end * self.count as f64 * shift
    }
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
    stations: [f64; 20],
    setback: f64,
    nominal: f64,
    axial: f64,
    wave: Extension,
    pub mean_pull: f64,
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
            stations: core::array::from_fn(|i| card[0] * 2f64.powf(-(i as f64) / 12.)),
            setback: 0.,
            nominal: card[1],
            axial: 0.,
            wave: Extension::default(),
            mean_pull: 0.,
            twist: 0.,
            fret: 0.,
            length: card[0],
            terms: [Harmonic::default(); H],
            count: 0,
        }
    }

    /// Move the near support without stretching the guide layout. The
    /// card already gives the installed pin-to-pin distance in metres.
    pub fn offset(&mut self, distance: f64) -> bool {
        let length = self.card[0];
        if !(0.0..length).contains(&distance) {
            return false;
        }
        let mut stations = self.stations;
        for (i, l) in stations.iter_mut().enumerate().skip(1) {
            *l = distance + (length - distance) * 2f64.powf(-(i as f64) / 12.);
        }
        if !stations.windows(2).all(|p| p[0] > p[1]) {
            return false;
        }
        self.stations = stations;
        self.setback = distance;
        true
    }

    pub fn length_at(&self, fret: f64) -> f64 {
        let index = fret as usize;
        if index < self.stations.len() && index as f64 == fret {
            self.stations[index]
        } else {
            self.setback + (self.card[0] - self.setback) * 2f64.powf(-fret / 12.)
        }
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

    /// Quasistatic axial stiffness EA/L in N/m. A zero modulus preserves
    /// the prescribed-tension limit. The end can move toward the far pin.
    pub fn axial(&mut self, ea: f64) -> bool {
        if !(0.0..=1e6).contains(&ea) {
            return false;
        }
        self.axial = ea / self.card[0];
        true
    }

    pub fn waves(&mut self, loss: f64, pitch: f64, running: f64) -> bool {
        if running < 0.
            || (pitch != 0. && (!(1e-6..=self.card[7] / 2.).contains(&pitch) || loss <= 0.))
        {
            return false;
        }
        let valid = self
            .wave
            .prepare(self.card[0], self.card[2], self.axial, loss);
        self.wave.pitch = pitch;
        self.wave.running = running;
        valid
    }

    pub fn axial_state(&mut self, data: &mut [f64], restore: bool) {
        let (slip, data) = data.split_first_mut().unwrap();
        let q = self.wave.motion.as_flattened_mut();
        if restore {
            self.wave.drag.slip = *slip;
            q.copy_from_slice(data);
        } else {
            *slip = self.wave.drag.slip;
            data.copy_from_slice(q);
        }
    }

    pub fn contact(&mut self, x: f64, approach: f64) -> Option<&mut Traction> {
        let w = &mut self.wave;
        if w.count == 0 {
            return None;
        }
        let s = x / self.card[0];
        w.drag.position =
            (1. - s) * approach + w.contact.sample(s, self.axial, &w.motion[..w.count]);
        Some(&mut w.drag)
    }

    pub fn propagate(&mut self, speed: f64) -> f64 {
        self.wave.drift(speed)
    }

    pub fn longitudinal(&self) -> bool {
        self.wave.count != 0
    }

    pub fn jaw_load(&self) -> f64 {
        self.wave.shear
    }

    /// Moderate-slope extension of a guy, a belt between pulleys or a
    /// loom warp. The straight legs meet at a frictionless guide. The
    /// integral of a sine mode's slope against that ramp vanishes.
    /// Each mass-normalised u = omega*q contributes u²/(2(T+EI k²))
    /// to length. Both polarisations draw on one axial spring.
    pub fn reaction(
        &mut self,
        pin: [f64; 2],
        approach: f64,
        grip: Option<Grip<'_>>,
        path: Option<Run>,
    ) -> ([f64; 3], f64) {
        let [scale, t, ..] = self.card;
        let mut slope = pin.map(|x| x / t);
        let leg = if self.fret == 0. {
            0.
        } else {
            let l = self.length;
            (slope[0] * slope[0] + slope[1] * slope[1]) * l * scale / (scale - l)
        };
        let mut extension = if let Some(run) = path {
            0.5 * self.length * (slope[0] * slope[0] + slope[1] * slope[1]) + run.total
        } else {
            0.5 * leg
        } - approach;
        let mut force = pin;
        let mut energy = 0.;
        for h in &self.terms[..self.count] {
            let [[u, v], [y, z]] = h.motion;
            extension += 0.5 * h.compliance * (u * u + y * y);
            energy += 0.5 * (u * u + v * v);
            energy += 0.5 * (y * y + z * z);
            for j in 0..2 {
                let r = h.beta * h.motion[j][0];
                force[j] += r;
                slope[j] += h.compliance * r;
            }
        }
        let mut pull = self.axial * extension;
        energy += 0.5 * pull * extension;
        self.wave.shear = 0.;
        if let Some(pad) = grip.filter(|_| self.axial > 0. && self.fret > 0.) {
            let a = self.length + pad.inset;
            let share = (scale - a) / scale;
            // Without friction, each length takes strain extension/scale.
            // The excess beyond the jaw pulls material from the near
            // side. Only that part goes into its free axial movement.
            let beyond = if let Some(run) = path {
                run.total - run.prefix
            } else {
                let far = 0.5 * leg * self.length / scale;
                far * ((scale - a) / (scale - self.length))
            };
            let free = beyond - share * extension;
            let w = &mut self.wave;
            let (shear, stored) = if w.count == 0 {
                pad.shear(free, a * share / (scale * self.axial), 0., 0.)
            } else {
                let offset = w.grip.sample(a / scale, self.axial, &w.motion[..w.count]);
                pad.shear(free + offset, w.grip.tail.max(0.), w.pitch, w.running)
            };
            w.shear = shear;
            pull += share * shear;
            energy += stored;
        }
        self.mean_pull = pull;
        (
            [
                force[0] + pull * slope[0],
                force[1] + pull * slope[1],
                pull + self.wave.reaction(&mut energy),
            ],
            energy,
        )
    }

    /// Freeze incremental tension through the short support drift. The
    /// same derivative of extension loads the near end and restores each
    /// modal coordinate. The bending term receives no extra tension.
    pub fn drift(&mut self, pin: [f64; 2], speed: [f64; 2], pull: f64) -> [f64; 2] {
        let mut force = pin.map(|r| r * (1. + pull / self.card[1]));
        for h in &mut self.terms[..self.count] {
            let extra = pull * h.compliance;
            let arm = h.beta * (1. + extra);
            let kick = 0.5 * DT * extra * h.w;
            for j in 0..2 {
                let m = &mut h.motion[j];
                let u = m[0];
                m[0] -= DT * h.beta * speed[j];
                force[j] += arm * m[0];
                if kick != 0. {
                    m[1] -= kick * (u + m[0]);
                }
                h.pole.advance(m);
            }
        }
        force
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
            h.compliance = 1. / (t + flex);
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

    /// A kick at this same patch changes its next displacement by c F.
    /// Hold the supports and axial load fixed for this contact prediction.
    pub fn predict(&self, p: &Patch, point: f64) -> super::rounded::Follower {
        let mut free = [0.; 2];
        let mut c = 0.;
        for (i, h) in self.terms[..self.count].iter().enumerate() {
            for (v, [x, speed]) in free.iter_mut().zip(h.motion) {
                *v += p.q[i] * ((h.pole.a - 1.) * x + h.pole.b * speed);
            }
            c += DT * p.q[i] * h.pole.b * p.v[i];
        }
        let rolling = if self.twist > 0. {
            point * (self.length - point) / (self.twist * self.length)
        } else {
            0.
        };
        super::rounded::Follower {
            increment: free,
            compliance: c,
            radius: 0.5 * self.card[7],
            rolling,
            ..Default::default()
        }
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

    /// Moving viscoelastic surface. Speeds are in m/s along the two
    /// transverse axes, positive away from the board and across it.
    /// Return the reaction on the surface in N along those axes. The load
    /// cannot pull. Solve the viscous part at the post-impulse velocity
    /// using the actual inverse mass seen by this area of contact. Bound
    /// the tangential impulse by the load, even on the last step of slip.
    pub fn compress(
        &mut self,
        p: &Patch,
        elastic: f64,
        speed: [f64; 2],
        impedance: [f64; 2],
        friction: f64,
    ) -> [f64; 2] {
        self.press(p, elastic, speed, impedance, friction, [1., 0.])
    }

    /// A tilted nip can catch a line from either side. Both transverse
    /// coordinates see the same point mobility. Rotate the *relative*
    /// velocity to the unit outward normal and its tangent, solve there
    /// and rotate the reaction back before pushing the line.
    pub fn press(
        &mut self,
        p: &Patch,
        elastic: f64,
        speed: [f64; 2],
        impedance: [f64; 2],
        friction: f64,
        [a, b]: [f64; 2],
    ) -> [f64; 2] {
        let mut v = [-speed[0], -speed[1]];
        for (i, h) in self.terms[..self.count].iter().enumerate() {
            v[0] += p.v[i] * h.motion[0][1];
            v[1] += p.v[i] * h.motion[1][1];
        }
        let [normal, shear] = impedance;
        let closing = a * v[0] + b * v[1];
        let slip = a * v[1] - b * v[0];
        let load = ((elastic + closing * normal) / (1. + normal * DT * p.mobility)).max(0.);
        let resist = slip * shear / (1. + shear * DT * p.mobility);
        let limit = friction * load;
        let shear = resist.clamp(-limit, limit);
        let reaction = [a * load - b * shear, b * load + a * shear];
        self.push(p, [-reaction[0], -reaction[1]]);
        reaction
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

    /// Free a guide while a jaw still presses on the short leg behind
    /// it. Its taut static profile is a triangle, zero at both pins.
    /// Subtract the part of the jaw load carried by the old guide, as
    /// restop already includes the displacement there. Integrating the
    /// two linear pieces against the longer span gives this sine pair.
    pub fn unpin(&mut self, fret: f64, apex: [f64; 2], tail: Tail, load: [f64; 2]) -> bool {
        let pin = self.length;
        let gap = self.length_at(fret) - pin;
        if gap != tail.gap || !self.restop(fret, apex) {
            return false;
        }
        let backup = tail.reaction(-load[0]);
        let scale = (2. * self.card[2] / self.length).sqrt() / self.card[1];
        for h in &mut self.terms[..self.count] {
            let old = (h.k * pin).sin();
            let pair = (h.k * (pin + tail.inset)).sin() * sinc(h.k * tail.width) - tail.share * old;
            let d = h.w * scale * pair / h.k.powi(2);
            h.motion[0][0] += load[0] * d;
            h.motion[1][0] += load[1] * d;
            if backup > 0. {
                let back = (h.k * (pin + tail.backup)).sin() - (1. - tail.backup / gap) * old;
                h.motion[0][0] += h.w * scale * back * backup / h.k.powi(2);
            }
        }
        true
    }

    /// Fraction of a steady patch load carried at the far support.
    /// Project x/L in the same finite basis used for the incoming waves.
    pub fn far_share(&self, patch: &Patch) -> f64 {
        self.terms[..self.count]
            .iter()
            .enumerate()
            .map(|(i, h)| (if i % 2 == 0 { h.beta } else { -h.beta }) * patch.q[i])
            .sum()
    }

    /// Couple both transverse waves to a yielding far termination.
    /// Impedances are in N s/m. The slow lift sets the mean chord.
    /// Only the alternating traction of the waves drives this port.
    /// Examples include a cable leaving a lined clamp, a yarn lifting
    /// off a padded guide and a belt coming off a rubber idler.
    ///
    /// The far-end arm is the projection of x/L, as in slide().
    /// Use midpoint traction so each axis loses exactly dt Z v²
    /// relative to static equilibrium during this substep. The downward
    /// preload in N already contributes to the sag of the released line.
    pub fn yield_end(&mut self, impedance: [f64; 2], preload: f64) -> [f64; 2] {
        let modes = &mut self.terms[..self.count];
        let mut force = [preload, 0.];
        let mut tangent = 0.;
        for (i, h) in modes.iter().enumerate() {
            let b = if i % 2 == 0 { h.beta } else { -h.beta };
            tangent += b * b;
            for (f, m) in force.iter_mut().zip(h.motion) {
                *f += b * m[0];
            }
        }
        let velocity = std::array::from_fn(|j| force[j] / (impedance[j] + 0.5 * DT * tangent));
        for (i, h) in modes.iter_mut().enumerate() {
            let b = if i % 2 == 0 { h.beta } else { -h.beta };
            for (m, v) in h.motion.iter_mut().zip(velocity) {
                m[0] -= DT * b * v;
            }
        }
        velocity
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
    #[test]
    fn g1_lined_cable_clamp_takes_the_work_of_both_waves() {
        let mut s = line();
        let z = [0.27, 0.16];
        s.terms[0].motion = [[0.017, 0.011], [-0.003, -0.020]];
        s.terms[1].motion = [[-0.014, -0.004], [0.005, 0.001]];
        let before = energy(&s);
        let v = s.yield_end(z, 0.);
        let loss = DT * (z[0] * v[0].powi(2) + z[1] * v[1].powi(2));
        assert!(v[0] > 0. && v[1] < 0. && loss > 0.);
        assert!((before - energy(&s) - loss).abs() < 1e-15);

        // Clamp at the right end of a taut cable. Equal amplitudes in
        // the first two modes have equal and opposite slopes there.
        let mut balanced = line();
        balanced.terms[0].motion[0][0] = 0.02;
        balanced.terms[1].motion[0][0] = 0.02;
        assert!(balanced.yield_end(z, 0.)[0].abs() < 1e-14);
    }

    #[test]
    fn g1_padded_cable_support_carries_static_patch_without_launching_a_wave() {
        let mut s = line();
        let (x, load) = (0.108, 0.83);
        let p = s.patch(x, 0.00325);
        let preload = load * s.far_share(&p);
        // Balance of moments about the other end, up to modal truncation.
        assert!((preload - load * x / s.length).abs() < 0.01);
        for (h, v) in s.terms[..s.count].iter_mut().zip(p.v) {
            h.motion[0][0] = -v * load / h.w;
        }
        let z = [0.23, 0.14];
        assert!(s.yield_end(z, preload)[0].abs() < 1e-12);
        assert!(s.yield_end(z, 0.)[0] < -0.01);
    }

    #[test]
    fn g1_belt_loaded_at_midspan_then_released() {
        let mut belt = line();
        let [length, _, mu, ..] = belt.card;
        let ea = 1000.;
        let force = 1.5;
        let loss = 0.02;
        assert!(!belt.waves(loss, 0., 0.));
        assert!(belt.axial(ea) && belt.waves(loss, 0., 0.));
        let x = length * 0.5;
        let mut reaction = 0.;
        for _ in 0..12000 {
            belt.contact(x, 0.).unwrap().force = force;
            reaction = belt.reaction([0.; 2], 0., None, None).0[2];
            belt.propagate(0.);
        }
        // Equal loads at the supports, even modes absent. After
        // detachment the first stress mode follows free decay.
        assert!((reaction - 0.5 * force).abs() < 1e-5);
        assert!(belt.wave.motion[1][0].abs() < 1e-15);
        let w = PI / length * (ea / mu).sqrt();
        let amplitude = force * (2. / (mu * length)).sqrt() / w;
        for n in 0..160 {
            let t = n as f64 * DT;
            let a = loss * w * 0.5;
            let b = (w * w - a * a).sqrt();
            let reference = amplitude * (-a * t).exp() * ((b * t).cos() + a / b * (b * t).sin());
            assert!((belt.wave.motion[0][0] - reference).abs() < 2e-7);
            belt.propagate(0.);
        }
    }

    #[test]
    fn g1_detent_on_a_ribbed_feed_belt() {
        // A 1.05 N load exceeds the 1 N static limit. With 0.8 N
        // running friction, released energy covers 0.5 mm of slip:
        // two full ribs, not three. Stored energy must pay for travel.
        for direction in [-1., 1.] {
            let mut slip = Some(0.);
            let jaw = Grip {
                inset: 0.,
                travel: direction * 0.00105,
                stiffness: 1000.,
                limit: 1.,
                normal: 2.,
                slip: &mut slip,
            };
            let (force, energy) = jaw.shear(0., 0., 0.0002, 0.4);
            assert!((force - direction * 0.65).abs() < 1e-12);
            let advance = direction * slip.unwrap();
            assert!((advance - 0.0004).abs() < 1e-12);
            assert!(energy + 0.8 * advance <= 0.5 * 1.05 * 0.00105);
        }
    }

    #[test]
    fn g1_moving_pin_preserves_distances_between_guides() {
        let mut cord = line();
        let base = cord.card[0];
        let delta = 0.002;
        let mut longer = cord.card;
        longer[0] += delta;
        let mut other = Span::new(longer);
        assert!(!other.offset(longer[0]));
        assert!(!other.offset(f64::NAN));
        assert!(other.offset(delta));
        // A positive scale can still collapse adjacent guides in f64.
        // The rejected installation must leave both lookups intact.
        assert!(!other.offset(longer[0].next_down()));
        for n in [0., 1., 6.25, 12., 19.] {
            assert!(cord.tune(n) && other.tune(n));
            assert!((other.length - cord.length - delta).abs() < 1e-15);
            let ratio = other.terms[0].w / cord.terms[0].w;
            assert!((ratio - cord.length / (cord.length + delta)).abs() < 1e-14);
        }
        assert!((other.length_at(12.) - 0.327).abs() < 1e-15);
        assert_eq!(cord.length_at(0.), base);
    }

    #[test]
    fn g1_clamped_belt_over_a_backup_rail() {
        let mut belt = line();
        let [scale, t, ..] = belt.card;
        let ea = 1200.;
        assert!(belt.axial(ea) && belt.tune(12.));
        let gap = scale - belt.length;
        let u = 0.04;
        let a = 0.006;
        let load = 3.;
        // Clamp halfway between two level idlers. The normal deflection
        // is symmetric, while side pull acts over the entire belt.
        let tail = Tail::new(gap, 2. * u, u, a, [0.; 2], t);
        let normal = tail.path([0.; 2], [-load, 0.], t);
        // By virtual work, T * extra length is half load times mean
        // travel. Outside the clamp the slope magnitude is load/(2T).
        let travel = load / (2. * t) * (u - 2. * a / 3.);
        let extra = 0.5 * load * travel / t;
        assert!((normal.total - extra).abs() < 1e-16);
        assert!((normal.prefix - 0.5 * extra).abs() < 1e-16);
        let run = tail.path([0.; 2], [-load, 1.], t);
        let side = (u * (1. - u / gap) - a / 3.) / (2. * t * t);
        assert!((run.total - extra - side).abs() < 1e-16);
        let mut slip = None;
        let grip = Grip {
            inset: u,
            travel: 0.,
            stiffness: 500.,
            limit: 1.,
            normal: load,
            slip: &mut slip,
        };
        let ([_, _, pull], _) = belt.reaction([0.; 2], 0., Some(grip), Some(normal));
        assert!((pull - ea * extra / scale).abs() < 1e-13);
        // Half of the extra material goes to each side. Remove the
        // free strain already provided by the far length.
        assert!((slip.unwrap() + extra * u / scale).abs() < 1e-16);
    }

    #[test]
    fn g1_midspan_fairlead_and_two_axis_guy_stretch() {
        let mut guy = line();
        let [scale, t, mu, ..] = guy.card;
        let ea = 12000.;
        assert!(!guy.axial(-1.));
        assert!(guy.axial(ea));
        assert!(guy.tune(12.));
        let l = 0.5 * scale;
        // Straight two-leg excess is d²/l. A bowed leg with y=A sin(kx)
        // adds A² k² l/4, independently on both axes.
        let pin = [0.003, -0.004].map(|d| t * d / l);
        let w = guy.terms[0].w;
        let unit = w * (mu * l / 2.).sqrt();
        guy.terms[0].motion = [[0.001 * unit, 0.], [-0.002 * unit, 0.]];
        let take_up = 0.00001;
        let excess = (25e-6 + 5e-6 * PI * PI / 4.) / l - take_up;
        let expected = ea / scale * excess;
        let ([z, y, pull], stored) = guy.reaction(pin, take_up, None, None);
        assert!((pull - expected).abs() < 1e-12);
        assert!((z - (t + expected) * (0.003 + PI * 0.001) / l).abs() < 1e-12);
        assert!((y + (t + expected) * (0.004 + PI * 0.002) / l).abs() < 1e-12);
        assert!((stored - energy(&guy) - 0.5 * expected * excess).abs() < 1e-15);
        // Releasing the guy lets the same extra load accelerate its two
        // waves. Compare with the analytic free propagation of that kick.
        let free = guy.terms[0].pole;
        let mut predicted = guy.terms[0].motion;
        for m in &mut predicted {
            m[1] -= DT * w * expected / t * m[0];
            free.advance(m);
        }
        guy.drift(pin, [0.; 2], pull);
        for (a, b) in guy.terms[0]
            .motion
            .iter()
            .flatten()
            .zip(predicted.iter().flatten())
        {
            assert!((a - b).abs() < 1e-14);
        }
    }

    #[test]
    fn g1_line_hauler_seats_sticks_slips_and_reverses() {
        let mut rope = line();
        let scale = rope.length;
        let ea = 6_500.;
        assert!(rope.axial(ea));
        assert!(rope.tune(12.));
        let mut slip = None;
        let mut drag = |travel| {
            let grip = Grip {
                inset: 0.1 * scale,
                travel,
                stiffness: 2500.,
                limit: 1.,
                normal: 2.,
                slip: &mut slip,
            };
            rope.reaction([0.; 2], 0., Some(grip), None).0[2]
        };
        // Two axial lengths 60:40. The jaw and rope deflect by their
        // respective compliances. The near support carries 40% of shear.
        let c = 1. / 2500. + 0.6 * 0.4 * scale / ea;
        assert_eq!(drag(0.001), 0.);
        assert!((drag(0.001 + 0.5 * c) - 0.2).abs() < 1e-12);
        assert!((drag(0.002) - 0.4).abs() < 1e-12);
        assert!(drag(0.002 - c).abs() < 1e-12);
        assert!((drag(0.) + 0.4).abs() < 1e-12);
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
        let [load, _] = s.compress(&p, 0., [0.; 2], [0.26, 0.15], 0.62);
        let friction = (s.terms[0].motion[1][1] - v) / (DT * p.v[0]);
        assert!(load > 0. && energy(&s) < before);
        assert!((friction - 0.62 * load).abs() < 1e-12);
        let after = energy(&s);
        assert_eq!(s.compress(&p, 0., [2., 0.], [0.26, 0.15], 0.62), [0.; 2]);
        assert_eq!(energy(&s), after);
    }

    #[test]
    fn g1_moving_nip_drags_a_stationary_belt_cord() {
        // A powered roller presses and sweeps a belt cord. The same
        // port seats a warp thread or a wire in a moving cable clamp.
        let mut s = line();
        let p = s.patch(0.11, 0.00325);
        let [n, t] = s.compress(&p, 0., [-0.2, 0.1], [0.26, 0.15], 0.62);
        // Independent impulse balance. Recover surface speed from
        // the motion of the cord plus the drop across each impedance.
        let mut rate = [0.; 2];
        for (i, term) in s.terms[..s.count].iter().enumerate() {
            for (v, motion) in rate.iter_mut().zip(term.motion) {
                *v += p.v[i] * motion[1];
            }
        }
        assert!(n > 0. && t < 0. && t.abs() < 0.62 * n);
        assert!((rate[0] - n / 0.26 + 0.2).abs() < 1e-12);
        assert!((rate[1] - t / 0.15 - 0.1).abs() < 1e-12);
    }

    #[test]
    fn g1_canted_guide_brakes_a_sliding_warp_thread_from_either_side() {
        // A sliding cable shoe or a wire gripper has the same friction
        // cone. Compare the measured impulse in lab axes to a triangle
        // of known slope and solve the scalar closing impulse by hand.
        for side in [-1., 1.] {
            let mut s = line();
            let p = s.patch(0.11, 0.00325);
            s.terms[0].motion[1][1] = side * 0.5 / p.v[0];
            let before = energy(&s);
            let f = s.press(&p, 0., [0.; 2], [0.3, 0.6], 0.25, [0.6, 0.8 * side]);
            let inv_mass: f64 = p.v.iter().map(|v| v * v).sum();
            let impulse = 0.4 / (inv_mass + 1. / (DT * 0.3));
            for (axis, expected) in [0.4 * impulse, side * 0.95 * impulse]
                .into_iter()
                .enumerate()
            {
                assert!((f[axis] * DT - expected).abs() < 1e-16);
                assert!((s.terms[1].motion[axis][1] + p.v[1] * expected).abs() < 1e-15);
            }
            assert!(energy(&s) < before);
        }
    }

    #[test]
    fn g1_guide_on_a_warp_thread_spares_waves_with_a_node_under_the_pad() {
        // The integral of sin(n pi x/L) over a patch symmetric
        // about L/k vanishes for every multiple of k. A closing
        // fundamental in the same thread must still lose energy.
        for k in 2..=4 {
            let mut s = line();
            let p = s.patch(s.length / k as f64, 0.00325);
            s.terms[0].motion[0][1] = 0.01;
            for i in [k - 1, 2 * k - 1] {
                s.terms[i].motion[0][1] = -0.02;
            }
            let before = energy(&s);
            let [force, _] = s.press(&p, 0., [0.; 2], [0.3, 0.6], 0.25, [1., 0.]);
            assert!(force > 0. && energy(&s) < before);
            assert!(s.terms[0].motion[0][1] < 0.01);
            for i in [k - 1, 2 * k - 1] {
                assert!((s.terms[i].motion[0][1] + 0.02).abs() < 1e-16);
            }
        }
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
    fn g1_remove_guide_under_distributed_cable_load() {
        // Hold a cable at midspan with the displacement it would have
        // under the load alone. Removing that guide must leave exactly
        // the static solution of the longer cable, mode by mode.
        for near in [0.325, 0.13] {
            let mut s = line();
            assert!(s.tune(12.));
            let x = s.length;
            let tension = 60.;
            let load = [-1.2, 0.4];
            let tail = Tail::new(x, near, 0.065, 0.0024, [0., 0.], tension);
            // Optional lower rail at twice the load distance receives
            // half the normal load. There is no lateral reaction there.
            let rail = if near < x { 0.6 } else { 0. };
            let slope = 2. * tension / x;
            let apex = [(0.8 * load[0] + 0.6 * rail) / slope, 0.8 * load[1] / slope];
            assert!(s.unpin(0., apex, tail, load));
            let p = s.patch(x + 0.065, 0.0024);
            let r = s.patch(x + near, 0.);
            for (j, h) in s.terms[..s.count].iter().enumerate() {
                for (a, force) in load.into_iter().enumerate() {
                    let expected = force * p.q[j] + if a == 0 { rail * r.q[j] } else { 0. };
                    assert!((h.motion[a][0] - expected).abs() < 1e-14);
                    assert_eq!(h.motion[a][1], 0.);
                }
            }
        }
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
