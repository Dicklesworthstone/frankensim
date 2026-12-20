---
[package]
edition = "2024"
[features]
double-rate = []
---
#![forbid(unsafe_code)]
//! Offline force probes for the travelling-wave bow junction. No audio input.
//! Cargo script, std only. Input is SI material rows, passive bridge modes,
//! then millisecond controls. See data/instruments/phrases/bwv1010.md.
//! Optional `--short-spans` follows the sleeve and `--bend-guide`, before
//! the termination or bow. Resolve short dispersive paths from the contact
//! to the bridge and back. Leave moving paths and the afterlength unchanged.
//! Use `--pivot-clear SECONDS` instead of `--roll` with the same three geometric
//! offsets to hold each loaded pair in plane, then pivot off the trailing side.
mod causal_transit;
mod guide_span;
mod moving_span;
use causal_transit::{Fluid, HISTORY, Medium};
use guide_span::GuideSpan;
use moving_span::{Contact, MovingSpan, SharedFollower};
use std::{
    env,
    f64::consts::PI,
    fs::File,
    io::{self, BufWriter, Read, Write},
};

const RATE: f64 = if cfg!(feature = "double-rate") {
    96_000.
} else {
    48_000.
};
const BLOCK: usize = RATE as usize / 1000;

// Woodhouse & Galluzzo (2025), eqs. 9, 11, 13 and 14. A steady sliding
// curve cannot describe the jump from sticking: the contact is still cold.
// Galluzzo et al. (2017), table 2, cello rig. Quantities per unit area.
const RADIUS: f64 = 250e-6; // m at 1 N
const CAPACITY: f64 = 1010. * 250. * 1e-6; // J/m²/K, 1 µm active rosin
const PRESSURE: f64 = 1. / (PI * RADIUS * RADIUS);
const POLES: usize = 36;

fn steady(v: f64) -> f64 {
    0.2 * (v + 0.011).powf(-0.4)
}

// Infer the contact effusivity from the authors' reported crossing
// temperature (26.2 K above ambient), not from any musical recording.
fn bow_effusivity() -> f64 {
    let ratio = 0.4_f64.powf(2.5);
    let v = (0.27 * ratio - 0.011) / (1. - ratio);
    (PRESSURE * steady(v) / 26.2 - CAPACITY / (PI * RADIUS)) * (8. * RADIUS * v / 3.).sqrt()
}

fn equilibrium(v: f64) -> f64 {
    PRESSURE * steady(v) * v.sqrt()
        / (CAPACITY * v.sqrt() / (PI * RADIUS) + bow_effusivity() * (3. / (8. * RADIUS)).sqrt())
}

#[derive(Clone)]
struct Rosin {
    rise: f64,
    sliding: bool,
    // Temperatures of diffusion modes on each side of the sliding layer.
    surface: [[f64; 2]; POLES],
    rates: [(f64, f64); POLES],
    bow: f64,
    string: f64,
    yield_table: [f64; 1025],
}

impl Rosin {
    fn new() -> Self {
        // Tabulate Y(T)/Y(T0). Eq. 13 is an extrapolation above 0.3 m/s.
        // Hold the last tabulated yield above the 5 m/s end of Fig. 7.
        let yield_table = std::array::from_fn(|i| {
            let t = i as f64 * equilibrium(5.) / 1024.;
            let (mut lo, mut hi) = (0., 5.);
            for _ in 0..48 {
                let v = (lo + hi) / 2.;
                if equilibrium(v) < t { lo = v } else { hi = v }
            }
            steady(hi) / (0.5 * (hi + 0.27).powf(-0.4))
        });
        let step = 0.5 * std::f64::consts::LN_10;
        Self {
            rise: 0.,
            sliding: false,
            surface: [[0.; 2]; POLES],
            rates: std::array::from_fn(|i| {
                let rate = ((i as f64 + 0.5 - 12.) * step).exp();
                (rate, step * rate.sqrt() / PI)
            }),
            bow: bow_effusivity(),
            // Shielded string, Woodhouse (2003) Table I.
            string: (1.4_f64 * 3000. * 1000.).sqrt(),
            yield_table,
        }
    }

    fn strength(&self) -> f64 {
        let index = (self.rise * 1024. / equilibrium(5.)).min(1024.);
        let i = (index as usize).min(1023);
        self.yield_table[i] + (index - i as f64) * (self.yield_table[i + 1] - self.yield_table[i])
    }

    // Diffusive representation of a half-space: admittance e sqrt(s)
    // = e/pi integral sqrt(r) s/(s+r) d log r. On the moving side,
    // replace material at rate 3|v|/(8a), giving e sqrt(s+3|v|/(8a)).
    // Thus steady sliding recovers Eq. 5. Solve all heat sinks implicitly.
    fn heat(&mut self, normal: f64, traction: f64, slip: f64) {
        let (source, turnover, advection) = if normal > 0. {
            let travel = slip.abs() / (RADIUS * normal.sqrt());
            (
                PRESSURE * traction * slip / normal,
                0.375 * travel,
                CAPACITY * travel / PI,
            )
        } else {
            // The hair leaves. Rosin on the string still conducts into it.
            (0., 0., 0.)
        };
        let mut rhs = RATE * CAPACITY * self.rise + source;
        let mut diagonal = RATE * CAPACITY + advection;
        let bow = if normal > 0. { self.bow } else { 0. };
        for (&(r, weight), &[x, y]) in self.rates.iter().zip(&self.surface) {
            let a = self.string * weight / (RATE + r);
            let b = bow * weight / (RATE + r + turnover);
            diagonal += RATE * a + (RATE + turnover) * b;
            rhs += RATE * (a * x + b * y);
        }
        self.rise = rhs / diagonal;
        for (&(r, _), [x, y]) in self.rates.iter().zip(&mut self.surface) {
            *x = (RATE * *x + r * self.rise) / (RATE + r);
            *y = if normal > 0. {
                (RATE * *y + r * self.rise) / (RATE + r + turnover)
            } else {
                0.
            };
        }
    }
}

// F = 2 Z (v - v_free). Continue the high-speed sliding root until its
// turning point, otherwise use stick whenever the static cone admits it.
fn contact(delta: f64, load: f64, z: f64, sliding: &mut bool) -> (f64, f64) {
    if load == 0. {
        *sliding = false;
        return (0., delta);
    }
    let v = delta.abs();
    let a = 0.5 * load / (2. * z);
    let b: f64 = 0.27;
    let limit = a * b.powf(-0.4);
    if v <= limit {
        let turn = (0.4 * a).powf(1. / 1.4) - b;
        if !*sliding || turn <= 0. || v < turn + (turn + b) / 0.4 {
            *sliding = false;
            return (2. * z * delta, 0.);
        }
    }
    // On the stable branch this convex function has a nonnegative
    // derivative. Starting from v bounds the decreasing Newton iterates.
    let mut u = v;
    for _ in 0..16 {
        let drag = a * (u + b).powf(-0.4);
        let change = (u + drag - v) / (1. - 0.4 * drag / (u + b)).max(1e-12);
        u = (u - change).clamp(0., v);
        if change.abs() < 1e-12 {
            break;
        }
    }
    *sliding = true;
    let slip = u.copysign(delta);
    (2. * z * (delta - slip), slip)
}

const GRID: f64 = 8.;

#[derive(Clone)]
struct Path {
    line: [f64; 2 * HISTORY],
    head: usize,
    medium: Medium,
    fluid: std::sync::Arc<Fluid>,
    nominal: f64,
    fixed: std::cell::OnceCell<Vec<f64>>,
    // Only encountered transit lengths need storage. Interpolate between
    // two nearby physical solutions as the stopping finger rolls.
    arrivals: std::rc::Rc<[std::cell::OnceCell<Vec<f64>>]>,
    attenuation: f64,
}

impl Path {
    fn new(time: f64, speed: f64, ei_t: f64, eta: f64, eta_b: f64, share: f64) -> Self {
        Self {
            line: [0.; 2 * HISTORY],
            head: 0,
            nominal: time,
            fluid: std::sync::Arc::new([(0., 0.); HISTORY / 2]),
            fixed: Default::default(),
            medium: Medium {
                bend: ei_t / speed.powi(2),
                tension_loss: eta,
                bending_loss: eta_b,
            },
            arrivals: vec![Default::default(); (time * GRID).ceil() as usize + 2].into(),
            attenuation: (-PI * eta * share).exp(),
        }
    }

    fn read(&self, samples: f64) -> f64 {
        let line = &self.line[self.head..self.head + HISTORY];
        // Short bridge-side twist returns can precede the second sample.
        // Use a passive convex delay there. Cubic interpolation would
        // require the outgoing wave we are currently solving for.
        if self.medium.bend == 0. && (1.0..2.).contains(&samples) {
            return self.attenuation * (line[0] + (samples - 1.) * (line[1] - line[0]));
        }
        assert!((2.0..900.).contains(&samples), "path outside delay budget");
        if self.medium.bend == 0. {
            // Non-dispersive torsion and the analytic flexible-string limit.
            let n = samples as usize;
            let t = samples - n as f64;
            let (y, z) = (line[n - 1], line[n]);
            let left = line[n - 2] - 2. * y + z;
            let right = y - 2. * z + line[n + 1];
            let curve = t * (t - 1.) / 6. * ((2. - t) * left + (1. + t) * right);
            return self.attenuation * (y + t * (z - y) + curve);
        }
        let convolve = |h: &[f64]| {
            let mut sums = [0.; 4];
            for (a, b) in line.chunks_exact(4).zip(h.chunks_exact(4)) {
                for j in 0..4 {
                    sums[j] += a[j] * b[j];
                }
            }
            let mut total = sums.iter().sum::<f64>();
            for k in h.len() / 4 * 4..h.len() {
                total += line[k] * h[k];
            }
            total
        };
        if samples == self.nominal {
            return convolve(
                self.fixed
                    .get_or_init(|| self.medium.transit(samples, &self.fluid, RATE)),
            );
        }
        let value = |index: usize| {
            convolve(
                self.arrivals[index]
                    .get_or_init(|| self.medium.transit(index as f64 / GRID, &self.fluid, RATE)),
            )
        };
        let u = samples * GRID;
        let i = u as usize;
        let a = value(i);
        a + (u - i as f64) * (value(i + 1) - a)
    }

    fn push(&mut self, x: f64) {
        self.head = (self.head + HISTORY - 1) % HISTORY;
        self.line[self.head] = x;
        self.line[self.head + HISTORY] = x;
    }
}

// Surface velocity from twist. Pinned ends reflect with a sign change.
// The stop follows the finger, with constant torsional wave speed. Loss
// matches open-string Q at the fundamental only.
#[derive(Clone)]
struct Twist {
    z: f64,
    full: f64,
    short: f64,
    bridge: Path,
    finger: Path,
    inner: Span,
}

impl Twist {
    // A fixed end reflects with reversed sign. For returns inside one
    // sample use the same passive linear interpolant as Path::read at
    // 1..2 steps. Its current-sample term must participate in contact.
    fn direct(&self) -> f64 {
        -self.bridge.attenuation * (1. - self.short).max(0.)
    }

    fn incident(&self, far: f64) -> [f64; 2] {
        let near = if self.short < 1. {
            let history = self.bridge.line[self.bridge.head];
            let outgoing = self.inner.incoming([0., far])[0];
            self.direct() * outgoing - self.bridge.attenuation * self.short * history
        } else {
            -self.bridge.read(self.short)
        };
        [near, far]
    }

    // If a is the direct inner transmission, a unit load at each
    // contact sends [1,a]/(2Z) towards the end. Its immediate return
    // therefore adds a symmetric rank-one term r [1,a]^T [1,a]/(2Z).
    fn mobility(&self) -> [f64; 3] {
        let a = self.inner.direct();
        let r = self.direct();
        let y = 0.5 / self.z;
        [
            (1. + r) * y,
            (1. + r * a * a) * y,
            a * (1. + r) * 0.5 / self.z,
        ]
    }

    fn scatter(&mut self, mut outside: [f64; 2], force: [f64; 2]) {
        let launch = force.map(|f| f / (2. * self.z));
        outside[0] += self.direct() * (launch[0] + self.inner.direct() * launch[1]);
        let [r, l] = self.inner.scatter(outside, launch);
        self.bridge.push(r);
        self.finger.push(l);
    }
}

// A lossless short span between two work ports. Each direction has
// integer travel followed by a scattering junction for the remaining
// fraction of a step. The 2x2 scattering matrix is orthogonal. Keep
// the direct term explicit for a transit shorter than one time step.
#[derive(Clone)]
struct Span {
    delay: f64,
    fifo: Vec<[f64; 2]>,
    index: usize,
    a: f64,
    b: f64,
    state: [f64; 2],
}

impl Span {
    fn new(delay: f64) -> Self {
        assert!((0.0..64.).contains(&delay));
        let a = (1. - delay.fract()) / (1. + delay.fract());
        Self {
            delay,
            fifo: vec![[0.; 2]; delay as usize],
            index: 0,
            a,
            b: (1. - a * a).sqrt(),
            state: [0.; 2],
        }
    }

    fn direct(&self) -> f64 {
        if self.fifo.is_empty() { self.a } else { 0. }
    }

    fn incoming(&self, outside: [f64; 2]) -> [f64; 2] {
        let x = self.fifo.get(self.index).unwrap_or(&outside);
        std::array::from_fn(|i| self.a * x[1 - i] + self.b * self.state[1 - i])
    }

    // Outside waves enter at opposite ends. Each applied force adds
    // F/(2Z) to both the outgoing interior and exterior characteristics.
    fn scatter(&mut self, outside: [f64; 2], launch: [f64; 2]) -> [f64; 2] {
        let mut x = std::array::from_fn(|i| outside[i] + launch[i]);
        let incoming = self.incoming(x);
        if !self.fifo.is_empty() {
            std::mem::swap(&mut x, &mut self.fifo[self.index]);
            self.index = (self.index + 1) % self.fifo.len();
        }
        self.state = std::array::from_fn(|i| self.b * x[i] - self.a * self.state[i]);
        std::array::from_fn(|i| incoming[i] + launch[i])
    }
}

fn ribbon_load(normal: f64) -> [f64; 2] {
    // A tilted ribbon bearing just up to its bridge edge. Linear
    // pressure rises toward the fingerboard. Gauss integration gives
    // a line of action one sixth of the width beyond the centre.
    let part = 0.5 * (1. - 1. / 3.0_f64.sqrt());
    [part * normal, (1. - part) * normal]
}

// Solve both tractions before advancing heat or wave storage.
// Sub-step transmission couples even two sticking contacts.
fn tractions(
    free: [f64; 2],
    loads: [f64; 2],
    mobility: [f64; 2],
    cross: f64,
    film: &mut [Rosin; 2],
) -> io::Result<([f64; 2], [f64; 2])> {
    if loads == [0.; 2] {
        for r in film {
            r.sliding = false;
            r.heat(0., 0., 0.);
        }
        return Ok(([0.; 2], free));
    }
    // At a lifted edge the force vanishes exactly. The remaining point
    // sees its own mobility, without a second sticking constraint.
    for i in 0..2 {
        if loads[i] == 0. {
            let j = 1 - i;
            let mut force = [0.; 2];
            let mut slip = free;
            let limit = loads[j] * film[j].strength();
            (force[j], slip[j]) = contact(free[j], limit, 0.5 / mobility[j], &mut film[j].sliding);
            slip[i] -= cross * force[j];
            film[i].sliding = false;
            film[i].heat(0., 0., 0.);
            film[j].heat(loads[j], force[j], slip[j]);
            return Ok((force, slip));
        }
    }
    let bound = [loads[0] * film[0].strength(), loads[1] * film[1].strength()];
    let mut force = [0.; 2];
    let mut slip = [0.; 2];
    // Eliminate the other force at *fixed other slip*. The resulting
    // Schur complement stays positive. Iterating on the two forces
    // instead can oscillate near the stick/slide turning point.
    let ratio = [cross / mobility[1], cross / mobility[0]];
    let effective = [
        mobility[0] - ratio[0] * cross,
        mobility[1] - ratio[1] * cross,
    ];
    assert!(effective[0] > 0. && effective[1] > 0.);
    for _ in 0..2048 {
        for i in 0..2 {
            (force[i], slip[i]) = contact(
                free[i] - ratio[i] * (free[1 - i] - slip[1 - i]),
                bound[i],
                0.5 / effective[i],
                &mut film[i].sliding,
            );
        }
        if (0..2).all(|i| {
            (free[i] - slip[i] - mobility[i] * force[i] - cross * force[1 - i]).abs() < 1e-10
        }) {
            for i in 0..2 {
                assert!(force[i] * slip[i] >= -1e-13);
                film[i].heat(loads[i], force[i], slip[i]);
            }
            return Ok((force, slip));
        }
    }
    Err(io::Error::other(format!(
        "contact imbalance {free:?} {slip:?} {force:?} {bound:?} {mobility:?} {cross}"
    )))
}

// Brass wolf suppressor. A point mass separates the short span returning
// to the bridge from the one terminating at the tailpiece. Midpoint
// velocity makes the work at both wave ports equal to the mass's ΔKE.
#[derive(Clone)]
struct Weight {
    mass: f64,
    speed: f64,
    outward: Path,
    far: Path,
    far_time: f64,
}

impl Weight {
    fn scatter(&mut self, z: f64, a: f64, b: f64) -> (f64, f64) {
        let inertia = self.mass * RATE;
        let v = (inertia * self.speed + z * (a + b)) / (inertia + z);
        self.speed = 2. * v - self.speed;
        (v - a, v - b)
    }
}

// Axial vibration of a strip with both ends carried by the hand.
// Linear elements on each side, with lag measured in the bow frame.
// Treat the contact station as frozen over a step (no convective terms).
const EACH: usize = 4;
const DOF: usize = 2 * EACH - 1;
const MID: usize = EACH - 1;
#[derive(Default, Clone)]
struct Strip {
    lag: [f64; DOF],
    rate: [f64; DOF],
}

impl Strip {
    // Midpoint velocity is free motion plus mobility times the force.
    // Assemble 2M/dt + C + K dt/2 and solve both right-hand sides.
    fn predict(
        &self,
        lengths: [f64; 2],
        ea: f64,
        viscosity_area: f64,
        line_mass: f64,
        acceleration: f64,
    ) -> [[f64; 2]; DOF] {
        let mut d = [0.; DOF];
        let mut off = [0.; DOF];
        let mut rhs = [[0.; 2]; DOF];
        rhs[MID][1] = 1.;
        for (side, length) in lengths.into_iter().enumerate() {
            let h = length / EACH as f64;
            let mass = line_mass * h / 6.;
            let k = ea / h;
            let stiffness = viscosity_area / h + k / (2. * RATE);
            for e in side * EACH..(side + 1) * EACH {
                for end in 0..2 {
                    let j = e + end;
                    if j == 0 || j > DOF {
                        continue;
                    }
                    let i = j - 1;
                    d[i] += 4. * RATE * mass + stiffness;
                    rhs[i][0] += 4. * RATE * mass * self.rate[i] - k * self.lag[i]
                        + 3. * mass * acceleration;
                    let other = e + 1 - end;
                    if other > 0 && other <= DOF {
                        let l = other - 1;
                        off[i.min(l)] = 2. * RATE * mass - stiffness;
                        rhs[i][0] += 2. * RATE * mass * self.rate[l] + k * self.lag[l];
                    }
                }
            }
        }
        for i in 1..DOF {
            let f = off[i - 1] / d[i - 1];
            d[i] -= f * off[i - 1];
            for j in 0..2 {
                rhs[i][j] -= f * rhs[i - 1][j];
            }
        }
        for i in (0..DOF).rev() {
            for j in 0..2 {
                if i + 1 < DOF {
                    rhs[i][j] -= off[i] * rhs[i + 1][j];
                }
                rhs[i][j] /= d[i];
            }
        }
        rhs
    }

    fn advance(&mut self, solution: [[f64; 2]; DOF], force: f64) {
        for (i, [base, mobility]) in solution.into_iter().enumerate() {
            let velocity = base + mobility * force;
            self.lag[i] += velocity / RATE;
            self.rate[i] = 2. * velocity - self.rate[i];
        }
    }
}

// A force-driven mass against a passive one-port u = free + mobility*N.
// The midpoint step enforces nonpenetration at the end of the step.
// Normal reaction N and remaining clearance are complementary. Closing
// a gap dissipates N*old_gap. Sustained contact transfers work exactly.
#[derive(Clone, Default)]
struct Follower {
    speed: f64,
    gap: f64,
}

impl Follower {
    fn advance(&mut self, dt: f64, mass: f64, drive: f64, free: f64, mobility: f64) -> f64 {
        let y = dt / (2. * mass);
        let closing = self.speed + y * drive - free - self.gap / dt;
        let reaction = closing.max(0.) / (y + mobility);
        self.gap = (-dt * closing).max(0.);
        self.speed += 2. * y * (drive - reaction);
        reaction
    }
}

#[derive(Clone, Copy)]
struct Tangent {
    waves: [f64; 2],
    twist: [f64; 2],
    free: [f64; 2],
    diagonal: [f64; 2],
    cross: f64,
}

// During a landing a transverse wave may return directly from the new
// pad, or pass under it twice on the way to a lower stop (or the nut).
// Store lengths separately: interpolating from one finger's distance
// to another's in a millisecond would sweep through unplayed pitches.
#[derive(Clone, Copy)]
struct Returns {
    front: [f64; 2],
    rear: [f64; 2],
}

impl Returns {
    fn valid(self) -> bool {
        [self.front, self.rear]
            .into_iter()
            .all(|[length, gain]| (0.3..=1.).contains(&length) && (0.0..=1.).contains(&gain))
            && self.front[1] + self.rear[1] <= 1.
    }

    fn at(mut self, mut next: Self, t: f64) -> Self {
        // At a trill the held lower stop changes slots when the upper
        // finger lands or lifts. Pair the continuing ray by distance.
        // Blending the two different lengths would play a chirp and
        // duplicate the lower reflection at the instant of transfer.
        let continues = |one: Self, pair: Self| {
            one.rear[1] == 0.
                && pair.rear[1] > 0.
                && (one.front[0] - pair.rear[0]).abs() < (one.front[0] - pair.front[0]).abs()
        };
        if continues(self, next) {
            std::mem::swap(&mut self.front, &mut self.rear);
        } else if continues(next, self) {
            std::mem::swap(&mut next.front, &mut next.rear);
        }
        let interpolate = |[a, x]: [f64; 2], [b, y]: [f64; 2]| {
            let length = if x == 0. {
                b
            } else if y == 0. {
                a
            } else {
                a + t * (b - a)
            };
            [length, x + t * (y - x)]
        };
        Self {
            front: interpolate(self.front, next.front),
            rear: interpolate(self.rear, next.rear),
        }
    }

    fn reflect(self, wave: impl Fn(f64) -> f64) -> f64 {
        let ray = |[distance, gain]: [f64; 2]| {
            if gain == 0. {
                0.
            } else {
                -gain * wave(distance)
            }
        };
        ray(self.front) + ray(self.rear)
    }
}

#[derive(Clone)]
struct Wire {
    follower: Follower,
    flexure: Option<MovingSpan>,
    independent: Option<[MovingSpan; 2]>,
    axial: Option<[MovingSpan; 2]>,
    strips: [Strip; 2],
    last_speed: f64,
    hair_density: f64,
    hair_ea: f64,
    hair_damping: f64,
    hair_length: f64,
    z: f64,
    short: f64,
    full: f64,
    to_bridge: Path,
    from_bridge: Path,
    stop: Path,
    returns: Option<Returns>,
    tail: Path,
    tail_time: f64,
    weight: Option<Weight>,
    twist: Option<Twist>,
    rosin: [Rosin; 2],
    inner: Span,
    guide: Option<(GuideSpan, f64)>,
}

impl Wire {
    fn new(
        [length, tension, density, ei, eta, eta_b, bow_m, hz, z, q]: [f64; 10],
        [hair_ea, hair_damping, hair_length]: [f64; 3],
        afterlength: f64,
        [width, mass]: [f64; 2],
    ) -> Self {
        assert!(
            length > bow_m
                && bow_m > 0.
                && tension > 0.
                && density > 0.
                && ei >= 0.
                && eta >= 0.
                && eta_b >= 0.
        );
        let speed = (tension / density).sqrt();
        let full = length * RATE / speed;
        // Gauss stations integrate constant pressure and its first
        // two moments. Distances to BOTH outside ends shrink accordingly.
        let separation = width / 3.0_f64.sqrt();
        let near = bow_m - 0.5 * separation;
        let far = bow_m + 0.5 * separation;
        let short = near * RATE / speed;
        let path = |time| Path::new(time, speed, ei / tension, eta, eta_b, time / (2. * full));
        let to_bridge = path(short);
        let tail_time = 2. * afterlength * RATE / speed;
        let twist = (hz > 0.).then(|| {
            assert!(q > 0. && z > 0.);
            let full = RATE / hz;
            let short = full * near / length;
            let round_trip = |t| Path::new(t, 2. * length * hz, 0., 1. / q, 0., t / full);
            Twist {
                z,
                full,
                short,
                bridge: round_trip(short),
                finger: round_trip(full * (1. - far / length)),
                inner: Span::new(full * separation / (2. * length)),
            }
        });
        Self {
            follower: Follower::default(),
            flexure: None,
            independent: None,
            axial: None,
            strips: Default::default(),
            last_speed: 0.,
            hair_density: mass / (2. * hair_length),
            hair_ea: hair_ea / 2.,
            hair_damping: hair_damping / 2.,
            hair_length,
            z: tension / speed,
            short,
            full,
            from_bridge: to_bridge.clone(),
            to_bridge,
            stop: path(2. * (length - far) * RATE / speed),
            returns: None,
            // One round trip to a fixed tailpiece. The shorter segment's
            // fundamental sees a full cycle of material loss per return.
            tail: Path::new(tail_time, speed, ei / tension, eta, eta_b, 1.),
            tail_time,
            weight: None,
            twist,
            rosin: [Rosin::new(), Rosin::new()],
            inner: Span::new(separation * RATE / speed),
            guide: None,
        }
    }

    // Replace the short flexible path and its two adjoining boundary
    // layers in the draw plane only. Retain the actual tap positions for
    // twist, thermal contact and the separate normal-plane solve.
    fn bend(&mut self, row: [f64; 10], width: f64, modes: usize) {
        let [length, tension, density, ei, eta, eta_b, bow, ..] = row;
        if ei == 0. {
            return;
        }
        let speed = (tension / density).sqrt();
        let separation = width / 3.0_f64.sqrt();
        // End moment errors decay on sqrt(EI/T). Keep at least half
        // the clear guide to either support for wave propagation.
        let room = bow.min(length - bow) - separation / 2.;
        let layer = (4. * (ei / tension).sqrt()).min(room / 2.);
        let span = separation + 2. * layer;
        let flight = span * RATE / speed;
        self.short = (bow - span / 2.) * RATE / speed;
        let path = |t| Path::new(t, speed, ei / tension, eta, eta_b, t / (2. * self.full));
        self.to_bridge = path(self.short);
        self.from_bridge = self.to_bridge.clone();
        self.stop = path(2. * (self.full - self.short - flight));
        let guide = GuideSpan::new(
            [span, separation],
            [tension, density, ei],
            [eta, eta_b],
            RATE,
            modes,
        );
        self.guide = Some((guide, flight));
    }

    fn attach(&mut self, row: [f64; 10], length: f64, distance: f64, mass: f64) {
        let [_, tension, density, ei, eta, eta_b, ..] = row;
        assert!(mass > 0. && distance > 0. && distance < length);
        let speed = (tension / density).sqrt();
        let segment = |d: f64| {
            Path::new(
                d * RATE / speed,
                speed,
                ei / tension,
                eta,
                eta_b,
                d / (2. * length),
            )
        };
        self.tail_time = distance * RATE / speed;
        self.tail = segment(distance);
        let far = 2. * (length - distance);
        self.weight = Some(Weight {
            mass,
            speed: 0.,
            outward: self.tail.clone(),
            far: segment(far),
            far_time: far * RATE / speed,
        });
    }

    // Split the distal round trip into two one-way paths. A point
    // attachment divides the guide, so split only the span beyond it.
    // Called once on the resting line before any filter is evaluated.
    fn split_return(&mut self) -> Path {
        let (path, time) = match &mut self.weight {
            Some(w) => (&mut w.far, &mut w.far_time),
            None => (&mut self.tail, &mut self.tail_time),
        };
        assert!(path.fixed.get().is_none() && *time >= 4.);
        *time *= 0.5;
        path.nominal = *time;
        path.attenuation = path.attenuation.sqrt();
        path.clone()
    }

    fn send(&mut self, wave: f64, terminal: Option<(&mut Path, f64)>) {
        if let Some(w) = &mut self.weight {
            let a = w.outward.read(self.tail_time);
            let arrival = w.far.read(w.far_time);
            let b = if terminal.is_some() {
                arrival
            } else {
                -arrival
            };
            let (near, far) = w.scatter(self.z, a, b);
            self.tail.push(near);
            if let Some((outward, reflection)) = terminal {
                outward.push(far);
                w.far.push(reflection);
            } else {
                w.far.push(far);
            }
            w.outward.push(wave);
        } else if let Some((outward, reflection)) = terminal {
            outward.push(wave);
            self.tail.push(reflection);
        } else {
            self.tail.push(wave);
        }
    }

    fn immerse(&mut self, fluid: std::sync::Arc<Fluid>) {
        for path in [
            &mut self.stop,
            &mut self.from_bridge,
            &mut self.to_bridge,
            &mut self.tail,
        ] {
            path.fluid = fluid.clone();
        }
        if let Some(w) = &mut self.weight {
            w.outward.fluid = fluid.clone();
            w.far.fluid = fluid;
        }
    }

    fn outside(&self, ratio: f64, reflection: f64) -> [f64; 2] {
        let flight = self.guide.as_ref().map_or(self.inner.delay, |(_, t)| *t);
        let wave = |r| self.stop.read(2. * (self.full * r - self.short - flight));
        let back = match self.returns {
            Some(paths) => paths.reflect(wave),
            None => -reflection * wave(ratio),
        };
        [self.from_bridge.read(self.short), back]
    }

    fn bow(&mut self, control: [f64; 4], position: f64, loads: [f64; 2]) -> io::Result<[f64; 4]> {
        let speed = control[2];
        assert!(position > 0. && position < self.hair_length);
        let acceleration = (speed - self.last_speed) * RATE;
        self.last_speed = speed;
        let mut motion = [[[0.; 2]; DOF]; 2];
        let response = if let Some(strips) = &mut self.axial {
            strips.each_mut().map(|s| {
                let [v, y, _] = s.predict(position / self.hair_length, acceleration);
                [v, y]
            })
        } else {
            motion = self.strips.each_ref().map(|s| {
                s.predict(
                    [position, self.hair_length - position],
                    self.hair_ea,
                    self.hair_damping,
                    self.hair_density,
                    acceleration,
                )
            });
            motion.each_ref().map(|m| m[MID])
        };
        let port = self.tangent(control, response);
        let (force, slip) =
            tractions(port.free, loads, port.diagonal, port.cross, &mut self.rosin)?;
        for i in 0..2 {
            if let Some(strips) = &mut self.axial {
                strips[i].accept(force[i]);
            } else {
                self.strips[i].advance(motion[i], force[i]);
            }
        }
        Ok(self.finish(port, force, slip, loads))
    }

    fn tangent(
        &mut self,
        [ratio, reflection, speed, _]: [f64; 4],
        response: [[f64; 2]; 2],
    ) -> Tangent {
        assert!((0.0..=1.).contains(&reflection));
        let waves = self.outside(ratio, reflection);
        let mobility = response[0][1];
        let (mut free, mut diagonal, mut cross) = if let Some((guide, _)) = &mut self.guide {
            let (v, y, link) = guide.predict(waves);
            let slip = std::array::from_fn(|i| speed - response[i][0] - v[i]);
            (slip, [y + mobility; 2], link)
        } else {
            let inner = self.inner.incoming(waves);
            let slip = std::array::from_fn(|i| speed - response[i][0] - waves[i] - inner[i]);
            (
                slip,
                [0.5 / self.z + mobility; 2],
                self.inner.direct() * 0.5 / self.z,
            )
        };
        let mut twist = [0.; 2];
        if let Some(t) = &self.twist {
            let wave = |r| t.finger.read(t.full * r - t.short - 2. * t.inner.delay);
            twist = t.incident(match self.returns {
                Some(paths) => paths.reflect(wave),
                None => -reflection * wave(ratio),
            });
            let back = t.inner.incoming(twist);
            for i in 0..2 {
                free[i] -= twist[i] + back[i];
            }
            let [near, far, link] = t.mobility();
            diagonal[0] += near;
            diagonal[1] += far;
            cross += link;
        }
        Tangent {
            waves,
            twist,
            free,
            diagonal,
            cross,
        }
    }

    fn finish(
        &mut self,
        port: Tangent,
        force: [f64; 2],
        slip: [f64; 2],
        loads: [f64; 2],
    ) -> [f64; 4] {
        let normal = loads[0] + loads[1];
        assert!((0.0..=20.).contains(&normal));
        if let Some(t) = &mut self.twist {
            t.scatter(port.twist, force);
        }
        self.scatter(port.waves, force);
        [force[0] + force[1], slip[1], normal, slip[0]]
    }

    fn contact(&self, waves: [f64; 2], position: f64, drive: f64) -> Contact {
        let inner = self.inner.incoming(waves);
        let [a, b] = ribbon_load(1.);
        Contact {
            fraction: position / self.hair_length,
            drive,
            free: a * (waves[0] + inner[0]) + b * (waves[1] + inner[1]),
            mobility: (a * a + b * b + 2. * a * b * self.inner.direct()) / (2. * self.z),
        }
    }

    // Like fs-couple's BowContactLoad, use the same local reactions for
    // transverse scattering, friction cones and sliding heat production.
    fn press(&mut self, [ratio, reflection, _, drive]: [f64; 4], position: f64) -> [f64; 2] {
        let waves = self.outside(ratio, reflection);
        if let Some(spans) = &mut self.independent {
            // Between these stations the normal wave takes at least one
            // full step. All mutual motion is in the incoming histories.
            // Only the prescribed hand drive follows the tilt weights.
            let inner = self.inner.incoming(waves);
            let hand = ribbon_load(drive);
            let loads = std::array::from_fn(|i| {
                spans[i].press(
                    position / self.hair_length,
                    hand[i],
                    waves[i] + inner[i],
                    0.5 / self.z,
                )
            });
            self.scatter(waves, loads);
            return loads;
        }
        let normal = if drive == 0. && self.flexure.is_none() {
            // Prescribed lift. The player takes up the moving ribbon
            // and seats it at rest at the start of the next stroke.
            self.follower = Follower::default();
            0.
        } else {
            let Contact {
                fraction,
                free,
                mobility,
                ..
            } = self.contact(waves, position, drive);
            if let Some(span) = &mut self.flexure {
                span.press(fraction, drive, free, mobility)
            } else {
                let mass = 2. * self.hair_density * self.hair_length / 3.;
                self.follower
                    .advance(1. / RATE, mass, drive, free, mobility)
            }
        };
        let loads = ribbon_load(normal);
        self.scatter(waves, loads);
        loads
    }

    fn scatter(&mut self, waves: [f64; 2], force: [f64; 2]) {
        let [near, far] = if let Some((guide, _)) = &mut self.guide {
            guide.accept(waves, force)
        } else {
            self.inner.scatter(waves, force.map(|f| f / (2. * self.z)))
        };
        self.to_bridge.push(near);
        self.stop.push(far);
    }
}

// Two edges on each string. A string couples its two edges, and each
// strip of hair couples the same edge across strings. In sum/difference
// coordinates across the ribbon this mobility is two 2x2 blocks.
fn double_stop(
    ports: [Tangent; 2],
    loads: [[f64; 2]; 2],
    link: f64,
    films: [&mut [Rosin; 2]; 2],
) -> io::Result<[([f64; 2], [f64; 2]); 2]> {
    let mut inverse = [[0.; 4]; 4];
    for sign in [1., -1.] {
        let [a, b] = ports.map(|p| p.diagonal[0] + sign * p.cross);
        let det = a * b - link * link;
        assert!(a > 0. && b > 0. && det > 0.);
        let block = [[b, -link], [-link, a]];
        for (i, row) in inverse.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                let parity = if i % 2 == j % 2 { 1. } else { sign };
                *value += 0.5 * parity * block[i / 2][j / 2] / det;
            }
        }
    }
    // The reflected short path reduces the near-edge mobility more
    // than the far edge's. Add the two nonnegative differences to
    // the parity solution by successive Sherman-Morrison updates.
    for (k, port) in ports.iter().enumerate() {
        let difference = port.diagonal[1] - port.diagonal[0];
        if difference != 0. {
            let row = inverse[2 * k + 1];
            let gain = difference / (1. + difference * row[2 * k + 1]);
            for i in 0..4 {
                for j in 0..4 {
                    inverse[i][j] -= gain * row[i] * row[j];
                }
            }
        }
    }
    let bound =
        std::array::from_fn::<_, 4, _>(|i| loads[i / 2][i % 2] * films[i / 2][i % 2].strength());
    let free = std::array::from_fn::<_, 4, _>(|i| ports[i / 2].free[i % 2]);
    let mut slip = [0.; 4];
    let mut f = [0.; 4];
    for _ in 0..2048 {
        // F = inverse * (free - slip). Eliminate the other three
        // forces at fixed neighbouring slip as in tractions().
        for i in 0..4 {
            let z = inverse[i][i];
            let mut delta = free[i];
            for j in 0..4 {
                if j != i {
                    delta += inverse[i][j] / z * (free[j] - slip[j]);
                }
            }
            (f[i], slip[i]) = contact(delta, bound[i], 0.5 * z, &mut films[i / 2][i % 2].sliding);
        }
        if (0..4).all(|i| {
            let p = ports[i / 2];
            (free[i] - slip[i] - p.diagonal[i % 2] * f[i] - p.cross * f[i ^ 1] - link * f[i ^ 2])
                .abs()
                < 1e-10
        }) {
            for i in 0..4 {
                assert!(f[i] * slip[i] >= -1e-13);
                films[i / 2][i % 2].heat(loads[i / 2][i % 2], f[i], slip[i]);
            }
            return Ok([
                ([f[0], f[1]], [slip[0], slip[1]]),
                ([f[2], f[3]], [slip[2], slip[3]]),
            ]);
        }
    }
    Err(io::Error::other(format!(
        "double stop imbalance {free:?} {slip:?} {f:?} {bound:?} {link}"
    )))
}

#[derive(Clone)]
struct SharedBow {
    normal: BowStrip,
    board: bool,
    far: Option<BowStrip>,
    offsets: [f64; 4],
    axial: Option<[MovingSpan; 2]>,
    last_speed: f64,
}

// Each strip spans all the strings. It can lose the departing string
// while its neighbour is still compressed against both strings.
#[derive(Clone)]
struct BowStrip {
    span: MovingSpan,
    roll: [f64; 3],
    pivot_steps: Option<u32>,
    previous_drive: [f64; 4],
    cut_at_zero: bool,
    bearing: [bool; 4],
    roll_steps: u32,
    follow_steps: u32,
}

impl SharedBow {
    fn press(&mut self, wires: &mut [Wire], row: [[f64; 4]; 4], x: f64) -> [[f64; 2]; 4] {
        // Normal reaction on a stopped string seats it on the fingerboard.
        // A resistive finger alone admits steady velocity under a constant
        // normal load, leaving the hair behind during a long slur. The hard
        // seat constrains normal velocity only, never the transverse draw.
        let waves = std::array::from_fn::<_, 4, _>(|i| {
            wires[i].outside(row[i][0], if self.board { 1. } else { row[i][1] })
        });
        let reactions = if let Some(far) = &mut self.far {
            // A full transit step separates the two stations on each
            // string. The other station enters through the wave history.
            let inner = std::array::from_fn::<_, 4, _>(|i| wires[i].inner.incoming(waves[i]));
            let ports = |k: usize| {
                std::array::from_fn(|i| Contact {
                    fraction: (x + self.offsets[i]) / wires[i].hair_length,
                    drive: row[i][3],
                    free: waves[i][k] + inner[i][k],
                    mobility: 0.5 / wires[i].z,
                })
            };
            let [a, b] = ribbon_load(1.);
            let left = self.normal.press(ports(0), a);
            let right = far.press(ports(1), b);
            std::array::from_fn(|i| [left[i], right[i]])
        } else {
            let ports =
                std::array::from_fn(|i| wires[i].contact(waves[i], x + self.offsets[i], row[i][3]));
            self.normal.press(ports, 1.).map(ribbon_load)
        };
        for i in 0..4 {
            wires[i].scatter(waves[i], reactions[i]);
        }
        reactions
    }
}

impl BowStrip {
    fn press(&mut self, mut ports: [Contact; 4], hand_share: f64) -> [f64; 4] {
        // Keep the unloaded neighbour only through the first loss of
        // compression. A retake, a full lift or a new pair clears it.
        let mut driven = (0..4).filter(|&i| ports[i].drive > 0.);
        let pair = (driven.next(), driven.next());
        let departing = match pair {
            (Some(i), None) if !self.cut_at_zero && self.previous_drive[i] > 0. => {
                (0..4).find(|&j| i.abs_diff(j) == 1 && self.bearing[j])
            }
            _ => None,
        };
        // The player's pressure share follows the roll across the bridge.
        // In the rotating frame the two strings have opposite normal
        // velocities. A lifted bow or a held double stop adds no motion.
        for i in 0..3 {
            let j = i + 1;
            let before = self.previous_drive[i] + self.previous_drive[j];
            let paired = ports[i].drive > 0. && ports[j].drive > 0.;
            let finishing = (departing == Some(i) && ports[j].drive > 0.)
                || (departing == Some(j) && ports[i].drive > 0.);
            // A strip lying across both supports can redistribute force
            // without rotating. Do not prescribe a second displacement
            // from the changing force ratio in that case.
            if self.pivot_steps.is_none() && before > 0. && (paired || finishing) {
                let share = ports[j].drive / (ports[i].drive + ports[j].drive);
                let speed = self.roll[i] * RATE * (share - self.previous_drive[j] / before);
                ports[i].free += speed;
                ports[j].free -= speed;
            }
        }
        // If the outgoing string is still compressed at the end of the
        // gesture, pivot about the incoming support until separation.
        // A pressure-driven roll repeats the observed transfer duration.
        // For a seated pair use the player's crossing time instead, since
        // both supports may carry weight for an arbitrarily long time.
        if let (Some(i), Some(j)) = pair {
            if self.previous_drive[i] == 0. || self.previous_drive[j] == 0. {
                self.roll_steps = 0;
            }
            self.roll_steps += 1;
            self.follow_steps = 0;
        } else if let (Some(i), Some(j)) = (pair.0, departing) {
            let steps = self.pivot_steps.unwrap_or(self.roll_steps + 1);
            if self.previous_drive[j] == 0. && self.follow_steps < steps {
                let step = PI / f64::from(steps);
                let angle = step * f64::from(self.follow_steps);
                // From the common secant to the remaining tangent is
                // half the tangent-to-tangent angle, at full spacing.
                let arm = self.roll[i.min(j)] * if self.pivot_steps.is_some() { 0.5 } else { 1. };
                ports[j].free += arm * RATE * (angle.cos() - (angle + step).cos());
                self.follow_steps += 1;
            }
        }
        self.previous_drive = ports.map(|p| p.drive);
        // Compute the roll from the same full hand motion on both strips.
        // Tilt apportions the imposed load only. Reactions are unilateral.
        for p in &mut ports {
            p.drive *= hand_share;
        }
        let reactions = self.span.press_unloading(ports, departing);
        self.bearing = reactions.map(|n| n > 0.);
        reactions
    }
}

impl SharedBow {
    fn draw(
        &mut self,
        wires: &mut [Wire],
        row: [[f64; 4]; 4],
        x: f64,
        loads: [[f64; 2]; 4],
    ) -> io::Result<[[f64; 4]; 4]> {
        let strips = self.axial.as_mut().unwrap();
        let speed = row[0][2];
        assert!(row.iter().all(|r| r[2] == speed));
        let acceleration = (speed - self.last_speed) * RATE;
        self.last_speed = speed;
        let mut contact = (0..4).filter(|&i| loads[i] != [0.; 2]);
        let first = contact.next();
        let second = contact.next();
        let mut response = [[[0.; 2]; 2]; 4];
        let mut link = 0.;
        let fraction = |i: usize| (x + self.offsets[i]) / wires[i].hair_length;
        for (k, strip) in strips.iter_mut().enumerate() {
            // During lift only the support acceleration drives the strip.
            let [v, y, _] = strip.predict(first.map_or(0.5, fraction), acceleration);
            if let Some(i) = first {
                response[i][k] = [v, y];
            }
            if let Some(j) = second {
                let ([v, y, _], cross) = strip.second(fraction(j));
                response[j][k] = [v, y];
                link = cross;
            }
        }
        let ports = std::array::from_fn::<_, 4, _>(|i| wires[i].tangent(row[i], response[i]));
        let mut result = [([0.; 2], [0.; 2]); 4];
        if let (Some(i), Some(j)) = (first, second) {
            let (left, right) = wires.split_at_mut(j);
            [result[i], result[j]] = double_stop(
                [ports[i], ports[j]],
                [loads[i], loads[j]],
                link,
                [&mut left[i].rosin, &mut right[0].rosin],
            )?;
        }
        for (i, p) in ports.iter().enumerate() {
            if second.is_none() || loads[i] == [0.; 2] {
                result[i] = tractions(p.free, loads[i], p.diagonal, p.cross, &mut wires[i].rosin)?;
            }
        }
        for (k, strip) in strips.iter_mut().enumerate() {
            let force = first.map_or(0., |i| result[i].0[k]);
            if let Some(j) = second {
                strip.accept_pair(force, result[j].0[k]);
            } else {
                strip.accept(force);
            }
        }
        Ok(std::array::from_fn(|i| {
            wires[i].finish(ports[i], result[i].0, result[i].1, loads[i])
        }))
    }
}

const PORTS: usize = 8;
type Ports = [f64; PORTS];

fn dot(a: Ports, b: Ports) -> f64 {
    (0..PORTS).map(|i| a[i] * b[i]).sum()
}

// Unit-mass coordinates. The same signed port shapes map forces into
// this coordinate and its velocity back to all connected guides.
#[derive(Clone)]
struct Mode {
    shape: Ports,
    loss: f64,
    sum_square: f64,
    b: f64,
    a1: f64,
    a2: f64,
    s1: f64,
    s2: f64,
}
impl Mode {
    fn new(omega: f64, loss: f64, shape: Ports) -> Self {
        assert!((0.0..PI * RATE).contains(&omega) && omega > 0. && loss >= 0.);
        assert!(shape.iter().all(|v| v.is_finite()) && loss.is_finite());
        // Prewarped bilinear discretization of s/(s² + loss s + omega²).
        let (sin, cos) = Self::phase(omega / RATE);
        let alpha = sin * loss / (2. * omega);
        Self {
            shape,
            loss,
            sum_square: 0.,
            b: if loss == 0. {
                sin / (2. * omega)
            } else {
                alpha / (loss * (1. + alpha))
            },
            a1: 2. * cos / (1. + alpha),
            a2: (alpha - 1.) / (1. + alpha),
            s1: 0.,
            s2: 0.,
        }
    }
    // Keep the paired evaluation used by the damped bridge. Separate
    // sin and cos calls can change an ulp of a pole on Apple Silicon.
    // Inlining across the lossless branch can separate them again.
    #[inline(never)]
    fn phase(w: f64) -> (f64, f64) {
        w.sin_cos()
    }
    fn accept(&mut self, force: f64) -> f64 {
        let x = self.b * force;
        let velocity = x + self.s1;
        self.sum_square += velocity * velocity;
        self.s1 = self.a1 * velocity + self.s2;
        self.s2 = self.a2 * velocity - x;
        velocity
    }
}

#[derive(Clone)]
struct Body {
    modes: Vec<Mode>,
    history: Ports,
    lower: [Ports; PORTS],
}

impl Body {
    fn new(modes: Vec<Mode>, impedance: Ports) -> Self {
        // F = Z (incoming - v), v = history + B F. Z is the sum at
        // this port. Factor Z^-1 + B once, positive definite
        // even when the retained modes span fewer than eight ports.
        let mut lower = [[0.; PORTS]; PORTS];
        for i in 0..PORTS {
            for j in 0..=i {
                let mut a = if i == j { 1. / impedance[i] } else { 0. };
                for m in &modes {
                    a += m.b * m.shape[i] * m.shape[j];
                }
                a -= dot(lower[i], lower[j]);
                lower[i][j] = if i == j { a.sqrt() } else { a / lower[j][j] };
            }
            assert!(lower[i][i].is_finite() && lower[i][i] > 0.);
        }
        Self {
            modes,
            history: [0.; PORTS],
            lower,
        }
    }

    fn step(&mut self, incoming: Ports) -> (Ports, Ports) {
        let mut force = [0.; PORTS];
        for i in 0..PORTS {
            force[i] =
                (incoming[i] - self.history[i] - dot(self.lower[i], force)) / self.lower[i][i];
        }
        for i in (0..PORTS).rev() {
            for j in i + 1..PORTS {
                force[i] -= self.lower[j][i] * force[j];
            }
            force[i] /= self.lower[i][i];
        }
        let mut velocity = [0.; PORTS];
        self.history = [0.; PORTS];
        for m in &mut self.modes {
            let speed = m.accept(dot(m.shape, force));
            for (i, &c) in m.shape.iter().enumerate() {
                velocity[i] += c * speed;
                self.history[i] += c * m.s1;
            }
        }
        (force, velocity)
    }

    fn dissipated(&self) -> f64 {
        self.modes
            .iter()
            .map(|m| m.loss * m.sum_square / RATE)
            .sum()
    }
}

type Gesture = (f64, [[f64; 4]; 4]);

// Distal end of a bank of guides. Each port terminates ONE span, so
// F = Z (2a-v), unlike the bridge where F = 2Z (a_left+a_right-v).
// The returning velocity wave is b = v-a. Hence F v = Z (a²-b²).
#[derive(Clone)]
struct Terminal {
    response: Body,
    outward: Vec<Path>,
    work: f64,
}

impl Terminal {
    fn new(strings: &mut [Wire; PORTS], modes: Vec<Mode>) -> Self {
        let response = Body::new(modes, strings.each_ref().map(|w| w.z));
        let outward = strings.iter_mut().map(Wire::split_return).collect();
        Self {
            response,
            outward,
            work: 0.,
        }
    }

    fn reflect(&mut self) -> (Ports, Ports, Ports) {
        let a: Ports = std::array::from_fn(|i| {
            let p = &self.outward[i];
            p.read(p.nominal)
        });
        let (f, v) = self.response.step(a.map(|x| 2. * x));
        self.work += dot(f, v) / RATE;
        (std::array::from_fn(|i| v[i] - a[i]), f, v)
    }
}

#[derive(Clone)]
struct Supports {
    bridge: Body,
    terminal: Option<Terminal>,
    fingers: Option<std::rc::Rc<[[Returns; 4]]>>,
    frame: usize,
}

// The player feels the slip of the hair. A single short release at the
// same point of each wave round trip has a circular mean near unity.
// Two equally strong, opposite releases cancel. No mic or pitch input.
#[derive(Default)]
struct Grip {
    phase: f64,
    moment: [f64; 2],
    travel: f64,
    previous: Option<f64>,
    weakest: Option<f64>,
    samples: usize,
    deficit: f64,
}

const MIN_LOCK: f64 = 0.5;

impl Grip {
    fn observe(&mut self, transit: f64, slip: f64) {
        self.phase += 1. / transit;
        self.samples += 1;
        let (s, c) = (2. * PI * self.phase).sin_cos();
        self.moment[0] += slip.abs() * c;
        self.moment[1] += slip.abs() * s;
        self.travel += slip.abs();
        if self.phase >= 6. {
            let lock = self.moment[0].hypot(self.moment[1]) / self.travel.max(f64::MIN_POSITIVE);
            // Ignore an isolated transient (attack, finger change or lift).
            if let Some(old) = self.previous {
                let pair = old.max(lock);
                self.weakest = Some(self.weakest.unwrap_or(pair).min(pair));
                // Charge the current window once, only if both failed.
                // Six trips last longer on a low string than a high one.
                self.deficit += self.samples as f64 * (MIN_LOCK - pair).max(0.);
            }
            self.samples = 0;
            self.previous = Some(lock);
            self.moment = [0.; 2];
            self.travel = 0.;
            self.phase -= 6.;
        }
    }
}

fn main() -> io::Result<()> {
    let mut args = env::args().skip(1).peekable();
    let input = File::open(args.next().expect("control file"))?;
    let mut out = BufWriter::new(File::create_new(args.next().expect("probe file"))?);
    let mut bytes = Vec::new();
    input.take((160 << 20) + 1).read_to_end(&mut bytes)?;
    assert!(bytes.len() <= 160 << 20, "oversized control file");
    let mut values = bytes
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()));
    let mut read = || values.next().expect("truncated controls");
    let count = read() as usize;
    let n = read() as usize;
    assert!((1..=1_200_000).contains(&count) && (1..=1025).contains(&n));
    let extra_start = 8 * (6 + 40 + (2 + PORTS) * n + (count + 1) * 17);
    let standard = extra_start + 8 * (2 + 4 * HISTORY);
    // After fluid loading, solid wires can supply four shielded surface
    // effusivities in C G D treble order. Original strings use Table I.
    assert!(bytes.len() >= standard && (bytes.len() - standard).is_multiple_of(8));
    let hair = [read(), read(), read()];
    assert!(hair.iter().all(|&v| v > 0.));
    let afterlength = read();
    assert!(afterlength > 0.);
    let rows: [[f64; 10]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| read()));
    let mut extra = bytes[extra_start..]
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()));
    let ribbon = [extra.next().unwrap(), extra.next().unwrap()];
    assert!(ribbon[0] > 0. && ribbon[0] < 0.04 && ribbon[1] > 0. && ribbon[1] < 0.1);
    let mut strings: [Wire; PORTS] = std::array::from_fn(|i| {
        let mut row = rows[i % 4];
        if i >= 4 {
            row[7] = 0.; // no applied torque from a radial load
        }
        Wire::new(row, hair, afterlength, ribbon)
    });
    if let Some(index) = args.next_if(|s| !s.starts_with("--")) {
        let i = index.parse::<usize>().expect("string index");
        let distance = args.next().unwrap().parse().expect("bridge distance (m)");
        let mass = args.next().unwrap().parse().expect("mass (kg)");
        strings[i].attach(rows[i], afterlength, distance, mass);
        strings[4 + i].attach(rows[i], afterlength, distance, mass);
    }
    let modes = (0..n)
        .map(|_| {
            let (omega, loss) = (read(), read());
            assert!(loss > 0.);
            Mode::new(omega, loss, std::array::from_fn(|_| read()))
        })
        .collect();
    let bridge = Body::new(modes, strings.each_ref().map(|s| 2. * s.z));
    if args.next_if(|s| s == "--bend-guide").is_some() {
        let count = args.next().unwrap().parse().expect("number of guide modes");
        for i in 0..4 {
            strings[i].bend(rows[i], ribbon[0], count);
        }
    }
    let short_spans = args.next_if(|s| s == "--short-spans").is_some();
    for i in 0..4 {
        let fluid = std::sync::Arc::new(std::array::from_fn(|_| {
            let (r, x) = (extra.next().unwrap(), extra.next().unwrap());
            assert!(r >= 0. && x >= 0. && (r + x).is_finite());
            (r, x)
        }));
        strings[i].immerse(fluid.clone());
        strings[i + 4].immerse(fluid);
        if short_spans {
            // Each polarization has a reciprocal pair of fixed paths.
            // The guide can shorten one pair without changing the other.
            for k in [i, i + 4] {
                let wire = &mut strings[k];
                let path = &wire.to_bridge;
                if path.medium.bend > 0. && path.nominal <= 32. {
                    let h = path
                        .medium
                        .short_span(path.nominal, &path.fluid, RATE)
                        .map_err(|e| {
                            io::Error::other(format!("path {k} ({} steps): {e}", path.nominal))
                        })?;
                    path.fixed.set(h.clone()).unwrap();
                    wire.from_bridge.fixed.set(h).unwrap();
                }
            }
        }
    }
    // Same row layout as the bridge. An empty bank is the clamped
    // comparison on exactly the same two one-way propagation paths.
    let terminal = if args.next_if(|arg| arg == "--termination").is_some() {
        const SIZE: usize = 8 * (PORTS + 2);
        let mut rows = Vec::new();
        File::open(args.next().expect("mode file"))?
            .take((SIZE * 256 + 1) as u64)
            .read_to_end(&mut rows)?;
        if !rows.len().is_multiple_of(SIZE) {
            return Err(io::Error::other("invalid terminal mode bank"));
        }
        let modes = rows
            .chunks_exact(SIZE)
            .map(|row| {
                let value =
                    |i: usize| f64::from_le_bytes(row[8 * i..8 * i + 8].try_into().unwrap());
                Mode::new(value(0), value(1), std::array::from_fn(|i| value(i + 2)))
            })
            .collect();
        Some(Terminal::new(&mut strings, modes))
    } else {
        None
    };
    let fingers = if args.next_if(|arg| arg == "--fingers").is_some() {
        let file = File::open(args.next().expect("finger contact file"))?;
        if file.metadata()?.len() != ((count + 1) * 4 * 4 * 8) as u64 {
            return Err(io::Error::other("incomplete finger history"));
        }
        let mut file = io::BufReader::new(file);
        let mut frames = Vec::with_capacity(count + 1);
        for _ in 0..=count {
            let mut bytes = [0; 128];
            file.read_exact(&mut bytes)?;
            let value = |j: usize| f64::from_le_bytes(bytes[8 * j..8 * j + 8].try_into().unwrap());
            let paths: [Returns; 4] = std::array::from_fn(|j| Returns {
                front: [value(4 * j), value(4 * j + 1)],
                rear: [value(4 * j + 2), value(4 * j + 3)],
            });
            if !paths.iter().all(|p| p.valid()) {
                return Err(io::Error::other("invalid finger return"));
            }
            frames.push(paths);
        }
        Some(frames.into())
    } else {
        None
    };
    let mut body = Supports {
        bridge,
        terminal,
        fingers,
        frame: 0,
    };
    // Optional blocks: four effusivities, then six mechanical parameters
    // with an optional transverse strip count (absent means one).
    // Old controls (no mechanical block) retain both original laws for A/B.
    assert!(matches!(extra.len(), 0 | 4 | 6 | 7 | 10 | 11));
    if matches!(extra.len(), 4 | 10 | 11) {
        for wire in &mut strings[..4] {
            let e = extra.next().unwrap();
            assert!(e.is_finite() && e > 0.);
            for film in &mut wire.rosin {
                film.string = e;
            }
        }
    }
    let mut shared = None;
    if extra.len() >= 6 {
        let [mass, tension, ei, qt, n, qa] = std::array::from_fn(|_| extra.next().unwrap());
        let count = extra.next().unwrap_or(1.);
        assert!(count == 1. || count == 2.);
        assert!(tension > 0. && (1.0..=256.).contains(&n) && n.fract() == 0.);
        // Unbonded fibres share mass, tension and bending rigidity in
        // proportion to the number of hairs. No parallel-axis term.
        let normal = MovingSpan::new(
            RATE,
            hair[2],
            mass / count,
            tension / count,
            ei / count,
            qt,
            n as usize,
        );
        let axial = MovingSpan::new(RATE, hair[2], ribbon[1] / 2., hair[0] / 2., 0., qa, 8);
        if count == 2. {
            for wire in &strings[4..] {
                assert_eq!(wire.inner.direct(), 0., "unresolved normal transit");
            }
        }
        if let Some(kind) = args.next_if(|a| a == "--shared-bow" || a == "--shared-normal") {
            let offsets = std::array::from_fn(|_| args.next().unwrap().parse::<f64>().unwrap());
            assert!(offsets.iter().all(|x| x.abs() < hair[2]));
            assert!(offsets.windows(2).all(|x| x[0] > x[1]));
            let pivot_steps = if args.next_if(|a| a == "--pivot-clear").is_some() {
                let steps = args
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                    .map(|t| (t * RATE).round())
                    .filter(|s| (1.0..=f64::from(u32::MAX)).contains(s))
                    .ok_or_else(|| io::Error::other("unresolved pivot duration (seconds)"))?;
                Some(steps as u32)
            } else {
                None
            };
            let roll = if pivot_steps.is_some() || args.next_if(|a| a == "--roll").is_some() {
                std::array::from_fn(|_| args.next().unwrap().parse::<f64>().unwrap())
            } else {
                [0.; 3]
            };
            assert!(roll.iter().all(|x| x.is_finite() && *x >= 0.));
            let strip = BowStrip {
                span: normal,
                roll,
                pivot_steps,
                previous_drive: [0.; 4],
                cut_at_zero: args.next_if(|a| a == "--cut-at-zero").is_some(),
                bearing: [false; 4],
                roll_steps: 0,
                follow_steps: 0,
            };
            shared = Some(SharedBow {
                board: args.next_if(|a| a == "--board").is_some(),
                far: (count == 2.).then(|| strip.clone()),
                normal: strip,
                offsets,
                axial: (kind == "--shared-bow").then(|| [axial.clone(), axial.clone()]),
                last_speed: 0.,
            });
        } else {
            for wire in &mut strings[4..] {
                if count == 2. {
                    wire.independent = Some([normal.clone(), normal.clone()]);
                } else {
                    wire.flexure = Some(normal.clone());
                }
            }
        }
        if shared.as_ref().is_none_or(|bow| bow.axial.is_none()) {
            for wire in &mut strings[..4] {
                wire.axial = Some([axial.clone(), axial.clone()]);
            }
        }
    }
    let controls: Vec<Gesture> = (0..=count)
        .map(|_| {
            (
                read(),
                std::array::from_fn::<_, 4, _>(|_| std::array::from_fn::<_, 4, _>(|_| read())),
            )
        })
        .collect();
    let mut contacts = if args.next_if(|a| a == "--contact-loads").is_some() {
        let path = args.next().expect("contact probe file");
        let edges = if args.next_if(|a| a == "--edge-states").is_some() {
            let path = args.next().expect("edge history file");
            Some(BufWriter::new(File::create_new(path)?))
        } else {
            None
        };
        assert!(args.next().is_none());
        Some(ContactHistory {
            loads: BufWriter::new(File::create_new(path)?),
            edges,
        })
    } else if let Some(option) = args.next() {
        let loads = match option.as_str() {
            "--rehearse" => None,
            "--rehearse-recovery" if body.fingers.is_some() => {
                let path = args
                    .next()
                    .ok_or_else(|| io::Error::other("missing grip loads"))?;
                Some(grip_trials(File::open(path)?, &controls)?)
            }
            _ => return Err(io::Error::other("invalid bow rehearsal or missing fingers")),
        };
        assert!(args.next().is_none());
        rehearse(
            &controls,
            strings.to_vec(),
            body,
            shared,
            loads.as_deref(),
            &mut out,
        )?;
        return out.flush();
    } else {
        None
    };
    let work = play(
        &controls,
        1.,
        &mut strings,
        &mut body,
        shared.as_mut(),
        Some(&mut out),
        contacts.as_mut(),
    )?
    .0;
    if let Some(mut history) = contacts {
        history.loads.flush()?;
        if let Some(ref mut edges) = history.edges {
            edges.flush()?;
        }
    }
    // For each prewarped midpoint mode the excess of input work over
    // dissipation is nonnegative stored energy (scaled by its time warp).
    if let Some(t) = body.terminal {
        let loss = t.response.dissipated();
        assert!(loss <= t.work + 1e-9 * t.work.abs().max(1.));
        eprintln!("terminal work {:.9} J, loss {loss:.9} J", t.work);
    }
    let loss = body.bridge.dissipated();
    assert!(loss <= work + 1e-9 * work.abs().max(1.));
    eprintln!("shell work {work:.9} J, solid + diagonal radiation loss {loss:.9} J");
    out.flush()
}

const EFFORT: [f64; 5] = [1., 1.125, 0.875, 1.25, 0.75];

// Nonlinear grip: multiplying the muscle request need not multiply the
// force delivered to the hair. The nominal trial is already in controls.
fn grip_trials(file: impl Read, controls: &[Gesture]) -> io::Result<Vec<Vec<[f64; 4]>>> {
    let mut input = io::BufReader::new(file);
    let mut value = || {
        let mut bytes = [0; 8];
        input.read_exact(&mut bytes)?;
        Ok::<_, io::Error>(f64::from_le_bytes(bytes))
    };
    let mut trials = Vec::new();
    for &factor in &EFFORT[1..] {
        if value()? != factor {
            return Err(io::Error::other("wrong grip effort"));
        }
        let mut loads = Vec::with_capacity(controls.len());
        for (_, row) in controls {
            let mut forces = [0.; 4];
            for (force, gesture) in forces.iter_mut().zip(row) {
                *force = value()?;
                if !force.is_finite() || *force < 0. || (*force > 0. && gesture[3] == 0.) {
                    return Err(io::Error::other("invalid grip force or lift"));
                }
            }
            loads.push(forces);
        }
        trials.push(loads);
    }
    if input.read(&mut [0])? != 0 {
        return Err(io::Error::other("excess grip data"));
    }
    Ok(trials)
}

// Rehearse from a common physical state only at a bow lift. Keep the
// nominal gesture unless consecutive windows lose single-slip motion.
// Emit *only* hand loads. Playback starts afresh and never splices states.
fn rehearse(
    controls: &[Gesture],
    mut strings: Vec<Wire>,
    mut body: Supports,
    mut shared: Option<SharedBow>,
    loads: Option<&[Vec<[f64; 4]>]>,
    out: &mut impl Write,
) -> io::Result<()> {
    let mut begin = 0;
    let mut changes = 0;
    let mut attempts = 0;
    out.write_all(&1_f64.to_le_bytes())?;
    for end in 1..controls.len() {
        if end + 1 < controls.len()
            && (controls[end].1.iter().any(|c| c[3] > 0.)
                || controls[end - 1].1.iter().all(|c| c[3] == 0.))
        {
            continue;
        }
        let mut best = None;
        let mut score = f64::NEG_INFINITY;
        let mut gesture = controls[begin..=end].to_vec();
        for (i, factor) in EFFORT.into_iter().enumerate() {
            let mut trial = strings.clone();
            let mut shell = body.clone();
            let mut bow = shared.clone();
            let mut scale = factor;
            if let Some(loads) = loads
                && i > 0
            {
                for ((_, row), forces) in gesture.iter_mut().zip(&loads[i - 1][begin..=end]) {
                    for (wire, &force) in row.iter_mut().zip(forces) {
                        wire[3] = force;
                    }
                }
                scale = 1.;
            }
            let (_, lock, deficit) = play(
                &gesture,
                scale,
                &mut trial,
                &mut shell,
                bow.as_mut(),
                None,
                None,
            )?;
            attempts += 1;
            // Still stop at the first acceptable stroke. If none passes,
            // prefer a grip that recovers over sustained multiple slips.
            let quality = if loads.is_some() { -deficit } else { lock };
            if quality > score {
                best = Some((factor, trial, shell, bow));
                score = quality;
            }
            if lock >= MIN_LOCK {
                break;
            }
        }
        let (factor, trial, shell, bow) = best.unwrap();
        changes += usize::from(factor != 1.);
        strings = trial;
        body = shell;
        shared = bow;
        for _ in begin..end {
            out.write_all(&factor.to_le_bytes())?;
        }
        begin = end;
    }
    eprintln!("Rehearsal: {attempts} physical trials, {changes} pressure changes");
    Ok(())
}

struct ContactHistory {
    loads: BufWriter<File>,
    edges: Option<BufWriter<File>>,
}

// Label the exact two contact regimes before any f32 conversion or
// decimation. A released edge may move with nonzero relative velocity.
fn edge_tag(k: usize, loads: [f64; 2], slips: [f64; 2]) -> u8 {
    let state = |i: usize| {
        if loads[i] == 0. {
            0
        } else {
            1 + u8::from(slips[i] != 0.)
        }
    };
    ((1 + k as u8) << 4) | state(0) | (state(1) << 2)
}

fn play(
    controls: &[Gesture],
    factor: f64,
    strings: &mut [Wire],
    body: &mut Supports,
    mut shared: Option<&mut SharedBow>,
    mut out: Option<&mut BufWriter<File>>,
    mut contacts: Option<&mut ContactHistory>,
) -> io::Result<(f64, f64, f64)> {
    let split =
        strings[4].independent.is_some() || shared.as_ref().is_some_and(|b| b.far.is_some());
    // When running without a shared modal span or per-wire flexure, use ONE
    // shared translational+rotational inertial follower across all four strings
    // so overlapping crossings never duplicate body momentum.
    let mut shared_follower =
        if shared.is_none() && strings[4].flexure.is_none() && strings[4].independent.is_none() {
            let mass = 2. * strings[4].hair_density * strings[4].hair_length / 3.;
            let inertia = mass * strings[4].hair_length * strings[4].hair_length / 12.;
            Some(SharedFollower::new(
                mass,
                inertia,
                [0.024, 0.008, -0.008, -0.024],
            ))
        } else {
            None
        };
    let mut grips: [Grip; 4] = Default::default();
    let mut lock = 1_f64;
    let mut deficit = 0.;
    let mut unloading = [0_u32; 4];
    let mut longest = 0;
    let mut adjusted = controls.iter().map(|&(x, mut row)| {
        for c in &mut row {
            c[3] *= factor;
        }
        (x, row)
    });
    let (mut x, mut start) = adjusted.next().unwrap();
    let mut work = 0.;
    for (next, end) in adjusted {
        for step in 0..BLOCK {
            let t = step as f64 / BLOCK as f64;
            let mut row = [0.0_f64; 3 + 2 * PORTS + 4 + 4 + 2];
            let incoming: Ports =
                std::array::from_fn(|i| strings[i].to_bridge.read(strings[i].short));
            let tail: Ports = std::array::from_fn(|i| {
                let s = &strings[i];
                let wave = s.tail.read(s.tail_time);
                if s.weight.is_some() || body.terminal.is_some() {
                    wave
                } else {
                    -wave
                }
            });
            let reflection = body.terminal.as_mut().map(Terminal::reflect);
            let (loads, bridge) = body
                .bridge
                .step(std::array::from_fn(|i| incoming[i] + tail[i]));
            work += dot(loads, bridge) / RATE;
            let mut largest = 0.;
            let mut tag = 0;
            // Condense the four normal ports before evaluating slip.
            let position = x + t * (next - x);
            let controls = std::array::from_fn(|k| {
                std::array::from_fn(|j| start[k][j] + t * (end[k][j] - start[k][j]))
            });
            if let Some(fingers) = body.fingers.as_ref() {
                for k in 0..4 {
                    let paths = fingers[body.frame][k].at(fingers[body.frame + 1][k], t);
                    strings[k].returns = Some(paths);
                    // Normal support is rigid once seated on the board.
                    let mut normal = paths;
                    if shared.as_ref().is_some_and(|b| b.board) {
                        if normal.rear[1] == 0. {
                            normal.front[1] = 1.;
                        } else if normal.front[1] == 0. {
                            normal.rear[1] = 1.;
                        }
                    }
                    strings[k + 4].returns = Some(normal);
                }
            }
            let reactions = match shared.as_deref_mut() {
                Some(bow) => bow.press(&mut strings[4..], controls, position),
                None => {
                    if let Some(follower) = shared_follower.as_mut() {
                        let waves = std::array::from_fn::<_, 4, _>(|k| {
                            strings[4 + k].outside(controls[k][0], controls[k][1])
                        });
                        let ports = std::array::from_fn::<_, 4, _>(|k| {
                            strings[4 + k].contact(waves[k], position, controls[k][3])
                        });
                        let normals = follower.advance(
                            1. / RATE,
                            ports.map(|p| p.drive),
                            ports.map(|p| p.free),
                            ports.map(|p| p.mobility),
                        );
                        let loads = normals.map(ribbon_load);
                        for k in 0..4 {
                            strings[4 + k].scatter(waves[k], loads[k]);
                        }
                        loads
                    } else {
                        std::array::from_fn(|k| strings[4 + k].press(controls[k], position))
                    }
                }
            };
            // Sample the solved reactions on the display clock, including
            // any string still bearing after its hand drive reached zero.
            if step % 16 == 0
                && let Some(writer) = contacts.as_mut()
            {
                for [near, far] in reactions {
                    writer
                        .loads
                        .write_all(&((near + far) as f32).to_le_bytes())?;
                }
            }
            let draw = match shared.as_deref_mut() {
                Some(bow) if bow.axial.is_some() => {
                    Some(bow.draw(&mut strings[..4], controls, position, reactions)?)
                }
                _ => None,
            };
            for index in 0..PORTS {
                let i = (index + 4) % PORTS;
                let s = &mut strings[i];
                let k = i % 4;
                let control = controls[k];
                if i < 4 {
                    let [force, slip, load, near_slip] = match &draw {
                        Some(result) => result[k],
                        None => s.bow(control, position, reactions[k])?,
                    };
                    if load > 0. && control[3] == 0. {
                        unloading[k] += 1;
                        longest = longest.max(unloading[k]);
                    } else {
                        unloading[k] = 0;
                    }
                    if out.is_none() {
                        if start[k][3] > 0. || end[k][3] > 0. || load > 0. {
                            let [near, far] = reactions[k];
                            let travel = near * near_slip.abs() + far * slip.abs();
                            grips[k].observe(
                                2. * s.full * control[0],
                                if load > 0. { travel / load } else { 0. },
                            );
                        } else if grips[k].phase != 0. || grips[k].previous.is_some() {
                            lock = lock.min(grips[k].weakest.unwrap_or(1.));
                            deficit += grips[k].deficit;
                            grips[k] = Grip::default();
                        }
                    }
                    row[0] += force;
                    row[1] += load;
                    if load > largest {
                        tag = edge_tag(k, reactions[k], [near_slip, slip]);
                        row[2] = slip;
                        row[27] = near_slip;
                        // The most loaded string supplies both slip probes.
                        // Reserve endpoints for exact lift even after f32 packing.
                        let [near, far] = reactions[k];
                        row[28] = if near == 0. || far == 0. {
                            near / load
                        } else {
                            (near / load).clamp(f32::EPSILON as f64, 1. - f32::EPSILON as f64)
                        };
                        largest = load;
                    }
                    row[3 + 2 * PORTS + i] = s.rosin[1].rise;
                    row[7 + 2 * PORTS + i] = s.rosin[0].rise;
                }
                row[3 + i] = -loads[i];
                row[3 + PORTS + i] = bridge[i];
                s.from_bridge.push(bridge[i] - incoming[i]);
                let terminal = body
                    .terminal
                    .as_mut()
                    .map(|t| (&mut t.outward[i], reflection.as_ref().unwrap().0[i]));
                s.send(bridge[i] - tail[i], terminal);
            }
            if let Some(edges) = contacts.as_mut().and_then(|c| c.edges.as_mut()) {
                edges.write_all(&[tag])?;
            }
            if let Some(writer) = out.as_mut() {
                for &x in &row[..28 + usize::from(split)] {
                    assert!(x.is_finite() && x.abs() < 1000.);
                    writer.write_all(&(x as f32).to_le_bytes())?;
                }
            }
        }
        start = end;
        x = next;
        body.frame += 1;
    }
    if out.is_some() && shared.is_some() {
        eprintln!("longest contact after hand transfer: {longest} samples");
    }
    for g in grips {
        lock = lock.min(g.weakest.unwrap_or(1.));
        deficit += g.deficit;
    }
    Ok((work, lock, deficit))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g3_trill_keeps_the_lower_stop_at_its_own_delay_both_ways() {
        let low = Returns {
            front: [0.75, 0.98],
            rear: [1., 0.],
        };
        let both = Returns {
            front: [0.66, 0.1],
            rear: [0.75, 0.98 * 0.9 * 0.9],
        };
        for i in 0..=10 {
            let t = i as f64 / 10.;
            for mid in [low.at(both, t), both.at(low, 1. - t)] {
                assert!(mid.valid());
                assert_eq!(mid.front[0], 0.66);
                assert_eq!(mid.rear[0], 0.75);
                assert!((mid.front[1] - 0.1 * t).abs() < 1e-15);
                assert!((mid.rear[1] - 0.98 * (1. - 0.19 * t)).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn g0_partial_finger_passes_a_wave_both_ways_without_inserting_a_glissando() {
        let open = Returns {
            front: [1., 0.],
            rear: [1., 1.],
        };
        let stopped = Returns {
            front: [0.75, 1.],
            rear: [1., 0.],
        };
        for i in 0..=100 {
            let x = i as f64 / 100.;
            let mid = open.at(stopped, x);
            assert!(mid.valid());
            assert_eq!(mid.front[0], 0.75);
            let wave = |r| if r == 0.75 { 1. } else { -1. };
            assert!((mid.reflect(wave) - (1. - 2. * x)).abs() < 1e-14);
            let partial = Returns {
                front: [0.75, x],
                rear: [1., (1. - x).powi(2)],
            };
            assert!(partial.valid());
            assert!(partial.reflect(|_| 1.).abs() <= 1.);
        }
        assert!(
            !Returns {
                front: [0.75, 0.99],
                ..open
            }
            .valid()
        );
        assert!(
            !Returns {
                front: [f64::NAN, 0.],
                ..open
            }
            .valid()
        );
    }

    fn guides(weight: bool) -> Box<[Wire; PORTS]> {
        let row = [0.65, 100., 0.01, 0., 0., 0., 0.05, 0., 0., 0.];
        (0..PORTS)
            .map(|_| {
                let mut w = Wire::new(row, [16000., 1., 0.61], 0.1, [0.012, 0.003]);
                if weight {
                    w.attach(row, 0.1, 0.025, 0.004);
                }
                w
            })
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .ok()
            .unwrap()
    }

    #[test]
    fn g1_two_fixed_returns_have_the_right_delay_and_polarity() {
        for weighted in [false, true] {
            let mut wires = guides(weighted);
            let mut bank = Terminal::new(&mut wires, vec![]);
            let arrival = if weighted { 0.075 } else { 0.1 };
            let steps = (arrival * RATE / 100.).round() as usize;
            for frame in 0..=steps + 1 {
                let (back, f, v) = bank.reflect();
                let a = if frame == steps { 1. } else { 0. };
                assert!((back[0] + a).abs() < 1e-12);
                assert!((f[0] - 2. * a).abs() < 1e-12);
                assert_eq!(v, [0.; PORTS]);
                bank.outward[0].push(f64::from(frame == 0));
            }
            assert_eq!(bank.work, 0.);
        }
    }

    #[test]
    fn g3_suspended_end_moves_an_idle_wire_and_balances_power() {
        for damping in [0., 21.] {
            let mut wires = guides(false);
            let mode = Mode::new(900., damping, [1., -0.75, 0., 0., 0., 0.35, 0., 0.]);
            let mut bank = Terminal::new(&mut wires, vec![mode]);
            let mut total = 0.;
            let mut movement = 0.;
            for i in 0..1000 {
                let a: Ports =
                    std::array::from_fn(|j| bank.outward[j].read(bank.outward[j].nominal));
                let (b, f, v) = bank.reflect();
                let balance = dot(a, a) - dot(b, b);
                assert!((balance - dot(f, v)).abs() < 1e-14);
                total += balance / RATE;
                assert!(total >= bank.response.dissipated() - 1e-16);
                movement += v[1].abs();
                for (j, w) in wires.iter_mut().enumerate() {
                    w.send(
                        f64::from(j == 0 && i < 48),
                        Some((&mut bank.outward[j], b[j])),
                    );
                }
            }
            assert!(movement > 0.);
            assert!((bank.work - total).abs() < 1e-16);
        }
    }

    #[test]
    fn g0_loaded_slip_is_distinct_from_flight_and_sub_float_motion() {
        assert_eq!(edge_tag(3, [0., 1.], [1., 0.]), 0x44);
        assert_eq!(edge_tag(1, [1., 2.], [1e-90, 0.]), 0x26);
        assert_eq!(edge_tag(0, [2., 1.], [0., -0.2]), 0x19);
    }

    #[test]
    fn g0_short_torsion_return_is_causal_and_passive() {
        let mut p = Path::new(1.25, 5208., 0., 0., 0., 0.);
        p.push(1.);
        assert_eq!(p.read(1.), 1.);
        assert_eq!(p.read(1.25), 0.75);
        p.push(0.);
        assert_eq!(p.read(1.25), 0.25);
        assert_eq!(p.read(2.), 1.);
    }

    #[test]
    fn g1_same_step_torsion_return_matches_both_scattered_velocities() {
        let mut t = Twist {
            z: 0.41,
            full: 9.,
            short: 0.63,
            bridge: Path::new(0.63, 1., 0., 0., 0., 0.),
            finger: Path::new(8., 1., 0., 0., 0., 0.),
            inner: Span::new(0.15),
        };
        t.inner.state = [-0.21, 0.39];
        t.bridge.push(0.37);
        for force in [[0.3, -0.2], [-0.8, 0.], [0., 0.51]] {
            let history = t.bridge.read(1.);
            let outside = t.incident(-0.18);
            let back = t.inner.incoming(outside);
            let [a, b, link] = t.mobility();
            assert!(a > 0. && a * b > link * link);
            let near = outside[0] + back[0] + a * force[0] + link * force[1];
            let far = outside[1] + back[1] + b * force[1] + link * force[0];
            t.scatter(outside, force);
            let outgoing = t.bridge.read(1.);
            let reflected = -(0.63 * history + 0.37 * outgoing);
            assert!((near - (reflected + outgoing)).abs() < 1e-14);
            assert!((far - (outside[1] + t.finger.read(1.))).abs() < 1e-14);
        }
    }

    #[test]
    fn g1_grip_counts_release_clusters_independently_of_slip_scale() {
        for scale in [0.01, 1., -0.5] {
            let mut one = Grip::default();
            let mut two = Grip::default();
            for i in 0..2400 {
                one.observe(100., if i % 100 < 10 { scale } else { 0. });
                two.observe(100., if i % 50 < 10 { scale } else { 0. });
            }
            assert!(one.weakest.unwrap() > 0.98);
            assert!(two.weakest.unwrap() < 1e-10);
        }
    }

    #[test]
    fn g0_grip_trials_keep_the_lift_and_effort_order() {
        let mut controls = [(0., [[0.; 4]; 4]); 2];
        controls[0].1[2][3] = 0.7;
        let mut rows = Vec::new();
        for &effort in &EFFORT[1..] {
            for value in [effort, 0., 0., 0.6 * effort, 0., 0., 0., 0., 0.] {
                rows.extend(value.to_le_bytes());
            }
        }
        let loads = grip_trials(rows.as_slice(), &controls).unwrap();
        assert_eq!(loads[2][0][2], 0.75);
        assert_eq!(loads[3][1], [0.; 4]);
        assert!(grip_trials(&rows[9 * 8..], &controls).is_err());
        assert!(grip_trials(&rows[..rows.len() - 1], &controls).is_err());
        controls[0].1[2][3] = 0.;
        assert!(grip_trials(rows.as_slice(), &controls).is_err());
    }

    #[test]
    fn g1_grip_charges_time_after_two_consecutive_failures() {
        // Binary periods give exact six-trip boundaries. Opposite slips
        // cancel completely, so a failed pair costs half a window.
        for period in [64, 128] {
            let mut grip = Grip::default();
            for (double, failures) in [(true, 0), (false, 0), (true, 0), (true, 1), (false, 1)] {
                for i in 0..6 * period {
                    let slip = i % period == 0 || (double && i % period == period / 2);
                    grip.observe(period as f64, f64::from(slip));
                }
                assert!((grip.deficit - (failures * 3 * period) as f64).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn g0_fractional_span_balances_both_wave_ports_and_storage() {
        for duration in [0.13, 0.341, 1., 2.5, 4.68] {
            let mut span = Span::new(duration);
            let norm = |v: [f64; 2]| v[0] * v[0] + v[1] * v[1];
            let storage = |s: &Span| norm(s.state) + s.fifo.iter().copied().map(norm).sum::<f64>();
            let z = 1.42;
            for i in 0..2000 {
                let t = i as f64;
                let wave = [t.sin(), (2.7 * t).cos()];
                let f = [(0.2 * t).cos(), (0.3 * t).sin()];
                let prev = storage(&span);
                let out = span.scatter(wave, f.map(|x| x / (2. * z)));
                let power = f[0] * (wave[0] + out[0]) + f[1] * (wave[1] + out[1]);
                let balance = z * (storage(&span) - prev + norm(out) - norm(wave));
                assert!((power - balance).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn g0_bar_midpoint_work_goes_into_strain_and_inertia() {
        let mut s = Strip::default();
        let lengths = [0.16, 0.45];
        let (ea, mu) = (6400., 0.00078);
        let mut work = 0.;
        for i in 0..600 {
            let f = (0.1 * i as f64).sin();
            let v = s.predict(lengths, ea, 0., mu, 0.);
            work += f * (v[MID][0] + v[MID][1] * f) / RATE;
            s.advance(v, f);
            let mut energy = 0.;
            let at = |x: [f64; DOF], i: usize| if i == 0 || i > DOF { 0. } else { x[i - 1] };
            for j in 0..DOF + 1 {
                let h = lengths[j / EACH] / EACH as f64;
                let (a, b) = (at(s.rate, j), at(s.rate, j + 1));
                let strain = (at(s.lag, j + 1) - at(s.lag, j)) / h;
                energy += h * (0.5 * ea * strain * strain + mu * (a * a + a * b + b * b) / 6.);
            }
            assert!((work - energy).abs() < 1e-16);
        }
    }

    #[test]
    fn g0_detached_edge_carries_neither_friction_nor_heat_input() {
        for i in 0..2 {
            let mut film = [Rosin::new(), Rosin::new()];
            let mut loads = [0.8; 2];
            loads[i] = 0.;
            let (f, u) = tractions([2., -2.], loads, [1.58; 2], 0.26, &mut film).unwrap();
            assert_eq!((f[i], film[i].rise), (0., 0.));
            assert!(f[1 - i] * u[1 - i] > 0. && film[1 - i].rise > 0.);
            for j in 0..2 {
                assert!(([2., -2.][j] - u[j] - 1.58 * f[j] - 0.26 * f[1 - j]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn g3_crossing_releases_at_separation_and_does_not_recatch_the_unloaded_string() {
        let mut bow = BowStrip {
            span: MovingSpan::new(RATE, 0.61, 0.0062, 70., 2.108e-4, 20., 64),
            roll: [0.001, 0.0014, 0.0016],
            pivot_steps: None,
            previous_drive: [0.; 4],
            cut_at_zero: false,
            bearing: [false; 4],
            roll_steps: 0,
            follow_steps: 0,
        };
        let mut ports = [0.024, 0.008, -0.008, -0.024].map(|x| Contact {
            fraction: (0.3 + x) / 0.61,
            drive: 0.,
            free: -0.05,
            mobility: 0.25,
        });
        ports[1].drive = 1e-6;
        ports[2].drive = 1.;
        // The last samples of a roll between two adjacent strings.
        let initial = bow.press(ports, 1.);
        // A force shift on a seated pair adds no kinematic sweep.
        // After the shift, lift the outgoing support by the half angle.
        let mut pivot = bow.clone();
        pivot.pivot_steps = Some(32 * BLOCK as u32);
        let mut level = bow.clone();
        level.roll = [0.; 3];
        let mut shift = ports;
        shift[1].drive = 0.4;
        shift[2].drive = 0.6;
        let seated = pivot.press(shift, 1.);
        assert_eq!(seated, level.press(shift, 1.));
        assert_ne!(seated, bow.clone().press(shift, 1.));
        shift[1].drive = 0.;
        assert_eq!(pivot.press(shift, 1.), level.press(shift, 1.));
        // Independently prescribe the secant-to-tangent displacement on
        // a level strip. This driven support closes 1.6 mm in 32 ms, so
        // a 1.4 mm lift need not separate it. Never force release on time.
        let step = PI / (32. * BLOCK as f64);
        for it in 0..32 * BLOCK {
            let mut moving = shift;
            moving[1].free += 0.0014 * RATE * (step * (it as f64 + 0.5)).sin() * (0.5 * step).sin();
            let a = pivot.press(shift, 1.);
            let b = level.press(moving, 1.);
            assert!((a[1] - b[1]).abs() < 1e-10 && (a[2] - b[2]).abs() < 1e-10);
        }
        assert!(pivot.bearing[1]);
        bow.roll_steps = 36 * BLOCK as u32 - 1;
        assert!(initial[1] > 0. && initial[2] > 0.);
        ports[1].drive = 0.;
        let mut cut = bow.clone();
        cut.cut_at_zero = true;
        let previous = cut.press(ports, 1.);
        let next = bow.press(ports, 1.);
        assert_eq!(previous[1], 0.);
        assert!(next[1] > 0. && next[2] > 0.);
        assert_ne!(next[2], previous[2]);
        let mut lifted = bow.clone();
        let mut lift = ports;
        lift[2].drive = 0.;
        assert_eq!(lifted.press(lift, 1.), [0.; 4]);
        // The two edges see different incoming waves during the same
        // hand transfer. One separates while the other finishes the roll.
        let [a, b] = ribbon_load(1.);
        let mut near = bow.clone();
        let mut far = bow.clone();
        let mut opening = ports;
        opening[1].free = 1.;
        assert_eq!(near.press(opening, a)[1], 0.);
        assert!(far.press(ports, b)[1] > 0.);
        assert_eq!(near.press(ports, a)[1], 0.);
        assert!(far.press(ports, b)[1] > 0.);
        // Keep the former string moving toward the bow. Without a
        // follow-through it would continue to press on the hair.
        let mut stopped = bow.clone();
        stopped.roll = [0.; 3];
        let mut separated = false;
        for _ in 0..=bow.roll_steps {
            let held = stopped.press(ports, 1.);
            if bow.press(ports, 1.)[1] == 0. {
                assert!(held[1] > 0.);
                separated = true;
                break;
            }
        }
        assert!(separated);
        ports[1].free = -1.;
        assert_eq!(bow.press(ports, 1.)[1], 0.);
    }

    #[test]
    fn g0_slip_on_one_string_tugs_the_other_without_creating_heat_at_stick() {
        let port = Tangent {
            waves: [0.; 2],
            twist: [0.; 2],
            free: [0.; 2],
            diagonal: [0.75; 2],
            cross: 0.15,
        };
        let moving = Tangent {
            free: [1., 0.85],
            ..port
        };
        let loads = [ribbon_load(0.5), ribbon_load(1.)];
        let mut first = [Rosin::new(), Rosin::new()];
        let mut second = first.clone();
        let link = 0.2;
        let [(f, u), (g, v)] =
            double_stop([moving, port], loads, link, [&mut first, &mut second]).unwrap();
        assert!(u.iter().all(|s| *s > 0.) && first.iter().all(|r| r.rise > 0.));
        assert_eq!(v, [0.; 2]);
        assert!(second.iter().all(|r| r.rise == 0.));
        assert!(g[0].abs() + g[1].abs() > 1e-4);
        for i in 0..2 {
            assert!(
                (moving.free[i] - u[i] - 0.75 * f[i] - 0.15 * f[1 - i] - link * g[i]).abs() < 1e-10
            );
            assert!((0.75 * g[i] + 0.15 * g[1 - i] + link * f[i]).abs() < 1e-10);
        }
        let [_, (isolated, _)] =
            double_stop([moving, port], loads, 0., [&mut first, &mut second]).unwrap();
        assert_eq!(isolated, [0.; 2]);
        // Only the far edge still touches the moving string.
        let [(f, _), (g, _)] = double_stop(
            [moving, port],
            [[0., loads[0][1]], loads[1]],
            link,
            [&mut first, &mut second],
        )
        .unwrap();
        assert_eq!(f[0], 0.);
        assert!(!first[0].sliding && f[1] > 0. && g[1] < 0.);
    }

    #[test]
    fn g0_coupled_slip_uses_the_other_contact_velocity() {
        let mut r = [Rosin::new(), Rosin::new()];
        let mut partial = false;
        for i in 0..1024 {
            let t = i as f64 * 0.012;
            let v = [t.sin(), (1.8 * t).sin()];
            let (f, u) = tractions(v, ribbon_load(1.5), [1.58; 2], 0.26, &mut r).unwrap();
            partial |= (u[0] == 0.) != (u[1] == 0.);
            for j in 0..2 {
                assert!(f[j] * u[j] >= 0.);
                assert!((v[j] - u[j] - 1.58 * f[j] - 0.26 * f[1 - j]).abs() < 1e-10);
            }
        }
        assert!(partial && r[0].rise != r[1].rise);
    }

    #[test]
    fn g3_higher_effusivity_cools_both_during_and_after_sliding() {
        let mut a = Rosin::new();
        let mut b = a.clone();
        b.string *= 2.;
        for n in 0..480 {
            let load = if n < 240 { 1. } else { 0. };
            for film in [&mut a, &mut b] {
                film.heat(load, 0.2 * load, 0.1);
            }
            assert!(b.rise > 0. && b.rise < a.rise);
        }
    }

    #[test]
    fn g1_diffusion_reaches_sliding_equilibrium_then_cools() {
        let mut r = Rosin::new();
        let cold = r.strength();
        // In the stationary half-space the steady flux vanishes. Remove
        // that sink here to check the moving half-space in isolation.
        r.string = 0.;
        for _ in 0..2400 {
            r.heat(1., steady(0.3), 0.3);
        }
        assert!((r.rise / equilibrium(0.3) - 1.).abs() < 0.01);
        assert!(r.strength() < cold);
        let mut r = Rosin::new();
        for _ in 0..500 {
            r.heat(1., steady(0.3), 0.3);
        }
        let hot = r.rise;
        for _ in 0..48000 {
            let previous = r.rise;
            r.heat(0., 0., 0.);
            assert!(r.rise < previous);
        }
        assert!(r.rise > 0. && r.rise < hot / 10.);
    }

    #[test]
    fn g1_stiff_string_transit_preserves_phase_and_loss() {
        let c = Medium {
            bend: 6.2e-4 * 0.01614 / 131.48_f64.powi(2),
            tension_loss: 0.00012,
            bending_loss: 0.047,
        };
        for samples in [39.89, 654.14] {
            let h = c.transit(samples, &[(0., 0.); HISTORY / 2], RATE);
            for hz in [65., 1000., 3000., 5000.] {
                let w = 2. * PI * hz;
                let (mut re, mut im) = c.propagation(samples / RATE, w);
                for (i, a) in h.iter().enumerate() {
                    let (s, t) = (-w * (i + 1) as f64 / RATE).sin_cos();
                    re -= a * t;
                    im -= a * s;
                }
                assert!(re.hypot(im) < 0.002);
            }
        }
    }

    #[test]
    fn g1_two_unbonded_halves_recover_full_span_under_symmetric_loading() {
        let span = |share: f64| {
            MovingSpan::new(
                RATE,
                0.61,
                0.0062 * share,
                70. * share,
                1e-5 * share,
                20.,
                64,
            )
        };
        let mut whole = span(1.);
        let mut half = span(0.5);
        for i in 0..1024 {
            let x = 0.3 + i as f64 / RATE;
            let free = 0.15 * (i as f64 / 37.).sin();
            // Two identical local impedances in parallel halve mobility.
            let a = whole.press(x, 1., free, 0.25);
            let b = half.press(x, 0.5, free, 0.5);
            assert!((a - 2. * b).abs() < 1e-10);
        }
    }

    #[test]
    fn g1_normal_load_partitions_between_both_ends() {
        // Hold the round trip at 576 steps inside the path history.
        let scale = 48_000. / RATE;
        let mut s = Wire::new(
            [0.6 * scale, 100., 0.01, 0., 0., 0., 0.1 * scale, 0., 0., 0.],
            [10000., 10., 0.61],
            0.116,
            [4. * 100. / RATE * 3.0_f64.sqrt(), 0.001],
        );
        // Constant 1 N load 1/6 of the distance from the bridge.
        // Average the rigid-end reaction over one exact round trip.
        let mut total = 0.;
        for _ in 0..576 {
            let incoming = s.to_bridge.read(s.short);
            s.scatter(s.outside(1., 1.), ribbon_load(1.));
            s.from_bridge.push(-incoming);
            total += 2. * s.z * incoming;
        }
        let centroid = 0.1 * scale + (4. * 100. / RATE * 3.0_f64.sqrt()) / 6.;
        assert!((total / 576. - (1. - centroid / (0.6 * scale))).abs() < 1e-10);
    }

    #[test]
    fn g0_unilateral_follower_balances_work_through_separation_and_return() {
        let (dt, mass, drive, mobility) = (1. / RATE, 0.0003, 1., 0.35);
        let mut state = Follower::default();
        for free in [0., 1., 0., -2., 0.] {
            let (v, gap) = (state.speed, state.gap);
            let n = state.advance(dt, mass, drive, free, mobility);
            let surface = free + mobility * n;
            let mid = (state.speed + v) / 2.;
            assert!(n >= 0. && state.gap >= 0. && n * state.gap == 0.);
            assert!((state.gap - gap - dt * (surface - mid)).abs() < 1e-16);
            let kinetic = mass * (state.speed.powi(2) - v * v) / 2.;
            assert!((kinetic + dt * (n * surface - drive * mid) + n * gap).abs() < 1e-16);
            if free == 1. {
                assert!(n == 0. && state.gap > 0.);
            }
            if free == -2. {
                assert!(n > 0. && gap > 0.);
            }
        }
    }

    #[test]
    fn g0_weight_takes_exactly_the_lost_wave_energy() {
        let row = [0.7, 116.7, 0.0062, 0., 0., 0., 0.105, 0., 0., 0.];
        let mut wire = Wire::new(row, [10000., 10., 0.61], 0.116, [0.013, 0.001]);
        wire.attach(row, 0.116, 0.045, 0.0026);
        let w = wire.weight.as_mut().unwrap();
        for i in 0..1000 {
            let (a, b) = ((i as f64).sin(), (i as f64 / 3.).cos());
            let before = w.speed;
            let (x, y) = w.scatter(wire.z, a, b);
            let balance = wire.z * (a * a + b * b - x * x - y * y) / RATE;
            let kinetic = 0.5 * w.mass * (w.speed * w.speed - before * before);
            assert!((balance - kinetic).abs() < 1e-18);
        }
    }

    #[test]
    fn g1_lossless_fractional_transit() {
        for offset in 0..=16 {
            let transit = 15. + f64::from(offset) / 16.;
            let mut path = Path::new(transit, 200., 0., 0., 0., 1.);
            let mut moments = [0.; 4];
            let mut gain = [0.; 2];
            for i in 0..40 {
                let v = path.read(transit);
                let t = f64::from(i) - transit;
                for (m, factor) in moments.iter_mut().zip([1., t, t * t, t * t * t]) {
                    *m += v * factor;
                }
                let phase = t * 2. * PI * 5000. / RATE;
                gain[0] += v * phase.cos();
                gain[1] += v * phase.sin();
                path.push(if i == 0 { 1. } else { 0. });
            }
            moments[0] -= 1.;
            assert!(moments.iter().all(|m| m.abs() < 1e-12));
            assert!((0.995..=1.000000000001).contains(&gain[0].hypot(gain[1])));
        }
    }

    #[test]
    fn g1_tailpiece_returns_an_inverted_wave_after_two_transits() {
        let mut wire = Wire::new(
            [0.69, 135.9, 0.00331, 0., 0., 0., 0.07, 0., 0., 0.],
            [10000., 10., 0.61],
            0.116,
            [0.013, 0.001],
        );
        let mut amplitude = 0.;
        let mut moment = 0.;
        for i in 0..128 {
            let returned = -wire.tail.read(wire.tail_time);
            amplitude += returned;
            moment += i as f64 * returned;
            wire.tail.push(if i == 0 { 1. } else { 0. });
        }
        let expected = 2. * 0.116 * RATE * (0.00331_f64 / 135.9).sqrt();
        assert!((amplitude + 1.).abs() < 1e-12);
        assert!((moment / amplitude - expected).abs() < 1e-10);
    }

    #[test]
    fn g0_contact_power_balance() {
        let mut sliding = false;
        for i in (-500..500).chain((-500..500).rev()) {
            let (z, normal) = (0.67, 1.4);
            let delta = i as f64 * 0.01;
            let (f, slip) = contact(delta, normal, z, &mut sliding);
            assert!(slip * f >= 0.);
            assert!((f - 2. * z * (delta - slip)).abs() < 1e-10);
            if slip != 0. {
                assert!((f.abs() - normal * 0.5 * (slip.abs() + 0.27).powf(-0.4)).abs() < 1e-8);
            }
        }
    }
    #[test]
    fn g3_opposite_notch_loads_rock_the_body_and_conserve_port_work() {
        let shape = [1., 0.25, -0.25, -1., 0.5, 0.2, -0.2, -0.5];
        let z = [3., 2., 2., 3., 3., 2., 2., 3.];
        let mut body = Body::new(vec![Mode::new(1200., 31., shape)], z);
        let mut total = 0.;
        for i in 0..2000 {
            let mut input = [0.; PORTS];
            if i < 48 {
                input[0] = 1.;
                input[3] = -1.;
            }
            let (f, v) = body.step(input);
            assert!(f.iter().sum::<f64>().abs() < 1e-13);
            for j in 0..PORTS {
                assert!((z[j] * (input[j] - v[j]) - f[j]).abs() < 1e-13);
            }
            assert!((dot(f, v) - dot(shape, f) * v[0]).abs() < 1e-14);
            total += dot(f, v);
            assert!(total > 0. && total / RATE >= body.dissipated());
        }
    }
    #[test]
    fn g1_reciprocal_cross_mobility() {
        let pulse = |port: usize| {
            let mut body = Body::new(
                vec![
                    Mode::new(900., 25., [2., 1., 0., -1., -2., 0., -1., 0.]),
                    Mode::new(1260., 40., [1.; PORTS]),
                ],
                [1.; PORTS],
            );
            let mut input = [0.; PORTS];
            input[port] = 1.;
            body.step(input).1
        };
        for i in 0..PORTS {
            for j in 0..PORTS {
                assert!((pulse(i)[j] - pulse(j)[i]).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn g1_mode_at_resonance() {
        let loss = 400. * PI / 20.;
        let shape = (0.07 * loss).sqrt();
        let mut mode = Mode::new(400. * PI, loss, [shape; PORTS]);
        let mut error = 0.;
        for i in 0..500 * BLOCK {
            let f = (400. * PI * i as f64 / RATE).sin();
            let v = shape * mode.accept(shape * f);
            if i > 500 * BLOCK - 4000 {
                error += (v - 0.07 * f).powi(2);
            }
        }
        assert!(error < 1e-9);
    }
}
