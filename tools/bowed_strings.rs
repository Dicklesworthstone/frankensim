---
[package]
edition = "2024"
[features]
double-rate = []
[dependencies]
fs-biomech = { path = "../crates/fs-biomech" }
fs-math = { path = "../crates/fs-math" }
---
#![forbid(unsafe_code)]
//! Offline force probes for the travelling-wave bow junction. No audio input.
//! Cargo script. Input is SI material rows, passive bridge modes,
//! then millisecond controls. See data/instruments/phrases/bwv1010.md.
//! Optional `--short-spans` follows the sleeve and `--bend-guide`, before
//! `--twist-cycles`, `--grooves K0 K1 K2 K3` (N/m), the termination or bow.
//! Resolve reciprocal short dispersive paths from contact to bridge and,
//! with `--termination`, on both sides of a point load. Moving paths and
//! unsplit round trips keep their original transfer.
//! Use `--pivot-clear SECONDS` instead of `--roll` with the same three geometric
//! offsets to hold each loaded pair in plane, then pivot off the trailing side.
//! Follow those offsets with `--incline` to turn the hand through the
//! differential settlement of a loaded pair before leaving the plane.
//! `--moving-contact FILE`, before `--short-spans`, holds for every row how far
//! the contact is from its reference distance, in metres away from the bridge.
//! With both options the terminal still has fixed paths. Only the two legs
//! that follow the moving load use the interpolated continuum response.
//! `--opening FILE`, after the termination and `--carrier`, gives the air plug
//! of the body's openings the separated flow of its own size. Eight numbers:
//! area (m²), hydraulic diameter, depth (m), density (kg/m³), linear resistance
//! (Pa s/m³), discharge coefficients out and in, formation length in diameters.
//! Then the plug's participation in every bridge mode. The plug's mass is in
//! the modes. `--opening-pressure FILE` after the contact probes keeps its drop.
//! `--rehearse-starts FILE` tries every start of a draw under other loads,
//! each from the state that all the draws before it have left behind.
#[path = "../crates/fs-vfit/src/waveguide/causal_transit.rs"]
pub mod causal_transit;
#[path = "../crates/fs-sliding-spans/src/cycle_loss.rs"]
mod cycle_loss;
#[path = "../crates/fs-sliding-spans/src/rolling.rs"]
mod rolling;
#[path = "../crates/fs-sliding-spans/src/traverse.rs"]
mod traverse;
pub use fs_biomech::press as finger_contact;
use fs_biomech::press::grasp::Handle;
use traverse::Traverse;
#[path = "../crates/fs-vfit/src/waveguide/guide_span.rs"]
pub mod guide_span;
#[path = "../crates/fs-vfit/src/impedance.rs"]
pub mod impedance;
#[path = "../crates/fs-vfit/src/waveguide/loaded_span.rs"]
pub mod loaded_span;
#[path = "../crates/fs-vfit/src/quadratic_loss.rs"]
pub mod quadratic_loss;
#[path = "../crates/fs-modal/src/moving_span.rs"]
pub mod moving_span;
#[path = "../crates/fs-airflow/src/reversing_opening.rs"]
pub mod reversing_opening;
#[path = "../crates/fs-vfit/src/waveguide/error.rs"]
pub mod waveguide;
#[path = "../crates/fs-vfit/src/waveguide/section.rs"]
pub mod section;
#[path = "../crates/fs-vfit/src/waveguide/short_span.rs"]
pub mod short_span;
#[path = "../crates/fs-tribo/src/rosin_thermal/finite_memory.rs"]
pub mod finite_memory;
#[path = "../crates/fs-tribo/src/release_history.rs"]
pub mod release_history;
#[path = "../crates/fs-modal/src/wave_ports.rs"]
pub mod wave_ports;
#[cfg(test)]
use causal_transit::Medium;
use causal_transit::{Fluid, HISTORY};
use finite_memory::{
    Layer,
    coupled_patches::{PairedMobility, ResolvedFilm as Rosin, linked_pairs},
};
use guide_span::GuideSpan;
use impedance::TranslatingMount;
use loaded_span::LoadedSpan as Path;
use moving_span::{BalancedCarrier, Contact, MovingSpan, SharedFollower};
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

fn patches(layer: Layer) -> [Rosin; 2] {
    let film = Rosin::prepare(RATE, layer).expect("invalid thermal layer");
    [film.clone(), film]
}

fn path(time: f64, speed: f64, ei_t: f64, eta: f64, eta_b: f64, share: f64) -> Path {
    Path::new(time, speed, ei_t, [eta, eta_b], share, RATE).expect("invalid span")
}

fn prepare(port: usize, path: &Path, reverse: &Path) -> io::Result<()> {
    path.prepare_pair(reverse)
        .map_err(|e| io::Error::other(format!("path {port} ({} steps): {e}", path.nominal())))
}

// The return to the moving contact and the round trip to the anchor
// both start at the guide. Torsion passes through the sliding sleeve
// and ends at the anchor. The sleeve carries transverse inertia only.
#[derive(Clone)]
struct Groove {
    contact: rolling::RollingContact,
    back: Path,
    tail: Path,
}

impl Groove {
    fn incident(&mut self, lateral: f64, path: &Path, contact: f64) -> f64 {
        let a = path.read(contact);
        let b = -self.tail.read(self.tail.nominal());
        self.contact.incident(lateral, [a, b])
    }

    fn scatter(&mut self, guide: f64, force: f64) -> f64 {
        let (axis, [back, after]) = self.contact.scatter(guide, force);
        self.back.push(back);
        self.tail.push(after);
        axis
    }
}

// Surface velocity from twist. Pinned ends reflect with a sign change.
// The stop follows the finger, with constant torsional wave speed. Loss
// matches open-string Q at the fundamental only unless --twist-cycles
// is set. The short leg retains the reference-frequency approximation.
const TAPS: usize = BLOCK / 6;
#[derive(Clone)]
struct Twist {
    z: f64,
    full: f64,
    short: f64,
    bridge: Path,
    groove: Option<Box<Groove>>,
    finger: Path,
    cycles: Option<cycle_loss::CycleLoss<TAPS>>,
    inner: Span,
    drift: f64,
}

impl Twist {
    fn guide(&mut self, k: f64, length: f64, after: f64, q: f64, z: f64) -> io::Result<f64> {
        let near = self.short / 2.;
        let far = self.full * after / length;
        if !(1. ..900.).contains(&near) || !(1. ..900.).contains(&far) {
            return Err(io::Error::other("unresolved torsional guide path"));
        }
        let contact = rolling::RollingContact::new(self.z, k, RATE)
            .ok_or_else(|| io::Error::other("invalid groove stiffness"))?;
        let impedance = contact.impedance(z);
        let speed = 2. * length * RATE / self.full;
        let leg = |t| path(t, speed, 0., 1. / q, 0., t / self.full);
        self.bridge = leg(near);
        self.groove = Some(Box::new(Groove {
            contact,
            back: self.bridge.clone(),
            tail: leg(far),
        }));
        Ok(impedance)
    }

    // A fixed end reflects with reversed sign. For returns inside one
    // sample use the same passive linear interpolant as Path::read at
    // 1..2 steps. Its current-sample term must participate in contact.
    fn direct(&self) -> f64 {
        -self.bridge.transmission() * (1. - self.short).max(0.)
    }

    fn incident(&self, far: f64) -> [f64; 2] {
        let near = if let Some(g) = &self.groove {
            g.back.read(self.short / 2.)
        } else if self.short < 1. {
            let history = self.bridge.last_launch();
            let outgoing = self.inner.incoming([0., far])[0];
            self.direct() * outgoing - self.bridge.transmission() * self.short * history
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
        let mut waves = self.inner.scatter(outside, launch);
        if self.drift != 0. {
            waves = Station::carry(self.drift, launch[0] + launch[1], waves);
        }
        let [r, l] = waves;
        self.bridge.push(r);
        self.finger
            .push(self.cycles.as_mut().map_or(l, |c| c.transmit(l)));
    }
}

type Span = short_span::ShortSpan<63>;

fn ribbon_load(normal: f64) -> [f64; 2] {
    // A tilted ribbon bearing just up to its bridge edge. Linear
    // pressure rises toward the fingerboard. Gauss integration gives
    // a line of action one sixth of the width beyond the centre.
    let part = 0.5 * (1. - 1. / 3.0_f64.sqrt());
    [part * normal, (1. - part) * normal]
}

fn tractions(
    free: [f64; 2],
    loads: [f64; 2],
    diagonal: [f64; 2],
    cross: f64,
    film: &mut [Rosin; 2],
) -> io::Result<([f64; 2], [f64; 2])> {
    PairedMobility { free, diagonal, cross }
        .solve(loads, film)
        .map_err(|why| io::Error::other(format!(
            "{why} {free:?} {loads:?} {diagonal:?} {cross}"
        )))
}

// Brass wolf suppressor. A point mass separates the short span returning
// to the bridge from the one terminating at the tailpiece. Midpoint
// velocity makes the work at both wave ports equal to the mass's ΔKE.
#[derive(Clone)]
struct Weight {
    mount: TranslatingMount,
    outward: Path,
    far: Path,
    far_time: f64,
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
            .all(|[length, gain]| length > 0. && length <= 1. && (0.0..=1.).contains(&gain))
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
    reference: Option<Station>,
}

// Where a moving contact was built, as transit times to the near end in
// steps, and what a metre along the guide adds to them. Transverse first.
#[derive(Clone, Copy)]
struct Station {
    near: [f64; 2],
    per_metre: [f64; 2],
    // Speed over the wave speed, away from the near end.
    drift: [f64; 2],
}

impl Station {
    // The guide passes under a moving load with a kink in it. Its velocity
    // differs from one side to the other by the load's speed times the
    // change of slope, so the two launched waves are unequal.
    fn carry(drift: f64, launch: f64, [near, far]: [f64; 2]) -> [f64; 2] {
        [near - drift * launch, far + drift * launch]
    }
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
        let segment = |time| path(time, speed, ei / tension, eta, eta_b, time / (2. * full));
        let to_bridge = segment(short);
        let tail_time = 2. * afterlength * RATE / speed;
        let twist = (hz > 0.).then(|| {
            assert!(q > 0. && z > 0.);
            let full = RATE / hz;
            let short = full * near / length;
            let round_trip = |t| path(t, 2. * length * hz, 0., 1. / q, 0., t / full);
            Twist {
                z,
                full,
                short,
                bridge: round_trip(short),
                groove: None,
                finger: round_trip(full * (1. - far / length)),
                cycles: None,
                inner: Span::new(full * separation / (2. * length)).expect("torsional transit"),
                drift: 0.,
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
            stop: segment(2. * (length - far) * RATE / speed),
            returns: None,
            // One round trip to a fixed tailpiece. The shorter segment's
            // fundamental sees a full cycle of material loss per return.
            tail: path(tail_time, speed, ei / tension, eta, eta_b, 1.),
            tail_time,
            weight: None,
            twist,
            rosin: patches(Layer::reference()),
            inner: Span::new(separation * RATE / speed).expect("transverse transit"),
            guide: None,
            reference: None,
        }
    }

    // Let the contact move along the guide, within these offsets. A path
    // reads its transfer at any shorter length, so build both for the
    // longest one. The ends stay in place: what one side gains the other
    // loses.
    fn travel(&mut self, row: [f64; 10], [low, high]: [f64; 2]) {
        let [length, tension, density, ei, eta, eta_b, ..] = row;
        let speed = (tension / density).sqrt();
        let per_metre = RATE / speed;
        let far = self.stop.nominal();
        let near = self.short;
        let full = self.full;
        let span = |longest: f64, time: f64| {
            path(longest, speed, ei / tension, eta, eta_b, time / (2. * full))
        };
        self.to_bridge = span(near + high.max(0.) * per_metre, near);
        self.from_bridge = self.to_bridge.clone();
        self.stop = span(far - 2. * low.min(0.) * per_metre, far);
        let twist = self.twist.as_ref();
        self.reference = Some(Station {
            near: [near, twist.map_or(0., |t| t.short)],
            per_metre: [per_metre, twist.map_or(0., |t| t.full / length)],
            drift: [0.; 2],
        });
    }

    // Offset in metres, and its change over one step.
    fn place(&mut self, offset: f64, change: f64) {
        if let Some(s) = &mut self.reference {
            s.drift = s.per_metre.map(|m| m * change);
            self.short = s.near[0] + offset * s.per_metre[0];
            if let Some(t) = &mut self.twist {
                t.short = s.near[1] + offset * s.per_metre[1];
                t.drift = s.drift[1];
            }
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
        let segment = |t| path(t, speed, ei / tension, eta, eta_b, t / (2. * self.full));
        self.to_bridge = segment(self.short);
        self.from_bridge = self.to_bridge.clone();
        self.stop = segment(2. * (self.full - self.short - flight));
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
            path(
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
            mount: TranslatingMount::free_mass(mass, 2. * self.z, RATE).expect("invalid payload"),
            outward: self.tail.clone(),
            far: segment(far),
            far_time: far * RATE / speed,
        });
    }

    // Split the distal round trip into two one-way paths. A point
    // attachment divides the guide, so split only the span beyond it.
    // Called once on the resting line before any filter is evaluated.
    fn split_return(&mut self) -> io::Result<Path> {
        let (path, time) = match &mut self.weight {
            Some(w) => (&mut w.far, &mut w.far_time),
            None => (&mut self.tail, &mut self.tail_time),
        };
        let outward = path.split_return().map_err(io::Error::other)?;
        *time = path.nominal();
        Ok(outward)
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
            let [near, far] = w.mount.scatter_pair([a, b]).expect("invalid payload step");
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

    fn immerse(&mut self, fluid: std::sync::Arc<Fluid>) -> io::Result<()> {
        for path in [
            &mut self.stop,
            &mut self.from_bridge,
            &mut self.to_bridge,
            &mut self.tail,
        ] {
            path.immerse(fluid.clone()).map_err(io::Error::other)?;
        }
        if let Some(w) = &mut self.weight {
            w.outward.immerse(fluid.clone()).map_err(io::Error::other)?;
            w.far.immerse(fluid).map_err(io::Error::other)?;
        }
        Ok(())
    }

    // A guide splits the torsional reflection into two independent
    // one-way flights. Without it a sub-step round trip is resolved at
    // the contact itself. Transverse flights use the dispersive path.
    fn resolves_near(&self) -> bool {
        (2. ..900.).contains(&self.short)
            && self.twist.as_ref().is_none_or(|t| {
                if t.groove.is_some() {
                    (1. ..900.).contains(&(t.short / 2.))
                } else {
                    (0. ..900.).contains(&t.short)
                }
            })
    }

    // A high stop can be close to the end on a slow line and still
    // leave a long resolved path. Check the actual round trip from the
    // far contact, in samples, for both transverse motion and twist.
    fn resolves_stop(&self, ratio: f64) -> bool {
        let flight = self.guide.as_ref().map_or(self.inner.delay(), |(_, t)| *t);
        let back = 2. * (self.full * ratio - self.short - flight);
        (2. ..900.).contains(&back)
            && self.twist.as_ref().is_none_or(|t| {
                (1. ..900.).contains(&(ratio * t.full - t.short - 2. * t.inner.delay()))
            })
    }

    fn outside(&self, ratio: f64, reflection: f64) -> [f64; 2] {
        let flight = self.guide.as_ref().map_or(self.inner.delay(), |(_, t)| *t);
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
            let offset = if t.cycles.is_some() { TAPS as f64 } else { 0. };
            let wave = |r| {
                t.finger
                    .read(t.full * r - t.short - 2. * t.inner.delay() - offset)
            };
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
            if drive == 0. && spans[0].is_carried() {
                // Lifted by the hand, which brings the body to rest.
                spans.iter_mut().for_each(MovingSpan::clear);
                self.scatter(waves, [0.; 2]);
                return [0.; 2];
            }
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
        let mut out = if let Some((guide, _)) = &mut self.guide {
            guide.accept(waves, force)
        } else {
            self.inner.scatter(waves, force.map(|f| f / (2. * self.z)))
        };
        if let Some(s) = self.reference.filter(|s| s.drift[0] != 0.) {
            let launch = (force[0] + force[1]) / (2. * self.z);
            out = Station::carry(s.drift[0], launch, out);
        }
        let [near, far] = out;
        self.to_bridge.push(near);
        self.stop.push(far);
    }
}

fn double_stop(
    ports: [Tangent; 2],
    loads: [[f64; 2]; 2],
    link: f64,
    films: [&mut [Rosin; 2]; 2],
) -> io::Result<[([f64; 2], [f64; 2]); 2]> {
    let contacts = ports.map(|p| PairedMobility {
        free: p.free,
        diagonal: p.diagonal,
        cross: p.cross,
    });
    linked_pairs(contacts, loads, link, films)
        .map_err(|why| io::Error::other(format!("{why} {contacts:?} {loads:?} {link}")))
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

// One history per edge. They can leave a support at different times.
#[derive(Clone)]
struct BowStrip {
    span: MovingSpan,
    traverse: Traverse,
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
        let drive = ports.map(|p| p.drive);
        for p in &mut ports {
            p.drive *= hand_share;
        }
        self.traverse
            .advance(&mut self.span, ports, drive)
            .expect("unresolved span contact")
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

type Mode = wave_ports::DampedMode<PORTS>;
type Body = wave_ports::FactoredJunction<PORTS>;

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
    fn new(strings: &mut [Wire; PORTS], modes: Vec<Mode>, short_spans: bool) -> io::Result<Self> {
        let response =
            Body::new(modes, strings.each_ref().map(|w| w.z)).map_err(io::Error::other)?;
        let outward = strings
            .iter_mut()
            .map(Wire::split_return)
            .collect::<io::Result<Vec<_>>>()?;
        if short_spans {
            // Splitting changes the delay. Prepare each pair only after
            // the split, including the segment before a point mass.
            for (i, (span, wire)) in outward.iter().zip(strings).enumerate() {
                if let Some(load) = &wire.weight {
                    prepare(i, &wire.tail, &load.outward)?;
                    prepare(i, span, &load.far)?;
                } else {
                    prepare(i, span, &wire.tail)?;
                }
            }
        }
        Ok(Self {
            response,
            outward,
            work: 0.,
        })
    }

    fn reflect(&mut self) -> (Ports, Ports, Ports) {
        let a: Ports = std::array::from_fn(|i| {
            let p = &self.outward[i];
            p.read(p.nominal())
        });
        let (f, v) = self.response.step(a.map(|x| 2. * x));
        self.work += dot(f, v) / RATE;
        (std::array::from_fn(|i| v[i] - a[i]), f, v)
    }
}

#[derive(Clone)]
struct Supports {
    bridge: Body,
    opening: Option<Opening>,
    terminal: Option<Terminal>,
    fingers: Option<std::sync::Arc<[[Returns; 4]]>>,
    contact: Option<std::sync::Arc<[f64]>>,
    frame: usize,
}

// The air plug of the enclosure's openings: a port of the same modes, closed
// by the losses of the flow through it.
#[derive(Clone)]
struct Opening {
    port: wave_ports::ClosedPort<PORTS>,
    vent: reversing_opening::ReversingOpeningPort,
    drop: f64,
    heat: [f64; 2],
}

impl Opening {
    fn read(file: File, body: &Body, modes: usize) -> io::Result<Self> {
        let mut bytes = Vec::new();
        file.take(8 * (8 + modes as u64) + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() != 8 * (8 + modes) {
            return Err(io::Error::other("incomplete opening"));
        }
        let mut values = bytes
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()));
        let [area, diameter, depth, density, resistance, out, inward, formation] =
            std::array::from_fn(|_| values.next().unwrap());
        let vent = reversing_opening::ReversingOpeningPort::new(
            reversing_opening::ReversingOpeningSpec {
                area_m2: area,
                hydraulic_diameter_m: diameter,
                neck_length_m: depth,
                edge_radius_ratio: 0.,
                end_correction: reversing_opening::EndCorrectionOwnership::ExternalBothProvided,
                fluid_density_kg_m3: density,
                linear_viscous_resistance_pa_s_m3: resistance,
                cd_outflow: out,
                cd_inflow: inward,
                separation_formation_dh: formation,
                separation_enabled: true,
            },
        )
        .map_err(io::Error::other)?;
        Ok(Self {
            port: body.close(values.collect()).map_err(io::Error::other)?,
            vent,
            drop: 0.,
            heat: [0.; 2],
        })
    }
}

impl Supports {
    // Lines, modes and the opening's losses at one instant.
    fn step(&mut self, free: Ports) -> (Ports, Ports) {
        let Some(Opening {
            port,
            vent,
            drop,
            heat,
        }) = &mut self.opening
        else {
            return self.bridge.step(free);
        };
        let (loads, speeds, _) = self.bridge.step_closed(free, port, |open, mobility| {
            let taken = vent
                .resist(open, mobility, 1. / RATE)
                .expect("a finite flow through the opening");
            *drop = taken.pressure_drop_pa;
            heat[0] += taken.viscous_dissipation_j;
            heat[1] += taken.separation_dissipation_j;
            -*drop
        });
        (loads, speeds)
    }

    // Bring every guide's contact to where it is at this part of the frame.
    fn place(&self, strings: &mut [Wire], t: f64) {
        if let Some(track) = &self.contact {
            let [a, b] = [track[self.frame], track[self.frame + 1]];
            for s in strings {
                s.place(a + t * (b - a), (b - a) / BLOCK as f64);
            }
        }
    }
}

// The contact centre stays on the near quarter. Resolution at the two
// edges depends on wave speeds, rate and guide configuration, checked below.
fn moving_contact(file: File, count: usize, rows: &[[f64; 10]; 4]) -> io::Result<Vec<f64>> {
    let mut bytes = Vec::new();
    file.take(8 * count as u64 + 1).read_to_end(&mut bytes)?;
    let track: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let inside = |x: &f64| {
        rows.iter()
            .all(|r| r[6] + x > 0. && r[6] + x <= 0.25 * r[0])
    };
    if bytes.len() != 8 * count || !track.iter().all(inside) {
        return Err(io::Error::other("invalid contact offsets"));
    }
    Ok(track)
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

// At 96 kHz a single performance writes over 5 GB of bridge probes.
// Coalesce those short records before handing them to the filesystem.
fn probe_writer(path: String) -> io::Result<BufWriter<File>> {
    Ok(BufWriter::with_capacity(1 << 20, File::create_new(path)?))
}

fn main() -> io::Result<()> {
    let mut args = env::args().skip(1).peekable();
    let input = File::open(args.next().expect("control file"))?;
    let mut out = probe_writer(args.next().expect("probe file"))?;
    let mut bytes = Vec::new();
    input.take((160 << 20) + 1).read_to_end(&mut bytes)?;
    assert!(bytes.len() <= 160 << 20, "oversized control file");
    let mut values = bytes
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()));
    let mut read = || values.next().expect("truncated controls");
    let count = read() as usize;
    let n = read() as usize;
    assert!((1..=1_200_000).contains(&count) && (1..=2049).contains(&n));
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
            Mode::new(omega, loss, std::array::from_fn(|_| read()), RATE)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(io::Error::other)?;
    if args.next_if(|s| s == "--bend-guide").is_some() {
        let count = args.next().unwrap().parse().expect("number of guide modes");
        for i in 0..4 {
            strings[i].bend(rows[i], ribbon[0], count);
        }
    }
    let (track, reach) = if args.next_if(|s| s == "--moving-contact").is_some() {
        let file = File::open(args.next().expect("contact offsets"))?;
        let track = moving_contact(file, count + 1, &rows)?;
        let reach = track
            .iter()
            .fold([0_f64; 2], |[a, b], &x| [a.min(x), b.max(x)]);
        if reach != [0.; 2] {
            for (i, s) in strings.iter_mut().enumerate() {
                s.travel(rows[i % 4], reach);
            }
        }
        (Some(track), reach)
    } else {
        (None, [0.; 2])
    };
    let short_spans = args.next_if(|s| s == "--short-spans").is_some();
    let cyclic = args.next_if(|s| s == "--twist-cycles").is_some();
    let mut impedance = strings.each_ref().map(|s| 2. * s.z);
    if args.next_if(|s| s == "--grooves").is_some() {
        for (i, s) in strings[..4].iter_mut().enumerate() {
            let k = args
                .next()
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| io::Error::other("supply all four groove stiffnesses in N/m"))?;
            let t = s
                .twist
                .as_mut()
                .ok_or_else(|| io::Error::other("groove needs torsion"))?;
            impedance[i] = t.guide(k, rows[i][0], afterlength, rows[i][9], s.z)?;
        }
    }
    if track.is_some() {
        // The delays are affine in the commanded distance. Test both
        // endpoints before launching waves, then return to the origin.
        for (k, s) in strings.iter_mut().enumerate() {
            for offset in reach {
                s.place(offset, 0.);
                if !s.resolves_near() {
                    return Err(io::Error::other(format!("unresolved approach on port {k}")));
                }
            }
            s.place(0., 0.);
        }
    }
    // A zero excursion has exactly the same fixed short transfers
    // as the equivalent run without a distance file.
    let track = track.filter(|_| reach != [0.; 2]);
    let bridge = Body::new(modes, impedance).map_err(io::Error::other)?;
    for i in 0..4 {
        let fluid = std::sync::Arc::new(std::array::from_fn(|_| {
            let (r, x) = (extra.next().unwrap(), extra.next().unwrap());
            assert!(r >= 0. && x >= 0. && (r + x).is_finite());
            (r, x)
        }));
        strings[i].immerse(fluid.clone())?;
        strings[i + 4].immerse(fluid)?;
        if short_spans && track.is_none() {
            // Each polarization has a reciprocal pair of fixed paths.
            // The guide can shorten one pair without changing the other.
            for k in [i, i + 4] {
                let wire = &strings[k];
                prepare(k, &wire.to_bridge, &wire.from_bridge)?;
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
                Mode::new(value(0), value(1), std::array::from_fn(|i| value(i + 2)), RATE)
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(io::Error::other)?;
        Some(Terminal::new(&mut strings, modes, short_spans)?)
    } else {
        None
    };
    // The span between two points fixed in space keeps part of the hand's
    // load whenever the line below it sags. Carried by a free body, all of
    // it has to reach the line. Mass and inertia are those of the body, and
    // the hand that holds it resists its motion, so that it does not bounce.
    let carrier = if args.next_if(|a| a == "--carrier").is_some() {
        let hold: [f64; 4] =
            std::array::from_fn(|_| args.next().and_then(|v| v.parse().ok()).unwrap_or(-1.));
        if !hold.iter().all(|v| v.is_finite() && *v >= 0.) || hold[0] == 0. || hold[1] == 0. {
            return Err(io::Error::other(
                "invalid carrier: kg, kg m², N s/m, N m s/rad",
            ));
        }
        Some(hold)
    } else {
        None
    };
    let opening = if args.next_if(|a| a == "--opening").is_some() {
        let file = File::open(args.next().expect("opening file"))?;
        Some(Opening::read(file, &bridge, n)?)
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
        opening,
        terminal,
        fingers,
        contact: track.map(Into::into),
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
            let mut layer = Layer::reference();
            layer.effusivity[0] = e;
            wire.rosin = patches(layer);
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
        let normal = match carrier {
            // Each strip rides on its share of the one body.
            Some([body, inertia, drag, twist]) => MovingSpan::new_balanced(
                RATE,
                hair[2],
                mass / count,
                tension / count,
                ei / count,
                qt,
                n as usize,
                BalancedCarrier {
                    c_y: drag / count,
                    c_theta: twist / count,
                    ..BalancedCarrier::free_body(body / count, inertia / count)
                },
                1,
            ),
            None => MovingSpan::new(
                RATE,
                hair[2],
                mass / count,
                tension / count,
                ei / count,
                qt,
                n as usize,
            ),
        };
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
            let incline = pivot_steps.is_some() && args.next_if(|a| a == "--incline").is_some();
            let cut = args.next_if(|a| a == "--cut-at-zero").is_some();
            let mut traverse = Traverse::new(roll, pivot_steps, cut)
                .ok_or_else(|| io::Error::other("invalid roll geometry"))?;
            if incline && !traverse.incline(rows.map(|r| [r[0], r[1], r[6]])) {
                return Err(io::Error::other("invalid supports for the inclined grip"));
            }
            let strip = BowStrip {
                span: normal,
                traverse,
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
    if cyclic || body.fingers.is_some() {
        // Interpolation stays between the two endpoint lengths. Check
        // both possible rays before spending a single sample on a draw.
        let farthest = reach[1];
        for i in 0..4 {
            let mut ratio = 1.0_f64;
            for (frame, (_, c)) in controls.iter().enumerate() {
                if !(c[i][0] > 0. && c[i][0] <= 1.) {
                    return Err(io::Error::other("invalid return distance"));
                }
                ratio = ratio.min(c[i][0]);
                if let Some(paths) = &body.fingers {
                    let p = paths[frame][i];
                    // A seated board can reactivate a zero-gain ray.
                    ratio = ratio.min(p.front[0]).min(p.rear[0]);
                }
            }
            for k in [i, i + 4] {
                strings[k].place(farthest, 0.);
                if !strings[k].resolves_stop(ratio) {
                    return Err(io::Error::other(format!("unresolved return on port {k}")));
                }
            }
            if !cyclic {
                continue;
            }
            let Some(t) = &mut strings[i].twist else {
                continue;
            };
            let shortest = ratio * t.full - t.short - 2. * t.inner.delay();
            t.cycles = Some(
                cycle_loss::CycleLoss::new(t.full, rows[i][9], shortest)
                    .ok_or_else(|| io::Error::other("unresolved cyclic torsion loss"))?,
            );
        }
    }
    let mut contacts = if args.next_if(|a| a == "--contact-loads").is_some() {
        let path = args.next().expect("contact probe file");
        let edges = if args.next_if(|a| a == "--edge-states").is_some() {
            let path = args.next().expect("edge history file");
            Some(probe_writer(path)?)
        } else {
            None
        };
        let air = if args.next_if(|a| a == "--opening-pressure").is_some() {
            assert!(body.opening.is_some(), "no opening to record");
            let path = args.next().expect("opening pressure file");
            Some(probe_writer(path)?)
        } else {
            None
        };
        assert!(args.next().is_none());
        Some(ContactHistory {
            loads: probe_writer(path)?,
            edges,
            air,
        })
    } else if let Some(option) = args.next() {
        let mut input = || {
            File::open(
                args.next()
                    .ok_or_else(|| io::Error::other("missing grip data"))?,
            )
        };
        if option == "--rehearse-starts" {
            let plan = Starts::read(input()?, &controls)?;
            assert!(args.next().is_none());
            practise(&controls, strings.to_vec(), body, shared, &plan, &mut out)?;
            return out.flush();
        }
        let (loads, grasp) = match option.as_str() {
            "--rehearse" => (None, None),
            "--rehearse-recovery" if body.fingers.is_some() => {
                (Some(grip_trials(input()?, &controls)?), None)
            }
            "--rehearse-grip" if body.fingers.is_some() => {
                (None, Some(Grasp::read(input()?, &controls)?))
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
            grasp.as_ref(),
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
        None,
        contacts.as_mut(),
    )?
    .0;
    if let Some(mut history) = contacts {
        history.loads.flush()?;
        for probe in [&mut history.edges, &mut history.air].into_iter().flatten() {
            probe.flush()?;
        }
    }
    // For each prewarped midpoint mode the excess of input work over
    // dissipation is nonnegative stored energy (scaled by its time warp).
    if let Some(t) = body.terminal {
        let loss = t.response.dissipated();
        assert!(loss <= t.work + 1e-9 * t.work.abs().max(1.));
        eprintln!("terminal work {:.9} J, loss {loss:.9} J", t.work);
    }
    let mut loss = body.bridge.dissipated();
    if let Some(Opening { heat: [thin, wake], .. }) = body.opening {
        loss += thin + wake;
        eprintln!("opening: viscous {thin:.9} J, separated flow {wake:.9} J");
    }
    assert!(loss <= work + 1e-9 * work.abs().max(1.));
    eprintln!("shell work {work:.9} J, solid + diagonal radiation loss {loss:.9} J");
    out.flush()
}

const EFFORT: [f64; 5] = [1., 1.125, 0.875, 1.25, 0.75];

// A constant grasp geometry, with five possible sets of muscle demands
// per millisecond. The pad and tendon states belong to the player, not
// to any one effort. The input carries no predicted contact forces.
struct Grasp {
    handle: Handle,
    frames: Vec<[f64; 26]>,
}

impl Grasp {
    fn read(input: impl Read, controls: &[Gesture]) -> io::Result<Self> {
        fn row<const N: usize>(reader: &mut impl Read) -> io::Result<[f64; N]> {
            let mut data = [0.; N];
            for x in &mut data {
                let mut bytes = [0; 8];
                reader.read_exact(&mut bytes)?;
                *x = f64::from_le_bytes(bytes);
                if !x.is_finite() {
                    return Err(io::Error::other("non-finite grasp input"));
                }
            }
            Ok(data)
        }
        let mut file = io::BufReader::new(input);
        if row::<5>(&mut file)? != EFFORT {
            return Err(io::Error::other("unexpected grip effort order"));
        }
        let mut digits = Vec::with_capacity(4);
        for _ in 0..4 {
            let card = row(&mut file)?;
            let middle = row(&mut file)?;
            let [across, down, arm] = row(&mut file)?;
            // Match the live grasp and FGR2. Only the exact zero pair
            // places the bearing on the tip instead of the middle link.
            let site = (middle != [0., 0.]).then_some(middle);
            let system = finger_contact::Finger::from_card(card, site, false)
                .and_then(|finger| finger.mechanics(across, down))
                .ok_or_else(|| io::Error::other("unreachable grip"))?;
            digits.push((system, arm));
        }
        let mut frames = Vec::with_capacity(controls.len());
        for (index, (_, gesture)) in controls.iter().enumerate() {
            // Weight moment, lever to the resultant, four load shares,
            // then four recruitment targets for each effort.
            let frame = row::<26>(&mut file)?;
            let total = gesture.iter().map(|c| c[3]).sum::<f64>();
            let loaded = total > 0.;
            let share = &frame[2..6];
            if frame[1..].iter().any(|&x| x < 0.)
                || !total.is_finite()
                || (loaded && index == 0)
                || loaded != (frame[1] > 0.)
                || share.iter().zip(gesture).any(|(&q, c)| {
                    c[3] < 0. || (q > 0.) != (c[3] > 0.) || (q * total - c[3]).abs() > 1e-12 * total
                })
            {
                return Err(io::Error::other("inconsistent grip geometry or lift"));
            }
            frames.push(frame);
        }
        if file.read(&mut [0])? != 0 {
            return Err(io::Error::other("excess grip commands"));
        }
        Ok(Self {
            handle: Handle(digits.try_into().unwrap_or_else(|_| unreachable!())),
            frames,
        })
    }

    fn advance(&self, hand: &mut [finger_contact::Motion; 4], t: usize, choice: usize) -> [f64; 4] {
        let frame = &self.frames[t];
        // Even in flight advance all four fingers, but exert no load.
        let goals = std::array::from_fn(|j| frame[6 + 4 * choice + j]);
        let normal = self.handle.advance(hand, goals).load(frame[0], frame[1]);
        std::array::from_fn(|k| normal * frame[2 + k])
    }
}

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
// Emit efforts. A dynamic grip also returns the four loads for comparison
// against a fresh replay. Playback never splices states or uses trial audio.
fn rehearse(
    controls: &[Gesture],
    mut strings: Vec<Wire>,
    mut body: Supports,
    mut shared: Option<SharedBow>,
    loads: Option<&[Vec<[f64; 4]>]>,
    grasp: Option<&Grasp>,
    out: &mut impl Write,
) -> io::Result<()> {
    let mut begin = 0;
    let mut changes = 0;
    let mut attempts = 0;
    let mut hand = Default::default();
    out.write_all(&1_f64.to_le_bytes())?;
    if let Some(grasp) = grasp {
        for force in grasp.advance(&mut hand, 0, 0) {
            out.write_all(&force.to_le_bytes())?;
        }
    }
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
        let mut selected = Vec::new();
        for (i, factor) in EFFORT.into_iter().enumerate() {
            let mut trial = strings.clone();
            let mut shell = body.clone();
            let mut bow = shared.clone();
            let mut scale = factor;
            let mut fingers = hand.clone();
            if let Some(grasp) = grasp {
                // The common lift frame has already been integrated.
                for (t, (_, row)) in gesture.iter_mut().enumerate().skip(1) {
                    let forces = grasp.advance(&mut fingers, begin + t, i);
                    for (wire, force) in row.iter_mut().zip(forces) {
                        wire[3] = force;
                    }
                }
                scale = 1.;
            } else if let Some(loads) = loads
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
                None,
            )?;
            attempts += 1;
            // Still stop at the first acceptable stroke. If none passes,
            // prefer a grip that recovers over sustained multiple slips.
            let quality = if loads.is_some() || grasp.is_some() {
                -deficit
            } else {
                lock
            };
            if quality > score {
                best = Some((factor, trial, shell, bow, fingers));
                if grasp.is_some() {
                    selected.clear();
                    selected.extend(gesture[1..].iter().map(|(_, row)| row.map(|c| c[3])));
                }
                score = quality;
            }
            if lock >= MIN_LOCK {
                break;
            }
        }
        let (factor, trial, shell, bow, fingers) = best.unwrap();
        changes += usize::from(factor != 1.);
        strings = trial;
        body = shell;
        shared = bow;
        hand = fingers;
        for t in 0..end - begin {
            out.write_all(&factor.to_le_bytes())?;
            if let Some(row) = selected.get(t) {
                for force in row {
                    out.write_all(&force.to_le_bytes())?;
                }
            }
        }
        begin = end;
    }
    eprintln!("Rehearsal: {attempts} physical trials, {changes} pressure changes");
    Ok(())
}

// One draw of the plan: where its load is laid on, and what it sounds.
struct Start {
    lay: usize,
    parts: Vec<Part>,
}

// Rows of the controls through which the drive holds one line at one
// length. The first part of a draw has to catch. Later parts only have to
// keep going when the line is stopped at another length.
struct Part {
    begin: usize,
    end: usize,
    wire: usize,
    line: release_history::Line,
}

impl Part {
    fn mark(&self, rows: &[Gesture], forces: &[[f64; 4]], at: usize) -> release_history::Chatter {
        let last = self.end.min(at + rows.len() - 1);
        let held = (self.begin..last)
            .rev()
            .find(|&t| rows[t - at].1[self.wire][3] > 0.)
            .unwrap_or(self.begin);
        let span = (self.begin - at) * BLOCK..(held + 1 - at) * BLOCK;
        let force: Vec<f64> = forces[span.clone()].iter().map(|f| f[self.wire]).collect();
        let speed: Vec<f64> = span
            .map(|q| {
                let [a, b] = [0, 1].map(|n| rows[q / BLOCK + n].1[self.wire][2]);
                a + (b - a) * (q % BLOCK) as f64 / BLOCK as f64
            })
            .collect();
        release_history::chatter(&force, &speed, self.line, RATE)
    }
}

// Loads to try, in order of preference: over the plan while the contact
// catches, and over the plan for the draw. `catching` fades between them.
struct Starts {
    good: f64,
    most: f64,
    tries: Vec<[f64; 2]>,
    starts: Vec<Start>,
    catching: Vec<f64>,
}

impl Starts {
    fn read(mut input: impl Read, controls: &[Gesture]) -> io::Result<Self> {
        let mut bytes = Vec::new();
        input.read_to_end(&mut bytes)?;
        let data: Vec<f64> = bytes
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let bad = || io::Error::other("invalid list of starts");
        let [count, tries, good, most] = *data.first_chunk().ok_or_else(bad)?;
        let (n, k) = (count as usize, tries as usize);
        let sound = data.iter().all(|x| x.is_finite() && *x >= 0.) && k > 0 && most > 0.;
        if !sound || data.len() != 4 + 2 * k + 7 * n + controls.len() {
            return Err(bad());
        }
        let (tries, rest) = data[4..].split_at(2 * k);
        let (rows, catching) = rest.split_at(7 * n);
        // Rows that share their first number are parts of the same draw.
        let mut starts: Vec<Start> = Vec::new();
        for r in rows.chunks_exact(7) {
            let part = Part {
                begin: r[1] as usize,
                end: r[2] as usize,
                wire: r[3] as usize,
                line: release_history::Line {
                    hz: r[4],
                    station: r[5],
                    impedance: r[6],
                },
            };
            let lay = r[0] as usize;
            if lay == 0
                || lay > part.begin
                || part.begin >= part.end
                || part.end >= controls.len()
                || part.wire > 3
            {
                return Err(bad());
            }
            match starts.last_mut() {
                Some(draw) if draw.lay == lay => draw.parts.push(part),
                _ => starts.push(Start {
                    lay,
                    parts: vec![part],
                }),
            }
        }
        // Between two draws the state is taken: each needs a row of its own.
        if !starts.windows(2).all(|p| {
            p[0].lay + 1 < p[1].lay && p[0].parts.iter().all(|part| part.begin < p[1].lay)
        }) {
            return Err(bad());
        }
        Ok(Self {
            good,
            most,
            tries: tries.chunks_exact(2).map(|t| [t[0], t[1]]).collect(),
            starts,
            catching: catching.to_vec(),
        })
    }
}

// Whether a dry contact catches depends on what still travels along the
// line, so a load that was good after a short run-up can fail in place.
// Here every try begins from the complete state after all draws before it.
// The first load in order of preference that catches is kept, or the best.
// Writes the four loads of every row. Playing them again from rest gives
// the same history to the last bit. Only the support force is judged.
fn practise(
    controls: &[Gesture],
    strings: Vec<Wire>,
    body: Supports,
    shared: Option<SharedBow>,
    plan: &Starts,
    out: &mut impl Write,
) -> io::Result<()> {
    type State = (Vec<Wire>, Supports, Option<SharedBow>);
    const HANDS: usize = 7;
    fn advance(state: &mut State, rows: &[Gesture]) -> io::Result<Vec<[f64; 4]>> {
        let mut forces = Vec::with_capacity(rows.len() * BLOCK);
        let (strings, body, shared) = state;
        play(rows, 1., strings, body, shared.as_mut(), None, Some(&mut forces), None)?;
        Ok(forces)
    }
    let mut state = (strings, body, shared);
    let mut rows = controls.to_vec();
    let mut at = 0;
    for (index, start) in plan.starts.iter().enumerate() {
        if start.lay > at + 1 {
            advance(&mut state, &rows[at..start.lay])?;
            at = start.lay - 1;
        }
        let stop = plan
            .starts
            .get(index + 1)
            .map_or(controls.len() - 1, |next| next.lay - 1);
        let attempt = |k: usize| -> io::Result<_> {
            let [catch, draw] = plan.tries[k];
            let mut part = rows[at..=stop].to_vec();
            for (t, (_, row)) in part.iter_mut().enumerate().skip(1) {
                let share = draw * ((catch / draw - 1.) * plan.catching[at + t] + 1.);
                let whole = row.iter().map(|c| c[3]).sum::<f64>().max(1e-9);
                for c in row {
                    c[3] *= share.min(plan.most / whole);
                }
            }
            let mut trial = state.clone();
            let forces = advance(&mut trial, &part)?;
            let marks: Vec<_> = start
                .parts
                .iter()
                .map(|p| p.mark(&part, &forces, at))
                .collect();
            // A later part that carries on loses a few periods at the change.
            let later: f64 = marks[1..]
                .iter()
                .map(|m| (m.lost - plan.good).max(0.))
                .sum();
            let cost = marks[0].cost() + later;
            Ok((k, cost, marks[0], trial, part))
        };
        let mut best = attempt(0)?;
        let (first, planned) = (best.1, best.2);
        let mut next = 1;
        while best.1 >= plan.good && next < plan.tries.len() {
            let batch = next..(next + HANDS).min(plan.tries.len());
            next = batch.end;
            let results = std::thread::scope(|scope| {
                let hands: Vec<_> = batch.map(|k| scope.spawn(move || attempt(k))).collect();
                hands
                    .into_iter()
                    .map(|h| h.join().expect("a try stopped"))
                    .collect::<io::Result<Vec<_>>>()
            })?;
            for result in results {
                // In order, so that the choice never depends on the threads.
                if best.1 >= plan.good && result.1 < best.1 {
                    best = result;
                }
            }
        }
        let (k, cost, mark, trial, part) = best;
        eprintln!(
            "start {index} try {k} wait {:.6} lost {:.6} first {:.6} {:.6} cost {cost:.6} {first:.6}",
            mark.wait, mark.lost, planned.wait, planned.lost
        );
        state = trial;
        rows[at + 1..=stop].copy_from_slice(&part[1..]);
        at = stop;
    }
    for (_, row) in &rows {
        for wire in row {
            out.write_all(&wire[3].to_le_bytes())?;
        }
    }
    Ok(())
}

struct ContactHistory {
    loads: BufWriter<File>,
    edges: Option<BufWriter<File>>,
    air: Option<BufWriter<File>>,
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
    mut support: Option<&mut Vec<[f64; 4]>>,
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
        body.place(strings, 0.);
        for (s, c) in strings.iter_mut().zip(start) {
            if let Some(t) = &mut s.twist
                && let Some(cycles) = &mut t.cycles
            {
                let samples = t.full * c[0] - t.short - 2. * t.inner.delay();
                cycles.prepare(samples, t.finger.transmission());
            }
        }
        for step in 0..BLOCK {
            let t = step as f64 / BLOCK as f64;
            let mut row = [0.0_f64; 3 + 2 * PORTS + 4 + 4 + 2];
            body.place(strings, t);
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
            let mut free = std::array::from_fn(|i| incoming[i] + tail[i]);
            for (s, v) in strings[..4].iter_mut().zip(&mut free) {
                if let Some(t) = &mut s.twist
                    && let Some(g) = &mut t.groove
                {
                    *v = g.incident(*v, &t.bridge, t.short / 2.);
                }
            }
            let (loads, bridge) = body.step(free);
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
                    row[3 + 2 * PORTS + i] = s.rosin[1].temperature_rise();
                    row[7 + 2 * PORTS + i] = s.rosin[0].temperature_rise();
                }
                row[3 + i] = -loads[i];
                row[3 + PORTS + i] = bridge[i];
                // Record the velocity that does work on the structure.
                // Both transverse spans see the velocity of the axis.
                let mut axis = bridge[i];
                if let Some(t) = &mut s.twist
                    && let Some(g) = &mut t.groove
                {
                    axis = g.scatter(bridge[i], loads[i]);
                }
                s.from_bridge.push(axis - incoming[i]);
                let terminal = body
                    .terminal
                    .as_mut()
                    .map(|t| (&mut t.outward[i], reflection.as_ref().unwrap().0[i]));
                s.send(axis - tail[i], terminal);
            }
            if let Some(edges) = contacts.as_mut().and_then(|c| c.edges.as_mut()) {
                edges.write_all(&[tag])?;
            }
            if let Some(air) = contacts.as_mut().and_then(|c| c.air.as_mut()) {
                let drop = body.opening.as_ref().map_or(0., |o| o.drop);
                air.write_all(&(drop as f32).to_le_bytes())?;
            }
            if let Some(forces) = support.as_mut() {
                forces.push(std::array::from_fn(|k| row[3 + k]));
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
    fn g1_moving_load_resolves_both_flights_to_a_rolling_guide() {
        // A 100 m/s cable and a twist speed of 1600 m/s. The edge
        // nearest the support is exactly 2 mm inside the load centre.
        let row = [0.4, 40., 0.004, 0., 0., 0., 0.04, 2000., 0.3, 30.];
        let width = 0.004 * 3.0_f64.sqrt();
        let mut cable = Wire::new(row, [16000., 1., 0.61], 0.1, [width, 0.003]);
        cable.travel(row, [-0.037, 0.]);
        cable
            .twist
            .as_mut()
            .unwrap()
            .guide(1e5, 0.4, 0.1, 30., cable.z)
            .unwrap();
        let offset = 1600. / RATE + 0.002 - row[6];
        cable.place(offset + 0.0001, 0.);
        assert!(cable.resolves_near());
        cable.place(offset - 0.0001, 0.);
        assert!(!cable.resolves_near());
        cable.twist = None;
        assert!(cable.resolves_near());
        cable.place(-0.037, 0.);
        assert!(!cable.resolves_near());
    }

    #[test]
    fn g1_stop_resolution_follows_the_transit_from_the_far_contact() {
        // At c=100 m/s and L=0.4 m a quarter length leaves 0.06 m
        // less half the contact separation, or >50 samples at 48 kHz.
        let row = [0.4, 40., 0.004, 0., 0., 0., 0.04, 2000., 0.3, 30.];
        let mut wire = Wire::new(row, [16000., 1., 0.61], 0.1, [0.012, 0.003]);
        let high = Returns {
            front: [0.25, 1.],
            rear: [1., 0.],
        };
        assert!(high.valid() && wire.resolves_stop(high.front[0]));
        assert!(!wire.resolves_stop(0.105)); // inside the ribbon
        assert!(!wire.resolves_stop(0.12)); // unresolved twist only
        wire.twist = None;
        assert!(wire.resolves_stop(0.12));
        wire.travel(row, [0., 0.06]);
        wire.place(0.06, 0.);
        assert!(!wire.resolves_stop(0.25));
    }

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
    fn g0_split_span_preserves_static_reaction() {
        // A short loaded conveyor belt. Each propagation leg must carry a
        // steady characteristic unchanged, including beyond a point load.
        let row = [0.65, 100., 0.01, 5.6e-5, 0., 0., 0.05, 0., 0., 0.];
        let gap = 15.9 * 100. / RATE;
        let mut wires = guides(false);
        wires[0] = Wire::new(row, [16000., 1., 0.61], gap, [0.012, 0.003]);
        wires[1] = Wire::new(row, [16000., 1., 0.61], 2. * gap, [0.012, 0.003]);
        wires[1].attach(row, 2. * gap, gap, 0.002);
        let mut bank = Terminal::new(&mut wires, vec![], true).unwrap();
        let [first, second, ..] = &mut *wires;
        let w = second.weight.as_mut().unwrap();
        for leg in bank.outward.iter_mut().take(2).chain([
            &mut w.far,
            &mut w.outward,
            &mut first.tail,
            &mut second.tail,
        ]) {
            for _ in 0..HISTORY {
                leg.push(1.);
            }
            let dc = leg.read(leg.nominal());
            assert!((dc - 1.).abs() < 1e-13, "static transfer {dc}");
        }
        let mut wire = Wire::new(row, [16000., 1., 0.61], 190. / RATE, [0.012, 0.003]);
        assert!(wire.split_return().is_err());
    }

    #[test]
    fn g1_two_fixed_returns_have_the_right_delay_and_polarity() {
        for weighted in [false, true] {
            let mut wires = guides(weighted);
            let mut bank = Terminal::new(&mut wires, vec![], false).unwrap();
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
            let mode = Mode::new(900., damping, [1., -0.75, 0., 0., 0., 0.35, 0., 0.], RATE).unwrap();
            let mut bank = Terminal::new(&mut wires, vec![mode], false).unwrap();
            let mut total = 0.;
            let mut movement = 0.;
            for i in 0..1000 {
                let a: Ports =
                    std::array::from_fn(|j| bank.outward[j].read(bank.outward[j].nominal()));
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
        let mut p = path(1.25, 5208., 0., 0., 0., 0.);
        p.push(1.);
        assert_eq!(p.read(1.), 1.);
        assert_eq!(p.read(1.25), 0.75);
        p.push(0.);
        assert_eq!(p.read(1.25), 0.25);
        assert_eq!(p.read(2.), 1.);
    }

    #[test]
    fn g1_towed_cable_impulse_reaches_both_sides_of_guide() {
        // Matched lateral and surface impedances (1 N s/m). No groove
        // stiffness, stationary guide. A unit incident spin partitions
        // equally among four outgoing waves. Only the return toward
        // the source is inverted. Include attenuation on both trips.
        let q = 50.;
        let row = [1., 100., 0.01, 0., 0., 0., 0.125, RATE / 32., 1., q];
        let mut cable = Wire::new(row, [16000., 1., 0.61], 0.25, [0., 0.003]);
        let t = cable.twist.as_mut().unwrap();
        assert!(t.guide(-1., 1., 0.25, q, cable.z).is_err());
        let z = t.guide(0., 1., 0.25, q, cable.z).unwrap();
        assert_eq!(z, 1.);
        let attenuation = (-PI / (16. * q)).exp();
        for tick in 0..=10 {
            let back = t.incident(0.)[0];
            let g = t.groove.as_mut().unwrap();
            let force = z * g.incident(0., &t.bridge, t.short / 2.);
            let axis = g.scatter(0., force);
            let expected = match tick {
                2 => 0.5 * attenuation,
                10 => -0.25 * attenuation.powi(5),
                _ => 0.,
            };
            assert!((axis - expected).abs() < 1e-14, "axis at {tick}");
            let echo = if tick == 4 {
                -0.5 * attenuation.powi(2)
            } else {
                0.
            };
            assert!((back - echo).abs() < 1e-14, "reflection at {tick}");
            t.bridge.push(if tick == 0 { 1. } else { 0. });
        }
    }

    #[test]
    fn g1_same_step_torsion_return_matches_both_scattered_velocities() {
        let mut t = Twist {
            z: 0.41,
            full: 9.,
            short: 0.63,
            bridge: path(0.63, 1., 0., 0., 0., 0.),
            groove: None,
            finger: path(8., 1., 0., 0., 0., 0.),
            cycles: None,
            inner: Span::new(0.15).unwrap(),
            drift: 0.,
        };
        t.inner.scatter([-0.21, 0.39], [0.; 2]);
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
    fn g0_grasp_reads_mid_link_contacts_and_a_little_fingertip_together() {
        let read = |tip: [f64; 2]| {
            let mut data = EFFORT.to_vec();
            for (digit, site) in [
                [13.5, 7.565, 55.56, 12.40, 45.],
                [14.124, 7.832, 58.34, 12.23, 16.],
                [14.664, 7.12, 54.49, 12.35, -6.],
                [tip[0], tip[1], 51., 20., -33.],
            ]
            .into_iter()
            .enumerate()
            {
                let hand = finger_contact::HAND_MM[digit];
                data.extend(hand[..9].iter().chain(&site).map(|x| x * 0.001));
            }
            let bytes: Vec<_> = data.into_iter().flat_map(f64::to_le_bytes).collect();
            Grasp::read(bytes.as_slice(), &[])
        };
        read([0., 0.]).unwrap();
        assert!(read([0., 7.]).is_err());
        assert!(read([11., 0.]).is_err());
    }

    #[test]
    fn g3_lift_carries_grip_state_but_applies_no_string_load() {
        // Use the same index geometry at each of four test levers.
        let finger = finger_contact::Finger::from_card(
            [46.3, 27., 18.3, 15.48, 10.71, 7.71, 16.78, 9.07, 8.5].map(|x| x * 0.001),
            Some([0.0135, 0.0075]),
            false,
        )
        .unwrap();
        let mut lift = [0.; 26];
        lift[6] = 4.;
        let mut draw = [0.; 26];
        draw[1..4].copy_from_slice(&[0.25, 0.75, 0.25]);
        let grasp = Grasp {
            handle: Handle([(finger.mechanics(0.055, 0.012).unwrap(), 0.04); 4]),
            frames: vec![lift, draw],
        };
        let mut held = Default::default();
        for _ in 0..90 {
            assert_eq!(grasp.advance(&mut held, 0, 0), [0.; 4]);
        }
        let mut fresh = Default::default();
        assert_eq!(grasp.advance(&mut fresh, 1, 1), [0.; 4]);
        let [a, b, _, _] = grasp.advance(&mut held, 1, 1);
        assert!(a > 0. && (a - 3. * b).abs() < 1e-12);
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
            let mut film = patches(Layer::reference());
            let mut loads = [0.8; 2];
            loads[i] = 0.;
            let (f, u) = tractions([2., -2.], loads, [1.58; 2], 0.26, &mut film).unwrap();
            assert_eq!((f[i], film[i].temperature_rise()), (0., 0.));
            assert!(f[1 - i] * u[1 - i] > 0. && film[1 - i].temperature_rise() > 0.);
            for j in 0..2 {
                assert!(([2., -2.][j] - u[j] - 1.58 * f[j] - 0.26 * f[1 - j]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn g1_rollers_settling_under_a_transfer_tip_both_edges_of_a_belt() {
        // Two supports centred on 160 mm cables under 100 and 200 N.
        // Transfer 0.2 N in 20 ms. From the two vertical components of
        // tension, the first rises 80 µm and the second drops 40 µm.
        // Removing translation leaves 60 µm per side, or 3 mm/s.
        let belt = BowStrip {
            span: MovingSpan::new(RATE, 0.6, 0.006, 70., 0., 20., 32),
            traverse: Traverse::new([0.; 3], Some(32 * BLOCK as u32), false).unwrap(),
        };
        let mut cables = [[0.16, 100., 0.08]; 4];
        cables[2][1] = 200.;
        for edge in [0.25, 0.75] {
            let mut tilted = belt.clone();
            let mut level = belt.clone();
            assert!(tilted.traverse.incline(cables));
            // Equal initial sag. The tilt begins with the transfer.
            for n in 0..=20 * BLOCK {
                let transfer = 10. * n as f64 / RATE;
                let mut rollers = [0., 0.4 - transfer, 0.8 + transfer, 0.].map(|drive| Contact {
                    fraction: 0.48,
                    drive,
                    free: 0.,
                    mobility: 0.3,
                });
                rollers[2].fraction = 0.52;
                let a = tilted.press(rollers, edge);
                if n > 0 {
                    rollers[1].free = 0.003;
                    rollers[2].free = -0.003;
                }
                let b = level.press(rollers, edge);
                assert!(a[1] + a[2] > 0.);
                assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-10));
            }
        }
    }

    #[test]
    fn g3_crossing_releases_at_separation_and_does_not_recatch_the_unloaded_string() {
        let mut bow = BowStrip {
            span: MovingSpan::new(RATE, 0.61, 0.0062, 70., 2.108e-4, 20., 64),
            traverse: Traverse::new([0.001, 0.0014, 0.0016], None, false).unwrap(),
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
        pivot.traverse.pivot_steps = Some(32 * BLOCK as u32);
        let mut level = bow.clone();
        level.traverse.roll = [0.; 3];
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
        assert!(pivot.traverse.bearing[1]);
        bow.traverse.roll_steps = 36 * BLOCK as u32 - 1;
        assert!(initial[1] > 0. && initial[2] > 0.);
        ports[1].drive = 0.;
        let mut cut = bow.clone();
        cut.traverse.cut_at_zero = true;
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
        stopped.traverse.roll = [0.; 3];
        let mut separated = false;
        for _ in 0..=bow.traverse.roll_steps {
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
        let mut first = patches(Layer::reference());
        let mut second = first.clone();
        let link = 0.2;
        let [(f, u), (g, v)] =
            double_stop([moving, port], loads, link, [&mut first, &mut second]).unwrap();
        assert!(u.iter().all(|s| *s > 0.) && first.iter().all(|r| r.temperature_rise() > 0.));
        assert_eq!(v, [0.; 2]);
        assert!(second.iter().all(|r| r.temperature_rise() == 0.));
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
        assert!(!first[0].is_sliding() && f[1] > 0. && g[1] < 0.);
    }

    #[test]
    fn g0_coupled_slip_uses_the_other_contact_velocity() {
        let mut r = patches(Layer::reference());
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
        assert!(partial && r[0].temperature_rise() != r[1].temperature_rise());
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
    fn g2_trolley_running_out_on_a_cable_follows_the_lever_rule() {
        // 1 N hangs from a lossless cable between rigid anchors and runs
        // from 0.1 to 0.2 m of 0.6 m. Averaged over a round trip, the near
        // anchor carries what the support of a plank would.
        let scale = 48_000. / RATE;
        let width = 4. * 100. / RATE * 3.0_f64.sqrt();
        let row = [0.6 * scale, 100., 0.01, 0., 0., 0., 0.1 * scale, 0., 0., 0.];
        let mut s = Wire::new(row, [10000., 10., 0.61], 0.116, [width, 0.001]);
        let reach = 0.1 * scale;
        s.travel(row, [0., reach]);
        let trips = 60;
        for trip in 0..trips {
            let mut total = 0.;
            for k in 0..576 {
                let way = f64::from(trip * 576 + k) / f64::from(trips * 576);
                s.place(reach * way, reach / f64::from(trips * 576));
                let incoming = s.to_bridge.read(s.short);
                s.scatter(s.outside(1., 1.), ribbon_load(1.));
                s.from_bridge.push(-incoming);
                total += 2. * s.z * incoming;
            }
            let x = 0.1 * scale + reach * (f64::from(trip) + 0.5) / f64::from(trips) + width / 6.;
            let share = 1. - x / (0.6 * scale);
            assert!(
                (total / 576. - share).abs() < 0.002,
                "{trip}: {total} {share}"
            );
        }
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
            let before = w.mount.mass_velocity_m_s().unwrap();
            let [x, y] = w.mount.scatter_pair([a, b]).unwrap();
            let speed = w.mount.mass_velocity_m_s().unwrap();
            let balance = wire.z * (a * a + b * b - x * x - y * y) / RATE;
            let kinetic = 0.5 * 0.0026 * (speed * speed - before * before);
            assert!((balance - kinetic).abs() < 1e-18);
        }
    }

    #[test]
    fn g1_lossless_fractional_transit() {
        for offset in 0..=16 {
            let transit = 15. + f64::from(offset) / 16.;
            let mut path = path(transit, 200., 0., 0., 0., 1.);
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
    fn g3_opposite_notch_loads_rock_the_body_and_conserve_port_work() {
        let shape = [1., 0.25, -0.25, -1., 0.5, 0.2, -0.2, -0.5];
        let z = [3., 2., 2., 3., 3., 2., 2., 3.];
        let mut body = Body::new(vec![Mode::new(1200., 31., shape, RATE).unwrap()], z).unwrap();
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
                    Mode::new(900., 25., [2., 1., 0., -1., -2., 0., -1., 0.], RATE).unwrap(),
                    Mode::new(1260., 40., [1.; PORTS], RATE).unwrap(),
                ],
                [1.; PORTS],
            ).unwrap();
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
        let mut mode = Mode::new(400. * PI, loss, [shape; PORTS], RATE).unwrap();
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
