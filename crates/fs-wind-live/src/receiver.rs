//! One-way propagation from the bell and each chimney. Interference
//! happens at the receiver with an independent delay for each outlet.
use crate::air::Column;
use crate::bell;
use crate::profile::{Gas, HOLES, Profile};
use crate::{DT, SAMPLE_RATE};
use std::f64::consts::{PI, TAU};
use std::sync::{Arc, OnceLock};

const TAPS: usize = 60 * crate::RESOLUTION + 1;
const DELAY: usize = 2048 * crate::RESOLUTION;

// The room receives each source independently, before any spreading,
// propagation delay or interference. Apply the receiver's sampling aperture.
pub(crate) struct Outlets {
    history: Vec<[f64; TAPS]>,
    pos: usize,
}

impl Outlets {
    pub fn new(ports: usize) -> Self {
        Self {
            history: vec![[0.; TAPS]; ports + 1],
            pos: 0,
        }
    }
    pub fn step(&mut self, bore: &Column) {
        let (bell, holes) = self.history.split_last_mut().unwrap();
        bell[self.pos] = bore.bell_flow;
        for (i, h) in holes.iter_mut().enumerate() {
            h[self.pos] = bore.flow(i);
        }
        self.pos = (self.pos + 1) % TAPS;
    }
    pub fn read(&self, receiver: &Receiver, dest: &mut [f64]) {
        assert_eq!(dest.len(), self.history.len());
        for (out, h) in dest.iter_mut().zip(&self.history) {
            let (newer, older) = h.split_at(self.pos);
            *out = older
                .iter()
                .chain(newer)
                .zip(&receiver.chimneys.filter)
                .map(|(x, c)| x * c)
                .sum();
        }
    }
}

#[derive(Copy, Clone)]
struct Path {
    lag: usize,
    first: f64,
    second: f64,
}

impl Path {
    fn new(distance: f64) -> Self {
        let air = Gas::room();
        let samples = distance / (air.c() * DT);
        let weight = air.density / (4.0 * PI * distance);
        assert!(samples >= 1.0 && samples + 1.0 < DELAY as f64);
        Self {
            lag: samples as usize,
            first: weight * (1.0 - samples.fract()),
            second: weight * samples.fract(),
        }
    }

    #[inline]
    fn send(self, cursor: usize, flow: f64, delay: &mut [f64]) {
        let j = cursor + self.lag;
        delay[j % DELAY] += flow * self.first;
        delay[(j + 1) % DELAY] += flow * self.second;
    }
}

pub(crate) struct Receiver {
    holes: [Path; HOLES],
    bell: Path,
    chimneys: Arrivals,
    flare: Arrivals,
    base: usize,
    directional: bool,
}

// Keep the two linear radiation terms separate all the way through
// decimation. Both retain their physical polarity and arrival time.
struct Arrivals {
    delay: Vec<f64>,
    previous: f64,
    history: Vec<f64>,
    filter: Vec<f64>,
    pos: usize,
}

impl Arrivals {
    fn new(filter: Vec<f64>) -> Self {
        Self {
            delay: vec![0.; DELAY],
            previous: 0.,
            history: vec![0.; filter.len()],
            filter,
            pos: 0,
        }
    }
    fn advance(&mut self, base: usize) {
        let received = std::mem::take(&mut self.delay[base]);
        self.history[self.pos] = (received - self.previous) / DT;
        self.pos = (self.pos + 1) % self.history.len();
        self.previous = received;
    }

    fn pressure(&self) -> f64 {
        self.filtered(&self.filter)
    }

    fn filtered(&self, filter: &[f64]) -> f64 {
        let (older, newer) = self.history.split_at(self.pos);
        newer
            .iter()
            .chain(older)
            .zip(filter)
            .map(|(a, b)| a * b)
            .sum()
    }
}

impl Receiver {
    /// Free-space component of an array of volume sources. Locations
    /// and listener share one Cartesian frame in m. Bell comes last.
    #[cfg(all(feature = "folded-player", any(test, target_arch = "wasm32")))]
    pub(super) fn direct(
        profile: &Profile,
        mic: [f64; 3],
        source: impl Fn(usize) -> [f64; 3],
    ) -> Option<Self> {
        let mut view = Self::new(profile, 0.5, 0., false);
        for (i, p) in view.holes.iter_mut().chain([&mut view.bell]).enumerate() {
            let [x, y, z] = source(i);
            let r = (x - mic[0]).hypot(y - mic[1]).hypot(z - mic[2]);
            if !(1.0..(DELAY - 1) as f64).contains(&(r / (Gas::room().c() * DT))) {
                return None;
            }
            *p = Path::new(r);
        }
        Some(view)
    }

    /// Retarded paths from a curved source array, in metres from the
    /// inlet. Receiver directivity is referred to the last tangent.
    #[cfg(all(feature = "valve-player", any(test, target_arch = "wasm32")))]
    pub(super) fn array(profile: &Profile, mic: [f64; 3]) -> Option<Self> {
        let path = |i| {
            let ([x, y, z], [a, b, c]) = crate::profile::outlet_pose(profile, i)?;
            let [u, v, w] = [mic[0] - x, mic[1] - y, mic[2] - z];
            let r = u.hypot(v).hypot(w);
            let n = r / (Gas::room().c() * DT);
            if !(bell::LEAD as f64 + 1. ..(DELAY - 1) as f64).contains(&n) {
                return None;
            }
            Some((Path::new(r), ((a * u + b * v + c * w) / r).clamp(-1., 1.)))
        };
        let mut view = Self::new(profile, 0.5, 0., true);
        for (i, p) in view.holes.iter_mut().enumerate() {
            *p = path(i)?.0;
        }
        let (mut last, cosine) = path(profile.ports)?;
        last.lag -= bell::LEAD;
        view.bell = last;
        view.flare = Arrivals::new(response(profile, cosine, &view.chimneys.filter));
        Some(view)
    }

    // Two coordinates from the bell. Side is towards the front (+z)
    // of the keywork. Use the same rim centres as the displayed geometry.
    pub fn new(profile: &Profile, axial: f64, radial: f64, directional: bool) -> Self {
        let holes = profile.holes.map(|h| {
            let d = axial + profile.length - h.x;
            if !directional {
                return Path::new(d.hypot(radial));
            }
            let [_, y, z] = h.centre();
            Path::new(d.hypot(y.hypot(radial - z)))
        });
        let mut bell = Path::new(axial.hypot(radial));
        let mut filter = [0.0; TAPS];
        let cutoff = 0.38 * SAMPLE_RATE as f64 * DT;
        for (i, c) in filter.iter_mut().enumerate() {
            let k = i as f64 - (TAPS / 2) as f64;
            let a = TAU * i as f64 / (TAPS - 1) as f64;
            let sinc = if k == 0.0 {
                2.0 * cutoff
            } else {
                (TAU * k * cutoff).sin() / (PI * k)
            };
            *c = sinc * (0.42 - 0.5 * a.cos() + 0.08 * (2.0 * a).cos());
        }
        let dc = filter.iter().sum::<f64>();
        for c in &mut filter {
            *c /= dc;
        }
        let flare = if directional && (radial != 0. || axial < 0.) {
            assert!(bell.lag > bell::LEAD);
            bell.lag -= bell::LEAD;
            response(profile, axial / axial.hypot(radial), &filter)
        } else {
            filter.to_vec()
        };
        Self {
            holes,
            bell,
            chimneys: Arrivals::new(filter.to_vec()),
            flare: Arrivals::new(flare),
            base: 0,
            directional,
        }
    }

    pub fn step(&mut self, bore: &Column) {
        // Axial far field of the unflanged end: ρ/(4πr) d(Q+p/Zc)/dt.
        // Off axis the pattern above acts on this incident wave.
        let bell = if self.directional {
            bore.bell_incident
        } else {
            bore.bell_flow
        };
        self.bell.send(self.base, bell, &mut self.flare.delay);
        for (i, path) in self.holes.iter().enumerate() {
            let q = bore.flow(i);
            if q != 0.0 {
                path.send(self.base, q, &mut self.chimneys.delay);
            }
        }
        self.chimneys.advance(self.base);
        self.flare.advance(self.base);
        self.base = (self.base + 1) % DELAY;
    }

    /// (Coherent sum, bell contribution), in Pa.
    pub fn pressure(&self) -> (f64, f64) {
        let bell = self.flare.pressure();
        (bell + self.chimneys.pressure(), bell)
    }
}

fn response(profile: &Profile, cosine: f64, filter: &[f64]) -> Vec<f64> {
    let pattern = bell::pattern(profile.pieces.last().unwrap().r1, DT, cosine);
    let mut full = vec![0.; TAPS + pattern.len() - 1];
    // History is visited oldest first. Convolve the reversed impulse
    // response with the common decimator in this order.
    for (i, weight) in pattern.iter().rev().enumerate() {
        for (sample, &c) in full[i..].iter_mut().zip(filter) {
            *sample += weight * c;
        }
    }
    full
}

// Overlapping 40 Hz camera segments. Cubic B-splines are C², keep each
// range within its knot bounds and reproduce constant velocity. The same
// basis deposits a pulse between receiver samples without a kink when the
// integer part of its flight time changes. Both weights and first moments
// are conserved, even while the source moves.
fn spline(t: f64) -> [f64; 4] {
    let s = 1. - t;
    [
        s * s * s / 6.,
        (4. - 3. * t * t * (2. - t)) / 6.,
        (4. - 3. * s * s * (2. - s)) / 6.,
        t * t * t / 6.,
    ]
}

fn interpolate(a: [f64; 4], w: [f64; 4]) -> f64 {
    a[0] * w[0] + a[1] * w[1] + a[2] * w[2] + a[3] * w[3]
}

// Evaluate distance at emission, then scatter to the future arrival.
// Bunching of arrivals for an approaching source gives the Doppler shift
// and the retarded potential's 1/(1 + r'/c) factor without a second gain.
fn propagate(delay: &mut [f64], base: usize, q: f64, distance: f64) {
    let air = Gas::room();
    let lag = distance / (air.c() * DT);
    let amplitude = q * (air.density / (4. * PI)) / distance;
    let first = base + lag as usize - 1;
    for (i, w) in spline(lag.fract()).into_iter().enumerate() {
        delay[(first + i) % DELAY] += w * amplitude;
    }
}

const PERIOD: usize = SAMPLE_RATE * crate::STEPS / 40;

pub(crate) struct Stand {
    mic: Receiver,
    patterns: Arc<[Vec<f64>]>,
    ranges: [[f64; 4]; HOLES],
    bell: [f64; 4],
    x: [f64; 4],
    z: [f64; 4],
    pub(crate) elapsed: usize,
    pub point: [f64; 2],
}

impl Stand {
    pub fn new(profile: &Profile, side: &Receiver) -> Self {
        // Reuse the immutable kernels across takes, never the delay lines.
        // All current bodies share a rim. A different rim must compute its
        // own table. DT, ambient air and decimation are fixed in this build.
        type Bank = Arc<[Vec<f64>]>;
        static FIRST: OnceLock<(f64, Bank)> = OnceLock::new();
        let radius = profile.pieces.last().unwrap().r1;
        let filter = &side.chimneys.filter;
        let prepare = || -> Bank {
            (0..=10)
                .map(|j| response(profile, j as f64 / 8. - 0.25, filter))
                .collect()
        };
        let patterns = if side.directional {
            let (r, bank) = FIRST.get_or_init(|| (radius, prepare()));
            if *r == radius {
                bank.clone()
            } else {
                prepare()
            }
        } else {
            Arc::default()
        };
        let mic = Receiver {
            holes: side.holes,
            bell: side.bell,
            chimneys: Arrivals::new(filter.clone()),
            flare: Arrivals::new(side.flare.filter.clone()),
            base: 0,
            directional: side.directional,
        };
        Self {
            mic,
            patterns,
            ranges: [[0.; 4]; HOLES],
            bell: [0.; 4],
            x: [0.; 4],
            z: [0.; 4],
            elapsed: 0,
            point: [0., 0.45],
        }
    }

    pub fn segment(&mut self, profile: &Profile, points: [[f64; 2]; 4]) {
        self.elapsed = 0;
        self.x = points.map(|p| p[0]);
        self.z = points.map(|p| p[1]);
        self.bell = points.map(|[x, z]| x.hypot(z));
        self.ranges = profile.holes.map(|h| {
            let [u, y, v] = if self.mic.directional {
                h.centre()
            } else {
                [h.x, 0., 0.]
            };
            points.map(|[x, z]| (x + profile.length - u).hypot(y.hypot(z - v)))
        });
    }

    fn weights(&self) -> [f64; 4] {
        spline(self.elapsed as f64 / PERIOD as f64)
    }

    pub fn step(&mut self, bore: &Column) {
        let w = self.weights();
        self.elapsed = (self.elapsed + 1).min(PERIOD);
        let mic = &mut self.mic;
        let (q, lead) = if mic.directional {
            (bore.bell_incident, bell::LEAD)
        } else {
            (bore.bell_flow, 0)
        };
        propagate(
            &mut mic.flare.delay,
            mic.base + DELAY - lead,
            q,
            interpolate(self.bell, w),
        );
        for (i, r) in self.ranges.iter().enumerate() {
            let q = bore.flow(i);
            if q != 0. {
                propagate(&mut mic.chimneys.delay, mic.base, q, interpolate(*r, w));
            }
        }
        mic.chimneys.advance(mic.base);
        mic.flare.advance(mic.base);
        mic.base = (mic.base + 1) % DELAY;
    }

    pub fn pressure(&mut self) -> (f64, f64) {
        let w = self.weights();
        let x = interpolate(self.x, w);
        self.point = [x, interpolate(self.z, w)];
        let bell = if self.mic.directional {
            // Quasi-static directivity across the short radiation kernel.
            let u = (8. * x / interpolate(self.bell, w) + 2.).clamp(0., 10.);
            let j = (u as usize).min(9);
            let a = self.mic.flare.filtered(&self.patterns[j]);
            let b = self.mic.flare.filtered(&self.patterns[j + 1]);
            a + (u - j as f64) * (b - a)
        } else {
            self.mic.flare.pressure()
        };
        (bell + self.mic.chimneys.pressure(), bell)
    }
}

#[test]
fn g3_selecting_a_prepared_receiver_keeps_a_continuous_history() {
    let mut v = crate::Voice::new(crate::Setup::default()).unwrap();
    let mut positions = Positions::new(
        &v.geometry,
        &v.receiver,
        [[0.5, 0.], [0., 0.45], [-0.35, 0.2]],
    );
    assert!(!positions.select(3));
    assert!(positions.select(2));
    positions.prepare(&mut v.receiver);
    v.gesture(0, 1800., 0.0004, 0.).unwrap();
    let mut energy = 0.;
    for i in 0..4096 {
        match i {
            128 | 2800 => assert!(positions.select(1)),
            172 | 2000 => assert!(positions.select(0)),
            184 => assert!(positions.select(2)),
            198 => assert!(positions.select(1)),
            _ => {}
        }
        positions.prepare(&mut v.receiver);
        let s = v.sample().unwrap();
        if (640..2000).contains(&i) || i >= 3312 {
            assert_eq!(s.microphone, s.broadside);
            energy += s.microphone.powi(2);
        }
    }
    assert!(energy > 0.);
}

#[test]
fn g1_first_arrival_at_nearest_directional_receiver() {
    let profile = crate::profile::CONSERVATOIRE_SOAKED.lower(false);
    let mut pin = Spot::new(&profile, true);
    assert!(!pin.place(&profile, 0., 0.379));
    assert!(pin.place(&profile, 0., 0.38));
    let path = pin.active.bell;
    assert!(path.lag > 0);
    let fraction = path.second / (path.first + path.second);
    let centre = (path.lag + bell::LEAD) as f64 + fraction;
    assert!((centre * DT - 0.38 / Gas::room().c()).abs() < 1e-15);
    assert!((bell::LEAD as f64 * DT - 0.001).abs() < 1e-15);
}

#[test]
fn g1_retarded_time_for_a_source_in_uniform_motion() {
    // At t = te + (r0 + v·te)/c a moving monopole has potential
    // ρQ(te)/(4πr(te)(1+v/c)). Compare before decimation or differentiation.
    let air = Gas::room();
    let omega = TAU * 1200.;
    for v in [-1.6, 0., 1.6] {
        let mut delay = vec![0.; DELAY];
        let mut err = 0.;
        let mut energy = 0.;
        for n in 0..10080 {
            let t = n as f64 * DT;
            let base = n % DELAY;
            propagate(&mut delay, base, (omega * t).sin(), 0.5 + v * t);
            let received = std::mem::take(&mut delay[base]);
            if t > 0.002 {
                let rate = 1. + v / air.c();
                let te = (t - 0.5 / air.c()) / rate;
                let exact = air.density * (omega * te).sin() / (4. * PI * (0.5 + v * te) * rate);
                err += (received - exact).powi(2);
                energy += exact * exact;
            }
        }
        assert!((err / energy).sqrt() < 0.0005);
    }
}

// One microphone, independent of all other receivers. Build
// the new propagation paths before a block, run them for 8 ms (longer
// than the furthest path plus the filter memory) and crossfade over one
// block. Moving a pin does not drag an old pressure front to a new place.
pub(crate) struct Spot {
    pub(super) active: Receiver,
    pending: Option<Receiver>,
    remaining: usize,
    started: bool,
    point: [f64; 2],
}

impl Spot {
    #[cfg(all(target_arch = "wasm32", not(feature = "fine-grid")))]
    pub(crate) fn mouth_distance(&self, length: f64) -> f64 {
        (length + self.point[0]).hypot(self.point[1])
    }

    pub fn new(profile: &Profile, directional: bool) -> Self {
        Self::at(profile, [0.35, 0.35], directional)
    }

    pub(super) fn at(profile: &Profile, point: [f64; 2], directional: bool) -> Self {
        Self {
            active: Receiver::new(profile, point[0], point[1], directional),
            pending: None,
            remaining: 0,
            started: false,
            point,
        }
    }

    pub(super) fn admits(x: f64, z: f64) -> bool {
        // 1 cm field. Keep clear of the keywork and leave enough flight
        // time for the leading half of the plane-mode radiation filter.
        (-1.0..=1.0).contains(&x)
            && (-0.25..=0.60).contains(&z)
            && x.hypot(z) >= 0.38
            && (x >= 0. || z.abs() >= 0.12)
    }

    pub fn place(&mut self, profile: &Profile, x: f64, z: f64) -> bool {
        if !Self::admits(x, z) {
            return false;
        }
        if [x, z] == self.point {
            return true;
        }
        let next = Receiver::new(profile, x, z, self.active.directional);
        self.move_to(next, [x, z]);
        true
    }

    fn move_to(&mut self, next: Receiver, point: [f64; 2]) {
        if !self.started {
            self.pending = Some(std::mem::replace(&mut self.active, next));
        } else {
            self.pending = Some(next);
            self.remaining = 4 * crate::BLOCK;
        }
        self.point = point;
    }

    pub fn step(&mut self, column: &Column) {
        self.started = true;
        self.active.step(column);
        if self.remaining > 0
            && let Some(next) = &mut self.pending
        {
            next.step(column);
        }
    }

    pub fn pressure(&mut self) -> (f64, f64) {
        let (total, bell) = self.active.pressure();
        if self.remaining > 0
            && let Some(next) = &mut self.pending
        {
            self.remaining -= 1;
            if self.remaining < crate::BLOCK {
                let t = 1. - self.remaining as f64 / crate::BLOCK as f64;
                let (a, b) = next.pressure();
                if self.remaining == 0 {
                    // Retire the old buffers until the next control message.
                    std::mem::swap(&mut self.active, next);
                    return (a, b);
                }
                return (total + t * (a - total), bell + t * (b - bell));
            }
        }
        (total, bell)
    }
}

/// Precompute propagation paths and bell directivity before audio starts.
/// Only the selected receiver runs between switches. Rapid requests wait
/// for the present crossfade to finish and select the latest position.
#[cfg(any(test, all(target_arch = "wasm32", feature = "fine-grid")))]
pub(super) struct Positions<const N: usize> {
    places: [([f64; 2], Option<Receiver>); N],
    current: usize,
    retired: usize,
    requested: usize,
}

#[cfg(any(test, all(target_arch = "wasm32", feature = "fine-grid")))]
impl<const N: usize> Positions<N> {
    pub(super) fn new(profile: &Profile, spot: &Spot, points: [[f64; 2]; N]) -> Self {
        assert_eq!(points[0], spot.point);
        let places = std::array::from_fn(|i| {
            let [x, z] = points[i];
            assert!(Spot::admits(x, z));
            let path = (i != 0).then(|| Receiver::new(profile, x, z, spot.active.directional));
            (points[i], path)
        });
        Self {
            places,
            current: 0,
            retired: 0,
            requested: 0,
        }
    }

    pub(super) fn select(&mut self, index: usize) -> bool {
        if index >= N {
            return false;
        }
        self.requested = index;
        true
    }

    pub(super) fn prepare(&mut self, spot: &mut Spot) {
        if self.current == self.requested || spot.remaining != 0 {
            return;
        }
        if let Some(previous) = spot.pending.take() {
            self.places[self.retired].1 = Some(previous);
        }
        let (point, slot) = &mut self.places[self.requested];
        let mut next = slot.take().expect("inactive receiver");
        // Nothing heard at the old visit may reappear on returning.
        next.base = 0;
        for channel in [&mut next.chimneys, &mut next.flare] {
            channel.delay.fill(0.);
            channel.history.fill(0.);
            channel.previous = 0.;
            channel.pos = 0;
        }
        spot.move_to(next, *point);
        self.retired = self.current;
        self.current = self.requested;
    }
}
