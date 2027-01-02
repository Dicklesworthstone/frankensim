//! Air drawn beside the mouthpiece while the player rests. The continuous
//! player couples a second inlet to the tract. An independent draw during
//! sleep instead uses a compact oral volume and a matched posterior load.

use crate::{SAMPLE_RATE, jet::Jet, profile::Gas};
use std::f64::consts::PI;

const H: f64 = 1. / SAMPLE_RATE as f64;
// Player assumptions, not measurements of the soloist. Two 10 × 5 mm
// openings beside the beak, sharp-edge contraction, 5 mm through the lip.
#[cfg(any(not(feature = "fine-grid"), test))]
pub(crate) const AREA: f64 = 2. * 0.010 * 0.005;
#[cfg(any(not(feature = "fine-grid"), test))]
const JET: f64 = 0.65 * AREA;
const ORAL: f64 = 0.00035; // m²
#[cfg(any(not(feature = "fine-grid"), test))]
const SUCTION: f64 = 1500.; // Pa, maximum effort for a quick breath
const HISTORY: usize = 768; // over 5 m of flight at room temperature

/// A side inlet on a suction manifold, vented respirator or pump.
/// Perturbations about the mean flow, positive *into* the manifold.
#[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
#[derive(Default)]
pub(super) struct Neck {
    flow: f64,
    inertia: f64,
    source: f64,
    admittance: f64,
    exterior: crate::air::Rim,
    impedance: f64,
    pub sum: f64,
}

#[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
impl Neck {
    pub fn open(&self) -> bool {
        self.admittance > 0.
    }

    // Eliminate M du/dt + R u + p_ext = source - p at the same midpoint
    // as p = free - z (demand - u). Never delay p by an audio frame.
    fn free(&self) -> f64 {
        (self.inertia * self.flow + self.source + self.impedance * self.exterior.flow)
            * self.admittance
    }

    pub fn load(&self, p: f64, z: f64) -> (f64, f64) {
        let scale = 1. / (1. + z * self.admittance);
        ((p + z * self.free()) * scale, z * scale)
    }

    pub fn accept(&mut self, p: f64) -> f64 {
        let mid = self.free() - self.admittance * p;
        self.exterior.advance(self.impedance, mid);
        self.flow = 2. * mid - self.flow;
        self.sum += mid;
        mid
    }
}

pub(crate) struct Intake {
    jet: Jet,
    air: Gas,
    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    pub(super) baffled: bool,
    #[cfg(any(not(feature = "fine-grid"), test))]
    gesture: Gesture,
    pub flow: f64,
    perturbation: f64,
    pressure: f64,
    history: [f64; HISTORY],
    cursor: usize,
    paths: [(f64, f64); 2],
}

#[cfg(any(not(feature = "fine-grid"), test))]
#[derive(Default)]
struct Gesture {
    peak: f64,
    duration: usize,
    elapsed: usize,
}

impl Intake {
    pub fn new() -> Self {
        let air = Gas::room();
        Self {
            jet: Jet::duct(0x616972, (ORAL / PI).sqrt(), air.density),
            air,
            #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
            baffled: false,
            #[cfg(any(not(feature = "fine-grid"), test))]
            gesture: Gesture::default(),
            flow: 0.,
            perturbation: 0.,
            pressure: 0.,
            history: [0.; HISTORY],
            cursor: 0,
            paths: [(0., 0.); 2],
        }
    }

    pub fn position(&mut self, distances: [f64; 2]) {
        // Compact source in the facial half-space, at the mouth.
        self.paths = distances.map(|r| (r / (self.air.c() * H), self.air.density / (2. * PI * r)));
    }

    #[cfg(any(not(feature = "fine-grid"), test))]
    pub fn start(&mut self, frames: usize, missing: f64, distances: [f64; 2]) -> bool {
        if frames == 0 {
            self.gesture = Gesture::default();
            self.flow = 0.;
            self.perturbation = 0.;
            self.pressure = 0.;
            self.history.fill(0.);
            return true;
        }
        if !(SAMPLE_RATE / 40..=SAMPLE_RATE * 2).contains(&frames)
            || !missing.is_finite()
            || missing < 0.
            || self.gesture.elapsed < self.gesture.duration
            || !distances.iter().all(|d| (0.1..=5.).contains(d))
        {
            return false;
        }
        // A smooth opening and closing gesture. The sum of the squared
        // sines at midpoints is N/2. Don't replace more than was spent.
        let capacity = JET * (2. * SUCTION / self.air.density).sqrt();
        self.gesture.peak = capacity.min(2. * missing / (frames as f64 * H));
        self.gesture.elapsed = 0;
        self.gesture.duration = frames;
        self.position(distances);
        true
    }

    #[cfg(any(not(feature = "fine-grid"), test))]
    pub fn step(&mut self) -> [f64; 2] {
        let g = &mut self.gesture;
        if g.duration == 0 {
            return [0.; 2];
        }
        let flow = if g.elapsed < g.duration {
            let phase = PI * (g.elapsed as f64 + 0.5) / g.duration as f64;
            g.peak * phase.sin().powi(2)
        } else {
            0.
        };
        g.elapsed += 1;
        let done = g.elapsed == g.duration + 2 * HISTORY;
        let samples = self.radiate(flow, AREA, false);
        if done {
            self.gesture.duration = 0;
            self.perturbation = 0.;
            self.pressure = 0.;
        }
        samples
    }

    /// Oscillating component alone, outward positive (m³/s), for
    /// listeners that also account for the expanding chest.
    pub(crate) fn acoustic_flow(&self) -> f64 {
        -self.perturbation
    }

    // Draw the turbulent pressure once per audio frame, like the main
    // jet. Use the actual substep for the 5 mm neck and its end masses.
    // The mean flow is positive inward. Outward its jet breaks up in the
    // open. A `compact` cavity makes the noise right behind the neck. The
    // sections of a resolved airway make their own (`widening`).
    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    pub fn connect(&mut self, port: &mut Neck, flow: f64, area: f64, compact: bool) {
        let jet = 0.65 * area;
        if area == 0. {
            self.jet.pressure(0., 0.);
            *port = Neck::default();
            return;
        }
        let rho = self.air.density;
        let r = (area / (2. * PI)).sqrt();
        let end = if self.baffled {
            // Two short entries facing the same half-space. Keep the
            // inner ends separate. At long wavelengths their outer
            // face acts as one piston carrying the total volume flow.
            port.impedance = port.exterior.baffled((area / PI).sqrt(), super::DT);
            0.85 * r
        } else {
            port.impedance = 0.;
            1.7 * r
        };
        let next = 2. * (rho * (0.005 + end) / area) / super::DT;
        if self.baffled && next > port.inertia {
            port.flow *= port.inertia / next;
        }
        port.inertia = next;
        port.admittance = 1. / (next + rho * flow.abs() / jet.powi(2) + port.impedance);
        port.source = if compact {
            self.jet.pressure(flow / jet, jet)
        } else {
            0.
        };
        port.sum = 0.;
    }

    /// Prescribed mean flow from the respiratory solve (m³/s inward),
    /// combined open area of the two corners (m²). Advance through closure
    /// too, so sound already in flight can reach the listener.
    pub fn radiate(&mut self, flow: f64, area: f64, expanding_reservoir: bool) -> [f64; 2] {
        let old = self.flow;
        self.flow = flow;
        let jet = 0.65 * area;
        // Small acoustic motion about the incoming jet. The lip neck
        // has inertance M and the local slope of the Bernoulli loss R.
        // A 45 mm oral cavity vents into a matched posterior airway Y.
        // Midpoint solve of M du/dt = jet - R u - p, C dp/dt = u - Y p.
        let rho = self.air.density;
        let c = ORAL * 0.045 / self.air.bulk;
        let y = ORAL / (rho * self.air.c());
        let z = 1. / (2. * c / H + y);
        let u = if area == 0. {
            // Fully closed at the end of the step. Use the midpoint
            // flux for the final displacement. The cavity continues
            // to vent posteriorly and the turbulence clock keeps time.
            debug_assert_eq!(flow, 0.);
            self.jet.pressure(0., 0.);
            0.5 * self.perturbation
        } else {
            let m = rho * (0.005 + 1.7 * (area / (2. * PI)).sqrt()) / area;
            let r = rho * self.flow / jet.powi(2);
            let source = self.jet.pressure(self.flow / jet, jet);
            (source + 2. * m / H * self.perturbation - z * 2. * c / H * self.pressure)
                / (2. * m / H + r + z)
        };
        let p = z * (u + 2. * c / H * self.pressure);
        // A compact bellows expands by the mean volume drawn through its
        // inlet. At wavelengths long compared to the body these monopoles
        // cancel. The fast acoustic motion in the neck does not displace
        // the chest wall. A fixed inlet has no such return displacement.
        let mean = if expanding_reservoir {
            0.
        } else {
            old - self.flow
        };
        self.history[self.cursor] = (mean - 2. * (u + self.acoustic_flow())) / H;
        self.perturbation = 2. * u - self.perturbation;
        self.pressure = 2. * p - self.pressure;
        let samples = self.paths.map(|(delay, factor)| {
            let j = (self.cursor + HISTORY - delay as usize) % HISTORY;
            let a = self.history[j];
            factor * (a + delay.fract() * (self.history[(j + HISTORY - 1) % HISTORY] - a))
        });
        self.cursor = (self.cursor + 1) % HISTORY;
        samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    #[test]
    fn g1_suction_manifold_balances_both_ports_and_stored_energy() {
        let mut a = Intake::new();
        let mut n = Neck::default();
        let rate = 0.0008;
        a.connect(&mut n, -rate, AREA, true);
        assert_eq!(n.source, 0.);
        a.connect(&mut n, rate, AREA, true);
        let r = a.air.density * rate / JET.powi(2);
        let m = n.inertia * crate::DT / 2.;
        let z = 1.2e6;
        let demand = 2.3e-5;
        let mut work = 0.;
        for _ in 0..500 {
            let (intercept, slope) = n.load(-75., z);
            let p = intercept - slope * demand;
            let q = n.accept(p);
            assert!((p + 75. + z * (demand - q)).abs() < 1e-12);
            work += (n.source - p - r * q) * q * crate::DT;
        }
        assert!(work > 0.);
        assert!((work - 0.5 * m * n.flow.powi(2)).abs() < 1e-12 * work);
    }

    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    #[test]
    fn g1_baffled_vent_has_piston_resistance_and_passive_moving_ends() {
        // Sinusoidal pressure across a ventilation grille at rest.
        // Compare total impedance to the first terms of the exact
        // baffled piston series, plus the two internal necks.
        let mut a = Intake::new();
        a.baffled = true;
        let mut n = Neck::default();
        a.connect(&mut n, 0., AREA, false);
        let rho = a.air.density;
        let c = a.air.c();
        let radius = (AREA / PI).sqrt();
        let period = 512;
        let phase = 2. * PI / period as f64;
        let k = phase / (crate::DT * c);
        let mut re = 0.;
        let mut im = 0.;
        let mut work = 0.;
        for i in 0..period * 8 {
            let (s, p) = (phase * i as f64).sin_cos();
            let q = n.accept(-p);
            work += q * p * crate::DT;
            if i >= period * 7 {
                re += q * p;
                im -= q * s;
            }
        }
        let scale = 0.5 * period as f64 * AREA / (rho * c * (re * re + im * im));
        let length = 0.005 + 0.85 * radius / 2_f64.sqrt() + 8. * radius / (3. * PI);
        assert!((scale * re / (0.5 * (k * radius).powi(2)) - 1.).abs() < 0.003);
        assert!((-scale * im / (k * length) - 1.).abs() < 0.002);
        // Throttle then reopen without added work. Kinetic energy of
        // the two stores can only fall, even during the area change.
        let energy = |port: &Neck, r: f64| {
            port.inertia * crate::DT * port.flow.powi(2) / 4.
                + 0.5 * rho * 8. / (3. * PI * PI * r) * port.exterior.flow.powi(2)
        };
        let mut available = energy(&n, radius);
        assert!(available > 0. && work > available);
        for fraction in [0.55_f64, 0.01, 0.25, 1.] {
            a.connect(&mut n, 0., fraction * AREA, false);
            n.accept(0.);
            let after = energy(&n, radius * fraction.sqrt());
            assert!(after <= available);
            available = after;
        }
        a.connect(&mut n, 0., 0., false);
        assert!(!n.open());
        assert_eq!([n.flow, n.exterior.flow], [0., 0.]);
    }

    #[test]
    fn g1_closed_bellows_neck_vents_only_through_the_load() {
        let mut b = Intake::new();
        b.perturbation = 1e-5;
        b.radiate(0., 0., true);
        assert_eq!(b.acoustic_flow(), 0.);
        assert!(b.pressure > 0.);
        // A matched tube gives dp/dt = -c p / length after closure.
        let initial = b.pressure;
        let k = b.air.c() * H / (2. * 0.045);
        for _ in 0..24 {
            b.radiate(0., 0., true);
            assert_eq!(b.acoustic_flow(), 0.);
        }
        assert!((b.pressure / initial - ((1. - k) / (1. + k)).powi(24)).abs() < 1e-14);
    }

    #[test]
    fn g1_compact_bellows_has_no_net_monopole() {
        // With the duct no wider than the jet there is no expansion loss or
        // turbulence. Compare a breathing bellows to a fixed suction port.
        let mut moving = Intake::new();
        let mut fixed = Intake::new();
        let r = 32. * H * moving.air.c();
        moving.position([r; 2]);
        fixed.position([r; 2]);
        let rate = 0.0003;
        for i in 0..128 {
            let q = i as f64 * rate * H;
            assert_eq!(moving.radiate(q, 2. * ORAL, true), [0.; 2]);
            assert_eq!(moving.acoustic_flow(), 0.);
            let p = fixed.radiate(q, 2. * ORAL, false)[0];
            if i > 32 {
                assert!((p + rate * fixed.air.density / (2. * PI * r)).abs() < 1.0e-13);
            }
        }
    }

    #[test]
    fn g0_replaces_only_spent_air_and_refuses_overlap() {
        let mut b = Intake::new();
        let mics = [1., 0.5];
        assert!(!b.start(1, 0., mics));
        assert!(!b.start(4800, 0., [f64::NAN, 1.]));
        assert!(!b.start(4800, f64::NAN, mics));
        assert!(!b.start(4800, -1., mics));
        let mut missing = 0.;
        for _ in 0..4800 {
            missing += H * 0.0005;
            assert_eq!(b.step(), [0.; 2]);
        }
        assert!(b.start(4800, missing, mics));
        let mut volume = 0.;
        for i in 0..4800 {
            if i == 700 {
                assert!(!b.start(9600, 0., mics));
            }
            assert!(b.step().iter().all(|x| x.is_finite()));
            volume += b.flow * H;
        }
        assert!((volume - 0.00005).abs() < 1e-16);
        assert!((missing - volume).abs() < 1e-16);
        assert!(b.start(0, 0., mics));
        assert!(b.start(4800, 0., mics));
        for _ in 0..4800 {
            assert_eq!(b.step(), [0.; 2]);
        }
    }

    #[test]
    fn g1_flight_time_spreading_and_effort_limit() {
        let mut b = Intake::new();
        let near = 64. * H * b.air.c();
        assert!(b.start(4800, 0.001, [near, near * 2.]));
        let mut volume = 0.;
        let mut peak = 0.0_f64;
        let mut previous = [0.; 64];
        let mut flux = [0.; 64];
        for i in 0..7000 {
            let old = b.acoustic_flow() - b.flow;
            let [close, far] = b.step();
            volume += H * b.flow;
            if i < 64 {
                assert!(close.abs() < 1e-14);
            }
            assert!((previous[i % 64] - 2. * far).abs() < 1e-12);
            // The near receiver is exactly 64 samples away.
            assert!((flux[i % 64] - close).abs() < 1e-12);
            flux[i % 64] =
                (b.acoustic_flow() - b.flow - old) / H * b.air.density / (2. * PI * near);
            previous[i % 64] = close;
            peak = peak.max(close.abs());
            assert!(0.5 * b.air.density * (b.flow / JET).powi(2) <= SUCTION);
        }
        assert!(peak > 0. && volume > 0. && volume < 0.001);
        assert_eq!(b.step(), [0.; 2]);
    }
}
