//! Retarded pressure at one chimney due to the volume flow at another.
//! Lefebvre, Scavone & Kergomard (2013), Eq. 16, complete space (ε = 4).
//! Regularise each monopole on a spherical shell of its own mouth radius.
//! This is an exterior-field approximation, not diffraction by the body.
use crate::profile::{Gas, HOLES, Hole};
use std::f64::consts::PI;

#[derive(Clone, Copy, Default)]
struct Path {
    lag: usize,
    first: usize,
    count: usize,
}

impl Path {
    // For disjoint shells, averaging the retarded Green function on both
    // surfaces is exactly two box averages in time (half widths b_i/c).
    // The cumulative delay distribution is a trapezoid's integral.
    fn new(i: Hole, j: Hole, dt: f64, taps: &mut Vec<f64>) -> Self {
        let gas = Gas::room();
        let dx = gas.c() * dt;
        let [x, y, z] = i.centre();
        let [u, v, w] = j.centre();
        let r = (x - u).hypot((y - v).hypot(z - w));
        let (a, b, d) = (i.radius / dx, j.radius / dx, r / dx);
        assert!(a >= 0.5 && b >= 0.5 && d - a - b >= 1.);
        let cdf = |n: usize| {
            let t = n as f64 - d;
            let s = a + b - t.abs();
            let tail = if s <= 0. {
                0.
            } else if s < 2. * a.min(b) {
                s * s / (8. * a * b)
            } else {
                0.5 * (1. - t.abs() / a.max(b))
            };
            if t > 0. { 1. - tail } else { tail }
        };
        // Hold the midpoint flow over one step and average pressure over
        // that SAME interval. Integrating the time derivative leaves this
        // centred second difference. All contributing flows are in the past.
        let lag = (d + a + b).ceil() as usize;
        let first = taps.len();
        for n in ((d - a - b).floor() as usize..=lag).rev() {
            taps.push(gas.density / (4. * PI * r * dt) * (cdf(n + 1) - 2. * cdf(n) + cdf(n - 1)));
        }
        Self {
            lag,
            first,
            count: taps.len() - first,
        }
    }
}

// Holding each input and averaging its conjugate output preserves the
// integrated work of the passive free-space field. Replace only the self
// terms by the actual rim loads in air.rs. In units of ρc/(πb²) a shell's
// self impedance is (1-exp(-2sb/c))/8. With a=b/(c dt), u=sin²(θ/2), the
// held delay interpolates adjacent integers around 2a, hence its real part
// is at most min(1, (4a²+1/4)u)/4. The midpoint rim has real part
// 2a²u/(1-u+(a b/end)²u), at least this bound for a>=1/2 and end>=b/2.
// The bell has a different self load and is NOT a port in this approximation.
pub(crate) struct Exterior {
    paths: [[Path; HOLES]; HOLES],
    taps: Vec<f64>,
    history: [Vec<f64>; HOLES],
    cursor: usize,
    depth: usize,
    live: u32,
    remaining: [usize; HOLES],
}

impl Exterior {
    pub fn new(holes: &[Hole; HOLES], dt: f64) -> Self {
        let mut paths = [[Path::default(); HOLES]; HOLES];
        let mut taps = Vec::new();
        let mut depth = 0;
        for i in 0..HOLES {
            for j in 0..i {
                let path = Path::new(holes[i], holes[j], dt, &mut taps);
                depth = depth.max(path.lag);
                paths[i][j] = path;
                paths[j][i] = path;
            }
        }
        Self {
            paths,
            taps,
            history: std::array::from_fn(|_| vec![0.; 2 * depth]),
            cursor: 0,
            depth,
            live: 0,
            remaining: [0; HOLES],
        }
    }

    pub fn pressure(&self, lifts: &[f64; HOLES]) -> [f64; HOLES] {
        let mut p = [0.; HOLES];
        for (i, &lift) in lifts.iter().enumerate() {
            if lift == 0. {
                continue;
            }
            let mut sources = self.live & !(1 << i);
            while sources != 0 {
                let j = sources.trailing_zeros() as usize;
                sources &= sources - 1;
                let Path { lag, first, count } = self.paths[i][j];
                let start = self.cursor + self.depth - lag;
                let history = &self.history[j][start..start + count];
                let taps = &self.taps[first..first + count];
                p[i] += history.iter().zip(taps).map(|(q, w)| q * w).sum::<f64>();
            }
        }
        p
    }

    pub fn emit(&mut self, flows: &[f64; HOLES]) {
        for (j, &q) in flows.iter().enumerate() {
            // A pad shutting now cannot recall sound already in flight.
            if q != 0. {
                self.remaining[j] = self.depth;
                self.live |= 1 << j;
            } else if self.remaining[j] > 0 {
                self.remaining[j] -= 1;
                if self.remaining[j] == 0 {
                    self.live &= !(1 << j);
                }
            } else {
                continue;
            }
            self.history[j][self.cursor] = q;
            self.history[j][self.cursor + self.depth] = q;
        }
        self.cursor = (self.cursor + 1) % self.depth;
    }
}

#[test]
fn g2_all_pairs_match_the_free_field_delay_and_gain() {
    use crate::DT;
    let holes = crate::profile::ORIGINAL.lower(true).holes;
    let air = Gas::room();
    let field = Exterior::new(&holes, DT);
    for (i, a) in holes.iter().enumerate() {
        for (j, b) in holes[..i].iter().enumerate() {
            let [x, y, z] = a.centre();
            let [u, v, w] = b.centre();
            let d = ((x - u).powi(2) + (y - v).powi(2) + (z - w).powi(2)).sqrt();
            let path = field.paths[i][j];
            assert_eq!(path.first, field.paths[j][i].first);
            let taps = &field.taps[path.first..path.first + path.count];
            assert!(taps.iter().sum::<f64>().abs() < 1e-8);
            for hz in [100., 500., 1500., 3500., 6000.] {
                let omega = 2. * PI * hz;
                let k = omega / air.c();
                let sinc = |x: f64| x.sin() / x;
                let gain =
                    air.density * omega / (4. * PI * d) * sinc(k * a.radius) * sinc(k * b.radius);
                let mut real = 0.;
                let mut imag = 0.;
                for (m, tap) in taps.iter().enumerate() {
                    // Undo travel phase. The remaining derivative is +jω.
                    let (sin, cos) = (k * d - omega * DT * (path.lag - m) as f64).sin_cos();
                    real += tap * cos;
                    imag += tap * sin;
                }
                let error = real.hypot(imag - gain) / gain;
                assert!(error < 0.01, "ports {i}/{j}, {hz} Hz, {error}");
            }
        }
    }
}

#[test]
fn g0_closed_sources_leave_a_reciprocal_wave_in_flight() {
    use crate::DT;
    let holes = crate::profile::ORIGINAL.lower(true).holes;
    let pulse = |i: usize, j: usize| {
        let mut field = Exterior::new(&holes, DT);
        let mut q = [0.; HOLES];
        q[i] = 1e-6;
        for _ in 0..field.depth - 1 {
            field.emit(&[0.; HOLES]);
        }
        field.emit(&q);
        let mut samples = Vec::new();
        while field.live != 0 {
            let p = field.pressure(&[1.; HOLES]);
            assert_eq!(p[i], 0.);
            samples.push(p[j]);
            field.emit(&[0.; HOLES]);
        }
        assert_eq!(field.pressure(&[1.; HOLES]), [0.; HOLES]);
        assert!(samples.iter().any(|&p| p > 0.) && samples.iter().any(|&p| p < 0.));
        samples
    };
    assert_eq!(pulse(0, 23), pulse(23, 0));
    assert_eq!(pulse(7, 8), pulse(8, 7));
}
