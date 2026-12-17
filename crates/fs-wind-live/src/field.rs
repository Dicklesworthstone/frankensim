//! Diagnostic section through the body and the two microphones. This
//! observer reads the actual outgoing volume flows, never the score. It
//! runs in the display instance, including during freeze and slow replay.
use crate::profile::{Gas, HOLES, Profile};
use crate::{BLOCK, SAMPLE_RATE};
use std::f64::consts::{PI, TAU};

// SI grid, centimetre spacing. x = −1..1 m from the bell, z = +60..−25 cm.
const COLS: usize = 201;
const PIXELS: usize = COLS * 86;
pub const CHANNELS: usize = HOLES + 2;
pub const HISTORY: usize = 3 * BLOCK;
const TAPS: usize = 97;
const LAGS: usize = HISTORY - TAPS - 1;

struct Ray {
    index: usize,
    near: f32,
    far: f32,
}

pub(crate) struct Field {
    pub flows: Vec<f32>,
    pub image: Vec<f32>,
    paths: Vec<Vec<Ray>>,
    kernel: [f32; TAPS],
    strengths: Vec<f32>,
}

impl Field {
    pub fn new(profile: &Profile, directional: bool) -> Self {
        let air = Gas::room();
        let samples = SAMPLE_RATE as f64;
        // Band limit before differentiating. At 1.4 kHz, ka = 0.72 at
        // the bell. Retain the first two terms Q + cos(θ)·p/Zc there.
        // Coaxial point sources are the alternate observer control.
        let cutoff = 1400. / samples;
        let mut kernel = std::array::from_fn(|j| {
            let t = j as f64 / (TAPS - 1) as f64;
            let a = TAU * cutoff * (j as f64 - (TAPS / 2) as f64);
            let sinc = if a == 0. { 1. } else { a.sin() / a };
            (sinc * (0.42 - 0.5 * (TAU * t).cos() + 0.08 * (2. * TAU * t).cos())) as f32
        });
        let gain = SAMPLE_RATE as f32 / (2. * kernel.iter().sum::<f32>());
        for k in &mut kernel {
            *k *= gain;
        }
        let paths = (0..CHANNELS)
            .map(|i| {
                let (x, y, z) = if let Some(h) = profile.holes.get(i) {
                    let [x, y, z] = if directional {
                        h.centre()
                    } else {
                        [h.x, 0., 0.]
                    };
                    (x - profile.length, y, z)
                } else {
                    (0., 0., 0.)
                };
                (0..PIXELS)
                    .map(|n| {
                        let dx = (n % COLS) as f64 * 0.01 - 1. - x;
                        let dz = 0.60 - (n / COLS) as f64 * 0.01 - z;
                        let r = (dx * dx + y * y + dz * dz).sqrt();
                        let lag = r * samples / air.c();
                        let mut w = if r < 0.04 {
                            0.
                        } else {
                            air.density / (4. * PI * r)
                        };
                        if i == HOLES + 1 {
                            w *= if directional && r > 0. { dx / r } else { 0. };
                        }
                        assert!((lag as usize) + 1 < LAGS);
                        Ray {
                            index: lag as usize,
                            near: (w * (1. - lag.fract())) as f32,
                            far: (w * lag.fract()) as f32,
                        }
                    })
                    .collect()
            })
            .collect();
        Self {
            paths,
            kernel,
            flows: vec![0.; HISTORY * CHANNELS],
            image: vec![0.; 2 * PIXELS],
            strengths: vec![0.; LAGS],
        }
    }

    // Input frames oldest first at 48 kHz. Central difference + symmetric
    // FIR put the image 49 samples behind the last available frame.
    // Separate planes allow signed superposition and isolation in the UI.
    pub fn project(&mut self) {
        self.image.fill(0.);
        let (holes, bell) = self.image.split_at_mut(PIXELS);
        let mut history = [0.; HISTORY];
        for (j, rays) in self.paths.iter().enumerate() {
            for (u, f) in history.iter_mut().zip(self.flows.as_chunks::<CHANNELS>().0) {
                *u = f[j];
            }
            if history.iter().all(|q| *q == 0.) {
                continue;
            }
            for (lag, s) in self.strengths.iter_mut().enumerate() {
                let window = &history[HISTORY - TAPS - 2 - lag..];
                *s = self
                    .kernel
                    .iter()
                    .zip(window.windows(3))
                    .map(|(k, u)| k * (u[2] - u[0]))
                    .sum();
            }
            let dest = if j < HOLES { &mut *holes } else { &mut *bell };
            for (p, r) in dest.iter_mut().zip(rays) {
                *p += r.near * self.strengths[r.index] + r.far * self.strengths[r.index + 1];
            }
        }
    }
}

#[test]
fn g1_g3_retarded_pressure_and_cancellation() {
    // Put two equal and opposite test sources at mirror stations about
    // x = −30 cm. The whole perpendicular bisector must be silent.
    let mut p = crate::profile::ORIGINAL.lower(false);
    p.holes[0].x = p.length - 0.2;
    p.holes[1].x = p.length - 0.4;
    let mut field = Field::new(&p, false);
    let air = Gas::room();
    let omega = TAU * 300.;
    let radius = 0.5;
    let delay = radius / air.c();
    let mut err = 0.;
    let mut energy = 0.;
    for n in 0..16 {
        let phase = TAU * n as f64 / 16.;
        for (i, f) in field
            .flows
            .as_chunks_mut::<CHANNELS>()
            .0
            .iter_mut()
            .enumerate()
        {
            let t = (i as f64 - (HISTORY - 1 - 49) as f64) / SAMPLE_RATE as f64;
            let q = (1e-4 * (omega * t + phase).sin()) as f32;
            f[0] = q;
            f[1] = -q;
            f[HOLES] = q;
        }
        field.project();
        assert!(field.image[60 * COLS + 150].abs() > 0.);
        for row in field.image[..PIXELS].as_chunks::<COLS>().0 {
            assert_eq!(row[70], 0.);
        }
        let oracle =
            1e-4 * omega * air.density / (4. * PI * radius) * (phase - omega * delay).cos();
        let observed = field.image[PIXELS + 60 * COLS + 150] as f64;
        err += (observed - oracle).powi(2);
        energy += oracle * oracle;
    }
    assert!((err / energy).sqrt() < 0.005, "{err} / {energy}");
}
