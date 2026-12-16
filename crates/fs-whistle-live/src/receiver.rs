//! Coherent retarded-time 8-aperture exterior sound propagation (rectangular
//! window + 6 drilled brass tone holes + unflanged open foot) to a listener
//! microphone, with 4x -> 1x Blackman-sinc anti-aliasing decimation and an
//! explicitly labeled optional small-room early-reflection bank.

use crate::bore::BoreColumn;
use crate::geometry::{Gas, WhistleGeometry, HOLES};
use crate::{DT, SAMPLE_RATE};
use std::f64::consts::{PI, TAU};

const TAPS: usize = 65;
const DELAY: usize = 2048;

#[derive(Copy, Clone)]
struct AcousticPath {
    lag: usize,
    first: f64,
    second: f64,
}

impl AcousticPath {
    fn new(distance_m: f64) -> Self {
        let air = Gas::room();
        let samples = distance_m / (air.c() * DT);
        let weight = air.density / (4.0 * PI * distance_m);
        assert!(samples >= 1.0 && samples + 2.0 < DELAY as f64);
        Self {
            lag: samples as usize,
            first: weight * (1.0 - samples.fract()),
            second: weight * samples.fract(),
        }
    }

    #[inline]
    fn send_flow(self, cursor: usize, flow: f64, delay: &mut [f64]) {
        let j = cursor + self.lag;
        delay[j % DELAY] += flow * self.first;
        delay[(j + 1) % DELAY] += flow * self.second;
    }

    #[inline]
    fn send_pressure(self, cursor: usize, pressure_at_1m: f64, inv_dist: f64, delay: &mut [f64]) {
        let j = cursor + self.lag;
        let p = pressure_at_1m * inv_dist;
        delay[j % DELAY] += p * (1.0 - (self.second / (self.first + self.second)));
        delay[(j + 1) % DELAY] += p * (self.second / (self.first + self.second));
    }
}

/// Optional small timber room early-reflection tap bank (explicitly labeled
/// separate from pure anechoic output; OFF by default in verification tests).
struct RoomReflections {
    buf: Vec<f64>,
    pos: usize,
    taps: [(usize, f64); 6],
    lp: f64,
}

impl RoomReflections {
    fn new() -> Self {
        // 6 physically spaced early studio reflections (6.5 ms .. 29 ms) at 48 kHz.
        let taps = [
            (312, 0.14),
            (468, -0.11),
            (691, 0.09),
            (947, -0.075),
            (1183, 0.06),
            (1429, -0.045),
        ];
        Self {
            buf: vec![0.0; 2048],
            pos: 0,
            taps,
            lp: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, anechoic_pa: f64) -> f64 {
        let mut wet = 0.0;
        let len = self.buf.len();
        for &(lag, gain) in &self.taps {
            wet += gain * self.buf[(self.pos + len - lag) % len];
        }
        // Timber wall HF absorption (~4.5 kHz gentle roll-off on reflected energy only).
        self.lp += 0.35 * (wet - self.lp);
        self.buf[self.pos] = anechoic_pa + 0.28 * self.lp;
        self.pos = (self.pos + 1) % len;
        anechoic_pa + self.lp
    }
}

pub(crate) struct Receiver {
    window: AcousticPath,
    window_inv_dist: f64,
    holes: [AcousticPath; HOLES],
    foot: AcousticPath,
    multi_aperture: bool,
    flow_delay: Vec<f64>,
    direct_delay: Vec<f64>,
    base: usize,
    prev_flow_sum: f64,
    history: [f64; TAPS],
    filter: [f64; TAPS],
    pos: usize,
    room: Option<RoomReflections>,
}

impl Receiver {
    /// Place microphone in front of the player at `distance_m` (`0.2..3.0 m`),
    /// centered axially along the whistle (`x_mic = 0.13 m`, `y_mic = distance_m * 0.82`,
    /// `z_mic = distance_m * 0.57`) so the window, open holes, and foot all radiate
    /// with true 3D path-length phase differences.
    pub fn new(geom: &WhistleGeometry, distance_m: f64, multi_aperture: bool, room_reverb: bool) -> Self {
        let xm = 0.13;
        let ym = distance_m * 0.82;
        let zm = distance_m * 0.57;
        let dist = |x: f64, y: f64| -> f64 {
            let dx = xm - x;
            let dy = ym - y;
            (dx * dx + dy * dy + zm * zm).sqrt()
        };

        let d_win = dist(0.0, geom.fipple_outer_radius());
        let window = AcousticPath::new(d_win);
        let holes = geom.holes.map(|h| AcousticPath::new(dist(h.x, geom.brass_outer_radius)));
        let foot = AcousticPath::new(dist(geom.length, 0.0));

        // Anti-aliasing low-pass FIR for 192 kHz -> 48 kHz decimation.
        let mut filter = [0.0; TAPS];
        let cutoff = 0.40 * SAMPLE_RATE as f64 * DT;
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
        let dc: f64 = filter.iter().sum();
        for c in &mut filter {
            *c /= dc;
        }

        Self {
            window,
            window_inv_dist: 1.0 / d_win,
            holes,
            foot,
            multi_aperture,
            flow_delay: vec![0.0; DELAY],
            direct_delay: vec![0.0; DELAY],
            base: 0,
            prev_flow_sum: 0.0,
            history: [0.0; TAPS],
            filter,
            pos: 0,
            room: room_reverb.then(RoomReflections::new),
        }
    }

    #[inline]
    pub fn step(&mut self, bore: &BoreColumn, window_flow: f64, direct_noise_at_1m: f64) {
        self.window.send_flow(self.base, window_flow, &mut self.flow_delay);
        if direct_noise_at_1m != 0.0 {
            self.window.send_pressure(
                self.base,
                direct_noise_at_1m,
                self.window_inv_dist,
                &mut self.direct_delay,
            );
        }
        if self.multi_aperture {
            self.foot.send_flow(self.base, bore.foot_flow, &mut self.flow_delay);
            for (j, path) in self.holes.iter().enumerate() {
                let q = bore.hole_flow(j);
                if q != 0.0 {
                    path.send_flow(self.base, q, &mut self.flow_delay);
                }
            }
        }
        let flow_sum = std::mem::take(&mut self.flow_delay[self.base]);
        let direct_p = std::mem::take(&mut self.direct_delay[self.base]);
        let monopole_p = (flow_sum - self.prev_flow_sum) / DT;
        self.prev_flow_sum = flow_sum;

        self.history[self.pos] = monopole_p + direct_p;
        self.pos = (self.pos + 1) % TAPS;
        self.base = (self.base + 1) % DELAY;
    }

    /// Decimated `48 kHz` exterior microphone pressure `[Pa]`.
    #[inline]
    pub fn sample_48k(&mut self) -> f64 {
        let (older, newer) = self.history.split_at(self.pos);
        let anechoic: f64 = newer
            .iter()
            .chain(older.iter())
            .zip(self.filter.iter())
            .map(|(a, b)| a * b)
            .sum();
        if let Some(room) = self.room.as_mut() {
            room.process(anechoic)
        } else {
            anechoic
        }
    }
}
