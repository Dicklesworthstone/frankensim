//! A travelling torsional wave in a lossy round shaft, flexible cable
//! or drive spring. A constant material Q specifies energy loss per cycle,
//! not per trip. For d samples of flight the small-loss amplitude is
//! exp(-a |w|), a = d/(2Q), w in rad/sample. Integrate against cos(n w)
//! on [0,pi] to get the symmetric weights. Keep N pairs. Set the centre
//! coefficient to preserve the reference fundamental exactly. This is
//! propagation within the feedback loop, before the next friction solve.
//! No dispersion from internal friction or frequency-dependent Q is claimed.

use std::f64::consts::{PI, TAU};

#[derive(Clone)]
pub(crate) struct CycleLoss<const N: usize> {
    q: f64,
    period: f64,
    launch: [f64; 64],
    head: usize,
    cosine: [f64; N],
    side: [f64; N],
    centre: f64,
}

impl<const N: usize> CycleLoss<N> {
    /// The reference period is the open round trip in samples. The
    /// shortest possible flight must also cover interpolation lookahead.
    pub(crate) fn new(period: f64, q: f64, shortest: f64) -> Option<Self> {
        // Truncation leaves nonnegative side weights. Their sum cannot
        // exceed 1 - h0 for the infinite series. Bound that sum at the
        // longest trip to guarantee a nonnegative centre at every stop.
        let b = PI * (0.5 * period / q);
        if N == 0
            || N >= 32
            || !b.is_normal()
            || q <= 0.
            || !q.is_finite()
            || !(N as f64 + 2. ..=period).contains(&shortest)
            || -(-b).exp_m1() / b < -(-PI / q).exp_m1()
        {
            return None;
        }
        Some(Self {
            q,
            period,
            launch: [0.; 64],
            head: 0,
            cosine: std::array::from_fn(|i| ((i + 1) as f64 * TAU / period).cos()),
            side: [0.; N],
            centre: 1.,
        })
    }

    /// The caller's line still includes scalar reference transmission.
    /// Factor it out here, leaving the existing end impedances in place.
    pub(crate) fn prepare(&mut self, samples: f64, transmission: f64) {
        let a = 0.5 * samples / self.q;
        let edge = (-PI * a).exp();
        let scale = a / (PI * transmission);
        self.centre = (-PI / self.q * (samples / self.period)).exp() / transmission;
        for i in 0..N {
            let n = (i + 1) as f64;
            self.side[i] = scale * (1. + if i % 2 == 0 { edge } else { -edge }) / (a * a + n * n);
            self.centre -= 2. * self.side[i] * self.cosine[i];
        }
    }

    /// Centre on the launch N steps ago. Count those steps exactly
    /// once in the transit time, also when the endpoint moves.
    pub(crate) fn transmit(&mut self, y: f64) -> f64 {
        self.launch[self.head] = y;
        let at = self.head + 64 - N;
        self.head = (self.head + 1) & 63;
        let read = |j: usize| self.launch[j & 63];
        let mut value = self.centre * read(at);
        for n in 1..=N {
            value += self.side[n - 1] * (read(at + n) + read(at - n));
        }
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_rotating_shaft_amplitude_and_transit() {
        // 1.6 m shaft, 2,400 m/s shear speed, 96 kHz clock.
        let period = 2. * 1.6 * 96_000. / 2400.;
        let q = 34.;
        let gain = (-PI / q).exp();
        let mut wave = CycleLoss::<16>::new(period, q, 32.).unwrap();
        assert!(CycleLoss::<16>::new(period, q, 17.99).is_none());
        for d in [period, 0.4 * period] {
            wave.prepare(d, gain);
            let mut sum = 0.;
            for t in 0..64 {
                let y = gain * wave.transmit(if t == 0 { 1. } else { 0. });
                assert!(y >= 0.);
                sum += y;
            }
            assert!(sum <= 1.);
            for n in [1., 3., 8., 17., 31.] {
                let w = n * TAU / period;
                let expected = (-0.5 * w * d / q).exp();
                let tolerance = if n == 1. { 1e-12 } else { 0.03 };
                for t in 0..256 {
                    let y = gain * wave.transmit((t as f64 * w).sin());
                    if t >= 32 {
                        assert!((y - expected * ((t - 16) as f64 * w).sin()).abs() < tolerance);
                    }
                }
            }
            for _ in 0..64 {
                wave.transmit(0.);
            }
        }
    }
}
