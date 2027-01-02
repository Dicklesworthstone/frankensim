//! A travelling torsional wave in a lossy round shaft, flexible cable
//! or drive spring. A constant material Q specifies energy loss per cycle,
//! not per trip. For d samples of flight the small-loss amplitude is
//! exp(-a |w|), a = d/(2Q), w in rad/sample. Integrate against cos(n w)
//! on [0,pi] to get the symmetric weights. Keep N pairs. Set the centre
//! coefficient to preserve the reference fundamental exactly. This is
//! propagation within the feedback loop, before the next friction solve.
//! No dispersion from internal friction or frequency-dependent Q is claimed.

use std::f64::consts::{FRAC_2_PI, PI, TAU};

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
        if N == 0
            || N >= 32
            || !(period / q).is_normal()
            || q <= 0.
            || !q.is_finite()
            || !(N as f64 + 2. ..=period).contains(&shortest)
        {
            return None;
        }
        let mut law = Self {
            q,
            period,
            launch: [0.; 64],
            head: 0,
            cosine: std::array::from_fn(|i| ((i + 1) as f64 * TAU / period).cos()),
            side: [0.; N],
            centre: 1.,
        };
        // The side weights are nonnegative. With a nonnegative centre and
        // a sum of at most one, no partial gains energy at any stop. The
        // weights vary slowly with the trip, so 33 trips cover the range.
        for i in 0..=32 {
            law.prepare(shortest + (period - shortest) * f64::from(i) / 32., 1.);
            if !(law.centre >= 0. && law.centre + 2. * law.side.iter().sum::<f64>() <= 1.) {
                return None;
            }
        }
        Some(law)
    }

    /// Share of the infinite series that N pairs leave to the centre.
    fn remainder(period: f64, q: f64) -> f64 {
        1. - FRAC_2_PI * ((N as f64 + 1.) / (0.5 * period / q)).atan()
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

/// Short filter for most shafts. A long or slow one spreads each launch
/// over more samples. It takes the wide filter once the short one would
/// leave over a tenth of the series in its centre, provided that even
/// the shortest return can accommodate the lookahead. At short flights
/// use fewer pairs, preserving the reference loss and giving up accuracy
/// away from it. The two interpolation samples are never spent.
#[derive(Clone)]
pub(crate) enum ShaftLoss {
    Close(CycleLoss<10>),
    Short(CycleLoss<16>),
    Wide(CycleLoss<31>),
}

impl ShaftLoss {
    pub(crate) fn new(period: f64, q: f64, shortest: f64) -> Option<Self> {
        if shortest < 18. {
            CycleLoss::new(period, q, shortest).map(Self::Close)
        } else if shortest >= 33. && CycleLoss::<16>::remainder(period, q) > 0.1 {
            CycleLoss::new(period, q, shortest).map(Self::Wide)
        } else {
            CycleLoss::new(period, q, shortest).map(Self::Short)
        }
    }

    /// Samples from a launch to the centre of its filtered image.
    pub(crate) fn radius(&self) -> usize {
        match self {
            Self::Close(_) => 10,
            Self::Short(_) => 16,
            Self::Wide(_) => 31,
        }
    }

    pub(crate) fn prepare(&mut self, samples: f64, transmission: f64) {
        match self {
            Self::Close(law) => law.prepare(samples, transmission),
            Self::Short(law) => law.prepare(samples, transmission),
            Self::Wide(law) => law.prepare(samples, transmission),
        }
    }

    pub(crate) fn transmit(&mut self, y: f64) -> f64 {
        match self {
            Self::Close(law) => law.transmit(y),
            Self::Short(law) => law.transmit(y),
            Self::Wide(law) => law.transmit(y),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_short_return_along_a_sliding_spline_is_causal_and_passive() {
        // A sliding collar leaves as little as 75 mm of a 1 m shaft
        // transmitting torque at 1200 m/s, a 12-sample round trip.
        let period = 2. * 96000. / 1200.;
        let q = 34.;
        assert!(ShaftLoss::new(period, q, 11.99).is_none());
        for length in [0.075, 0.13, 0.62] {
            let delay = period * length;
            let mut law = ShaftLoss::new(period, q, delay).unwrap();
            let radius = law.radius();
            assert!(radius as f64 + 2. <= delay);
            let gain = (-PI * length / q).exp();
            law.prepare(delay, gain);
            let mut envelope = 0.;
            let mut amplitude = 0.;
            for n in 0..=2 * radius {
                let y = law.transmit(if n == 0 { 1. } else { 0. }) * gain;
                envelope += y.abs();
                amplitude += y * (TAU * (n as f64 - radius as f64) / period).cos();
            }
            assert!(envelope <= 1.);
            assert!((amplitude - gain).abs() < 1e-14);
        }
    }

    #[test]
    fn g1_long_drive_shaft_keeps_its_loss_per_cycle() {
        // 4.7 m steel shaft, 3,215 m/s. Held at both ends it twists at
        // 342 Hz. Sixteen pairs would leave its low partials with too
        // little loss.
        let period = 96_000. / 342.;
        let q = 34.;
        assert!(matches!(
            ShaftLoss::new(2. * 1.6 * 96_000. / 2400., q, 32.),
            Some(ShaftLoss::Short(_))
        ));
        let mut wide = ShaftLoss::new(period, q, 0.32 * period).unwrap();
        assert_eq!(wide.radius(), 31);
        let mut short = ShaftLoss::Short(CycleLoss::new(period, q, 0.32 * period).unwrap());
        let gain = (-PI / q).exp();
        let mut worst = [0f64; 2];
        for (law, worst) in [&mut wide, &mut short].into_iter().zip(&mut worst) {
            law.prepare(period, gain);
            let (mut image, r) = ([0.; 64], law.radius());
            for (t, y) in image.iter_mut().enumerate() {
                *y = gain * law.transmit(if t == 0 { 1. } else { 0. });
                assert!(*y >= 0.);
            }
            assert!(image.iter().sum::<f64>() <= 1.);
            for n in 1..60 {
                let w = f64::from(n) * TAU / period;
                let got: f64 = (0..64)
                    .map(|t| image[t] * ((t as f64 - r as f64) * w).cos())
                    .sum();
                *worst = worst.max((got - (-0.5 * w * period / q).exp()).abs());
            }
        }
        assert!(worst[0] < 0.045 && worst[1] > 0.12, "{worst:?}");
    }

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
