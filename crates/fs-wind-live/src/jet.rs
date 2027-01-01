//! Fluctuating pressure **inside** the feedback loop. This uses the card's
//! Oldham & Ukpoho duct trend as an extrapolation to a reed. Unlike the offline
//! filter bank we use one damped stochastic resonator per third octave, assigning
//! its total variance to that band. Overlapping skirts are approximate.
use crate::profile::Profile;
use std::f64::consts::{PI, TAU};

struct Band {
    /// One resonator per independent stream, for successive places.
    state: Vec<[f64; 2]>,
    first: usize,
    share: f64,
    cos: f64,
    sin: f64,
    innovation: f64,
    log_hz: f64,
}

pub(crate) struct Jet {
    bands: Vec<Band>,
    trend: Vec<(f64, f64)>,
    radius: f64,
    half_density: f64,
    key: u64,
    counter: u64,
}

impl Jet {
    /// One jet whose eddies push at several places in a row, too far apart to
    /// know of each other. `crossing` is the time in which sound passes them
    /// all, s. In a band whose quarter period is longer, n such pushes of
    /// 1/sqrt(n) act on the wave as one at their root mean square distance
    /// from the closed end. The first stream is the card's own.
    pub fn new(profile: &Profile, density: f64, places: usize, crossing: f64) -> Self {
        let [seed, r] = profile.noise;
        let mut jet = Self::duct(seed as u64, r, density);
        let n = places as f64;
        for band in &mut jet.bands {
            if 4. * crossing * band.log_hz.exp() > 1. {
                band.state.resize(places, [0.; 2]);
                band.share = n.sqrt().recip();
            } else {
                band.first = (n / 3f64.sqrt()) as usize;
            }
        }
        jet
    }

    /// Independent jets of one size, each as strong as `duct` alone.
    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    pub(crate) fn row(seed: u64, r: f64, density: f64, places: usize) -> Self {
        let mut jet = Self::duct(seed, r, density);
        for band in &mut jet.bands {
            band.state.resize(places, [0.; 2]);
        }
        jet
    }

    pub(crate) fn duct(seed: u64, r: f64, density: f64) -> Self {
        let card = include_str!(
            "../../../data/instruments/descriptions/voice/stevens-shadle-1985.preset.tsv"
        );
        let trend = card
            .lines()
            .filter(|s| s.starts_with("oldham_ukpoho\t"))
            .map(|line| {
                let (st, db) = line.split('\t').nth(2).unwrap().split_once(',').unwrap();
                // Interpolate the printed curve in log-frequency / dB.
                (
                    st.parse::<f64>().unwrap().ln(),
                    (db.parse::<f64>().unwrap() - 120.0) * 10.0_f64.ln() / 20.0,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(trend.len(), 4);
        let bands = (0..34)
            .filter_map(|j| {
                let hz = 1000.0 * 10.0f64.powf((j as f64 - 20.0) * 0.1);
                if hz >= 100.0 / r {
                    return None;
                }
                let angle = TAU * hz / super::SAMPLE_RATE as f64;
                let bandwidth = hz * (10.0f64.powf(0.05) - 10.0f64.powf(-0.05));
                let d = (-PI * bandwidth / super::SAMPLE_RATE as f64).exp();
                Some(Band {
                    state: vec![[0.; 2]],
                    first: 0,
                    share: 1.,
                    cos: d * angle.cos(),
                    sin: d * angle.sin(),
                    innovation: (3.0 * (1.0 - d * d)).sqrt(),
                    log_hz: hz.ln(),
                })
            })
            .collect();
        Self {
            bands,
            trend,
            radius: r,
            half_density: 0.5 * density,
            key: seed,
            counter: 0,
        }
    }

    /// Use the last resolved slit jet. At an expansion the Borda–Carnot
    /// loss is rho/2 * (v_jet - v_duct)^2. Neither breath pressure nor a
    /// player gate can sustain this source behind a sealed reed.
    pub fn pressure(&mut self, speed: f64, area: f64) -> f64 {
        let mut whole = [0.];
        self.pressures(speed, area, &mut whole);
        whole[0]
    }

    /// The same law, its power shared among the places.
    pub fn pressures(&mut self, speed: f64, area: f64, out: &mut [f64]) {
        let sigma = area / (PI * self.radius * self.radius);
        let active = speed > 0.0 && sigma > 0.0 && sigma < 1.0;
        let log_time = if active {
            (PI * self.radius * 0.5 * (1.0 - sigma) / speed).ln()
        } else {
            0.0
        };
        let loss = self.half_density * (speed * (1.0 - sigma)).powi(2);
        out.fill(0.0);
        let mut segment = 0;
        for (i, band) in self.bands.iter_mut().enumerate() {
            let k = band.innovation / 2_147_483_648.0;
            for (place, state) in band.state.iter_mut().enumerate() {
                // SplitMix64 finalizer, keyed by stream, frame and band,
                // independent of worker count or activation. Both components
                // have variance 1/3.
                let mut v = (self.counter << 6 | i as u64)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(self.key ^ ((place as u64) << 32));
                v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                v ^= v >> 31;
                let [x, y] = *state;
                *state = [
                    band.cos * x - band.sin * y + k * (v as i32) as f64,
                    band.sin * x + band.cos * y + k * ((v >> 32) as i32) as f64,
                ];
            }
            if active {
                let st = band.log_hz + log_time;
                while segment + 1 < self.trend.len() && self.trend[segment + 1].0 < st {
                    segment += 1;
                }
                if segment + 1 == self.trend.len() || st < self.trend[0].0 {
                    continue;
                }
                let (a, y) = self.trend[segment];
                let (b, z) = self.trend[segment + 1];
                let gain = (y + (z - y) * (st - a) / (b - a)).exp() * band.share;
                for (total, state) in out[band.first..].iter_mut().zip(&band.state) {
                    *total += state[0] * gain;
                }
            }
        }
        self.counter = self.counter.wrapping_add(1);
        for total in out {
            *total *= loss;
        }
    }
}
