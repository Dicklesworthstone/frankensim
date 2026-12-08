//! Seeded turbulence noise: the shared core of the opt-in glottal aspiration source of the voice, written so
//! that any other flow-driven noise source (a flute's jet noise, say) can use the same generator and
//! filter and supply its own amplitude law.
//!
//! THE CORE (no physics): [`ColouredGaussian`], a unit-variance Gaussian passed through a first-order low-pass
//! whose cutoff the caller may change every step. The Gaussian numbers are the repository's own: `fs_rand::Stream`
//! (counter-based Philox keyed by `(seed, kernel, tile)`, normals by Box-Muller on `fs_math::det`), under this
//! module's own kernel id [`GLOTTAL_NOISE_KERNEL`], so a declared seed gives the same bits on every platform and
//! the stream never touches another consumer's. The filter ORDER is a modelling choice of this code: the source
//! below says "a low-pass filter" and names no order.
//!
//! THE VOICE DRIVER ([`AspirationCard`], [`GlottalAspiration`]): a pressure source in series with the glottal
//! channel (Sondhi and Schroeter 1987 put the aspiration source there), gated by a threshold Reynolds number,
//! with the amplitude law of Elie and Laprie, "Acoustic impact of the glottal chink on the production of
//! fricatives: A numerical study" (preprint dated 2016-12-28, Role of glottal chink in fricatives), Eq. (4):
//!
//! ```text
//! P_n(t) = xi * w_c(t) * (Re^2 - Re_c^2) * U^3 / a^(3/2)      for Re > Re_c, and 0 otherwise
//! Re     = rho u d / mu,  u = U / a,  d = 2 sqrt(a / pi)
//! f_c    = 0.15 sqrt(pi) U / a^(3/2)        (the cutoff of the low-pass that colours w_c; Elie and Laprie, p. 6)
//! ```
//!
//! with `U` the glottal volume flow, `a` the glottal area, `w_c` unit-variance coloured Gaussian noise.
//! WHAT IS AND IS NOT FROM THE SOURCE:
//! - `Re_c = 1700` is the value Elie and Laprie use, citing Sondhi and Schroeter 1987, and they call it
//!   "arbitrarily chosen": a published value, not a measured one. It is the card's optional third field.
//! - `xi` is "an arbitrarily adjustable real constant used to control the noise level" and was tuned there
//!   to natural-speech fricative/vowel ratios (0.61e-7 .. 4.3e-7 by place of articulation, fricatives, not
//!   aspiration). No source gives it for glottal aspiration, so it has NO DEFAULT: a card without it is
//!   refused by name. Its unit here is Pa s^3 m^-6 (`P_n` in Pa, `U^3 / a^(3/2)` in m^6 s^-3).
//! - READING 1, the Reynolds number: the preprint prints `Re = 2 rho U / (mu pi sqrt(a))`. With `d = 2 sqrt(a / pi)`
//!   (the diameter behind the cutoff above) and `u = U / a`, the definition `Re = rho u d / mu` gives
//!   `2 rho U / (mu sqrt(pi a))`, which differs from the printed form by a factor `sqrt(pi)`. This code uses the
//!   definition.
//! - READING 2, the gate: printed, `max{0, xi w_c (Re^2 - Re_c^2) ...}` would pass noise BELOW `Re_c` (a negative
//!   `Re^2 - Re_c^2` times a negative `w_c`) and half-wave rectify it above. The text says the source "is
//!   activated when the Reynolds number is above a certain critical value", so this code gates on `Re > Re_c`
//!   and keeps the noise signed (zero-mean).
//! - READING 3, the colour: `w_c` has unit equilibrium variance, so that `xi` times the flow terms is the
//!   stationary rms pressure. The cutoff changes with the flow every step. Its matched-pole Ornstein--Uhlenbeck
//!   transition carries the normalised state and pairs its decay with the corresponding innovation variance;
//!   a smaller cutoff does not amplify retained history. Closed gates still clear the state, so reopening
//!   retains the finite warmup, and flow/noise feedback need not have a stationary unit-variance distribution.
//! - READING 4, the sample: the law is quasi-steady in the island's own previous-step flow and area (one
//!   mechanics step of lag, no implicit loop).
//!
//! With no `aspiration_noise` key the island never touches any of this and a performance is bit-identical to
//! one written before the key existed.
//!
//! THE VOICE JET NOISE ([`JetNoiseCard`], [`GlottalJetNoise`]): the second opt-in glottal source, beside the one above and
//! not a replacement for it. It is Stevens' form (a series pressure source proportional to the pressure drop across the
//! constriction) with Verge's measured fraction and band from a flue jet, applied to the glottal jet as an extrapolation;
//! see [`JetNoiseCard`] for the law, what each part rests on, and the label a page must carry. It draws through the
//! flue row's band-pass [`ButterworthBandGaussian`] under its own kernel id [`GLOTTAL_JET_NOISE_KERNEL`] and, like the
//! flue's `jet_noise` row, has five required fields and no default.
//!
//! THE JET NOISE FILTER ([`ButterworthBandGaussian`]): the flue's, the voice's and the brass lip's `jet_noise` rows draw
//! through one 2-pole Butterworth band-pass, Verge's prescribed shape, normalised so that the rms inside the card's band
//! is the card's gain. A band that reaches the step's Nyquist frequency keeps only its part below it, at the whole band's
//! density, and a band wholly above it is silent ([`BandCoverage`]); see that type for the source and what it does not
//! claim. [`BandedGaussian`], the band these rows drew through before, is kept unchanged only as the tests' planted
//! reference.

use fs_math::det;
use fs_rand::{Stream, StreamKey};

const TURBULENCE_PRESET_CARD: &str =
    include_str!("../../../data/instruments/descriptions/voice/stevens-shadle-1985.preset.tsv");

struct TurbulencePresetCard {
    re_crit_sondhi_schroeter: f64,
    stevens_shadle_anchor_db: f64,
    stevens_shadle_band_hz: f64,
    dyne_per_cm2_pa: f64,
    shadle_tube_area_m2: f64,
    oldham_ukpoho_trend: [(f64, f64); 4],
    stevens_shadle_upper: [(f64, f64); 16],
}

fn turbulence_preset() -> &'static TurbulencePresetCard {
    static CARD: std::sync::OnceLock<TurbulencePresetCard> = std::sync::OnceLock::new();
    CARD.get_or_init(|| {
        let mut re_crit = None;
        let mut anchor_db = None;
        let mut band_hz = None;
        let mut dyne_pa = None;
        let mut tube_r = None;
        let mut oldham = [(0.0, 0.0); 4];
        let mut oldham_seen = [false; 4];
        let mut stevens = [(0.0, 0.0); 16];
        let mut stevens_seen = [false; 16];
        for line in TURBULENCE_PRESET_CARD.lines().skip(2) {
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() != 7 {
                continue;
            }
            match cols[0] {
                "scalar" => {
                    let v: f64 = cols[2].parse().expect("valid turbulence scalar");
                    match cols[1] {
                        "re_crit_sondhi_schroeter" => re_crit = Some(v),
                        "stevens_shadle_anchor_db" => anchor_db = Some(v),
                        "stevens_shadle_band_hz" => band_hz = Some(v),
                        "dyne_per_cm2_pa" => dyne_pa = Some(v),
                        "shadle_tube_radius_m" => tube_r = Some(v),
                        _ => {}
                    }
                }
                "oldham_ukpoho" => {
                    let idx: usize = cols[1].parse().expect("valid oldham index");
                    let mut p = cols[2].split(',');
                    let x: f64 = p.next().unwrap().parse().expect("valid St");
                    let y: f64 = p.next().unwrap().parse().expect("valid dB");
                    oldham[idx] = (x, y);
                    oldham_seen[idx] = true;
                }
                "stevens_shadle_upper" => {
                    let idx: usize = cols[1].parse().expect("valid stevens index");
                    let mut p = cols[2].split(',');
                    let x: f64 = p.next().unwrap().parse().expect("valid Hz");
                    let y: f64 = p.next().unwrap().parse().expect("valid dB");
                    stevens[idx] = (x, y);
                    stevens_seen[idx] = true;
                }
                _ => {}
            }
        }
        assert!(oldham_seen.iter().all(|&b| b), "incomplete oldham_ukpoho table");
        assert!(stevens_seen.iter().all(|&b| b), "incomplete stevens_shadle_upper table");
        let r = tube_r.expect("missing shadle_tube_radius_m");
        TurbulencePresetCard {
            re_crit_sondhi_schroeter: re_crit.expect("missing re_crit_sondhi_schroeter"),
            stevens_shadle_anchor_db: anchor_db.expect("missing stevens_shadle_anchor_db"),
            stevens_shadle_band_hz: band_hz.expect("missing stevens_shadle_band_hz"),
            dyne_per_cm2_pa: dyne_pa.expect("missing dyne_per_cm2_pa"),
            shadle_tube_area_m2: core::f64::consts::PI * r * r,
            oldham_ukpoho_trend: oldham,
            stevens_shadle_upper: stevens,
        }
    })
}

/// `Re_c` of Elie and Laprie, citing Sondhi and Schroeter (1987), loaded from
/// `data/instruments/descriptions/voice/stevens-shadle-1985.preset.tsv` [-].
pub static RE_CRIT_SONDHI_SCHROETER: std::sync::LazyLock<f64> =
    std::sync::LazyLock::new(|| turbulence_preset().re_crit_sondhi_schroeter);

/// Kernel id of this module's noise stream in `fs_rand`'s `(seed, kernel, tile)` key: "glot". Another driver of the
/// same core takes its own kernel id, so no two consumers share a stream.
pub const GLOTTAL_NOISE_KERNEL: u32 = 0x676c_6f74;

/// First-order Gaussian colour with unit equilibrium variance and a changing relaxation cutoff.
///
/// The state is the normalised output, not an unnormalised filter memory rescaled at each new cutoff.
/// This is the exact Ornstein--Uhlenbeck transition for a cutoff held over one step; see Gillespie,
/// Phys. Rev. E 54, 2084 (1996), <https://doi.org/10.1103/PhysRevE.54.2084>. It is a stochastic
/// colour model, not a resolved turbulent field or an additional acoustic-source calibration.
#[derive(Clone, Debug)]
pub struct ColouredGaussian {
    white: Stream,
    y: f64,
}

impl ColouredGaussian {
    /// A stream at `seed` under `kernel` (tile 0), filter at rest.
    #[must_use]
    pub fn new(seed: u64, kernel: u32) -> Self {
        Self {
            white: StreamKey {
                seed,
                kernel,
                tile: 0,
            }
            .stream(),
            y: 0.0,
        }
    }

    /// One sample at `cutoff_hz` and step `dt` seconds:
    /// `y_next = b y + sqrt(1 - b^2) x`, `b = exp(-2 pi f_c dt)`, with one unit normal `x`.
    /// For a fixed cutoff this is the previous normalised matched-pole filter, up to rounding.
    /// For a prescribed changing cutoff, `V_next = b^2 V + 1 - b^2` retains unit equilibrium
    /// variance without amplifying stored history. A zero-start or cleared filter warms toward it;
    /// no instantaneous normalisation of startup or feedback-driven variance is applied.
    ///
    /// `expm1` resolves the innovation even when the pole rounds to one. An unresolved positive
    /// interval retains the state and consumes its one draw; the white limit is that draw itself.
    /// Non-positive or non-finite cutoff/step values close and clear the source through [`Self::skip`].
    pub fn step(&mut self, cutoff_hz: f64, dt: f64) -> f64 {
        if !(cutoff_hz > 0.0 && cutoff_hz.is_finite() && dt > 0.0 && dt.is_finite()) {
            return self.skip();
        }
        let x = self.white.next_normal();
        let relaxation = core::f64::consts::TAU * (cutoff_hz * dt);
        let alpha = -det::expm1(-relaxation);
        // 1 - b^2 = alpha * (2 - alpha): one exponential evaluation, with
        // neither small-interval cancellation nor a cutoff-dependent state gain.
        self.y = (1.0 - alpha) * self.y + det::sqrt(alpha * (2.0 - alpha)) * x;
        self.y
    }

    /// A step with the source closed: the generator advances by one white sample (so the noise at a given
    /// step does not depend on how long the gate was shut), the filter is cleared and the output is zero.
    pub fn skip(&mut self) -> f64 {
        let x = self.white.next_normal();
        self.skip_with(x)
    }

    fn skip_with(&mut self, _white: f64) -> f64 {
        self.y = 0.0;
        0.0
    }
}

/// Kernel id of the flue jet-noise stream in `fs_rand`'s `(seed, kernel, tile)` key: "jetn". The flue driver
/// ([`ButterworthBandGaussian`] under this id) never touches the glottal stream or the flue island's onset-seed stream.
pub const FLUE_JET_NOISE_KERNEL: u32 = 0x6a65_746e;

/// The matched-pole coefficient of a first-order low-pass of cutoff `cutoff_hz` at step `dt`.
fn one_pole_alpha(cutoff_hz: f64, dt: f64) -> f64 {
    (1.0 - det::exp(-core::f64::consts::TAU * cutoff_hz * dt)).clamp(0.0, 1.0)
}

/// Stationary variance of `y_hi - y_lo`, two one-pole low-passes `y_k += alpha_k (x - y_k)` driven by the SAME unit
/// white sample: `v_k = alpha_k / (2 - alpha_k)` each and the covariance `alpha_lo alpha_hi / (1 - (1 - alpha_lo)(1 - alpha_hi))`
/// (the fixed point of `c = (1 - alpha_lo)(1 - alpha_hi) c + alpha_lo alpha_hi`).
fn band_variance(alpha_lo: f64, alpha_hi: f64) -> f64 {
    let denominator = alpha_lo + alpha_hi - alpha_lo * alpha_hi;
    if denominator <= 0.0 {
        return 0.0;
    }
    alpha_hi / (2.0 - alpha_hi) + alpha_lo / (2.0 - alpha_lo) - 2.0 * alpha_lo * alpha_hi / denominator
}

/// Gaussian noise through a band, normalised to unit variance: the difference of two first-order low-passes (cutoffs
/// `f_lo < f_hi`, both changeable every step) driven by ONE white sample per step. The band edges are a modelling
/// choice of this code (a soft first-order edge on each side), not of any source that names a band.
#[derive(Clone, Debug)]
pub struct BandedGaussian {
    white: Stream,
    y_lo: f64,
    y_hi: f64,
}

impl BandedGaussian {
    /// A stream at `seed` under `kernel` (tile 0), both filters at rest.
    #[must_use]
    pub fn new(seed: u64, kernel: u32) -> Self {
        Self {
            white: StreamKey { seed, kernel, tile: 0 }.stream(),
            y_lo: 0.0,
            y_hi: 0.0,
        }
    }

    /// One band sample for edges `f_lo_hz < f_hi_hz` and step `dt` seconds, scaled by the closed-form stationary
    /// standard deviation at the present edges (quasi-stationary). Edges that are not
    /// ordered, positive and finite count as closed and are [`BandedGaussian::skip`]; edges so close or so high that
    /// the two poles coincide give exactly zero (the difference vanishes identically).
    pub fn step(&mut self, f_lo_hz: f64, f_hi_hz: f64, dt: f64) -> f64 {
        if !(f_lo_hz > 0.0 && f_hi_hz > f_lo_hz && f_hi_hz.is_finite() && dt > 0.0 && dt.is_finite()) {
            return self.skip();
        }
        let x = self.white.next_normal();
        let (a_lo, a_hi) = (one_pole_alpha(f_lo_hz, dt), one_pole_alpha(f_hi_hz, dt));
        self.y_lo += a_lo * (x - self.y_lo);
        self.y_hi += a_hi * (x - self.y_hi);
        let variance = band_variance(a_lo, a_hi);
        if !(variance > 0.0 && variance.is_finite()) {
            return 0.0;
        }
        (self.y_hi - self.y_lo) / det::sqrt(variance)
    }

    /// A step with the source closed: exactly one white sample is drawn (the stream index does not depend on how long
    /// the gate was shut), both filters are cleared and the output is zero.
    pub fn skip(&mut self) -> f64 {
        let _ = self.white.next_normal();
        self.y_lo = 0.0;
        self.y_hi = 0.0;
        0.0
    }
}

/// The 16-point Gauss-Legendre rule on `[-1, 1]`, positive half `(node, weight)`; the rule is symmetric.
const GAUSS_LEGENDRE_16: [(f64, f64); 8] = [
    (0.095_012_509_837_637_44, 0.189_450_610_455_068_6),
    (0.281_603_550_779_258_9, 0.182_603_415_044_923_6),
    (0.458_016_777_657_227_4, 0.169_156_519_395_002_6),
    (0.617_876_244_402_643_8, 0.149_595_988_816_576_65),
    (0.755_404_408_355_003_1, 0.124_628_971_255_533_95),
    (0.865_631_202_387_831_6, 0.095_158_511_682_493),
    (0.944_575_023_073_232_6, 0.062_253_523_938_647_61),
    (0.989_400_934_991_649_9, 0.027_152_459_411_754_055),
];

/// The variance INSIDE the -3 dB edges of the band-pass `b s / (s^2 + b s + c)` taken through the bilinear map
/// `s = (1 - z^-1) / (1 + z^-1)` (prewarped: `u = tan(pi f dt)`, `b = u_hi - u_lo`, `c = u_lo u_hi`), for a unit white
/// input: `(1/pi) int_{w_lo}^{w_hi} |H(e^{jw})|^2 dw`. With `u = tan(w / 2)` and the low-pass prototype frequency
/// `x = (u^2 - c) / (b u)` (`x = -1` at `u_lo`, `+1` at `u_hi`, `|H|^2 = 1 / (1 + x^2)`, `du / dx = b u / r`,
/// `r = sqrt(b^2 x^2 + 4 c)`) it is `(2/pi) int_{-1}^{1} b u / (r (1 + x^2) (1 + u^2)) dx`. A single 16-point rule
/// under-resolves wide bands near Nyquist; compare whole and split rules, refining within an explicit panel cap.
/// Unresolved quadrature refuses the section instead of silently changing its calibrated gain. Without
/// warping (`u << 1`) it is `b / 2`: an analog 2-pole Butterworth band-pass puts exactly half its power inside its edges.
fn butterworth_in_band_variance(b: f64, c: f64) -> Option<f64> {
    let rule = |lo: f64, hi: f64| {
        let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
        let mut sum = 0.0;
        for &(node, weight) in &GAUSS_LEGENDRE_16 {
            for sign in [-1.0, 1.0] {
                let x = mid + sign * half * node;
                let r = det::sqrt(b * b * x * x + 4.0 * c);
                // The positive root without cancellation on either side.
                let u = if x >= 0.0 {
                    0.5 * (b * x + r)
                } else {
                    2.0 * c / (r - b * x)
                };
                sum += weight * (b * u / r) / ((1.0 + x * x) * (1.0 + u * u));
            }
        }
        sum * half
    };
    fn refine(
        rule: &impl Fn(f64, f64) -> f64,
        lo: f64,
        hi: f64,
        coarse: f64,
        panels: &mut usize,
    ) -> Option<f64> {
        if *panels < 2 {
            return None;
        }
        *panels -= 2;
        let mid = 0.5 * (lo + hi);
        let (left, right) = (rule(lo, mid), rule(mid, hi));
        let fine = left + right;
        if !fine.is_finite() || fine <= 0.0 {
            return None;
        }
        if (fine - coarse).abs() <= 2e-12 * fine {
            return Some(fine);
        }
        Some(refine(rule, lo, mid, left, panels)? + refine(rule, mid, hi, right, panels)?)
    }
    let mut panels = 254;
    refine(&rule, -1.0, 1.0, rule(-1.0, 1.0), &mut panels)
        .map(|integral| integral * core::f64::consts::FRAC_2_PI)
}

/// Covariance-normalized realization of a Butterworth band (or its Nyquist
/// high-pass limit). With `r²+s²=1`, `a=1-2b0`, `t²=1-a²`, its state obeys
/// `v=a*z1-t*x; z'=(r*z0-s*v, s*z0+r*v)`. The zero-input map cannot increase
/// `z0²+z1²`; also `F Fᵀ + G Gᵀ = I`, independently of the current band.
/// This retains unit state covariance through any prescribed band changes.
/// A zero-start state warms toward it, without instantaneous rescaling.
///
/// For a fixed band this is the AR(2) state transformed by its stationary
/// covariance Cholesky factor. Its output is exactly
/// `b0*(1-z^-2)/(1+a1*z^-1+a2*z^-2)` up to rounding. State choice matters
/// under retuning: see Rabenstein & Czarnach (1985),
/// <https://doi.org/10.1016/0165-1684(85)90090-8>.
#[derive(Clone, Copy, Debug, PartialEq)]
struct GaussianBandSection {
    rotation: [f64; 2],
    feedback: f64,
    innovation: f64,
    output: [f64; 2],
    gain: f64,
}

impl GaussianBandSection {
    fn new(rotation: [f64; 2], b0: f64, in_band_variance: f64, fraction: f64) -> Option<Self> {
        let direct = det::sqrt(b0);
        let memory = det::sqrt(1.0 - b0);
        let gain = det::sqrt(fraction) * direct / det::sqrt(in_band_variance);
        if !rotation.iter().all(|x| x.is_finite())
            || !direct.is_finite()
            || !memory.is_finite()
            || !gain.is_finite()
            || gain <= 0.0
        {
            return None;
        }
        Some(Self {
            rotation,
            feedback: 1.0 - 2.0 * b0,
            innovation: 2.0 * direct * memory,
            output: [direct, -memory],
            gain,
        })
    }

    fn step(self, state: &mut [f64; 2], white: f64) -> f64 {
        let y = self.output[0] * white + self.output[1] * state[1];
        let v = self.feedback * state[1] - self.innovation * white;
        let [r, s] = self.rotation;
        *state = [r * state[0] - s * v, s * state[0] + r * v];
        y * self.gain
    }
}

/// One 2-pole Butterworth band-pass section and the variance of its output inside its edges for a unit white input.
/// `y[n] = b0 (x[n] - x[n-2]) - a1 y[n-1] - a2 y[n-2]`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct BandBiquad {
    b0: f64,
    a1: f64,
    a2: f64,
    in_band_variance: f64,
    gaussian: GaussianBandSection,
}

impl BandBiquad {
    /// The section with -3 dB at exactly `f_lo_hz` and `f_hi_hz` at step `dt` (prewarped bilinear map of
    /// `b s / (s^2 + b s + c)`: `a0 = 1 + b + c`, `b0 = b / a0`, `a1 = 2 (c - 1) / a0`, `a2 = (1 - b + c) / a0`). None for edges
    /// that are not ordered and positive, or an upper edge at or above the Nyquist frequency `1 / (2 dt)`.
    fn design(f_lo_hz: f64, f_hi_hz: f64, dt: f64) -> Option<Self> {
        if !(f_lo_hz > 0.0 && f_hi_hz > f_lo_hz && dt > 0.0 && dt.is_finite() && f_hi_hz * dt < 0.5) {
            return None;
        }
        let pi = core::f64::consts::PI;
        let (u_lo, u_hi) = (det::tan(pi * f_lo_hz * dt), det::tan(pi * f_hi_hz * dt));
        let (b, c) = (u_hi - u_lo, u_lo * u_hi);
        if !(b > 0.0 && c > 0.0 && b.is_finite() && c.is_finite()) {
            return None;
        }
        let in_band_variance = butterworth_in_band_variance(b, c)?;
        if !(in_band_variance > 0.0 && in_band_variance.is_finite()) {
            return None;
        }
        let a0 = 1.0 + b + c;
        let b0 = b / a0;
        // Direct prewarped expressions avoid subtracting nearly equal
        // denominator coefficients when one edge approaches zero/Nyquist.
        let rotation = [(1.0 - c) / (1.0 + c), 2.0 * det::sqrt(c) / (1.0 + c)];
        let gaussian = GaussianBandSection::new(rotation, b0, in_band_variance, 1.0)?;
        Some(Self {
            b0,
            a1: 2.0 * (c - 1.0) / a0,
            a2: (1.0 - b + c) / a0,
            in_band_variance,
            gaussian,
        })
    }
}

/// Gaussian noise through ONE 2-pole Butterworth band-pass (a biquad), normalised so that its rms INSIDE the -3 dB edges
/// is one: the filter of the flue's, the voice's and the brass lip's `jet_noise` rows. It is Verge's own recipe for the flue
/// source, white noise through "an order two Butterworth pass-band digital filter" (M. P. Verge, PhD thesis, TU Eindhoven
/// 1995, sec. 6.5, p. 196). The recipe names no edges, and Verge never ran it: "In the results presented later, we,
/// however, did not use a turbulence noise source" (p. 198). One biquad has 6 dB/oct skirts, the slope of the pedestal
/// his measured source shows outside its peak (Fig. 5.15a, p. 160, read approximately: 8-10 x 1e-5 per analyser line over
/// St_h 0.055-0.10 and 2.5-5 x 1e-5 on either side; nothing is printed above St_h 0.135). The edges are the card's
/// Strouhal band (p. 196 prefers edges fixed in Hz; that is a separate step, not taken here), and the gain is defined
/// over that band, so the normalisation is in-band: the analog section puts
/// exactly half its power inside its edges, the bilinear one a little more (0.51-0.56 at the flue's settings), and the
/// total rms is about 1.4 times the in-band rms. [`BandedGaussian`] (two first-order low-passes, normalised on the
/// whole band) put only 0.26 of its power inside the same edges, 5.8 dB below the card's gain; it is kept unchanged,
/// used by no row, as the tests' planted reference. The coefficients and in-band normalisation follow the edges every
/// step. A covariance-normalized state prevents changing bands from amplifying stored history: stable frozen direct
/// forms alone do not guarantee stability under retuning. At fixed edges the original Butterworth transfer and
/// stationary in-band gain are retained up to rounding; previous sample bits are not promised. For a prescribed band
/// schedule, unit state covariance is invariant. Feedback-driven random edges need not have stationary variance,
/// and a rapidly changing band has no stationary spectrum or instantaneous in-band RMS claim.
///
/// AT NYQUIST (the voice and lip rows). The edges follow the jet, and a fast jet through a
/// narrow gap puts them above the step's Nyquist frequency `f_N = 1 / (2 dt)`. A band with `f_lo < f_N <= f_hi` keeps
/// only `[f_lo, f_N)`, at the whole band's mean in-band density (unit power over `f_hi - f_lo`, so power
/// `(f_N - f_lo) / (f_hi - f_lo)` there). It is drawn through a first-order high-pass at `f_lo` (prewarped: -3 dB at
/// exactly `f_lo`), the band-pass's own lower skirt (6 dB/oct). Nothing is renormalised into the narrower band:
/// Verge gives no spectrum above his band, and moving its power below Nyquist would be a number made here. A band with
/// `f_lo >= f_N` is silent. A band wholly below Nyquist retains the band-pass above and its fixed-band response
/// up to rounding. The high-pass uses the same normalized state as the band-pass's
/// Nyquist limit, so crossing the boundary does not reinterpret old output history.
/// [`ButterworthBandGaussian::step_with_coverage`] says which of the three a step was.
#[derive(Clone, Debug)]
pub struct ButterworthBandGaussian {
    white: Stream,
    state: [f64; 2],
    // Constant flow need not repeat the spectral normalization quadrature.
    prepared: Option<PreparedGaussianBand>,
}

#[derive(Clone, Copy, Debug)]
struct PreparedGaussianBand {
    inputs: [f64; 3],
    section: Option<(GaussianBandSection, BandCoverage)>,
}

impl ButterworthBandGaussian {
    /// A stream at `seed` under `kernel` (tile 0), the section at rest.
    #[must_use]
    pub fn new(seed: u64, kernel: u32) -> Self {
        Self::new_on_tile(seed, kernel, 0)
    }

    /// A stream at `seed` under `kernel` on `tile`, the section at rest: independent sections of one source (the
    /// constriction noise's third-octave bank) take one tile each, so no two of them draw the same numbers.
    #[must_use]
    pub fn new_on_tile(seed: u64, kernel: u32, tile: u32) -> Self {
        Self {
            white: StreamKey { seed, kernel, tile }.stream(),
            state: [0.0; 2],
            prepared: None,
        }
    }

    /// One sample for -3 dB edges `f_lo_hz < f_hi_hz` and step `dt` seconds, of unit rms inside the edges. An upper edge at
    /// or above the Nyquist frequency keeps the band's part below it (the type's AT NYQUIST); edges that are not ordered,
    /// positive and finite, or a lower edge at or above the Nyquist frequency, count as closed and are
    /// [`ButterworthBandGaussian::skip`].
    pub fn step(&mut self, f_lo_hz: f64, f_hi_hz: f64, dt: f64) -> f64 {
        self.step_with_coverage(f_lo_hz, f_hi_hz, dt).0
    }

    /// [`Self::step`], and how much of the band this step could represent.
    pub fn step_with_coverage(
        &mut self,
        f_lo_hz: f64,
        f_hi_hz: f64,
        dt: f64,
    ) -> (f64, BandCoverage) {
        let inputs = [f_lo_hz, f_hi_hz, dt];
        let prepared = match self.prepared {
            Some(prepared) if prepared.inputs == inputs => prepared,
            _ => {
                let section = BandBiquad::design(f_lo_hz, f_hi_hz, dt)
                    .map(|q| (q.gaussian, BandCoverage::Whole))
                    .or_else(|| {
                        TruncatedHighPass::design(f_lo_hz, f_hi_hz, dt)
                            .map(|h| (h.gaussian, BandCoverage::Truncated))
                    });
                let prepared = PreparedGaussianBand { inputs, section };
                self.prepared = Some(prepared);
                prepared
            }
        };
        match prepared.section {
            Some((section, coverage)) => {
                let white = self.white.next_normal();
                (section.step(&mut self.state, white), coverage)
            }
            None => (self.skip(), BandCoverage::Silent),
        }
    }

    /// One sample through an already designed whole-band section: the arithmetic of the whole-band branch of
    /// [`ButterworthBandGaussian::step_with_coverage`], for a source (the constriction noise's third-octave bank) that designs
    /// each section once. A band at or above the Nyquist frequency has no design and is [`ButterworthBandGaussian::skip`].
    fn step_designed(&mut self, q: &BandBiquad) -> f64 {
        let white = self.white.next_normal();
        q.gaussian.step(&mut self.state, white)
    }

    /// A step with the source closed: exactly one white sample is drawn (the stream index does not depend on how long
    /// the gate was shut), the section is cleared and the output is zero.
    pub fn skip(&mut self) -> f64 {
        let _ = self.white.next_normal();
        self.state = [0.0; 2];
        0.0
    }
}

/// How much of a jet-noise band one step can represent at its clock (Nyquist `f_N = 1 / (2 dt)`); see
/// [`ButterworthBandGaussian`]'s AT NYQUIST.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BandCoverage {
    /// The whole band lies below `f_N`: the 2-pole band-pass.
    Whole,
    /// `f_lo < f_N <= f_hi`: only `[f_lo, f_N)` is emitted, at the whole band's mean in-band density.
    Truncated,
    /// The lower edge is at or above `f_N` (or the edges are unusable): nothing in the band can be represented.
    Silent,
}

/// A jet-noise source's open-gate steps counted by [`BandCoverage`]. A step with the gate shut is not counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JetNoiseCoverage {
    /// Open-gate steps whose whole band lies below Nyquist.
    pub whole: u64,
    /// Open-gate steps whose band straddles Nyquist (only the part below it emitted).
    pub truncated: u64,
    /// Open-gate steps whose band lies wholly at or above Nyquist (silent although the gate was open).
    pub silent: u64,
}

impl JetNoiseCoverage {
    fn count(&mut self, coverage: BandCoverage) {
        match coverage {
            BandCoverage::Whole => self.whole += 1,
            BandCoverage::Truncated => self.truncated += 1,
            BandCoverage::Silent => self.silent += 1,
        }
    }

    /// Every open-gate step.
    #[must_use]
    pub const fn open_gate(&self) -> u64 {
        self.whole + self.truncated + self.silent
    }
}

/// The variance on `[f_lo, f_N)` of the prewarped first-order high-pass `s / (s + a)`, `a = u_lo = tan theta_lo`, for a
/// unit white input: `(2/pi) int_{theta_lo}^{pi/2} sin^2 / (sin^2 + a^2 cos^2) d theta` (`theta = pi f dt`,
/// `|H|^2 = u^2 / (u^2 + a^2)` with `u = tan theta`). In `u` it is `(2/pi) int_a^inf u^2 / ((u^2 + a^2)(1 + u^2)) du
/// = (2/pi) (pi/2 - atan a - a pi / 4) / (1 - a^2)`; near `a = 1`, where that is 0/0, the integrand in `theta` is smooth and
/// 16-point Gauss-Legendre is used instead (a test checks both against brute force).
fn high_pass_variance_to_nyquist(theta_lo: f64, u_lo: f64) -> f64 {
    let (pi, a) = (core::f64::consts::PI, u_lo);
    if (1.0 - a * a).abs() > 0.05 {
        return core::f64::consts::FRAC_2_PI * (0.5 * pi - det::atan(a) - 0.25 * pi * a) / (1.0 - a * a);
    }
    let half_pi = core::f64::consts::FRAC_PI_2;
    let (mid, half) = (0.5 * (theta_lo + half_pi), 0.5 * (half_pi - theta_lo));
    let mut sum = 0.0;
    for &(node, weight) in &GAUSS_LEGENDRE_16 {
        for x in [-node, node] {
            let theta = mid + half * x;
            let (s, c) = (det::sin(theta), det::cos(theta));
            sum += weight * (s * s) / (s * s + u_lo * u_lo * c * c);
        }
    }
    sum * half * core::f64::consts::FRAC_2_PI
}

/// The truncated band, `f_lo < f_N <= f_hi`: one first-order high-pass with -3 dB at exactly `f_lo` (prewarped bilinear
/// map of `s / (s + u_lo)`: `b0 = 1 / (1 + u_lo)`, `a1 = (u_lo - 1) / (1 + u_lo)`;
/// `y[n] = b0 (x[n] - x[n-1]) - a1 y[n-1]`), its variance on `[f_lo, f_N)` and the power that part of the band carries at
/// the whole band's density, `fraction = (f_N - f_lo) / (f_hi - f_lo)`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct TruncatedHighPass {
    b0: f64,
    a1: f64,
    in_band_variance: f64,
    fraction: f64,
    gaussian: GaussianBandSection,
}

impl TruncatedHighPass {
    /// None unless the edges are ordered, positive and finite, the lower edge below Nyquist and the upper edge at or
    /// above it.
    fn design(f_lo_hz: f64, f_hi_hz: f64, dt: f64) -> Option<Self> {
        if !(f_lo_hz > 0.0
            && f_hi_hz > f_lo_hz
            && f_hi_hz.is_finite()
            && dt > 0.0
            && dt.is_finite()
            && f_lo_hz * dt < 0.5
            && f_hi_hz * dt >= 0.5)
        {
            return None;
        }
        let theta_lo = core::f64::consts::PI * f_lo_hz * dt;
        let u_lo = det::tan(theta_lo);
        let in_band_variance = high_pass_variance_to_nyquist(theta_lo, u_lo);
        let fraction = (0.5 / dt - f_lo_hz) / (f_hi_hz - f_lo_hz);
        if !(u_lo > 0.0 && u_lo.is_finite() && in_band_variance > 0.0 && in_band_variance.is_finite() && fraction > 0.0) {
            return None;
        }
        let a0 = 1.0 + u_lo;
        let b0 = 1.0 / a0;
        // The band-pass approaches r=-1, s=0 as its upper edge approaches
        // Nyquist. The other state then alternates without entering output.
        let gaussian = GaussianBandSection::new([-1.0, 0.0], b0, in_band_variance, fraction)?;
        Some(Self {
            b0,
            a1: (u_lo - 1.0) / a0,
            in_band_variance,
            fraction,
            gaussian,
        })
    }
}

/// Test estimator: the mean square of `xs` inside `[f_lo_hz, f_hi_hz]`, from Hann-windowed 4096-sample periodograms
/// (Goertzel on each bin whose centre lies in the band, both signs of frequency, averaged over the whole segments).
#[cfg(test)]
pub(crate) fn in_band_mean_square(xs: &[f64], f_lo_hz: f64, f_hi_hz: f64, dt: f64) -> f64 {
    in_band_mean_square_in(xs, f_lo_hz, f_hi_hz, dt, 4096)
}

/// [`in_band_mean_square`] with `n`-sample segments (frequency resolution `1 / (n dt)`): a source drawn at a step much finer than
/// the audio rate (the nonlinear bore's gas step) needs longer segments to keep a third octave several bins wide.
#[cfg(test)]
pub(crate) fn in_band_mean_square_in(xs: &[f64], f_lo_hz: f64, f_hi_hz: f64, dt: f64, n: usize) -> f64 {
    let tau = core::f64::consts::TAU;
    let window: Vec<f64> = (0..n).map(|i| 0.5 - 0.5 * (tau * i as f64 / n as f64).cos()).collect();
    let w2: f64 = window.iter().map(|w| w * w).sum();
    let df = 1.0 / (n as f64 * dt);
    let (k_lo, k_hi) = ((f_lo_hz / df).ceil() as usize, (f_hi_hz / df).floor() as usize);
    let (mut total, mut segments) = (0.0, 0usize);
    for segment in xs.chunks_exact(n) {
        for k in k_lo..=k_hi {
            let coeff = 2.0 * (tau * k as f64 / n as f64).cos();
            let (mut s1, mut s2) = (0.0f64, 0.0f64);
            for (x, w) in segment.iter().zip(&window) {
                (s2, s1) = (s1, x * w + coeff * s1 - s2);
            }
            total += 2.0 * (s1 * s1 + s2 * s2 - coeff * s1 * s2) / (n as f64 * w2);
        }
        segments += 1;
    }
    total / segments as f64
}

/// The voice's opt-in aspiration card: `aspiration_noise <seed> <xi> [<re_crit>]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AspirationCard {
    /// Declared seed of the noise stream.
    pub seed: u64,
    /// The gain `xi` [Pa s^3 m^-6]. No default: no source gives it for glottal aspiration.
    pub xi: f64,
    /// The threshold Reynolds number `Re_c` [-]; [`RE_CRIT_SONDHI_SCHROETER`] when the card omits it.
    pub re_crit: f64,
}

impl AspirationCard {
    /// Refuse a card whose gain or threshold cannot be used.
    ///
    /// # Errors
    /// A named reason: `xi` must be finite and positive, `re_crit` finite and non-negative.
    pub fn validate(&self) -> Result<(), &'static str> {
        if !(self.xi.is_finite() && self.xi > 0.0) {
            return Err("aspiration_noise xi must be finite and positive");
        }
        if !(self.re_crit.is_finite() && self.re_crit >= 0.0) {
            return Err("aspiration_noise re_crit must be finite and non-negative");
        }
        Ok(())
    }
}

/// The Reynolds number of the glottal jet, `rho u d / mu` with `u = U / a` and the equivalent-circle diameter
/// `d = 2 sqrt(a / pi)`: `2 rho U / (mu sqrt(pi a))` (module doc, READING 1).
#[must_use]
pub fn reynolds_number(flow_m3_s: f64, area_m2: f64, rho: f64, mu: f64) -> f64 {
    if !(flow_m3_s > 0.0 && area_m2 > 0.0 && rho > 0.0 && mu > 0.0) {
        return 0.0;
    }
    2.0 * rho * flow_m3_s / (mu * det::sqrt(core::f64::consts::PI * area_m2))
}

/// The flow at which the jet reaches `re_crit`: the inverse of [`reynolds_number`] in the flow [m^3/s].
#[must_use]
pub fn onset_flow_m3_s(area_m2: f64, rho: f64, mu: f64, re_crit: f64) -> f64 {
    re_crit * mu * det::sqrt(core::f64::consts::PI * area_m2) / (2.0 * rho)
}

/// The cutoff of the low-pass that colours `w_c`, `0.15 sqrt(pi) U / a^(3/2)` [Hz] (Elie and Laprie, p. 6).
#[must_use]
pub fn colour_cutoff_hz(flow_m3_s: f64, area_m2: f64) -> f64 {
    if !(flow_m3_s > 0.0 && area_m2 > 0.0) {
        return 0.0;
    }
    0.15 * det::sqrt(core::f64::consts::PI) * flow_m3_s / (area_m2 * det::sqrt(area_m2))
}

/// The gated amplitude law for one sample of unit-variance coloured noise `w`: zero unless `re > re_crit`.
#[must_use]
pub fn gated_pressure_pa(xi: f64, w: f64, re: f64, re_crit: f64, flow_m3_s: f64, area_m2: f64) -> f64 {
    if !(re > re_crit && flow_m3_s > 0.0 && area_m2 > 0.0) {
        return 0.0;
    }
    xi * w * (re * re - re_crit * re_crit) * flow_m3_s * flow_m3_s * flow_m3_s / (area_m2 * det::sqrt(area_m2))
}

/// The aspiration source of one glottal island: the card, its noise stream and the last step's flow and area.
#[derive(Clone, Debug)]
pub struct GlottalAspiration {
    card: AspirationCard,
    noise: ColouredGaussian,
    last_flow_m3_s: f64,
    last_area_m2: f64,
}

impl GlottalAspiration {
    /// The source for `card`.
    ///
    /// # Errors
    /// The reason [`AspirationCard::validate`] gives.
    pub fn new(card: AspirationCard) -> Result<Self, &'static str> {
        card.validate()?;
        Ok(Self {
            noise: ColouredGaussian::new(card.seed, GLOTTAL_NOISE_KERNEL),
            card,
            last_flow_m3_s: 0.0,
            last_area_m2: 0.0,
        })
    }

    /// The card.
    #[must_use]
    pub const fn card(&self) -> &AspirationCard {
        &self.card
    }

    /// The series pressure [Pa] of this step from the last step's flow and area. The stream advances by exactly one
    /// white sample per call, gate open or shut.
    pub fn pressure_pa(&mut self, rho: f64, mu: f64, dt: f64) -> f64 {
        let (u, a) = (self.last_flow_m3_s, self.last_area_m2);
        let re = reynolds_number(u, a, rho, mu);
        if !(re > self.card.re_crit) {
            self.noise.skip();
            return 0.0;
        }
        let w = self.noise.step(colour_cutoff_hz(u, a), dt);
        gated_pressure_pa(self.card.xi, w, re, self.card.re_crit, u, a)
    }

    /// Remember this step's flow [m^3/s] and glottal area [m^2] for the next call of [`Self::pressure_pa`].
    pub fn record(&mut self, flow_m3_s: f64, area_m2: f64) {
        self.last_flow_m3_s = flow_m3_s;
        self.last_area_m2 = area_m2;
    }
}

/// Kernel id of the voice's jet-noise stream in `fs_rand`'s `(seed, kernel, tile)` key: "gjet". It is neither the
/// aspiration stream ("glot") nor the flue's jet-noise stream ("jetn"), so a card may carry both voice rows.
pub const GLOTTAL_JET_NOISE_KERNEL: u32 = 0x676a_6574;

/// The voice's opt-in jet-noise card: `jet_noise <seed> <gain> <st_lo> <st_hi> <re_on>`, every field required, no default.
///
/// THE LAW (the form is Stevens', the constant is Verge's, and putting the two on the glottis is an EXTRAPOLATION).
/// A pressure source in series with the glottal channel, proportional to the pressure drop across the constriction, of rms
/// `gain * rho U_j^2 / 2` inside the band `St_h = f h / U_j` in `[st_lo, st_hi]`, shut while `Re_h = U_j h / nu` is below
/// `re_on`. `U_j = Q / (L h)` is the speed of the glottal jet (`Q` the glottal flow, `L` the fold length, `h` the gap), so
/// `Re_h = Q / (L nu)`: the gap cancels and the gate is a flow threshold. The form, a sound-pressure source proportional to
/// the pressure drop across a constriction with weak dependence on its area, is Stevens (1971, JASA 50:1180); Krane (2005,
/// JASA 118:410) derives the same `p' ~ rho U^2` for plane-wave radiation in a tube. The CONSTANT, band and gate are
/// Verge's measurement (PhD thesis, TU Eindhoven 1995, sec. 5.5, Fig. 5.15a): a flue jet at a labium, slit 1 mm,
/// `gain` 1.3e-3 (0.92e-3 for the other analyser line width, +-3 dB), `St_h` 0.045-0.115, not determinable below
/// `Re_h` about 1700. No source measures any of it on a glottis, and the page that shows a render says so (MB's label:
/// "constriction noise from a flue-jet measurement (Verge 1995: flue jet at a labium, slit 1 mm), applied to the glottal
/// jet as an extrapolation; Stevens 1971 gives the form (a pressure source proportional to the pressure drop), not this
/// constant"). The numbers are the card's; nothing here supplies, tunes or reads one from a recording.
///
/// MEASURED SHORTFALL (SunnySnow, 2026-11-03, rendered on the 14 straight-tone site cards with this constant, through the
/// band this row used before, [`BandedGaussian`], whose rms inside the band was 2.8 to 5.8 dB under the gain at the
/// tests' settings; not re-measured on the present band): the noise the
/// law adds is about 53-64 dB under the harmonic power on the F4 notes (grader hnr, ours side, before and after), against a
/// total inter-harmonic power 28-33 dB under it in the recordings the grader compares with; no number from those recordings
/// enters the code. So at Verge's constant the law is about 20-30 dB too weak on the glottis: it leaves the grader's
/// spectral flux low (F4-a 0.37 to 0.51 against 2.8) and the hnr far from the recordings' (F4-a 72 to 58 dB against 28). It
/// is kept as the opt-in place for a constriction constant that is measured on a constriction like this one; only the
/// constant, band and gate would change, with their source.
///
/// The jet speed cannot exceed the Bernoulli speed of the whole driving pressure, `sqrt(2 p_drive / rho)`; the caller
/// passes that bound and `U_j` is clamped to it (a numerically tiny gap with a finite flow would otherwise give an
/// unbounded speed). With no `jet_noise` key the island never touches any of this and a performance is bit-identical to
/// one written before the key existed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JetNoiseCard {
    /// Declared seed of the noise stream.
    pub seed: u64,
    /// rms of the series pressure as a fraction of `rho U_j^2 / 2` [-]. No default.
    pub gain: f64,
    /// Lower edge of the band in `St_h = f h / U_j` [-].
    pub strouhal_lo: f64,
    /// Upper edge of the band in `St_h` [-].
    pub strouhal_hi: f64,
    /// `Re_h = U_j h / nu` below which the source is shut [-].
    pub reynolds_onset: f64,
}

impl JetNoiseCard {
    /// Refuse a card whose fields cannot be used.
    ///
    /// # Errors
    /// A named reason: the gain must be finite and positive, the band `0 < st_lo < st_hi` finite, the onset finite and non-negative.
    pub fn validate(&self) -> Result<(), &'static str> {
        if !(self.gain.is_finite() && self.gain > 0.0) {
            return Err("jet_noise gain must be finite and positive");
        }
        if !(self.strouhal_lo.is_finite() && self.strouhal_hi.is_finite() && self.strouhal_lo > 0.0 && self.strouhal_hi > self.strouhal_lo) {
            return Err("jet_noise needs a Strouhal band 0 < ST_LO < ST_HI");
        }
        if !(self.reynolds_onset.is_finite() && self.reynolds_onset >= 0.0) {
            return Err("jet_noise reynolds onset must be finite and non-negative");
        }
        Ok(())
    }
}

/// The glottal jet-noise source of one island: the card, its band-limited stream, the last step's flow and gap, and the
/// open-gate steps counted by how much of the band each could represent.
#[derive(Clone, Debug)]
pub struct GlottalJetNoise {
    card: JetNoiseCard,
    noise: ButterworthBandGaussian,
    last_flow_m3_s: f64,
    last_gap_m: f64,
    coverage: JetNoiseCoverage,
}

impl GlottalJetNoise {
    /// The source for `card`.
    ///
    /// # Errors
    /// The reason [`JetNoiseCard::validate`] gives.
    pub fn new(card: JetNoiseCard) -> Result<Self, &'static str> {
        card.validate()?;
        Ok(Self {
            noise: ButterworthBandGaussian::new(card.seed, GLOTTAL_JET_NOISE_KERNEL),
            card,
            last_flow_m3_s: 0.0,
            last_gap_m: 0.0,
            coverage: JetNoiseCoverage::default(),
        })
    }

    /// The open-gate steps so far, by how much of the band each could represent.
    #[must_use]
    pub const fn coverage(&self) -> JetNoiseCoverage {
        self.coverage
    }

    /// The card.
    #[must_use]
    pub const fn card(&self) -> &JetNoiseCard {
        &self.card
    }

    /// The series pressure [Pa] of this step from the last step's flow and gap (the law is quasi-steady in the island's
    /// own previous step, one mechanics step of lag and no implicit loop, as READING 4 of the aspiration source).
    /// `fold_length_m` is `L`, `max_speed_m_s` the Bernoulli bound `sqrt(2 p_drive / rho)` on the jet speed, `rho` and
    /// `mu` the gas density and dynamic viscosity. The stream advances by exactly one white sample per call, gate open
    /// or shut, so its index never depends on how long the gate was shut.
    pub fn pressure_pa(&mut self, fold_length_m: f64, max_speed_m_s: f64, rho: f64, mu: f64, dt: f64) -> f64 {
        let (q, h) = (self.last_flow_m3_s, self.last_gap_m);
        if !(q > 0.0 && h > 0.0 && fold_length_m > 0.0 && max_speed_m_s > 0.0 && rho > 0.0 && mu > 0.0) {
            let _ = self.noise.skip();
            return 0.0;
        }
        let speed = (q / (fold_length_m * h)).min(max_speed_m_s);
        let reynolds = speed * h * rho / mu;
        if !(reynolds >= self.card.reynolds_onset) {
            let _ = self.noise.skip();
            return 0.0;
        }
        let per_hz = speed / h;
        let (w, coverage) = self.noise.step_with_coverage(self.card.strouhal_lo * per_hz, self.card.strouhal_hi * per_hz, dt);
        self.coverage.count(coverage);
        self.card.gain * 0.5 * rho * speed * speed * w
    }

    /// Remember this step's flow [m^3/s] and gap [m] for the next call of [`Self::pressure_pa`].
    pub fn record(&mut self, flow_m3_s: f64, gap_m: f64) {
        self.last_flow_m3_s = flow_m3_s;
        self.last_gap_m = gap_m;
    }
}

/// Kernel id of the brass lip's jet-noise stream in `fs_rand`'s `(seed, kernel, tile)` key: "ljet". It is neither the voice's
/// ("gjet", "glot") nor the flue's ("jetn") stream.
pub const LIP_JET_NOISE_KERNEL: u32 = 0x6c6a_6574;

/// The brass lip's opt-in jet-noise source: the SAME card and the SAME law as the voice row ([`JetNoiseCard`]; Stevens' form,
/// Verge's constant, band and gate, an extrapolation, with the label and the measured shortfall written there), on the lip
/// channel instead of the glottis. `width` is the lip slit width `w`, `h` the lip gap, `Q` the jet flow the lip meters:
/// `U_j = Q / (w h)` is exactly the Bernoulli speed `sqrt(2 (p_blow - p_cup) / rho)` of the lip loop, and `Re_h = U_j h / nu =
/// Q / (w nu)`. The gate is therefore a flow threshold `Q >= Re_on w nu`, and it sees FORWARD flow only: a lip whose
/// mouth pressure is at or below the cup pressure (reverse or zero flow) has no jet and no source.
///
/// Measured on SilentBluff's V1 Bb4 hold (Cullen embouchure 19, 11.42 kPa, `--mouthpiece-wav` tap and the engine's own lip equation
/// run offline): `Re_h >= 1700` on 56 % of the steady hold, in every cycle, peaking above 5400; the source is 11.7 Pa rms while the
/// gate is open, 61 dB under the cup's AC rms (through the band this row used before, [`BandedGaussian`], whose whole-band
/// rms was the gain). Kept additive on purpose: it repeats the arithmetic of [`GlottalJetNoise`] so that
/// the landed voice path is untouched.
#[derive(Clone, Debug)]
pub struct LipJetNoise {
    card: JetNoiseCard,
    noise: ButterworthBandGaussian,
    last_flow_m3_s: f64,
    last_gap_m: f64,
    coverage: JetNoiseCoverage,
}

impl LipJetNoise {
    /// The source for `card`.
    ///
    /// # Errors
    /// The reason [`JetNoiseCard::validate`] gives.
    pub fn new(card: JetNoiseCard) -> Result<Self, &'static str> {
        card.validate()?;
        Ok(Self {
            noise: ButterworthBandGaussian::new(card.seed, LIP_JET_NOISE_KERNEL),
            card,
            last_flow_m3_s: 0.0,
            last_gap_m: 0.0,
            coverage: JetNoiseCoverage::default(),
        })
    }

    /// The open-gate samples so far, by how much of the band each could represent.
    #[must_use]
    pub const fn coverage(&self) -> JetNoiseCoverage {
        self.coverage
    }

    /// The card.
    #[must_use]
    pub const fn card(&self) -> &JetNoiseCard {
        &self.card
    }

    /// The series pressure [Pa] of this sample from the last sample's flow and gap (one sample of lag, no implicit loop).
    /// `width_m` is the lip slit width, `max_speed_m_s` the Bernoulli bound `sqrt(2 |p_blow - p_cup| / rho)` of the present
    /// pressure drop on the jet speed, `rho` and `mu` the gas density and dynamic viscosity. The stream advances by exactly
    /// one white sample per call, gate open or shut.
    pub fn pressure_pa(&mut self, width_m: f64, max_speed_m_s: f64, rho: f64, mu: f64, dt: f64) -> f64 {
        let (q, h) = (self.last_flow_m3_s, self.last_gap_m);
        if !(q > 0.0 && h > 0.0 && width_m > 0.0 && max_speed_m_s > 0.0 && rho > 0.0 && mu > 0.0) {
            let _ = self.noise.skip();
            return 0.0;
        }
        let speed = (q / (width_m * h)).min(max_speed_m_s);
        let reynolds = speed * h * rho / mu;
        if !(reynolds >= self.card.reynolds_onset) {
            let _ = self.noise.skip();
            return 0.0;
        }
        let per_hz = speed / h;
        let (w, coverage) = self.noise.step_with_coverage(self.card.strouhal_lo * per_hz, self.card.strouhal_hi * per_hz, dt);
        self.coverage.count(coverage);
        self.card.gain * 0.5 * rho * speed * speed * w
    }

    /// Remember this sample's jet flow [m^3/s] (signed: negative is reverse flow) and lip gap [m].
    pub fn record(&mut self, flow_m3_s: f64, gap_m: f64) {
        self.last_flow_m3_s = flow_m3_s;
        self.last_gap_m = gap_m;
    }
}

/// Kernel id of the lip's constriction-noise streams in `fs_rand`'s `(seed, kernel, tile)` key: "cons"; each third-octave
/// band of the bank takes its own tile.
pub const CONSTRICTION_NOISE_KERNEL: u32 = 0x636f_6e73;

/// Kernel id of the supraglottal (fricative) constriction-noise streams: "fric", so a card with both the glottal
/// `constriction_noise` row and a `fricative_noise` row on one seed draws two independent noises.
pub const FRICATIVE_NOISE_KERNEL: u32 = 0x6672_6963;

/// `K(St)` [-] of Oldham and Ukpoho's trend line: the ratio of the rms fluctuating force to the mean force the flow exerts on
/// the obstruction, loaded from `data/instruments/descriptions/voice/stevens-shadle-1985.preset.tsv` and interpolated linearly
/// in `(ln St, dB)`. `None` outside the printed line (`St < 0.1` or `St > 73`): there is no data there, and nothing is supplied.
#[must_use]
pub fn constriction_k(strouhal: f64) -> Option<f64> {
    let trend = &turbulence_preset().oldham_ukpoho_trend;
    let (first, last) = (trend[0], trend[trend.len() - 1]);
    if !(strouhal >= first.0 && strouhal <= last.0) {
        return None;
    }
    let x = det::ln(strouhal);
    for pair in trend.windows(2) {
        if strouhal <= pair[1].0 {
            let (x0, x1) = (det::ln(pair[0].0), det::ln(pair[1].0));
            let db = pair[0].1 + (pair[1].1 - pair[0].1) * (x - x0) / (x1 - x0);
            return Some(det::exp((db - 120.0) * (core::f64::consts::LN_10 / 20.0)));
        }
    }
    None
}

/// The cross-section [m^2] of Shadle's 2.54 cm Tygon tube loaded from
/// `data/instruments/descriptions/voice/stevens-shadle-1985.preset.tsv` (MIT RLE TR 506, 1985, p. 27).
pub static SHADLE_TUBE_AREA_M2: std::sync::LazyLock<f64> =
    std::sync::LazyLock::new(|| turbulence_preset().shadle_tube_area_m2);

/// Shadle's duct-area factor in pressure for a source in a duct of cross-section `area_m_m2` [m^2] (MB 18252).
#[must_use]
pub fn shadle_duct_area_factor(area_m_m2: f64) -> Option<f64> {
    (area_m_m2 > 0.0 && area_m_m2.is_finite()).then(|| *SHADLE_TUBE_AREA_M2 / area_m_m2)
}

/// Stevens' source level `L(f)` [dB re 1 dyn/cm^2 in a 300-Hz band] at the flow `u_m3_s` [m^3/s] through a constriction of area
/// `area_m2` [m^2]: the printed upper curve loaded from `stevens-shadle-1985.preset.tsv` interpolated linearly in `(ln f, dB)`
/// scaled by `+ 20 log10(U^3 A^-2.5) - anchor_db` with `U` in cm^3/s and `A` in cm^2. `None` off the printed curve
/// (`f < 550` or `f > 10 000` Hz) and unless the flow and area are positive and finite.
#[must_use]
pub fn stevens_shadle_level_db(f_hz: f64, u_m3_s: f64, area_m2: f64) -> Option<f64> {
    if !(u_m3_s > 0.0 && u_m3_s.is_finite() && area_m2 > 0.0 && area_m2.is_finite()) {
        return None;
    }
    let preset = turbulence_preset();
    let curve = &preset.stevens_shadle_upper;
    let (first, last) = (curve[0], curve[curve.len() - 1]);
    if !(f_hz >= first.0 && f_hz <= last.0) {
        return None;
    }
    let x = det::ln(f_hz);
    let (u_cgs, a_cgs) = (u_m3_s * 1.0e6, area_m2 * 1.0e4);
    let scale = 20.0 * (3.0 * det::ln(u_cgs) - 2.5 * det::ln(a_cgs)) / core::f64::consts::LN_10 - preset.stevens_shadle_anchor_db;
    for pair in curve.windows(2) {
        if f_hz <= pair[1].0 {
            let (x0, x1) = (det::ln(pair[0].0), det::ln(pair[1].0));
            return Some(pair[0].1 + (pair[1].1 - pair[0].1) * (x - x0) / (x1 - x0) + scale);
        }
    }
    None
}

/// The mean square [Pa^2] of Stevens' source between `lo_hz` and `hi_hz`: the integral of its spectral density
/// `(0.1 Pa)^2 10^(L(f) / 10) / 300 Hz` ([`stevens_shadle_level_db`]; the caption's levels are per 300-Hz band) over the part of
/// the band on the printed curve, by 16-point Gauss-Legendre in `ln f` on each piece between the table's points (on a piece the
/// density is a power of `f`, so the rule is exact to rounding). Zero off the curve, for an empty or non-finite band, and
/// unless the flow and area are usable.
#[must_use]
pub fn stevens_shadle_band_power_pa2(lo_hz: f64, hi_hz: f64, u_m3_s: f64, area_m2: f64) -> f64 {
    let preset = turbulence_preset();
    let curve = &preset.stevens_shadle_upper;
    let (first, last) = (curve[0].0, curve[curve.len() - 1].0);
    if !(lo_hz.is_finite() && hi_hz.is_finite()) || stevens_shadle_level_db(first, u_m3_s, area_m2).is_none() {
        return 0.0;
    }
    let (lo, hi) = (lo_hz.max(first), hi_hz.min(last));
    if !(lo < hi) {
        return 0.0;
    }
    let mut cuts = vec![lo];
    cuts.extend(curve.iter().map(|p| p.0).filter(|&f| f > lo && f < hi));
    cuts.push(hi);
    let mut total = 0.0;
    for piece in cuts.windows(2) {
        let (a, b) = (det::ln(piece[0]), det::ln(piece[1]));
        let (half, mid) = (0.5 * (b - a), 0.5 * (b + a));
        let mut sum = 0.0;
        for &(node, weight) in &GAUSS_LEGENDRE_16 {
            for x in [-node, node] {
                let f = det::exp(mid + half * x);
                if let Some(level) = stevens_shadle_level_db(f, u_m3_s, area_m2) {
                    let density = preset.dyne_per_cm2_pa
                        * preset.dyne_per_cm2_pa
                        * det::exp(level * (core::f64::consts::LN_10 / 10.0))
                        / preset.stevens_shadle_band_hz;
                    sum += weight * density * f;
                }
            }
        }
        total += sum * half;
    }
    total
}

/// Select how [`ConstrictionNoise`] evaluates the brass lip's constriction pressure source
/// (bead `frankensim-brass-realism-qbn7x.5`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConstrictionNoiseMode {
    /// Default legacy behaviour: steady Oldham & Ukpoho (1990) trend evaluated at held
    /// `blow_pa` and `sigma = 0` (`d = pi * r / 2`). Bit-identical to prior renders.
    #[default]
    SteadyOldham,
    /// Opt-in Oldham & Ukpoho (1990) evaluated at the instantaneous forward lip pressure
    /// drop `dp = (p_mouth - p_cup).max(0)`, jet speed `U_c = U / A_lip`, and open-area
    /// ratio `sigma = A_lip / A_cup` (spectral shape quantized to 1/24-octave in `U_c / (1 - sigma)`,
    /// amplitude scaled exactly linearly by instantaneous `dp`).
    InstantaneousOldham,
    /// Opt-in Stevens (Acoustic Phonetics Fig. 2.33(a)) / Shadle (1985, MIT RLE TR 506)
    /// measured human-scale jet-obstacle third-octave spectrum (`-25.4 dB` rolloff from
    /// 800 Hz to 10 kHz), scaled algebraically by instantaneous `U^3 * A_lip^{-2.5}` and
    /// Shadle's duct-area factor `A_tube / A_cup`.
    StevensShadle,
}

/// The lip's opt-in constriction-noise card: `constriction_noise <seed> <duct_radius_m>`. Two fields, no gain and no gate: the
/// law below has no free number, so the card has nowhere to tune one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstrictionNoiseCard {
    /// Declared seed of the noise streams.
    pub seed: u64,
    /// Radius `r` [m] of the duct the constriction opens into: the mouthpiece cup's rim radius.
    pub duct_radius_m: f64,
}

impl ConstrictionNoiseCard {
    /// Refuse a card whose radius cannot be used.
    ///
    /// # Errors
    /// A named reason: the duct radius must be finite and positive.
    pub fn validate(&self) -> Result<(), &'static str> {
        if !(self.duct_radius_m.is_finite() && self.duct_radius_m > 0.0) {
            return Err("constriction_noise duct radius must be finite and positive");
        }
        Ok(())
    }
}

/// Third-octave bands of the bank: the base-ten centres of IEC 61260-1, `1 kHz * 10^(n/10)` for `n = -20 ..= 13` (10 Hz to
/// 20 kHz; the nominal "standard centres" 10, 12.5, ..., 20000 Hz are these rounded), edges at `10^(+-1/20)` times the centre.
const CONSTRICTION_BANDS: usize = 34;

fn constriction_band_centre_hz(index: usize) -> f64 {
    1000.0 * det::pow(10.0, (index as f64 - 20.0) / 10.0)
}

/// `(1/pi) int_{w_a}^{w_b} |H(e^{jw})|^2 dw` of one designed section for a unit white input, by 16-point Gauss-Legendre on the
/// one interval (the integrand is smooth over a third octave: the section's quality factor is about 4.3).
fn biquad_power_between(q: &BandBiquad, w_a: f64, w_b: f64) -> f64 {
    let (half, mid) = (0.5 * (w_b - w_a), 0.5 * (w_b + w_a));
    let mut sum = 0.0;
    for &(node, weight) in &GAUSS_LEGENDRE_16 {
        for x in [-node, node] {
            let w = mid + half * x;
            let (s1, c1) = det::sin_cos(w);
            let (s2, c2) = det::sin_cos(2.0 * w);
            let (re, im) = (1.0 + q.a1 * c1 + q.a2 * c2, q.a1 * s1 + q.a2 * s2);
            sum += weight * 4.0 * q.b0 * q.b0 * s1 * s1 / (re * re + im * im);
        }
    }
    sum * half / core::f64::consts::PI
}

/// Solve the dense system `a x = b` (`a` row-major `n x n`) by Gaussian elimination with partial pivoting; `None` if singular.
fn solve_dense(mut a: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&r1, &r2| a[r1 * n + col].abs().total_cmp(&a[r2 * n + col].abs()))?;
        if !(a[pivot * n + col].abs() > 1.0e-12) {
            return None;
        }
        if pivot != col {
            for k in 0..n {
                a.swap(pivot * n + k, col * n + k);
            }
            b.swap(pivot, col);
        }
        for row in col + 1..n {
            let factor = a[row * n + col] / a[col * n + col];
            for k in col..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    for row in (0..n).rev() {
        let tail: f64 = (row + 1..n).map(|k| a[row * n + k] * b[k]).sum();
        b[row] = (b[row] - tail) / a[row * n + row];
    }
    Some(b)
}

/// One third-octave band of the constriction-noise bank.
#[derive(Clone, Debug)]
struct ConstrictionBand {
    centre_hz: f64,
    filter: ButterworthBandGaussian,
    /// The section, `None` while the band's upper edge is at or above the Nyquist frequency (never driven).
    design: Option<BandBiquad>,
}

/// The brass lip's opt-in CONSTRICTION NOISE (MB 1186): the printed duct-constriction noise law of Oldham and Ukpoho, applied
/// to the lip channel, in series with the lip's driving pressure, in third-octave bands.
///
/// THE LAW. Oldham and Ukpoho (J. Sound Vib. 140(2), 1990), as reprinted in Guedel (AIVC Contributed Report 02, 2005, eq. 3
/// and Fig. 10), give the plane-wave sound power per third octave that an obstruction in a circular duct radiates below the
/// duct's cutoff `f_c = 100 / r`: `L_W = 20 log K(St) + 10 log[rho A sigma^4 C_L^2 U_c^4 / 16 c] + 120`, `C_L = dp / (rho U^2 /
/// 2)`, `U_c = U / sigma`, `St = f d / U_c`, `d = pi r (1 - sigma) / 2`, with `K` the ratio of the rms fluctuating force to
/// the mean force on the obstruction (Nelson and Morfey's definition, which the text gives). With `sigma U_c = U` this is
/// `W = K^2 A dp^2 / (4 rho c)`: the power one direction of a plane wave carries from a pressure jump of rms `K dp` across the
/// obstruction (a series source `p_s` in a duct of impedance `rho c / A` on both sides puts `p_s / 2` on each, `W = p_s^2 A / 4
/// rho c`). So each third octave is a SERIES PRESSURE SOURCE of rms `K(St) dp`, the form [`LipJetNoise`] uses, with `K` from
/// [`constriction_k`] (the printed trend line) and no constant of this code.
///
/// WHAT THE LIP SUPPLIES. `dp` is the gesture's blowing pressure `P_blow` (the mean drop across the lip, the cup's mean
/// pressure being negligible against it); the speed through the constriction is the Bernoulli speed `U_c = sqrt(2 P_blow /
/// rho)`; the open-area ratio `sigma` (lip aperture over cup cross-section, at most a few percent) is taken as zero, so
/// `d = pi r / 2` with `r` the card's duct radius (the cup rim radius), which moves `St` by under 5 % (under 0.2 dB on the
/// printed line, inside the figure's reading error). A band is driven when its centre lies below `f_c` AND its `St = f d / U_c`
/// lies on the printed line (`0.1 <= St <= 73`); every other band is silent. The amplitude follows the HELD pressure, not a
/// cycle gate (MB 1186: the real floor depends less and less on phase as the pitch rises); the only gate is the lip's own
/// jet, which the loop records one sample late: no forward flow (`Q <= 0`, which includes a closed lip) and there is no
/// jet and no source, as for [`LipJetNoise`]. Every band's stream advances by one white sample per call whether the source
/// speaks or not, so the noise at a given sample never depends on how long it was silent.
///
/// THE BANK. One 2-pole Butterworth band-pass per third octave ([`ButterworthBandGaussian`], P1's section, each on its own
/// tile), unit rms inside its own -3 dB edges. Adjacent sections overlap (each puts about half its power outside its edges), so
/// a bank weighted literally by `K P` delivers 1.2 to 3.3 dB MORE than `K P` in a third octave (measured on the printed trend).
/// The weights are therefore the exact solution of `sum_j M_ij p_j = (K_i P)^2` over the driven bands, `M_ij` the fraction of
/// section `j`'s unit in-band power that falls inside band `i`'s edges (a Gauss-Legendre integral of the section's own
/// response, `M_jj = 1`); no number is chosen. Each driven third octave then carries `K P` (measured to within 0.24 dB over
/// 12 bands at 5 kPa, 32 kHz, a 8.4 mm cup), and the bands below the lowest driven one carry only the lowest section's skirt
/// (6.5, 13 and 17 dB under it in the next three third octaves in that run), not zero. A section's skirt falls about 2 dB per
/// third octave, so on the printed line's steep section (`St > 3`, 3.1 dB per band) the exact weight of a band is negative:
/// that band is dropped, the rest re-solved, and the dropped band carries its louder neighbour's skirt, above its own target
/// (by up to 13 dB in the worst case tested, a 30 Pa blow, where every amplitude is tiny). A held lip never reaches that
/// section: a trumpet at 11.4 kPa drives St 0.12-1.1.
///
/// WHAT IT DOES NOT CLAIM. The law was measured on dampers and orifice plates in a 300 mm duct at 10-25 m/s; the lip channel
/// is an extrapolation in size, Mach number and shape, and any page that shows a render says so. The scatter of the measured
/// points about the line is about +-6 dB. How much of the source reaches the cup against the lip's own resistance and the cup's
/// compliance is the loop's answer, not this law's. Above `f_c` and outside `0.1 <= St <= 73` the law gives no source and none is
/// invented. With no `constriction_noise` key a performance is bit-identical to one written before the key existed.
///
/// THE SUPRAGLOTTAL FORM ([`Self::new_fricative`], [`Self::pressure_pa_jet`]; MB 15368, rulings 15773 and 15828). The same
/// printed law at a constriction of the tract (section `k`, area `A_k`) opening into the duct `j` (area `A_j`, radius
/// `r = sqrt(A_j / pi)`, the card's `duct_radius_m`): `sigma = A_k / A_j` is no longer neglected, so `d = pi r (1 - sigma)
/// / 2` exactly as printed, `U_c = U / A_k` is the jet speed of the flow `U`, and `dp` is the drop the law's own
/// `sigma`-`C_L` relation gives, `rho U_c^2 (1 - sigma)^2 / 2` (the Borda-Carnot loss). The caller supplies the three; the
/// bands, the trend line, the cutoff `100 / r` and the bank are the lip's, on the streams of [`FRICATIVE_NOISE_KERNEL`].
/// The lip's entry ([`Self::pressure_pa`]) keeps its own arithmetic, bit for bit.
///
/// THE STEVENS FORM ([`Self::pressure_pa_stevens`]; MB 17504, 17645). The supraglottal source by another printed law, through
/// the same bank and streams: Stevens' sound pressure source at an obstacle, measured by Shadle ([`stevens_shadle_level_db`]),
/// each designed third octave carrying the root of [`stevens_shadle_band_power_pa2`] over its edges at the held flow `U` and
/// the constriction's area `A_k`, times Shadle's duct-area factor `A_tube / A_m` for the duct `A_m` the source sits in
/// ([`shadle_duct_area_factor`]; MB 18252): the printed curve is the source in Shadle's 5.067 cm^2 tube; Shadle's eq. 3.3 makes
/// the same dipole a pressure source inversely proportional to its duct's area. The law has no `K`, no Strouhal number, no
/// duct `j` and no cutoff of its own: the printed curve's span (0.55 to 10 kHz) is the source's, and a band partly on it
/// carries only that part. The overlap solve is the lip's. WHAT IT DOES NOT CLAIM: the figure is one constriction
/// (0.0804 cm^2), two flows (160 and 420 cm^3/s, jets of 19.9 and 52.2 m/s), one obstacle 3 cm downstream, one 5.0 cm^2
/// tube; the area exponent is untested by it, and its own two curves
/// sit 15.9 to 23.3 dB apart where the caption's `U^3` rule gives 25.15 dB (`p_s` as `U^1.89` to `U^2.78` between them). The
/// rule is used as printed and nothing is refitted; a page that shows a render says so. The series pressure sits where the
/// caller puts it: on the voice, the junction after the card's obstacle section `m` (MB 17712), after the constriction
/// itself unless the card names one.
#[derive(Clone, Debug)]
pub struct ConstrictionNoise {
    card: ConstrictionNoiseCard,
    bands: Vec<ConstrictionBand>,
    /// Row-major `CONSTRICTION_BANDS^2`: `M_ij`, the share of section `j`'s unit in-band power inside band `i`'s edges.
    overlap: Vec<f64>,
    /// What the cached amplitudes belong to (`[0, blow_pa, rho, 0, 0]` for the lip's entry, `[1, dp, U_c, sigma, r]` for
    /// the jet's, as bits), and the amplitudes `sqrt(p_j)` [Pa] per band.
    cached_for: Option<[u64; 5]>,
    amplitude_pa: Vec<f64>,
    last_flow_m3_s: f64,
}

impl ConstrictionNoise {
    /// The source for `card` at step `dt` seconds (the clock the loop's lip pressure is drawn on).
    ///
    /// # Errors
    /// The reason [`ConstrictionNoiseCard::validate`] gives, or an unusable step.
    pub fn new(card: ConstrictionNoiseCard, dt: f64) -> Result<Self, &'static str> {
        Self::on_kernel(card, dt, CONSTRICTION_NOISE_KERNEL)
    }

    /// The supraglottal source (type doc) for `card`, whose `duct_radius_m` is the radius of the duct `j` the
    /// constriction opens into, at step `dt` seconds, on the streams of [`FRICATIVE_NOISE_KERNEL`].
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn new_fricative(card: ConstrictionNoiseCard, dt: f64) -> Result<Self, &'static str> {
        Self::on_kernel(card, dt, FRICATIVE_NOISE_KERNEL)
    }

    fn on_kernel(card: ConstrictionNoiseCard, dt: f64, kernel: u32) -> Result<Self, &'static str> {
        card.validate()?;
        if !(dt > 0.0 && dt.is_finite()) {
            return Err("constriction_noise needs a positive finite step");
        }
        let edge = det::pow(10.0, 0.05);
        let bands: Vec<ConstrictionBand> = (0..CONSTRICTION_BANDS)
            .map(|index| {
                let centre_hz = constriction_band_centre_hz(index);
                ConstrictionBand {
                    centre_hz,
                    filter: ButterworthBandGaussian::new_on_tile(card.seed, kernel, index as u32),
                    design: BandBiquad::design(centre_hz / edge, centre_hz * edge, dt),
                }
            })
            .collect();
        let tau_dt = core::f64::consts::TAU * dt;
        let mut overlap = vec![0.0; CONSTRICTION_BANDS * CONSTRICTION_BANDS];
        for (j, band_j) in bands.iter().enumerate() {
            let Some(q) = band_j.design else { continue };
            for (i, band_i) in bands.iter().enumerate() {
                if band_i.design.is_some() {
                    let (w_a, w_b) = (tau_dt * band_i.centre_hz / edge, tau_dt * band_i.centre_hz * edge);
                    overlap[i * CONSTRICTION_BANDS + j] = biquad_power_between(&q, w_a, w_b) / q.in_band_variance;
                }
            }
        }
        Ok(Self { card, bands, overlap, cached_for: None, amplitude_pa: vec![0.0; CONSTRICTION_BANDS], last_flow_m3_s: 0.0 })
    }

    /// The card.
    #[must_use]
    pub const fn card(&self) -> &ConstrictionNoiseCard {
        &self.card
    }

    /// The bands the law drives at blowing pressure `blow_pa` in gas of density `rho`, as `(band index, centre_hz, K, target
    /// rms Pa)`: centre below `f_c = 100 / r` and `St = f d / U_c` on the printed line, `target = K * blow_pa`.
    #[must_use]
    pub fn driven_bands(&self, blow_pa: f64, rho: f64) -> Vec<(usize, f64, f64, f64)> {
        if !(blow_pa > 0.0 && blow_pa.is_finite() && rho > 0.0 && rho.is_finite()) {
            return Vec::new();
        }
        let u_c = det::sqrt(2.0 * blow_pa / rho);
        let d = core::f64::consts::FRAC_PI_2 * self.card.duct_radius_m;
        self.bands_on_line(blow_pa, u_c, d, self.card.duct_radius_m)
    }

    /// The bands the supraglottal form drives (type doc) for the drop `dp_pa`, the jet speed `jet_speed_m_s` and the
    /// open-area ratio `sigma = A_k / A_j`, as in [`Self::driven_bands`]: `d = pi r (1 - sigma) / 2`, `target = K * dp`.
    /// Empty unless `dp > 0`, `U_c > 0` and `0 <= sigma < 1`, all finite.
    #[must_use]
    pub fn driven_bands_jet(&self, dp_pa: f64, jet_speed_m_s: f64, open_area_ratio: f64) -> Vec<(usize, f64, f64, f64)> {
        self.driven_bands_jet_in(dp_pa, jet_speed_m_s, open_area_ratio, self.card.duct_radius_m)
    }

    /// [`Self::driven_bands_jet`] with the duct `j` of radius `duct_radius_m` in place of the card's (a moving tract's
    /// present shape): `d = pi r (1 - sigma) / 2` and the cutoff `100 / r` take that radius. Empty also unless `r > 0`
    /// and finite.
    #[must_use]
    pub fn driven_bands_jet_in(
        &self,
        dp_pa: f64,
        jet_speed_m_s: f64,
        open_area_ratio: f64,
        duct_radius_m: f64,
    ) -> Vec<(usize, f64, f64, f64)> {
        if !(dp_pa > 0.0
            && dp_pa.is_finite()
            && jet_speed_m_s > 0.0
            && jet_speed_m_s.is_finite()
            && (0.0..1.0).contains(&open_area_ratio)
            && duct_radius_m > 0.0
            && duct_radius_m.is_finite())
        {
            return Vec::new();
        }
        let d = core::f64::consts::PI * duct_radius_m * (1.0 - open_area_ratio) / 2.0;
        self.bands_on_line(dp_pa, jet_speed_m_s, d, duct_radius_m)
    }

    /// Bands with a centre below `f_c = 100 / r` whose `St = f d / U_c` is on the printed line, at `K(St) dp`.
    fn bands_on_line(&self, dp_pa: f64, u_c: f64, d: f64, duct_radius_m: f64) -> Vec<(usize, f64, f64, f64)> {
        let mut driven = Vec::new();
        let f_c = 100.0 / duct_radius_m;
        for (index, band) in self.bands.iter().enumerate() {
            if band.design.is_none() || !(band.centre_hz < f_c) {
                continue;
            }
            if let Some(k) = constriction_k(band.centre_hz * d / u_c) {
                driven.push((index, band.centre_hz, k, k * dp_pa));
            }
        }
        driven
    }

    /// Re-derive the per-band amplitudes for this blowing pressure and density (cached: they change only with the gesture).
    fn refresh(&mut self, blow_pa: f64, rho: f64) {
        let key = [0, blow_pa.to_bits(), rho.to_bits(), 0, 0];
        if self.cached_for == Some(key) {
            return;
        }
        self.cached_for = Some(key);
        let driven = self.driven_bands(blow_pa, rho);
        self.solve_amplitudes(&driven);
    }

    /// [`Self::refresh`] for the supraglottal form, in the duct of radius `duct_radius_m`.
    fn refresh_jet(&mut self, dp_pa: f64, jet_speed_m_s: f64, open_area_ratio: f64, duct_radius_m: f64) {
        let key = [1, dp_pa.to_bits(), jet_speed_m_s.to_bits(), open_area_ratio.to_bits(), duct_radius_m.to_bits()];
        if self.cached_for == Some(key) {
            return;
        }
        self.cached_for = Some(key);
        let driven = self.driven_bands_jet_in(dp_pa, jet_speed_m_s, open_area_ratio, duct_radius_m);
        self.solve_amplitudes(&driven);
    }

    /// The bank's weights for the `driven` bands (type doc, THE BANK).
    fn solve_amplitudes(&mut self, driven: &[(usize, f64, f64, f64)]) {
        self.amplitude_pa.iter_mut().for_each(|a| *a = 0.0);
        let n = driven.len();
        if n == 0 {
            return;
        }
        // Solve `sum_j M_ij p_j = (K_i P)^2` for the powers `p_j` of the kept bands. A section's skirt falls about 2 dB per
        // third octave (6 dB per octave in power), so on the printed line's steep section (St > 3, 31 dB per decade, 3.1 dB
        // per band) the louder band below puts MORE than the target into the band above and the exact weight there is
        // negative: that band is dropped (the most negative first) and the rest re-solved, so every kept band is exact and a
        // dropped band carries its neighbours' skirt, which is above its target. The flat section, where a held lip works,
        // never needs this.
        let mut keep: Vec<usize> = (0..n).collect();
        let power = loop {
            let m = keep.len();
            let mut a = vec![0.0; m * m];
            for (r, &kr) in keep.iter().enumerate() {
                for (c, &kc) in keep.iter().enumerate() {
                    a[r * m + c] = self.overlap[driven[kr].0 * CONSTRICTION_BANDS + driven[kc].0];
                }
            }
            let target: Vec<f64> = keep.iter().map(|&k| driven[k].3 * driven[k].3).collect();
            // The system is the identity plus the sections' skirts and is not singular; if it ever were, the uncorrected
            // weights `(K P)^2` (the literal recipe) are used instead.
            let Some(p) = solve_dense(a, target.clone()) else { break target };
            match p.iter().copied().enumerate().filter(|&(_, x)| x < 0.0).min_by(|x, y| x.1.total_cmp(&y.1)) {
                Some((worst, _)) => {
                    keep.remove(worst);
                }
                None => break p,
            }
        };
        for (&k, p) in keep.iter().zip(power) {
            self.amplitude_pa[driven[k].0] = det::sqrt(p);
        }
    }

    /// The series pressure [Pa] of this sample, from the last sample's jet flow. `blow_pa` is the gesture's blowing
    /// pressure, `rho` the gas density. Every band's stream advances by exactly one white sample per call, source speaking or
    /// not.
    pub fn pressure_pa(&mut self, blow_pa: f64, rho: f64) -> f64 {
        if !(self.last_flow_m3_s > 0.0 && blow_pa > 0.0 && blow_pa.is_finite() && rho > 0.0 && rho.is_finite()) {
            self.skip_all();
            return 0.0;
        }
        self.refresh(blow_pa, rho);
        self.sum_bands()
    }

    /// The supraglottal form's series pressure [Pa] of this sample (type doc), from the last sample's flow: `dp_pa` the
    /// drop across the constriction, `jet_speed_m_s` the jet speed `U_c = U / A_k`, `open_area_ratio` `sigma = A_k / A_j`,
    /// all at the held flow the caller states. Silent, every stream still advancing by one sample, while the recorded flow
    /// is not forward or the three are not usable (`dp > 0`, `U_c > 0`, `0 <= sigma < 1`, finite).
    pub fn pressure_pa_jet(&mut self, dp_pa: f64, jet_speed_m_s: f64, open_area_ratio: f64) -> f64 {
        self.pressure_pa_jet_in(dp_pa, jet_speed_m_s, open_area_ratio, self.card.duct_radius_m)
    }

    /// [`Self::pressure_pa_jet`] in the duct `j` of radius `duct_radius_m` (a moving tract's present shape; MB 16735 piece
    /// 2) in place of the card's: the bank, its streams and its bands are the same, and only `d` and the cutoff `100 / r`
    /// take that radius ([`Self::driven_bands_jet_in`]). Silent, as there, also while `r` is not finite and positive.
    pub fn pressure_pa_jet_in(&mut self, dp_pa: f64, jet_speed_m_s: f64, open_area_ratio: f64, duct_radius_m: f64) -> f64 {
        if !(self.last_flow_m3_s > 0.0
            && dp_pa > 0.0
            && dp_pa.is_finite()
            && jet_speed_m_s > 0.0
            && jet_speed_m_s.is_finite()
            && (0.0..1.0).contains(&open_area_ratio)
            && duct_radius_m > 0.0
            && duct_radius_m.is_finite())
        {
            self.skip_all();
            return 0.0;
        }
        self.refresh_jet(dp_pa, jet_speed_m_s, open_area_ratio, duct_radius_m);
        self.sum_bands()
    }

    /// The bands the Stevens form drives (type doc) at the flow `u_m3_s` through the constriction of area `area_k_m2`, with the
    /// source in the duct of area `area_m_m2`, as `(band index, centre_hz, 0, target rms Pa)`: every designed band with part of
    /// its edges on the printed curve, its target the root of [`stevens_shadle_band_power_pa2`] over those edges times
    /// [`shadle_duct_area_factor`] of `area_m_m2`. The law has no `K`; the third field is zero. Empty unless the flow and both
    /// areas are positive and finite.
    #[must_use]
    pub fn driven_bands_stevens(&self, u_m3_s: f64, area_k_m2: f64, area_m_m2: f64) -> Vec<(usize, f64, f64, f64)> {
        let Some(factor) = shadle_duct_area_factor(area_m_m2) else {
            return Vec::new();
        };
        let edge = det::pow(10.0, 0.05);
        let mut driven = Vec::new();
        for (index, band) in self.bands.iter().enumerate() {
            if band.design.is_none() {
                continue;
            }
            let power = stevens_shadle_band_power_pa2(band.centre_hz / edge, band.centre_hz * edge, u_m3_s, area_k_m2);
            if power > 0.0 {
                driven.push((index, band.centre_hz, 0.0, factor * det::sqrt(power)));
            }
        }
        driven
    }

    /// The Stevens form's series pressure [Pa] of this sample (type doc) at the held flow `u_m3_s` the caller states through
    /// the constriction of area `area_k_m2`, the source in the duct of area `area_m_m2` (Shadle's duct-area factor,
    /// [`shadle_duct_area_factor`]). Silent, every stream still advancing by one sample, while the recorded flow is not forward
    /// or the flow and areas are not positive and finite.
    pub fn pressure_pa_stevens(&mut self, u_m3_s: f64, area_k_m2: f64, area_m_m2: f64) -> f64 {
        if !(self.last_flow_m3_s > 0.0
            && u_m3_s > 0.0
            && u_m3_s.is_finite()
            && area_k_m2 > 0.0
            && area_k_m2.is_finite()
            && area_m_m2 > 0.0
            && area_m_m2.is_finite())
        {
            self.skip_all();
            return 0.0;
        }
        let key = [2, u_m3_s.to_bits(), area_k_m2.to_bits(), area_m_m2.to_bits(), 0];
        if self.cached_for != Some(key) {
            self.cached_for = Some(key);
            let driven = self.driven_bands_stevens(u_m3_s, area_k_m2, area_m_m2);
            self.solve_amplitudes(&driven);
        }
        self.sum_bands()
    }

    /// Advance every band's stream by one white sample, adding nothing.
    fn skip_all(&mut self) {
        for band in &mut self.bands {
            let _ = band.filter.skip();
        }
    }

    /// One sample of the bank at the cached amplitudes; every band's stream advances by one white sample.
    fn sum_bands(&mut self) -> f64 {
        let mut sum = 0.0;
        for (band, &amplitude) in self.bands.iter_mut().zip(&self.amplitude_pa) {
            match band.design {
                Some(q) if amplitude > 0.0 => sum += amplitude * band.filter.step_designed(&q),
                _ => {
                    let _ = band.filter.skip();
                }
            }
        }
        sum
    }

    /// Instantaneous Oldham & Ukpoho (1990) series pressure [Pa] optimized for per-sample brass lip coupling:
    /// caches the unit-`dp` third-octave Gram solve on 1/24-octave bins of `U_c / (1 - sigma)` (`< 1.5%`
    /// Strouhal bin error) and scales the band sum linearly by exact instantaneous `dp_pa`.
    /// Silent (while still advancing every Philox stream by one sample) unless forward flow was recorded and
    /// `dp_pa > 0`, `jet_speed_m_s > 0`, `0 <= open_area_ratio < 1` are all finite.
    pub fn pressure_pa_jet_scaled(&mut self, dp_pa: f64, jet_speed_m_s: f64, open_area_ratio: f64) -> f64 {
        let r = self.card.duct_radius_m;
        if !(self.last_flow_m3_s > 0.0
            && dp_pa > 0.0
            && dp_pa.is_finite()
            && jet_speed_m_s > 0.0
            && jet_speed_m_s.is_finite()
            && (0.0..1.0).contains(&open_area_ratio)
            && r > 0.0
            && r.is_finite())
        {
            self.skip_all();
            return 0.0;
        }
        let v_eff = jet_speed_m_s / (1.0 - open_area_ratio);
        if !(v_eff > 0.0 && v_eff.is_finite()) {
            self.skip_all();
            return 0.0;
        }
        const BINS_PER_OCTAVE: f64 = 24.0;
        let step_ln = core::f64::consts::LN_2 / BINS_PER_OCTAVE;
        let bin = (det::ln(v_eff) / step_ln).round();
        let bin_key = bin.clamp(-1.0e6, 1.0e6) as i64 as u64;
        let key = [3, bin_key, r.to_bits(), 0, 0];
        if self.cached_for != Some(key) {
            let v_q = det::exp((bin_key as i64 as f64) * step_ln);
            if !(v_q > 0.0 && v_q.is_finite()) {
                self.skip_all();
                return 0.0;
            }
            self.cached_for = Some(key);
            let d_base = core::f64::consts::FRAC_PI_2 * r;
            let driven = self.bands_on_line(1.0, v_q, d_base, r);
            self.solve_amplitudes(&driven);
        }
        dp_pa * self.sum_bands()
    }

    /// Instantaneous Stevens / Shadle (1985) series pressure [Pa] optimized for per-sample brass lip coupling:
    /// solves the third-octave overlap Gram matrix once per `area_m_m2` at a fixed reference point and multiplies
    /// the band sum by the exact log-space law `exp(3 ln(U / U_ref) - 2.5 ln(A_k / A_ref))` (avoiding `0 * Inf`
    /// as the lip closes, where Bernoulli `U ~ A_k` sends the factor smoothly to `0` as `A_k^{0.5}`).
    /// Silent (while still advancing every stream by one sample) unless forward flow and positive finite areas hold.
    pub fn pressure_pa_stevens_scaled(&mut self, u_m3_s: f64, area_k_m2: f64, area_m_m2: f64) -> f64 {
        const U_REF: f64 = 1.0e-4;
        const A_REF: f64 = 1.0e-5;
        if !(self.last_flow_m3_s > 0.0
            && u_m3_s > 0.0
            && u_m3_s.is_finite()
            && area_k_m2 > 0.0
            && area_k_m2.is_finite()
            && area_m_m2 > 0.0
            && area_m_m2.is_finite())
        {
            self.skip_all();
            return 0.0;
        }
        let log_gain = 3.0 * det::ln(u_m3_s / U_REF) - 2.5 * det::ln(area_k_m2 / A_REF);
        let gain = det::exp(log_gain);
        if !gain.is_finite() {
            self.skip_all();
            return 0.0;
        }
        let key = [4, area_m_m2.to_bits(), 0, 0, 0];
        if self.cached_for != Some(key) {
            self.cached_for = Some(key);
            let driven = self.driven_bands_stevens(U_REF, A_REF, area_m_m2);
            self.solve_amplitudes(&driven);
        }
        gain * self.sum_bands()
    }

    /// Last recorded signed volume flow [m^3/s].
    #[must_use]
    pub const fn last_flow_m3_s(&self) -> f64 {
        self.last_flow_m3_s
    }

    /// Remember this sample's jet flow [m^3/s] (signed: negative is reverse flow); the lip gap is not needed.
    pub fn record(&mut self, flow_m3_s: f64) {
        self.last_flow_m3_s = flow_m3_s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seed_gives_one_stream_other_seeds_and_other_kernels_other_streams() {
        let run = |seed, kernel| {
            let mut c = ColouredGaussian::new(seed, kernel);
            (0..64).map(|_| c.step(900.0, 1.0 / 96_000.0).to_bits()).collect::<Vec<u64>>()
        };
        assert_eq!(run(7, GLOTTAL_NOISE_KERNEL), run(7, GLOTTAL_NOISE_KERNEL));
        assert_ne!(run(7, GLOTTAL_NOISE_KERNEL), run(8, GLOTTAL_NOISE_KERNEL));
        assert_ne!(run(7, GLOTTAL_NOISE_KERNEL), run(7, GLOTTAL_NOISE_KERNEL + 1), "a driver's kernel id keeps its stream apart");
    }

    #[test]
    fn the_repository_stream_has_zero_mean_and_unit_variance_here() {
        let mut g = StreamKey { seed: 12_345, kernel: GLOTTAL_NOISE_KERNEL, tile: 0 }.stream();
        let n = 1usize << 17;
        let (mut s, mut s2) = (0.0, 0.0);
        for _ in 0..n {
            let z = g.next_normal();
            s += z;
            s2 += z * z;
        }
        let mean = s / n as f64;
        let var = s2 / n as f64 - mean * mean;
        assert!(mean.abs() < 0.02, "mean {mean}");
        assert!((var - 1.0).abs() < 0.03, "variance {var}");
    }

    #[test]
    fn coloured_noise_has_unit_variance_and_the_one_pole_correlation() {
        let (fc, dt) = (1000.0, 1.0 / 96_000.0);
        let mut c = ColouredGaussian::new(99, GLOTTAL_NOISE_KERNEL);
        // Settle the filter, then measure.
        for _ in 0..4096 {
            c.step(fc, dt);
        }
        let n = 1usize << 18;
        let xs: Vec<f64> = (0..n).map(|_| c.step(fc, dt)).collect();
        let var = xs.iter().map(|x| x * x).sum::<f64>() / n as f64;
        let r1 = xs.windows(2).map(|w| w[0] * w[1]).sum::<f64>() / (n - 1) as f64 / var;
        let rho = det::exp(-core::f64::consts::TAU * fc * dt);
        assert!((var - 1.0).abs() < 0.06, "variance {var}");
        assert!((r1 - rho).abs() < 0.02, "lag-1 correlation {r1} against {rho}");
    }

    #[test]
    fn coloured_noise_fixed_cutoff_matches_the_normalized_one_pole() {
        let dt = 1.0 / 96_000.0;
        for fc in [1000.0, 9000.0] {
            let mut actual = ColouredGaussian::new(31, GLOTTAL_NOISE_KERNEL);
            let mut white = StreamKey {
                seed: 31,
                kernel: GLOTTAL_NOISE_KERNEL,
                tile: 0,
            }
            .stream();
            let alpha = 1.0 - det::exp(-core::f64::consts::TAU * fc * dt);
            let scale = det::sqrt((2.0 - alpha) / alpha);
            let mut legacy = 0.0;
            for _ in 0..4096 {
                legacy += alpha * (white.next_normal() - legacy);
                let expected = legacy * scale;
                let observed = actual.step(fc, dt);
                assert!((observed - expected).abs() <= 4.0e-14 * expected.abs().max(1.0));
            }
            assert_eq!(actual.white.index(), white.index());
        }
    }

    #[test]
    fn coloured_noise_changes_relaxation_without_rescaling_or_clearing_history() {
        let seed = 47;
        let dt = 1.0 / 48_000.0;
        let mut actual = ColouredGaussian::new(seed, GLOTTAL_NOISE_KERNEL);
        let mut white = StreamKey {
            seed,
            kernel: GLOTTAL_NOISE_KERNEL,
            tile: 0,
        }
        .stream();
        // A white-limit step gives an already normalised, nonzero history.
        let mut expected = white.next_normal();
        assert_eq!(actual.step(1.0e8, dt).to_bits(), expected.to_bits());
        let initial = expected;
        // The old current-cutoff normalisation amplified the retained state by
        // thousands here, then erased it once 1-exp(-2*pi*fc*dt) rounded to zero.
        for (fc, interval) in [
            (0.001, dt),
            (1.0e-18, dt),
            (3000.0, 2.0 * dt),
            (80.0, 0.5 * dt),
        ] {
            let r = core::f64::consts::TAU * fc * interval;
            expected = (-r).exp() * expected + (-(-2.0 * r).exp_m1()).sqrt() * white.next_normal();
            let observed = actual.step(fc, interval);
            assert!((observed - expected).abs() <= 2.0e-14 * expected.abs().max(1.0));
            if fc <= 0.001 {
                assert!(
                    (observed - initial).abs() < 0.01,
                    "cutoff change created a history gain: {observed}"
                );
            }
        }
        assert_eq!(actual.white.index(), white.index());
        let mut replay = actual.clone();
        for fc in [900.0, 1.0e-10, 14_000.0] {
            assert_eq!(actual.step(fc, dt).to_bits(), replay.step(fc, dt).to_bits());
        }
        assert_eq!(actual.skip(), 0.0);
        let _ = replay.skip();
        assert_eq!(actual.y, 0.0);
        assert_eq!(actual.white.index(), replay.white.index());
        assert_eq!(
            actual.step(750.0, dt).to_bits(),
            replay.step(750.0, dt).to_bits()
        );
    }

    #[test]
    fn coloured_noise_prescribed_cutoff_changes_keep_equilibrium_variance() {
        let dt = 1.0 / 48_000.0;
        let cutoffs = [0.001, 12_000.0, 1.0e-18, 60.0, 24_000.0, 3.0];
        let mut mean = [0.0; 6];
        let mut power = [0.0; 6];
        let n = 1u64 << 15;
        for seed in 0..n {
            let mut source = ColouredGaussian::new(seed, GLOTTAL_NOISE_KERNEL);
            source.step(1.0e8, dt);
            for (i, cutoff) in cutoffs.into_iter().enumerate() {
                let y = source.step(cutoff, dt);
                mean[i] += y;
                power[i] += y * y;
            }
        }
        for (i, cutoff) in cutoffs.into_iter().enumerate() {
            let average = mean[i] / n as f64;
            let variance = power[i] / n as f64 - average * average;
            assert!(average.abs() < 0.03, "cutoff {cutoff}: mean {average}");
            assert!(
                (variance - 1.0).abs() < 0.04,
                "cutoff {cutoff}: variance {variance}"
            );
        }
    }

    #[test]
    fn the_gate_is_exactly_shut_at_and_below_the_onset_flow_and_open_above_it() {
        let (area, rho, mu) = (5.0e-6, 1.14, 1.9e-5);
        let onset = onset_flow_m3_s(area, rho, mu, *RE_CRIT_SONDHI_SCHROETER);
        assert!((reynolds_number(onset, area, rho, mu) - 1700.0).abs() < 1.0e-9 * 1700.0);
        for u in [0.0, 0.5 * onset, onset * (1.0 - 1.0e-9)] {
            let re = reynolds_number(u, area, rho, mu);
            assert_eq!(gated_pressure_pa(1.0e-3, 1.0, re, 1700.0, u, area), 0.0, "flow {u}");
        }
        // At the onset itself the law is continuous: rounding may put Re one ulp above Re_c, and then (Re^2 - Re_c^2) is
        // about 1e-12 of Re^2, so the pressure is below 1e-12 Pa, not exactly zero.
        let at = gated_pressure_pa(1.0e-3, 1.0, reynolds_number(onset, area, rho, mu), 1700.0, onset, area);
        assert!(at.abs() < 1.0e-12, "pressure at the onset flow {at}");
        let u = onset * 1.001;
        let re = reynolds_number(u, area, rho, mu);
        assert!(gated_pressure_pa(1.0e-3, 1.0, re, 1700.0, u, area) > 0.0);
        assert!(gated_pressure_pa(1.0e-3, -1.0, re, 1700.0, u, area) < 0.0, "the noise stays signed");
    }

    #[test]
    fn the_law_is_linear_in_the_gain_and_in_the_noise_and_has_the_printed_flow_terms() {
        let (u, a, rho, mu) = (3.0e-4, 6.0e-6, 1.14, 1.9e-5);
        let re = reynolds_number(u, a, rho, mu);
        let p = gated_pressure_pa(2.0e-5, 0.7, re, 1700.0, u, a);
        let by_hand = 2.0e-5 * 0.7 * (re * re - 1700.0 * 1700.0) * u.powi(3) / a.powf(1.5);
        assert!((p - by_hand).abs() < 1.0e-12 * by_hand.abs());
        assert!((gated_pressure_pa(4.0e-5, 0.7, re, 1700.0, u, a) - 2.0 * p).abs() < 1.0e-12 * p.abs());
        assert!((gated_pressure_pa(2.0e-5, 1.4, re, 1700.0, u, a) - 2.0 * p).abs() < 1.0e-12 * p.abs());
        // 0.15 sqrt(pi) U / a^(3/2)
        let fc = colour_cutoff_hz(u, a);
        assert!((fc - 0.15 * core::f64::consts::PI.sqrt() * u / a.powf(1.5)).abs() < 1.0e-9 * fc);
    }

    #[test]
    fn the_card_without_a_usable_gain_or_threshold_is_refused() {
        let ok = AspirationCard { seed: 1, xi: 1.0e-5, re_crit: 1700.0 };
        assert!(GlottalAspiration::new(ok).is_ok());
        for bad in [
            AspirationCard { xi: 0.0, ..ok },
            AspirationCard { xi: -1.0e-5, ..ok },
            AspirationCard { xi: f64::NAN, ..ok },
            AspirationCard { xi: f64::INFINITY, ..ok },
            AspirationCard { re_crit: -1.0, ..ok },
            AspirationCard { re_crit: f64::NAN, ..ok },
        ] {
            assert!(GlottalAspiration::new(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_stream_advances_one_sample_per_step_whether_the_gate_is_open_or_shut() {
        let card = AspirationCard { seed: 5, xi: 1.0e-5, re_crit: 1700.0 };
        let (area, rho, mu, dt) = (5.0e-6, 1.14, 1.9e-5, 1.0 / 96_000.0);
        let u_open = 2.0 * onset_flow_m3_s(area, rho, mu, 1700.0);
        // A: gate open from the start. B: gate shut for 10 steps, then open. After 10 steps both consumed 10 white samples, so
        // the first filtered samples differ only by the filter state (cleared in B) and the streams agree afterwards in the white draw.
        let mut a = GlottalAspiration::new(card).unwrap();
        let mut b = GlottalAspiration::new(card).unwrap();
        a.record(u_open, area);
        for _ in 0..10 {
            a.pressure_pa(rho, mu, dt);
        }
        b.record(0.0, area);
        for _ in 0..10 {
            assert_eq!(b.pressure_pa(rho, mu, dt), 0.0);
        }
        assert_eq!(a.noise.white.index(), b.noise.white.index(), "one white sample per step either way");
        assert!(a.noise.white.index() > 0, "the stream advanced");
    }

    #[test]
    fn banded_noise_has_unit_variance_no_dc_and_one_normal_per_step_gated_or_not() {
        let (f_lo, f_hi, dt) = (1000.0, 2500.0, 1.0 / 48_000.0);
        let mut g = BandedGaussian::new(41, FLUE_JET_NOISE_KERNEL);
        for _ in 0..4096 {
            g.step(f_lo, f_hi, dt);
        }
        let n = 1usize << 18;
        let xs: Vec<f64> = (0..n).map(|_| g.step(f_lo, f_hi, dt)).collect();
        let var = xs.iter().map(|x| x * x).sum::<f64>() / n as f64;
        assert!((var - 1.0).abs() < 0.06, "variance {var}");
        // A band-pass has no DC: the variance of 256-sample block means is far below the 1/256 of white noise.
        let means: Vec<f64> = xs.chunks(256).map(|c| c.iter().sum::<f64>() / 256.0).collect();
        let var_mean = means.iter().map(|m| m * m).sum::<f64>() / means.len() as f64;
        assert!(var_mean < 0.25 / 256.0, "block-mean variance {var_mean} against white's {}", 1.0 / 256.0);
        // One white sample per step, band open or shut, and the shut band clears the filters.
        let mut open = BandedGaussian::new(7, FLUE_JET_NOISE_KERNEL);
        let mut shut = BandedGaussian::new(7, FLUE_JET_NOISE_KERNEL);
        for _ in 0..6 {
            open.step(f_lo, f_hi, dt);
        }
        for _ in 0..6 {
            assert_eq!(shut.skip(), 0.0);
        }
        assert_eq!(open.white.index(), shut.white.index());
        assert!(open.white.index() > 0);
        assert_eq!((shut.y_lo, shut.y_hi), (0.0, 0.0));
        // A closed band (unordered or non-positive edges) is a skip as well: the same number of raw draws per step as an
        // open step (`next_normal` consumes more than one raw draw, so the per-step count is measured, not assumed).
        let before = open.white.index();
        let per_step = before / 6;
        assert_eq!(per_step * 6, before, "six open steps must advance the stream evenly");
        assert_eq!(open.step(2500.0, 1000.0, dt), 0.0);
        assert_eq!(open.step(0.0, 1000.0, dt), 0.0);
        assert_eq!(open.white.index(), before + 2 * per_step);
    }

    #[test]
    fn the_banded_variance_formula_matches_a_brute_force_run_and_the_seed_and_kernel_matter() {
        // Two one-pole low-passes driven by the same white stream, the difference measured directly.
        let (f_lo, f_hi, dt) = (700.0, 1900.0, 1.0 / 44_100.0);
        let (a_lo, a_hi) = (one_pole_alpha(f_lo, dt), one_pole_alpha(f_hi, dt));
        let mut white = StreamKey { seed: 3, kernel: FLUE_JET_NOISE_KERNEL, tile: 0 }.stream();
        let (mut y_lo, mut y_hi) = (0.0f64, 0.0f64);
        for _ in 0..8192 {
            let x = white.next_normal();
            y_lo += a_lo * (x - y_lo);
            y_hi += a_hi * (x - y_hi);
        }
        let n = 1usize << 19;
        let mut s2 = 0.0;
        for _ in 0..n {
            let x = white.next_normal();
            y_lo += a_lo * (x - y_lo);
            y_hi += a_hi * (x - y_hi);
            s2 += (y_hi - y_lo) * (y_hi - y_lo);
        }
        let measured = s2 / n as f64;
        let formula = band_variance(a_lo, a_hi);
        assert!((measured - formula).abs() < 0.03 * formula, "measured {measured} against {formula}");
        let run = |seed, kernel| {
            let mut g = BandedGaussian::new(seed, kernel);
            (0..64).map(|_| g.step(f_lo, f_hi, dt).to_bits()).collect::<Vec<u64>>()
        };
        assert_eq!(run(7, FLUE_JET_NOISE_KERNEL), run(7, FLUE_JET_NOISE_KERNEL));
        assert_ne!(run(7, FLUE_JET_NOISE_KERNEL), run(8, FLUE_JET_NOISE_KERNEL));
        assert_ne!(run(7, FLUE_JET_NOISE_KERNEL), run(7, GLOTTAL_NOISE_KERNEL), "the flue's kernel keeps its stream apart from the glottal one");
    }

    // |H(e^{jw})|^2 of a section, evaluated from its coefficients (independent of the closed forms in `design`).
    fn biquad_power(q: &BandBiquad, f_hz: f64, dt: f64) -> f64 {
        let w = core::f64::consts::TAU * f_hz * dt;
        let (c1, s1, c2, s2) = (w.cos(), w.sin(), (2.0 * w).cos(), (2.0 * w).sin());
        let (nr, ni) = (q.b0 * (1.0 - c2), q.b0 * s2);
        let (dr, di) = (1.0 + q.a1 * c1 + q.a2 * c2, -(q.a1 * s1 + q.a2 * s2));
        (nr * nr + ni * ni) / (dr * dr + di * di)
    }

    // (1/pi) int |H|^2 dw over [f_lo, f_hi], composite Simpson on `intervals` (even) intervals.
    fn biquad_variance_brute(q: &BandBiquad, f_lo: f64, f_hi: f64, dt: f64, intervals: usize) -> f64 {
        let h = (f_hi - f_lo) / intervals as f64;
        let mut s = biquad_power(q, f_lo, dt) + biquad_power(q, f_hi, dt);
        for i in 1..intervals {
            s += if i % 2 == 1 { 4.0 } else { 2.0 } * biquad_power(q, f_lo + i as f64 * h, dt);
        }
        s * h / 3.0 * 2.0 * dt
    }

    #[test]
    fn butterworth_band_is_minus_3_db_at_both_edges_unity_at_its_centre_and_6_db_per_octave_outside() {
        let (f_lo, f_hi, dt) = (1000.0, 2500.0, 1.0 / 48_000.0);
        let q = BandBiquad::design(f_lo, f_hi, dt).unwrap();
        let pi = core::f64::consts::PI;
        let (u_lo, u_hi) = ((pi * f_lo * dt).tan(), (pi * f_hi * dt).tan());
        let at_u = |u: f64| biquad_power(&q, u.atan() / (pi * dt), dt);
        assert!((biquad_power(&q, f_lo, dt) - 0.5).abs() < 1.0e-12, "lower edge {}", biquad_power(&q, f_lo, dt));
        assert!((biquad_power(&q, f_hi, dt) - 0.5).abs() < 1.0e-12, "upper edge {}", biquad_power(&q, f_hi, dt));
        assert!((at_u((u_lo * u_hi).sqrt()) - 1.0).abs() < 1.0e-12, "centre {}", at_u((u_lo * u_hi).sqrt()));
        // One section: |H| goes as f below the band and as 1/f above it (in prewarped frequency), 6.02 dB per octave.
        let lower = (at_u(u_lo / 8.0) / at_u(u_lo / 16.0)).sqrt();
        let upper = (at_u(8.0 * u_hi) / at_u(16.0 * u_hi)).sqrt();
        assert!((lower - 2.0).abs() < 0.02 && (upper - 2.0).abs() < 0.02, "skirts x{lower} and x{upper} per octave");
        assert_eq!(biquad_power(&q, 0.0, dt), 0.0, "no DC");
        // Edges out of order, non-positive, or at or above Nyquist: no section.
        for (lo, hi) in [(2500.0, 1000.0), (0.0, 1000.0), (1000.0, 24_000.0), (1000.0, f64::INFINITY), (f64::NAN, 2500.0)] {
            assert!(BandBiquad::design(lo, hi, dt).is_none(), "{lo}-{hi} Hz");
        }
    }

    #[test]
    fn butterworth_in_band_variance_matches_brute_force_and_the_unwarped_half_power_limit() {
        for (f_lo, f_hi, dt) in [(1000.0, 2500.0, 1.0 / 48_000.0), (956.0, 2442.0, 1.0 / 288_000.0), (5000.0, 12_780.0, 1.0 / 48_000.0)] {
            let q = BandBiquad::design(f_lo, f_hi, dt).unwrap();
            let brute = biquad_variance_brute(&q, f_lo, f_hi, dt, 200_000);
            assert!((q.in_band_variance - brute).abs() < 1.0e-9 * brute, "{f_lo}-{f_hi} Hz: {} against {brute}", q.in_band_variance);
            // The whole band holds more: the in-band fraction is above the analog one half, the more so the nearer the band
            // is to Nyquist (0.548, 0.508 and 0.722 here by an independent quadrature).
            let total = biquad_variance_brute(&q, 1.0e-9, 0.5 / dt - 1.0e-9, dt, 2_000_000);
            let fraction = q.in_band_variance / total;
            assert!(fraction > 0.5 && fraction < 0.75, "{f_lo}-{f_hi} Hz: in-band fraction {fraction}");
        }
        // Far below Nyquist the warping vanishes and the analog result holds: b / 2 with b = u_hi - u_lo.
        let dt = 1.0e-7;
        let q = BandBiquad::design(1000.0, 2500.0, dt).unwrap();
        let b = (core::f64::consts::PI * 2500.0 * dt).tan() - (core::f64::consts::PI * 1000.0 * dt).tan();
        assert!((q.in_band_variance / (0.5 * b) - 1.0).abs() < 1.0e-5, "{} against b/2 = {}", q.in_band_variance, 0.5 * b);
    }

    /// Wide bands used to lose power in the fixed prototype-coordinate rule,
    /// causing an artificial gain jump when the upper edge crossed Nyquist.
    #[test]
    fn wide_band_normalization_matches_independent_frequency_quadrature() {
        let dt = 1.0 / 48_000.0;
        for (lo, hi) in [(1000.0, 23_990.0), (200.0, 23_000.0)] {
            let q = BandBiquad::design(lo, hi, dt).unwrap();
            let brute = biquad_variance_brute(&q, lo, hi, dt, 200_000);
            assert!((q.in_band_variance / brute - 1.0).abs() < 2e-9);
        }
    }

    /// The planted negative: the in-band rms of a long stream is one for this filter, and the same estimator puts
    /// the old band (two one-pole low-passes, whole-band normalisation) 5.8 dB below it.
    #[test]
    fn butterworth_band_noise_has_unit_rms_inside_its_edges_where_the_old_band_is_5_8_db_low() {
        let (f_lo, f_hi, dt, n) = (1000.0, 2500.0, 1.0 / 48_000.0, 1usize << 19);
        let mut g = ButterworthBandGaussian::new(41, FLUE_JET_NOISE_KERNEL);
        let mut old = BandedGaussian::new(41, FLUE_JET_NOISE_KERNEL);
        for _ in 0..4096 {
            g.step(f_lo, f_hi, dt);
            old.step(f_lo, f_hi, dt);
        }
        let xs: Vec<f64> = (0..n).map(|_| g.step(f_lo, f_hi, dt)).collect();
        let olds: Vec<f64> = (0..n).map(|_| old.step(f_lo, f_hi, dt)).collect();
        let in_band = in_band_mean_square(&xs, f_lo, f_hi, dt);
        assert!((in_band - 1.0).abs() < 0.06, "in-band mean square {in_band} (rms within 3 %)");
        let old_db = 10.0 * in_band_mean_square(&olds, f_lo, f_hi, dt).log10();
        assert!((old_db + 5.8).abs() < 0.5, "the old band's in-band level {old_db} dB");
        // The whole stream carries the out-of-band skirts too: mean square 1 / (in-band fraction).
        let q = BandBiquad::design(f_lo, f_hi, dt).unwrap();
        let expected = biquad_variance_brute(&q, 1.0e-9, 0.5 / dt - 1.0e-9, dt, 2_000_000) / q.in_band_variance;
        let total = xs.iter().map(|x| x * x).sum::<f64>() / n as f64;
        assert!((total / expected - 1.0).abs() < 0.05, "total mean square {total} against {expected}");
    }

    #[test]
    fn butterworth_band_noise_draws_one_normal_per_step_open_shut_or_out_of_range_and_is_seeded() {
        let (f_lo, f_hi, dt) = (1000.0, 2500.0, 1.0 / 48_000.0);
        let mut open = ButterworthBandGaussian::new(7, FLUE_JET_NOISE_KERNEL);
        let mut shut = ButterworthBandGaussian::new(7, FLUE_JET_NOISE_KERNEL);
        for _ in 0..6 {
            open.step(f_lo, f_hi, dt);
            assert_eq!(shut.skip(), 0.0);
        }
        assert_eq!(open.white.index(), shut.white.index());
        assert!(open.white.index() > 0);
        assert_eq!(shut.state, [0.0; 2]);
        let before = open.white.index();
        let per_step = before / 6;
        assert_eq!(per_step * 6, before, "six open steps must advance the stream evenly");
        assert_eq!(open.step(2500.0, 1000.0, dt), 0.0);
        assert_eq!(open.step(30_000.0, 40_000.0, dt), 0.0, "a lower edge above Nyquist is a closed band");
        assert_eq!(open.white.index(), before + 2 * per_step);
        assert_eq!(open.state, [0.0; 2], "a closed band clears the section");
        let run = |seed, kernel| {
            let mut g = ButterworthBandGaussian::new(seed, kernel);
            (0..64).map(|_| g.step(f_lo, f_hi, dt).to_bits()).collect::<Vec<u64>>()
        };
        assert_eq!(run(7, FLUE_JET_NOISE_KERNEL), run(7, FLUE_JET_NOISE_KERNEL));
        assert_ne!(run(7, FLUE_JET_NOISE_KERNEL), run(8, FLUE_JET_NOISE_KERNEL));
        let banded: Vec<u64> = {
            let mut g = BandedGaussian::new(7, FLUE_JET_NOISE_KERNEL);
            (0..64).map(|_| g.step(f_lo, f_hi, dt).to_bits()).collect()
        };
        assert_ne!(run(7, FLUE_JET_NOISE_KERNEL), banded, "same white stream, another filter");
    }

    fn high_pass_power(h: &TruncatedHighPass, f_hz: f64, dt: f64) -> f64 {
        let w = core::f64::consts::TAU * f_hz * dt;
        let (nr, ni) = (h.b0 * (1.0 - w.cos()), h.b0 * w.sin());
        let (dr, di) = (1.0 + h.a1 * w.cos(), -h.a1 * w.sin());
        (nr * nr + ni * ni) / (dr * dr + di * di)
    }

    /// The Nyquist rule. A band below Nyquist is the band-pass; one straddling it keeps `[f_lo, f_N)` at the whole band's
    /// density, power `(f_N - f_lo) / (f_hi - f_lo)` there (planted negative: renormalising the whole band into the
    /// narrower one would put 1 there, 3 dB more at this band); one wholly above it is silent and still draws one normal.
    #[test]
    fn butterworth_band_noise_straddling_nyquist_keeps_the_band_density_below_it_and_is_silent_wholly_above_it() {
        let dt = 1.0 / 48_000.0;
        let mut g = ButterworthBandGaussian::new(23, FLUE_JET_NOISE_KERNEL);
        assert_eq!(g.step_with_coverage(1000.0, 2500.0, dt).1, BandCoverage::Whole);
        assert_eq!(g.step_with_coverage(12_000.0, 36_000.0, dt).1, BandCoverage::Truncated);
        assert_eq!(g.step_with_coverage(1000.0, 24_000.0, dt).1, BandCoverage::Truncated, "an upper edge AT Nyquist");
        assert_eq!(g.step_with_coverage(24_000.0, 36_000.0, dt).1, BandCoverage::Silent, "a lower edge AT Nyquist");
        assert_eq!(g.step_with_coverage(30_000.0, 40_000.0, dt).1, BandCoverage::Silent);
        assert_eq!(g.step_with_coverage(1000.0, f64::INFINITY, dt).1, BandCoverage::Silent);
        // The high-pass: -3 dB at f_lo, 1 at Nyquist, 6 dB per octave below, and its variance on [f_lo, f_N) by brute force.
        let (f_lo, f_hi) = (12_000.0, 36_000.0);
        let h = TruncatedHighPass::design(f_lo, f_hi, dt).unwrap();
        assert!((high_pass_power(&h, f_lo, dt) - 0.5).abs() < 1.0e-12, "{}", high_pass_power(&h, f_lo, dt));
        assert!((high_pass_power(&h, 0.5 / dt, dt) - 1.0).abs() < 1.0e-12);
        let pi = core::f64::consts::PI;
        let at_u = |u: f64| high_pass_power(&h, u.atan() / (pi * dt), dt);
        let u_lo = (pi * f_lo * dt).tan();
        let slope = (at_u(u_lo / 8.0) / at_u(u_lo / 16.0)).sqrt();
        assert!((slope - 2.0).abs() < 0.02, "skirt x{slope} per octave");
        // Both branches of the variance (closed form, and Gauss-Legendre near u_lo = 1 where the closed form is 0/0).
        for lo in [1000.0, 8000.0, 11_800.0, 12_000.0, 20_000.0, 23_000.0] {
            let h = TruncatedHighPass::design(lo, f_hi, dt).unwrap();
            let intervals = 200_000;
            let step = (0.5 / dt - lo) / intervals as f64;
            let mut brute = high_pass_power(&h, lo, dt) + high_pass_power(&h, 0.5 / dt, dt);
            for i in 1..intervals {
                brute += if i % 2 == 1 { 4.0 } else { 2.0 } * high_pass_power(&h, lo + i as f64 * step, dt);
            }
            brute *= step / 3.0 * 2.0 * dt;
            assert!((h.in_band_variance - brute).abs() < 1.0e-9 * brute, "f_lo {lo}: {} against {brute}", h.in_band_variance);
        }
        assert!((h.fraction - 0.5).abs() < 1.0e-15);
        // The stream: mean square on [f_lo, f_N) is the fraction (the Nyquist bin itself left out of the estimate).
        let n = 1usize << 19;
        let mut g = ButterworthBandGaussian::new(23, FLUE_JET_NOISE_KERNEL);
        for _ in 0..4096 {
            g.step(f_lo, f_hi, dt);
        }
        let xs: Vec<f64> = (0..n).map(|_| g.step(f_lo, f_hi, dt)).collect();
        let below = in_band_mean_square(&xs, f_lo, 0.5 / dt - 1.0, dt);
        assert!((below / 0.5 - 1.0).abs() < 0.06, "mean square {below} on [f_lo, f_N) against the density's 0.5");
        // One normal per step on every branch.
        let mut a = ButterworthBandGaussian::new(9, FLUE_JET_NOISE_KERNEL);
        let mut b = ButterworthBandGaussian::new(9, FLUE_JET_NOISE_KERNEL);
        for _ in 0..6 {
            a.step(1000.0, 2500.0, dt);
        }
        let (start, per_step) = (a.white.index(), a.white.index() / 6);
        assert_ne!(a.step(f_lo, f_hi, dt), 0.0);
        assert_eq!(a.step(30_000.0, 40_000.0, dt), 0.0);
        assert_eq!(a.white.index(), start + 2 * per_step);
        for _ in 0..8 {
            b.step(f_lo, f_hi, dt);
        }
        assert_eq!(b.white.index(), 8 * per_step);
    }

    /// G0/G3: changing realization must preserve the original frozen transfer
    /// and calibration. A direct-form reference independently filters the
    /// same original keyed white sequence at each of three fixed bands.
    #[test]
    fn butterworth_band_noise_fixed_bands_preserve_the_original_transfer() {
        for (f_lo, f_hi, dt) in [
            (1000.0, 2500.0, 1.0 / 48_000.0),
            (956.0, 2442.0, 1.0 / 288_000.0),
            (9000.0, 22_000.0, 1.0 / 48_000.0),
        ] {
            let mut g = ButterworthBandGaussian::new(13, FLUE_JET_NOISE_KERNEL);
            let mut white = StreamKey {
                seed: 13,
                kernel: FLUE_JET_NOISE_KERNEL,
                tile: 0,
            }
            .stream();
            let (mut x1, mut x2, mut y1, mut y2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let q = BandBiquad::design(f_lo, f_hi, dt).unwrap();
            for i in 0..20_000 {
                let x = white.next_normal();
                let y = q.b0 * (x - x2) - q.a1 * y1 - q.a2 * y2;
                (x2, x1, y2, y1) = (x1, x, y1, y);
                let (got, coverage) = g.step_with_coverage(f_lo, f_hi, dt);
                assert_eq!(coverage, BandCoverage::Whole);
                let expected = y / det::sqrt(q.in_band_variance);
                assert!(
                    (got - expected).abs() < 2e-11,
                    "sample {i}: {got} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn changing_bands_contract_without_input_and_cross_nyquist_continuously() {
        let dt = 1.0 / 48_000.0;
        let sections = [
            BandBiquad::design(1000.0, 2500.0, dt).unwrap().gaussian,
            BandBiquad::design(10_000.0, 22_000.0, dt).unwrap().gaussian,
            TruncatedHighPass::design(12_000.0, 36_000.0, dt)
                .unwrap()
                .gaussian,
        ];
        let mut state = [0.3, -1.7];
        for i in 0..300 {
            let before = state[0] * state[0] + state[1] * state[1];
            let _ = sections[i % sections.len()].step(&mut state, 0.0);
            let after = state[0] * state[0] + state[1] * state[1];
            assert!(
                after <= before * (1.0 + 1e-14),
                "step {i}: {before} -> {after}"
            );
        }
        let below = BandBiquad::design(1000.0, 24_000.0 * (1.0 - 1e-12), dt)
            .unwrap()
            .gaussian;
        let above = TruncatedHighPass::design(1000.0, 24_000.0, dt)
            .unwrap()
            .gaussian;
        let (mut left, mut right) = ([0.3, -1.7], [0.3, -1.7]);
        let yl = below.step(&mut left, 0.8);
        let yr = above.step(&mut right, 0.8);
        assert!(
            (yl - yr).abs() < 2e-10,
            "Nyquist output {yl} vs {yr}; gains {} vs {}",
            below.gain,
            above.gain
        );
        for (a, b) in left.into_iter().zip(right) {
            assert!((a - b).abs() < 2e-5, "Nyquist state {a} vs {b}");
        }
    }

    /// Prescribed changes preserve the unit equilibrium state distribution;
    /// they do not define a stationary spectrum during rapid retuning.
    #[test]
    fn changing_bands_preserve_gaussian_equilibrium_covariance() {
        let dt = 1.0 / 48_000.0;
        let bands = [(1000.0, 2500.0), (10_000.0, 22_000.0), (12_000.0, 36_000.0)];
        let mut sums = [[0.0; 3]; 3];
        let mut products = [[0.0; 4]; 3];
        let samples = 16_384;
        for seed in 0..samples {
            let mut initial = StreamKey {
                seed,
                kernel: GLOTTAL_NOISE_KERNEL,
                tile: 0,
            }
            .stream();
            let mut noise = ButterworthBandGaussian::new(seed, FLUE_JET_NOISE_KERNEL);
            noise.state = [initial.next_normal(), initial.next_normal()];
            for (i, &(lo, hi)) in bands.iter().cycle().take(12).enumerate() {
                let y = noise.step(lo, hi, dt);
                if i >= 9 {
                    let phase = i - 9;
                    let gain = noise.prepared.unwrap().section.unwrap().0.gain;
                    let values = [noise.state[0], noise.state[1], y / gain];
                    for j in 0..3 {
                        sums[phase][j] += values[j];
                        products[phase][j] += values[j] * values[j];
                    }
                    products[phase][3] += values[0] * values[1];
                }
            }
        }
        for phase in 0..3 {
            let means = sums[phase].map(|x| x / samples as f64);
            for j in 0..3 {
                let variance = products[phase][j] / samples as f64 - means[j] * means[j];
                assert!(means[j].abs() < 0.04, "phase {phase}: mean {}", means[j]);
                assert!(
                    (variance - 1.0).abs() < 0.05,
                    "phase {phase}: variance {variance}"
                );
            }
            let covariance = products[phase][3] / samples as f64 - means[0] * means[1];
            assert!(
                covariance.abs() < 0.04,
                "phase {phase}: covariance {covariance}"
            );
        }
    }

    /// G0 regression: stable frozen sections do not guarantee a stable changing
    /// direct form. The original two-step homogeneous recurrence has an
    /// eigenvalue -2.0805 for these wholly representable, positive bands.
    #[test]
    fn changing_jet_noise_bands_do_not_amplify_retained_history() {
        let dt = 1.0 / 48_000.0;
        let mut noise = ButterworthBandGaussian::new(71, FLUE_JET_NOISE_KERNEL);
        let mut maximum = 0.0f64;
        for i in 0..4096 {
            let (lo, hi) = if i % 2 == 0 {
                (1000.0, 2500.0)
            } else {
                (10_000.0, 22_000.0)
            };
            let sample = noise.step(lo, hi, dt);
            assert!(sample.is_finite(), "nonfinite sample at step {i}");
            maximum = maximum.max(sample.abs());
            assert!(
                maximum < 20.0,
                "artificial noise amplification {maximum} at step {i}"
            );
        }
    }

    const RHO: f64 = 1.15;
    const MU: f64 = 1.9e-5;

    fn jet_card() -> JetNoiseCard {
        JetNoiseCard { seed: 21, gain: 1.3e-3, strouhal_lo: 0.045, strouhal_hi: 0.115, reynolds_onset: 1700.0 }
    }

    #[test]
    fn glottal_and_lip_jet_noise_remain_bounded_when_the_gap_changes_band() {
        let card = JetNoiseCard {
            reynolds_onset: 0.0,
            ..jet_card()
        };
        let mut voice = GlottalJetNoise::new(card).unwrap();
        let mut lip = LipJetNoise::new(card).unwrap();
        let (width, speed, dt) = (0.014, 40.0, 1.0 / 48_000.0);
        let scale = card.gain * 0.5 * RHO * speed * speed;
        for i in 0..4096 {
            let lower_hz = [1000.0, 9000.0, 12_000.0][i % 3];
            let gap = card.strouhal_lo * speed / lower_hz;
            voice.record(width * gap * speed, gap);
            lip.record(width * gap * speed, gap);
            for pressure in [
                voice.pressure_pa(width, 100.0, RHO, MU, dt),
                lip.pressure_pa(width, 100.0, RHO, MU, dt),
            ] {
                assert!(pressure.is_finite() && pressure.abs() < 20.0 * scale);
            }
        }
        for coverage in [voice.coverage(), lip.coverage()] {
            assert_eq!(coverage.open_gate(), 4096);
            assert!(coverage.whole > 0 && coverage.truncated > 0);
            assert_eq!(coverage.silent, 0);
        }
    }

    /// Gauntlet G3. The series pressure's rms INSIDE the band `St_h` in `[st_lo, st_hi]` is `gain rho U_j^2 / 2` at the jet
    /// speed `Q / (L h)`, so it goes as the square of the speed (the pressure-drop-proportional form). Planted negative: the
    /// band this row drew through before, at the same edges and scale, measures 5.8 dB low on the same estimator.
    #[test]
    fn glottal_jet_noise_in_band_rms_is_gain_times_the_dynamic_pressure_and_goes_as_the_square_of_the_jet_speed() {
        let (l, h, dt, n) = (0.014, 0.8e-3, 1.0 / 192_000.0, 1usize << 19);
        let band = |speed: f64| (0.045 * speed / h, 0.115 * speed / h);
        let in_band_rms = |speed: f64| {
            let mut s = GlottalJetNoise::new(jet_card()).unwrap();
            s.record(speed * l * h, h);
            for _ in 0..4096 {
                s.pressure_pa(l, 1.0e3, RHO, MU, dt);
            }
            let xs: Vec<f64> = (0..n).map(|_| s.pressure_pa(l, 1.0e3, RHO, MU, dt)).collect();
            assert_eq!(s.coverage(), JetNoiseCoverage { whole: (n + 4096) as u64, truncated: 0, silent: 0 });
            let (f_lo, f_hi) = band(speed);
            in_band_mean_square(&xs, f_lo, f_hi, dt).sqrt()
        };
        let u = 40.0;
        let expected = 1.3e-3 * 0.5 * RHO * u * u;
        let measured = in_band_rms(u);
        assert!((measured / expected - 1.0).abs() < 0.03, "in-band rms {measured} against gain rho U^2 / 2 = {expected}");
        let doubled = in_band_rms(2.0 * u);
        assert!((doubled / measured - 4.0).abs() < 0.2, "twice the speed must give four times the rms, got {}", doubled / measured);
        let (f_lo, f_hi) = band(u);
        let mut old = BandedGaussian::new(21, GLOTTAL_JET_NOISE_KERNEL);
        for _ in 0..4096 {
            old.step(f_lo, f_hi, dt);
        }
        let olds: Vec<f64> = (0..n).map(|_| expected * old.step(f_lo, f_hi, dt)).collect();
        let old_db = 20.0 * (in_band_mean_square(&olds, f_lo, f_hi, dt).sqrt() / expected).log10();
        assert!((old_db + 5.8).abs() < 0.5, "the old band's in-band level {old_db} dB re gain rho U^2 / 2");
    }

    /// With `Re_h = U_j h / nu` and `U_j = Q / (L h)` the gap cancels: the gate is a flow threshold `Q = Re_on L nu`.
    #[test]
    fn glottal_jet_noise_gate_is_a_flow_threshold_because_the_gap_cancels() {
        let (l, dt) = (0.014, 1.0 / 192_000.0);
        let q_on = 1700.0 * l * (MU / RHO);
        for h in [0.2e-3, 0.6e-3, 1.5e-3] {
            let mut shut = GlottalJetNoise::new(jet_card()).unwrap();
            shut.record(0.99 * q_on, h);
            assert!((0..64).all(|_| shut.pressure_pa(l, 1.0e3, RHO, MU, dt) == 0.0), "below the flow threshold at gap {h}");
            let mut open = GlottalJetNoise::new(jet_card()).unwrap();
            open.record(1.01 * q_on, h);
            assert!((0..64).any(|_| open.pressure_pa(l, 1.0e3, RHO, MU, dt) != 0.0), "above the flow threshold at gap {h}");
        }
        // No flow, no gap, no driving pressure, or no fold: no jet and no noise.
        let mut none = GlottalJetNoise::new(jet_card()).unwrap();
        none.record(2.0 * q_on, 0.0);
        assert_eq!(none.pressure_pa(l, 1.0e3, RHO, MU, dt), 0.0);
        none.record(2.0 * q_on, 1e-3);
        assert_eq!(none.pressure_pa(l, 0.0, RHO, MU, dt), 0.0, "a zero drive bound means no jet");
    }

    /// The jet cannot be faster than the Bernoulli speed of the whole driving pressure: a tiny gap with a finite flow must
    /// not give an unbounded speed. Ungated here (onset 0) so the clamp alone is read.
    #[test]
    fn glottal_jet_noise_speed_is_bounded_by_the_bernoulli_speed_of_the_drive() {
        let (l, dt, vmax) = (0.014, 1.0 / 192_000.0, 50.0);
        let card = JetNoiseCard { reynolds_onset: 0.0, ..jet_card() };
        let mut s = GlottalJetNoise::new(card).unwrap();
        s.record(5.0e-4, 0.3e-3); // raw speed Q / (L h) = 119 m/s, above the bound
        for _ in 0..4096 {
            s.pressure_pa(l, vmax, RHO, MU, dt);
        }
        let n = 1usize << 18;
        let xs: Vec<f64> = (0..n).map(|_| s.pressure_pa(l, vmax, RHO, MU, dt)).collect();
        // The band is that of the CLAMPED speed: St_h * vmax / h.
        let rms = in_band_mean_square(&xs, 0.045 * vmax / 0.3e-3, 0.115 * vmax / 0.3e-3, dt).sqrt();
        let expected = 1.3e-3 * 0.5 * RHO * vmax * vmax;
        assert!((rms / expected - 1.0).abs() < 0.05, "in-band rms {rms} against the clamped {expected}");
        // A gap so small that the clamped jet is nowhere near turbulent is shut by the gate (Re_h on the CLAMPED speed).
        let mut tiny = GlottalJetNoise::new(jet_card()).unwrap();
        tiny.record(5.0e-4, 1.0e-9);
        assert!((0..64).all(|_| tiny.pressure_pa(l, vmax, RHO, MU, dt) == 0.0));
    }

    #[test]
    fn the_jet_noise_card_without_a_usable_field_is_refused_and_the_stream_advances_one_sample_per_step() {
        let ok = jet_card();
        assert!(ok.validate().is_ok());
        for bad in [
            JetNoiseCard { gain: 0.0, ..ok },
            JetNoiseCard { gain: f64::NAN, ..ok },
            JetNoiseCard { strouhal_lo: 0.0, ..ok },
            JetNoiseCard { strouhal_lo: 0.115, strouhal_hi: 0.045, ..ok },
            JetNoiseCard { strouhal_hi: f64::INFINITY, ..ok },
            JetNoiseCard { reynolds_onset: -1.0, ..ok },
        ] {
            assert!(GlottalJetNoise::new(bad).is_err(), "{bad:?}");
        }
        let (l, dt) = (0.014, 1.0 / 192_000.0);
        let q_on = 1700.0 * l * (MU / RHO);
        let (mut open, mut shut) = (GlottalJetNoise::new(ok).unwrap(), GlottalJetNoise::new(ok).unwrap());
        open.record(2.0 * q_on, 1e-3);
        shut.record(0.1 * q_on, 1e-3);
        for _ in 0..50 {
            open.pressure_pa(l, 1.0e3, RHO, MU, dt);
            shut.pressure_pa(l, 1.0e3, RHO, MU, dt);
        }
        assert_eq!(open.noise.white.index(), shut.noise.white.index(), "one white sample per call, gate open or shut");
        assert!(open.noise.white.index() > 0);
        let run = |seed| {
            let mut s = GlottalJetNoise::new(JetNoiseCard { seed, ..ok }).unwrap();
            s.record(2.0 * q_on, 1e-3);
            (0..64).map(|_| s.pressure_pa(l, 1.0e3, RHO, MU, dt).to_bits()).collect::<Vec<u64>>()
        };
        assert_eq!(run(7), run(7));
        assert_ne!(run(7), run(8));
        assert_ne!(GLOTTAL_JET_NOISE_KERNEL, GLOTTAL_NOISE_KERNEL);
        assert_ne!(GLOTTAL_JET_NOISE_KERNEL, FLUE_JET_NOISE_KERNEL);
    }

    const LIP_DT: f64 = 1.0 / 32_000.0;
    const LIP_WIDTH: f64 = 9.0e-3;

    /// Gauntlet G3, the POSITIVE case planted on an open gap: a 1 mm lip gap passing 9e-4 m^3/s is a 100 m/s jet at
    /// `Re_h = Q / (w nu) = 6000`, well past the 1700 gate; the source is then nonzero and its rms INSIDE the band
    /// (4500-11500 Hz, below the 16 kHz Nyquist) is `gain rho U_j^2 / 2`. Planted negative: the band this row drew through
    /// before measures 2.75 dB low there on the same estimator.
    #[test]
    fn lip_jet_noise_speaks_on_a_planted_open_gap_with_in_band_rms_gain_times_the_dynamic_pressure() {
        let mut s = LipJetNoise::new(jet_card()).unwrap();
        s.record(9.0e-4, 1.0e-3);
        let bound = 1.0e3; // far above the 100 m/s jet: the clamp is not what is read here
        for _ in 0..4096 {
            s.pressure_pa(LIP_WIDTH, bound, RHO, MU, LIP_DT);
        }
        let n = 1usize << 18;
        let xs: Vec<f64> = (0..n).map(|_| s.pressure_pa(LIP_WIDTH, bound, RHO, MU, LIP_DT)).collect();
        assert!(xs.iter().filter(|x| **x != 0.0).count() > n * 99 / 100, "an open gate speaks on (almost) every sample");
        assert_eq!(s.coverage(), JetNoiseCoverage { whole: (n + 4096) as u64, truncated: 0, silent: 0 });
        let (f_lo, f_hi) = (4500.0, 11_500.0);
        let rms = in_band_mean_square(&xs, f_lo, f_hi, LIP_DT).sqrt();
        let expected = 1.3e-3 * 0.5 * RHO * 100.0 * 100.0;
        assert!((rms / expected - 1.0).abs() < 0.03, "in-band rms {rms} against gain rho U^2 / 2 = {expected}");
        let mut old = BandedGaussian::new(21, LIP_JET_NOISE_KERNEL);
        for _ in 0..4096 {
            old.step(f_lo, f_hi, LIP_DT);
        }
        let olds: Vec<f64> = (0..n).map(|_| expected * old.step(f_lo, f_hi, LIP_DT)).collect();
        let old_db = 20.0 * (in_band_mean_square(&olds, f_lo, f_hi, LIP_DT).sqrt() / expected).log10();
        assert!((old_db + 2.75).abs() < 0.5, "the old band's in-band level {old_db} dB re gain rho U^2 / 2");
    }

    /// Gauntlet G0/G3 planted negative (MB 16406): reverse flow, where the mouth pressure is at or below the cup pressure, and
    /// zero flow or a closed lip give no source, with the SAME gap and magnitude that speak when the flow is forward.
    #[test]
    fn lip_jet_noise_is_silent_on_reverse_or_zero_flow_and_a_closed_lip() {
        let speaks = |q: f64, h: f64| {
            let mut s = LipJetNoise::new(jet_card()).unwrap();
            s.record(q, h);
            (0..256).any(|_| s.pressure_pa(LIP_WIDTH, 1.0e3, RHO, MU, LIP_DT) != 0.0)
        };
        assert!(speaks(9.0e-4, 1.0e-3), "forward flow through an open gap speaks (the negatives below are not vacuous)");
        assert!(!speaks(-9.0e-4, 1.0e-3), "reverse flow (blow at or below the cup pressure) has no jet and no source");
        assert!(!speaks(0.0, 1.0e-3), "no flow, no jet");
        assert!(!speaks(9.0e-4, 0.0), "a closed lip has no jet");
        // A zero bound (no drive) shuts it as well.
        let mut s = LipJetNoise::new(jet_card()).unwrap();
        s.record(9.0e-4, 1.0e-3);
        assert_eq!(s.pressure_pa(LIP_WIDTH, 0.0, RHO, MU, LIP_DT), 0.0);
    }

    /// With `Re_h = U_j h / nu` and `U_j = Q / (w h)` the gap cancels: the gate is the flow threshold `Q = Re_on w nu`, at
    /// every gap (the gate's opening is read from the open-gate count, which does not depend on where the band lies). At
    /// 1.01 times the threshold the jet is `0.0284 / h` m/s: at 1 mm its band (1280-3260 Hz) lies below the 16 kHz Nyquist
    /// and the source speaks; at 0.35 mm (10.4-26.6 kHz) it straddles Nyquist and the part below speaks; at 0.2 mm
    /// (31.9-81.6 kHz) it lies wholly above Nyquist, and the open gate is silent.
    #[test]
    fn lip_jet_noise_gate_is_a_flow_threshold_because_the_gap_cancels() {
        let q_on = 1700.0 * LIP_WIDTH * (MU / RHO);
        for h in [0.2e-3, 0.35e-3, 0.6e-3, 1.0e-3, 1.5e-3] {
            let mut shut = LipJetNoise::new(jet_card()).unwrap();
            shut.record(0.99 * q_on, h);
            assert!((0..64).all(|_| shut.pressure_pa(LIP_WIDTH, 1.0e3, RHO, MU, LIP_DT) == 0.0), "below the flow threshold at gap {h}");
            assert_eq!(shut.coverage().open_gate(), 0, "the gate stays shut below the flow threshold at gap {h}");
            let mut open = LipJetNoise::new(jet_card()).unwrap();
            open.record(1.01 * q_on, h);
            let xs: Vec<f64> = (0..64).map(|_| open.pressure_pa(LIP_WIDTH, 1.0e3, RHO, MU, LIP_DT)).collect();
            assert_eq!(open.coverage().open_gate(), 64, "the gate opens above the flow threshold at gap {h}");
            let speaks = xs.iter().any(|x| *x != 0.0);
            match h {
                h if h > 0.3e-3 && h < 0.4e-3 => {
                    assert_eq!(open.coverage().truncated, 64, "the band straddles Nyquist at gap {h}");
                    assert!(speaks, "the part of the band below Nyquist speaks at gap {h}");
                }
                h if h < 0.3e-3 => {
                    assert_eq!(open.coverage().silent, 64, "the band lies wholly above Nyquist at gap {h}");
                    assert!(!speaks, "nothing in the band can be represented at gap {h}");
                }
                _ => {
                    assert_eq!(open.coverage().whole, 64, "the band fits below Nyquist at gap {h}");
                    assert!(speaks, "the source speaks at gap {h}");
                }
            }
        }
    }

    #[test]
    fn lip_jet_noise_card_is_refused_unusable_and_the_stream_is_its_own_one_sample_per_call() {
        let ok = jet_card();
        for bad in [
            JetNoiseCard { gain: 0.0, ..ok },
            JetNoiseCard { strouhal_lo: 0.115, strouhal_hi: 0.045, ..ok },
            JetNoiseCard { reynolds_onset: -1.0, ..ok },
        ] {
            assert!(LipJetNoise::new(bad).is_err(), "{bad:?}");
        }
        let q_on = 1700.0 * LIP_WIDTH * (MU / RHO);
        let (mut open, mut shut) = (LipJetNoise::new(ok).unwrap(), LipJetNoise::new(ok).unwrap());
        open.record(2.0 * q_on, 1e-3);
        shut.record(0.1 * q_on, 1e-3);
        for _ in 0..50 {
            open.pressure_pa(LIP_WIDTH, 1.0e3, RHO, MU, LIP_DT);
            shut.pressure_pa(LIP_WIDTH, 1.0e3, RHO, MU, LIP_DT);
        }
        assert_eq!(open.noise.white.index(), shut.noise.white.index(), "one white sample per call, gate open or shut");
        assert!(open.noise.white.index() > 0);
        let run = |seed| {
            let mut s = LipJetNoise::new(JetNoiseCard { seed, ..ok }).unwrap();
            s.record(2.0 * q_on, 1e-3);
            (0..64).map(|_| s.pressure_pa(LIP_WIDTH, 1.0e3, RHO, MU, LIP_DT).to_bits()).collect::<Vec<u64>>()
        };
        assert_eq!(run(7), run(7));
        assert_ne!(run(7), run(8));
        for other in [GLOTTAL_NOISE_KERNEL, GLOTTAL_JET_NOISE_KERNEL, FLUE_JET_NOISE_KERNEL] {
            assert_ne!(LIP_JET_NOISE_KERNEL, other, "the lip's stream is its own");
        }
    }

    const CUP_RADIUS: f64 = 8.4e-3;
    const CONSTRICTION_DT: f64 = 1.0 / 32_000.0;

    fn constriction(seed: u64) -> ConstrictionNoise {
        ConstrictionNoise::new(ConstrictionNoiseCard { seed, duct_radius_m: CUP_RADIUS }, CONSTRICTION_DT).unwrap()
    }

    fn k2_db(k: f64) -> f64 {
        20.0 * k.log10() + 120.0
    }

    /// Gauntlet G0. The trend is the printed line: its four vertices exactly, the straight log-log segment between them, and
    /// no value outside the printed line (`St < 0.1` and `St > 73` have no data, and nothing is supplied there).
    #[test]
    fn constriction_trend_is_the_printed_line_and_absent_outside_it() {
        for (st, db) in [(0.1, 62.0), (0.4, 62.5), (3.0, 57.5), (73.0, 14.0)] {
            let k = constriction_k(st).expect("a vertex of the printed line");
            assert!((k2_db(k) - db).abs() < 1.0e-9, "St {st}: {} dB against the printed {db}", k2_db(k));
        }
        // K at the low end is the 1.26e-3 the flue-jet row's constant (1.3e-3) is the same size as.
        assert!((constriction_k(0.1).unwrap() - 1.2589e-3).abs() < 1.0e-6);
        // Between 0.4 and 3 the line is straight in (ln St, dB): at St 1 it is 62.5 - 5 ln(2.5) / ln(7.5).
        let at_one = 62.5 - 5.0 * (1.0f64 / 0.4).ln() / (3.0f64 / 0.4).ln();
        assert!((k2_db(constriction_k(1.0).unwrap()) - at_one).abs() < 1.0e-9);
        // Above St 3 it falls: 14 dB at 73 from 57.5 at 3 is about 31.4 dB per decade, and every step down is a drop.
        let mut last = f64::INFINITY;
        for st in [3.0, 5.0, 10.0, 20.0, 40.0, 73.0] {
            let k = constriction_k(st).unwrap();
            assert!(k < last, "St {st}");
            last = k;
        }
        assert!((k2_db(constriction_k(10.0).unwrap()) - (57.5 + (14.0 - 57.5) * (10.0f64 / 3.0).ln() / (73.0f64 / 3.0).ln())).abs() < 1.0e-9);
        for outside in [0.0999, 0.0, -1.0, 73.001, 1.0e3, f64::NAN, f64::INFINITY] {
            assert_eq!(constriction_k(outside), None, "St {outside}");
        }
    }

    /// Gauntlet G0. The bank's bands are the third octaves of IEC 61260-1, the card is refused when its radius is unusable, and
    /// the driven set follows the printed rules: centre under `f_c = 100 / r` AND `St = f d / U_c` on the printed line.
    #[test]
    fn constriction_bands_are_the_standard_third_octaves_and_the_driven_set_follows_the_printed_rules() {
        assert!((constriction_band_centre_hz(20) - 1000.0).abs() < 1.0e-9);
        assert!((constriction_band_centre_hz(0) - 10.0).abs() < 1.0e-9);
        assert!((constriction_band_centre_hz(33) - 19_952.623).abs() < 1.0e-2);
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(ConstrictionNoise::new(ConstrictionNoiseCard { seed: 1, duct_radius_m: bad }, CONSTRICTION_DT).is_err(), "radius {bad}");
        }
        assert!(ConstrictionNoise::new(ConstrictionNoiseCard { seed: 1, duct_radius_m: CUP_RADIUS }, 0.0).is_err());
        let source = constriction(1);
        let (blow, rho) = (5000.0, 1.2);
        let driven = source.driven_bands(blow, rho);
        assert!(!driven.is_empty());
        let f_c = 100.0 / CUP_RADIUS;
        let (u_c, d) = ((2.0f64 * blow / rho).sqrt(), core::f64::consts::FRAC_PI_2 * CUP_RADIUS);
        for &(_, centre, k, rms) in &driven {
            let st = centre * d / u_c;
            assert!(centre < f_c, "{centre} Hz is at or above the duct cutoff {f_c} Hz");
            assert!((0.1..=73.0).contains(&st), "St {st}");
            assert!((rms - k * blow).abs() < 1.0e-12 * rms, "the target is K P_blow");
        }
        // The driven set is the contiguous run of centres in [0.1 U_c / d, f_c): nothing below it, nothing at or above f_c.
        let lowest = 0.1 * u_c / d;
        let expected: Vec<usize> = (0..CONSTRICTION_BANDS)
            .filter(|&i| {
                let c = constriction_band_centre_hz(i);
                c >= lowest && c < f_c && c * 10f64.powf(0.05) < 16_000.0
            })
            .collect();
        assert_eq!(driven.iter().map(|&(i, ..)| i).collect::<Vec<_>>(), expected);
        // A pressure that is not a pressure drives nothing.
        for bad in [0.0, -5.0, f64::NAN] {
            assert!(source.driven_bands(bad, rho).is_empty(), "blow {bad}");
        }
        assert!(source.driven_bands(blow, 0.0).is_empty());
        // The cutoff is not a switch a duct can use. The Strouhal length grows with the radius, so St 0.1 sits at
        // `0.1 U_c / d = 0.2 U_c / (pi r)`, a fixed fraction (about U_c / 1571) of `f_c = 100 / r`, and some third octave of the
        // bank lies between them for every radius from a bore to a ballroom: a 3 m duct (f_c = 33 Hz) still drives 10-31.5 Hz.
        // Only a radius above 10 m has its cutoff under the lowest band (10 Hz) and drives nothing, at any blowing pressure.
        for radius in [1.0e-3, CUP_RADIUS, 0.15, 3.0] {
            let duct = ConstrictionNoise::new(ConstrictionNoiseCard { seed: 1, duct_radius_m: radius }, CONSTRICTION_DT).unwrap();
            assert!(!duct.driven_bands(blow, rho).is_empty(), "radius {radius} m must still have a driven band");
        }
        let hall = ConstrictionNoise::new(ConstrictionNoiseCard { seed: 1, duct_radius_m: 12.0 }, CONSTRICTION_DT).unwrap();
        for blow in [30.0, 3000.0, 14_000.0, 25_000.0] {
            assert!(hall.driven_bands(blow, rho).is_empty(), "a 12 m radius has f_c = 8.3 Hz, under every band, at {blow} Pa");
        }
    }

    /// Gauntlet G1. The overlap matrix has the unit diagonal by construction (an independent check of its Gauss-Legendre
    /// integral against the section's own in-band variance), and on the printed trend the literal recipe (each section scaled by
    /// `K P`) would deliver 1 dB or more over the printed level in the interior; the corrected bank's weights are all positive
    /// (the correction never needs its clamp) over the range of pressures and duct radii a lip or a damper can show.
    #[test]
    fn constriction_overlap_is_unit_on_the_diagonal_and_the_literal_recipe_would_overdeliver() {
        let source = constriction(1);
        for (j, band) in source.bands.iter().enumerate() {
            if band.design.is_some() {
                let m = source.overlap[j * CONSTRICTION_BANDS + j];
                assert!((m - 1.0).abs() < 1.0e-6, "band {j}: M_jj = {m}");
            }
        }
        assert!(source.overlap.iter().all(|&m| m >= 0.0 && m.is_finite()));
        let driven = source.driven_bands(5000.0, 1.2);
        let interior = driven[driven.len() / 2].0;
        let literal: f64 = driven.iter().map(|&(j, _, _, rms)| source.overlap[interior * CONSTRICTION_BANDS + j] * rms * rms).sum();
        let target = driven[driven.len() / 2].3.powi(2);
        let over_db = 10.0 * (literal / target).log10();
        assert!(over_db > 1.0 && over_db < 4.0, "the literal recipe delivers {over_db} dB over K P in the interior");
        // Over the range of pressures and duct radii a lip or a damper can show: every kept band is exact (to the solve), a band
        // is dropped only on the printed line's steep section (St > 3), and a dropped band carries MORE than its target.
        let mut worst_over_db: f64 = 0.0;
        for radius in [CUP_RADIUS, 0.05, 0.15] {
            for blow in [30.0, 300.0, 3000.0, 14_000.0, 25_000.0] {
                let mut s = ConstrictionNoise::new(ConstrictionNoiseCard { seed: 1, duct_radius_m: radius }, CONSTRICTION_DT).unwrap();
                s.refresh(blow, 1.2);
                let (u_c, d) = ((2.0f64 * blow / 1.2).sqrt(), core::f64::consts::FRAC_PI_2 * radius);
                let driven = s.driven_bands(blow, 1.2);
                for &(i, centre, _, rms) in &driven {
                    let delivered: f64 = driven.iter().map(|&(j, ..)| s.overlap[i * CONSTRICTION_BANDS + j] * s.amplitude_pa[j].powi(2)).sum();
                    let db = 10.0 * (delivered / (rms * rms)).log10();
                    if s.amplitude_pa[i] > 0.0 {
                        assert!(db.abs() < 1.0e-6, "radius {radius} blow {blow}: kept band {i} delivers {db:+.3e} dB");
                    } else {
                        assert!(centre * d / u_c > 3.0, "radius {radius} blow {blow}: band {i} at St {} was dropped on the flat section", centre * d / u_c);
                        assert!(db > 0.0, "radius {radius} blow {blow}: dropped band {i} must carry its neighbours' skirt, {db} dB");
                        worst_over_db = worst_over_db.max(db);
                    }
                }
            }
        }
        // Measured 12.6 dB at the worst of these cases (a 30 Pa blow); the module doc quotes it.
        assert!(worst_over_db < 15.0, "a dropped band carries its neighbours' skirt, {worst_over_db} dB over its target");
    }

    /// Gauntlet G1 and G2. Each driven third octave of the SUMMED output carries `K P` of the printed law to within 1 dB
    /// (measured with a Hann periodogram over the band's own edges, 2^19 samples), the third octaves below the lowest driven
    /// band carry only that section's skirt and fall away, and the bands the law does not drive stay at their skirt too.
    #[test]
    fn constriction_bank_delivers_k_p_in_each_driven_third_octave_and_nothing_below_the_first() {
        bank_delivers_k_p(CONSTRICTION_DT, 1usize << 19, 4096);
    }

    /// Gauntlet G1 and G2 at the nonlinear bore's gas step: the V2 loop draws the bank once per gas step, 512 kHz on the real
    /// cards (32 kHz output, 16 mechanics samples per output sample, one gas step each), where the 10 Hz sections are 1e-4 of a
    /// radian per step. Every driven third octave still carries `K P` and the skirts below the first still fall away.
    #[test]
    fn constriction_bank_delivers_k_p_at_the_nonlinear_bore_gas_step() {
        bank_delivers_k_p(1.0 / 512_000.0, 1usize << 21, 65_536);
    }

    fn bank_delivers_k_p(dt: f64, n: usize, segment: usize) {
        let (blow, rho) = (5000.0, 1.2);
        let mut source = ConstrictionNoise::new(ConstrictionNoiseCard { seed: 3, duct_radius_m: CUP_RADIUS }, dt).unwrap();
        let driven = source.driven_bands(blow, rho);
        source.record(1.0e-3);
        let xs: Vec<f64> = (0..n).map(|_| source.pressure_pa(blow, rho)).collect();
        let edge = 10f64.powf(0.05);
        let level_db = |centre: f64| 10.0 * (in_band_mean_square_in(&xs, centre / edge, centre * edge, dt, segment)).log10();
        let mut worst: f64 = 0.0;
        for &(_, centre, _, rms) in &driven {
            let delivered = level_db(centre) - 10.0 * (rms * rms).log10();
            assert!(delivered.abs() < 1.0, "{centre:.0} Hz delivers {delivered:+.2} dB against K P");
            worst = worst.max(delivered.abs());
        }
        let first = driven[0].0;
        let first_db = level_db(constriction_band_centre_hz(first));
        let below: Vec<f64> = (1..=3).map(|k| first_db - level_db(constriction_band_centre_hz(first - k))).collect();
        eprintln!("constriction bank at dt = 1/{:.0}: worst |delivered - K P| {worst:.3} dB over {} bands; {below:?} dB under the lowest driven band", 1.0 / dt, driven.len());
        // Measured here at 32 kHz: worst 0.236 dB over 12 bands, and 6.5, 13.3 and 16.9 dB under the lowest driven band (module doc).
        assert!(worst < 0.5,"worst deviation {worst} dB over {} bands", driven.len());
        assert!(below[0] > 3.0 && below[1] > below[0] + 3.0 && below[2] > below[1] + 2.0, "below the lowest driven band: {below:?} dB under it");
        let skirt = level_db(constriction_band_centre_hz(first - 1));
        assert!(skirt > first_db - 12.0, "the next band below carries the skirt, not silence: {skirt} against {first_db}");
    }

    /// Gauntlet G0/G3. No forward jet flow, no source (a planted flow makes the same source speak: the negatives are not
    /// vacuous), no source for a pressure that is not a drive, and every band's stream advances one white sample per call
    /// whether the source speaks or not; the bands' streams are different streams, the seed and kernel matter.
    #[test]
    fn constriction_noise_is_silent_without_a_forward_jet_and_keeps_one_white_sample_per_band_per_call() {
        let (blow, rho) = (5000.0, 1.2);
        let speaks = |flow: f64, blow: f64| {
            let mut s = constriction(5);
            s.record(flow);
            (0..4096).any(|_| s.pressure_pa(blow, rho) != 0.0)
        };
        assert!(speaks(1.0e-3, blow), "forward flow speaks");
        assert!(!speaks(-1.0e-3, blow), "reverse flow has no jet and no source");
        assert!(!speaks(0.0, blow), "no flow (a closed lip) has no jet");
        assert!(!speaks(1.0e-3, 0.0), "no blowing pressure, no drop to make noise from");
        let (mut open, mut shut) = (constriction(5), constriction(5));
        open.record(1.0e-3);
        shut.record(0.0);
        for _ in 0..50 {
            open.pressure_pa(blow, rho);
            shut.pressure_pa(blow, rho);
        }
        for (a, b) in open.bands.iter().zip(&shut.bands) {
            assert_eq!(a.filter.white.index(), b.filter.white.index(), "one white sample per call, source speaking or not");
            assert!(a.filter.white.index() > 0);
        }
        let run = |seed| {
            let mut s = constriction(seed);
            s.record(1.0e-3);
            (0..256).map(|_| s.pressure_pa(blow, rho).to_bits()).collect::<Vec<u64>>()
        };
        assert_eq!(run(7), run(7));
        assert_ne!(run(7), run(8));
        let tile = |t| {
            let mut g = ButterworthBandGaussian::new_on_tile(1, CONSTRICTION_NOISE_KERNEL, t);
            (0..16).map(|_| g.step(900.0, 1100.0, CONSTRICTION_DT).to_bits()).collect::<Vec<u64>>()
        };
        assert_ne!(tile(0), tile(1), "each band draws its own stream");
        let flue = |g: &mut ButterworthBandGaussian| (0..16).map(|_| g.step(900.0, 1100.0, CONSTRICTION_DT).to_bits()).collect::<Vec<u64>>();
        assert_eq!(flue(&mut ButterworthBandGaussian::new(9, FLUE_JET_NOISE_KERNEL)), flue(&mut ButterworthBandGaussian::new_on_tile(9, FLUE_JET_NOISE_KERNEL, 0)), "tile 0 is the flue's own stream");
        for other in [GLOTTAL_NOISE_KERNEL, GLOTTAL_JET_NOISE_KERNEL, FLUE_JET_NOISE_KERNEL, LIP_JET_NOISE_KERNEL] {
            assert_ne!(CONSTRICTION_NOISE_KERNEL, other, "the constriction noise stream is its own");
        }
    }

    /// The supraglottal form (MB 15368, 15828). `sigma` enters `d = pi r (1 - sigma) / 2` as printed, `K` is the trend at
    /// `St = f d / U_c`, the target is `K dp`, and no band at or above `f_c = 100 / r` is driven. At `sigma = 0` with the lip's
    /// own speed the driven set is the lip's bit for bit (`(pi r) / 2` and `(pi / 2) r` round alike: halving is exact).
    /// Unusable inputs drive nothing. The source is silent without a forward flow, keeps one white sample per band per call
    /// and draws the "fric" streams, so it is not the lip's noise on the same seed.
    #[test]
    fn fricative_form_puts_sigma_in_d_and_draws_its_own_streams() {
        // DVTD s1-11 /s/, level cut, ruled (C): A_k 0.1340 cm^2 opening into A_j 3.0602 cm^2; the rig's printed 0.5 W flow.
        let (a_k, a_j, rho, flow) = (0.1340e-4, 3.0602e-4, 1.1886, 5.1185e-4);
        let r = (a_j / core::f64::consts::PI).sqrt();
        let sigma = a_k / a_j;
        let u_c = flow / a_k;
        let dp = 0.5 * rho * u_c * u_c * (1.0 - sigma) * (1.0 - sigma);
        let dt = 1.0 / 40_000.0;
        let card = ConstrictionNoiseCard { seed: 5, duct_radius_m: r };
        let fric = ConstrictionNoise::new_fricative(card, dt).unwrap();
        let driven = fric.driven_bands_jet(dp, u_c, sigma);
        assert!(driven.len() > 3, "the /s/ jet drives bands: {driven:?}");
        let d = core::f64::consts::PI * r * (1.0 - sigma) / 2.0;
        for &(index, centre, k, target) in &driven {
            assert!(centre < 100.0 / r, "band {index} at {centre} Hz is not below f_c");
            assert_eq!(Some(k), constriction_k(centre * d / u_c), "band {index}");
            assert_eq!(target.to_bits(), (k * dp).to_bits(), "band {index}");
        }
        let lip = ConstrictionNoise::new(card, dt).unwrap();
        let lip_speed = det::sqrt(2.0 * dp / rho);
        assert_eq!(fric.driven_bands_jet(dp, lip_speed, 0.0), lip.driven_bands(dp, rho), "sigma 0 is the lip's set");
        for (dp, u, s) in [(0.0, u_c, sigma), (dp, 0.0, sigma), (dp, u_c, 1.0), (dp, u_c, -0.1), (dp, f64::NAN, sigma), (f64::INFINITY, u_c, sigma)] {
            assert!(fric.driven_bands_jet(dp, u, s).is_empty(), "({dp}, {u}, {s}) drives nothing");
        }
        let speaking = |seed, flow: f64| {
            let mut s = ConstrictionNoise::new_fricative(ConstrictionNoiseCard { seed, duct_radius_m: r }, dt).unwrap();
            s.record(flow);
            let xs: Vec<u64> = (0..512).map(|_| s.pressure_pa_jet(dp, u_c, sigma).to_bits()).collect();
            (xs, s.bands.iter().map(|b| b.filter.white.index()).collect::<Vec<_>>())
        };
        let (spoken, spoken_index) = speaking(5, flow);
        let (silent, silent_index) = speaking(5, 0.0);
        assert!(spoken.iter().any(|&x| x != 0), "a forward flow speaks");
        assert!(silent.iter().all(|&x| f64::from_bits(x) == 0.0), "no forward flow, no jet, no source");
        assert_eq!(spoken_index, silent_index, "one white sample per band per call, speaking or not");
        assert_eq!(spoken, speaking(5, flow).0, "one seed, one noise");
        assert_ne!(spoken, speaking(6, flow).0, "another seed, another noise");
        let mut lip_s = ConstrictionNoise::new(card, dt).unwrap();
        let mut fric_s = ConstrictionNoise::new_fricative(card, dt).unwrap();
        lip_s.record(flow);
        fric_s.record(flow);
        let lip_xs: Vec<u64> = (0..256).map(|_| lip_s.pressure_pa(dp, rho).to_bits()).collect();
        let fric_xs: Vec<u64> = (0..256).map(|_| fric_s.pressure_pa_jet(dp, lip_speed, 0.0).to_bits()).collect();
        assert_ne!(lip_xs, fric_xs, "the fricative streams are not the lip's on the same seed");
        for other in [GLOTTAL_NOISE_KERNEL, GLOTTAL_JET_NOISE_KERNEL, FLUE_JET_NOISE_KERNEL, LIP_JET_NOISE_KERNEL, CONSTRICTION_NOISE_KERNEL] {
            assert_ne!(FRICATIVE_NOISE_KERNEL, other, "the fricative stream is its own");
        }
    }

    /// The duct radius per call (MB 16735 piece 2, a moving tract): at the card's own radius the radius form is the card
    /// form bit for bit, sample by sample; at another radius it drives exactly the bands a source built on that radius
    /// drives, on the same streams; an unusable radius drives nothing and stays silent, one white sample per band per call.
    #[test]
    fn fricative_form_takes_the_present_shapes_duct_radius() {
        let (a_k, a_j, rho, flow) = (0.1340e-4, 3.0602e-4, 1.1886, 5.1185e-4);
        let r = (a_j / core::f64::consts::PI).sqrt();
        let (sigma, u_c) = (a_k / a_j, flow / a_k);
        let dp = 0.5 * rho * u_c * u_c * (1.0 - sigma) * (1.0 - sigma);
        let dt = 1.0 / 40_000.0;
        let on = |radius: f64| ConstrictionNoise::new_fricative(ConstrictionNoiseCard { seed: 5, duct_radius_m: radius }, dt).unwrap();
        let (mut card_form, mut radius_form) = (on(r), on(r));
        card_form.record(flow);
        radius_form.record(flow);
        for _ in 0..512 {
            assert_eq!(
                card_form.pressure_pa_jet(dp, u_c, sigma).to_bits(),
                radius_form.pressure_pa_jet_in(dp, u_c, sigma, r).to_bits(),
                "the card's radius: the card form"
            );
        }
        let wide = 1.5 * r;
        assert_eq!(on(r).driven_bands_jet_in(dp, u_c, sigma, wide), on(wide).driven_bands_jet(dp, u_c, sigma));
        assert_ne!(on(r).driven_bands_jet_in(dp, u_c, sigma, wide), on(r).driven_bands_jet(dp, u_c, sigma));
        let (mut built, mut moved) = (on(wide), on(r));
        built.record(flow);
        moved.record(flow);
        for _ in 0..512 {
            assert_eq!(
                built.pressure_pa_jet(dp, u_c, sigma).to_bits(),
                moved.pressure_pa_jet_in(dp, u_c, sigma, wide).to_bits(),
                "another radius: the source built on it, on the same streams"
            );
        }
        let mut bad = on(r);
        bad.record(flow);
        for radius in [0.0, -r, f64::NAN, f64::INFINITY] {
            assert!(bad.driven_bands_jet_in(dp, u_c, sigma, radius).is_empty(), "radius {radius}");
            assert_eq!(bad.pressure_pa_jet_in(dp, u_c, sigma, radius), 0.0, "radius {radius}");
        }
    }

    /// The Stevens form (MB 17504, 17645), test 1 of 4: at the caption's own anchor, 420 cm^3/s through a 0.32 cm circle, the
    /// level is the printed table point plus the anchor's own excess over the printed 212 dB (`20 log10(420^3 A^-2.5) - 212`,
    /// 0.13 dB), at every table point and on the `(ln f, dB)` line between two; and a 300-Hz band at the table's 1 kHz carries
    /// the printed band level, within the curve's own slope across it.
    #[test]
    fn stevens_form_reproduces_the_printed_curve_at_its_anchor() {
        let (u, a) = (420.0e-6, core::f64::consts::PI * 0.16e-2 * 0.16e-2);
        let excess = 20.0 * (3.0 * 420.0f64.log10() - 2.5 * (a * 1.0e4).log10()) - 212.0;
        assert!((excess - 0.13).abs() < 0.01, "the anchor's own excess over the printed 212 dB: {excess}");
        let curve = &turbulence_preset().stevens_shadle_upper;
        for &(f, db) in curve {
            let level = stevens_shadle_level_db(f, u, a).expect("on the printed curve");
            assert!((level - db - excess).abs() < 1.0e-9, "{f} Hz: {level} against {db} + {excess}");
        }
        let (p0, p1) = (curve[6], curve[7]);
        let mid = (p0.0 * p1.0).sqrt();
        let level = stevens_shadle_level_db(mid, u, a).expect("on the printed curve");
        assert!((level - (0.5 * (p0.1 + p1.1) + excess)).abs() < 1.0e-9, "the (ln f, dB) line between two table points");
        let band = stevens_shadle_band_power_pa2(850.0, 1150.0, u, a);
        let printed = 0.01 * 10f64.powf((33.19 + excess) / 10.0);
        let off_db = 10.0 * (band / printed).log10();
        assert!(off_db.abs() < 0.2, "a 300-Hz band at 1 kHz carries the printed band level: {off_db} dB off");
    }

    /// The Stevens form, test 2 of 4: the caption's rule as printed, `U^3` and `A^-2.5`: twice the flow raises every level by
    /// `60 log10 2` dB and a band's power 64 times; twice the area lowers every level by `50 log10 2` dB.
    #[test]
    fn stevens_form_scales_as_u_cubed_and_a_to_the_minus_two_and_a_half() {
        let (u, a) = (5.622e-4, 1.340_011e-5);
        for f in [550.0, 777.0, 1000.0, 3333.0, 6310.0, 10_000.0] {
            let base = stevens_shadle_level_db(f, u, a).expect("on the printed curve");
            let du = stevens_shadle_level_db(f, 2.0 * u, a).expect("on the printed curve") - base;
            let da = stevens_shadle_level_db(f, u, 2.0 * a).expect("on the printed curve") - base;
            assert!((du - 60.0 * 2f64.log10()).abs() < 1.0e-9, "{f} Hz: twice the flow gives {du} dB");
            assert!((da + 50.0 * 2f64.log10()).abs() < 1.0e-9, "{f} Hz: twice the area gives {da} dB");
        }
        let ratio = stevens_shadle_band_power_pa2(4467.0, 5623.0, 2.0 * u, a) / stevens_shadle_band_power_pa2(4467.0, 5623.0, u, a);
        assert!((ratio - 64.0).abs() < 64.0e-9, "a band's power at twice the flow: {ratio}");
    }

    /// The Stevens form, test 3 of 4: no source off the printed curve (below 550 Hz, above 10 kHz), none without a usable flow
    /// or area, none while the recorded flow is not forward; a band partly on the curve carries only that part; and every
    /// band's stream advances one white sample per call whether the source speaks or not.
    #[test]
    fn stevens_form_is_silent_off_the_curve_and_without_flow() {
        let (u, a) = (5.622e-4, 1.340_011e-5);
        for f in [10.0, 549.9, 10_000.1, 20_000.0, f64::NAN] {
            assert!(stevens_shadle_level_db(f, u, a).is_none(), "{f} Hz is off the printed curve");
        }
        for (uu, aa) in [(0.0, a), (-u, a), (f64::NAN, a), (u, 0.0), (u, f64::INFINITY)] {
            assert!(stevens_shadle_level_db(1000.0, uu, aa).is_none(), "flow {uu}, area {aa}");
            assert_eq!(stevens_shadle_band_power_pa2(900.0, 1100.0, uu, aa), 0.0, "flow {uu}, area {aa}");
        }
        assert_eq!(stevens_shadle_band_power_pa2(100.0, 549.0, u, a), 0.0, "below the printed curve");
        assert_eq!(stevens_shadle_band_power_pa2(10_001.0, 20_000.0, u, a), 0.0, "above the printed curve");
        let part = stevens_shadle_band_power_pa2(447.0, 562.0, u, a);
        let on_curve = stevens_shadle_band_power_pa2(550.0, 562.0, u, a);
        assert!(part > 0.0 && (part - on_curve).abs() <= 1.0e-12 * part, "only the part on the curve: {part} vs {on_curve}");
        let card = ConstrictionNoiseCard { seed: 5, duct_radius_m: (3.0602e-4 / core::f64::consts::PI).sqrt() };
        let source = ConstrictionNoise::new_fricative(card, 1.0 / 40_000.0).unwrap();
        let tube = *SHADLE_TUBE_AREA_M2; // the source in the printed tube: the duct-area factor is 1 (MB 18252)
        let driven = source.driven_bands_stevens(u, a, tube);
        assert!(!driven.is_empty(), "the rig's flow drives the printed span");
        assert!(driven.iter().all(|d| d.1 > 400.0 && d.1 < 12_000.0 && d.2 == 0.0 && d.3 > 0.0), "{driven:?}");
        assert!(source.driven_bands_stevens(0.0, a, tube).is_empty() && source.driven_bands_stevens(u, f64::NAN, tube).is_empty());
        let (mut open, mut shut, mut unusable) = (source.clone(), source.clone(), source);
        open.record(u);
        shut.record(0.0);
        unusable.record(u);
        let mut spoke = false;
        for _ in 0..256 {
            spoke |= open.pressure_pa_stevens(u, a, tube) != 0.0;
            assert_eq!(shut.pressure_pa_stevens(u, a, tube), 0.0, "no forward flow, no source");
            assert_eq!(unusable.pressure_pa_stevens(0.0, a, tube), 0.0, "no usable flow, no source");
        }
        assert!(spoke, "forward flow speaks");
        for ((x, y), z) in open.bands.iter().zip(&shut.bands).zip(&unusable.bands) {
            assert_eq!(x.filter.white.index(), z.filter.white.index(), "one white sample per call, source speaking or not");
            assert_eq!(x.filter.white.index(), y.filter.white.index(), "one white sample per call, source speaking or not");
            assert!(x.filter.white.index() > 0);
        }
    }

    /// The Stevens form's duct-area factor (MB 18252; Shadle 1985, eq. 3.3, p. 67, and p. 109): exactly 1 in the printed tube
    /// (2.54 cm across, 5.067 cm^2), so a source there is the printed source bit for bit; inversely proportional to the duct's
    /// area elsewhere: +14.420 dB at the s1-11 rig's obstacle section m = 90 (9.633136027e-05 m^2, the card's section row;
    /// Stevens' rounded 5.0 cm^2 would give 14.30 dB), twice the pressure at half the tube's area; none for an unusable area.
    #[test]
    fn stevens_form_carries_shadles_duct_area_factor() {
        let tube = *SHADLE_TUBE_AREA_M2;
        assert_eq!(shadle_duct_area_factor(tube), Some(1.0));
        let tube_cm2 = tube * 1.0e4;
        assert!((tube_cm2 - 5.067).abs() < 1.0e-3, "the 2.54 cm tube: {tube_cm2} cm^2");
        let at_teeth = 20.0 * shadle_duct_area_factor(9.633_136_027e-5).expect("a usable area").log10();
        assert!((at_teeth - 14.420).abs() < 5.0e-4, "s1-11's obstacle section m = 90: {at_teeth} dB");
        for bad in [0.0, -1.0e-4, f64::NAN, f64::INFINITY] {
            assert_eq!(shadle_duct_area_factor(bad), None, "area {bad}");
        }
        let (u, a) = (5.622e-4, 1.340_011e-5);
        let card = ConstrictionNoiseCard { seed: 5, duct_radius_m: (3.0602e-4 / core::f64::consts::PI).sqrt() };
        let source = ConstrictionNoise::new_fricative(card, 1.0 / 40_000.0).unwrap();
        let in_tube = source.driven_bands_stevens(u, a, tube);
        let edge = det::pow(10.0, 0.05);
        assert!(!in_tube.is_empty());
        for d in &in_tube {
            let printed = det::sqrt(stevens_shadle_band_power_pa2(d.1 / edge, d.1 * edge, u, a));
            assert_eq!(d.3.to_bits(), printed.to_bits(), "in the tube, the printed source bit for bit at {} Hz", d.1);
        }
        let half = source.driven_bands_stevens(u, a, 0.5 * tube);
        assert_eq!(half.len(), in_tube.len());
        for (t, h) in in_tube.iter().zip(&half) {
            assert_eq!((t.0, t.1.to_bits()), (h.0, h.1.to_bits()));
            assert!((h.3 / t.3 - 2.0).abs() < 1.0e-12, "half the tube's area: {} times the pressure at {} Hz", h.3 / t.3, t.1);
        }
        assert!(source.driven_bands_stevens(u, a, 0.0).is_empty() && source.driven_bands_stevens(u, a, f64::NAN).is_empty());
        let (mut wide, mut narrow, mut unusable) = (source.clone(), source.clone(), source);
        wide.record(u);
        narrow.record(u);
        unusable.record(u);
        let _ = wide.pressure_pa_stevens(u, a, tube);
        let _ = narrow.pressure_pa_stevens(u, a, 0.5 * tube);
        assert!(wide.amplitude_pa.iter().any(|&x| x > 0.0));
        for (w, n) in wide.amplitude_pa.iter().zip(&narrow.amplitude_pa) {
            assert!((n - 2.0 * w).abs() <= 1.0e-12 * n.abs(), "the series pressure's band amplitudes: {n} against twice {w}");
        }
        for _ in 0..256 {
            assert_eq!(unusable.pressure_pa_stevens(u, a, f64::NAN), 0.0, "no usable duct area, no source");
        }
        for ((x, y), z) in wide.bands.iter().zip(&narrow.bands).zip(&unusable.bands) {
            assert_eq!(x.filter.white.index(), y.filter.white.index(), "the same streams, one white sample per call");
            assert!(z.filter.white.index() > x.filter.white.index(), "an unusable area still advances every stream");
        }
    }

    #[test]
    fn scaled_stevens_matches_exact_gram_solve_and_scaled_jet_tracks_dp_linearly() {
        let card = ConstrictionNoiseCard { seed: 42, duct_radius_m: 0.009_014 };
        let dt = 1.0 / 48_000.0;
        let a_cup = core::f64::consts::PI * card.duct_radius_m * card.duct_radius_m;
        let u = 2.8e-4;
        let a_lip = 6.0e-6;
        let mut exact = ConstrictionNoise::new(card, dt).unwrap();
        let mut fast = ConstrictionNoise::new(card, dt).unwrap();
        exact.record(u);
        fast.record(u);
        for _ in 0..64 {
            let e = exact.pressure_pa_stevens(u, a_lip, a_cup);
            let f = fast.pressure_pa_stevens_scaled(u, a_lip, a_cup);
            assert!((e - f).abs() <= 1.0e-11 * e.abs().max(1.0), "stevens exact={e} vs fast={f}");
        }
        // Stevens-Shadle spectrum rolls off ~12 dB in third-octave band RMS and ~21 dB in
        // power spectral density (Pa^2/Hz, dividing by proportional bandwidth ~ f_c) from 1 kHz
        // to 8 kHz (fixing the flat Oldham plateau).
        let bands = exact.driven_bands_stevens(u, a_lip, a_cup);
        let b_1k = bands.iter().min_by(|a, b| (a.1 - 1000.0).abs().total_cmp(&(b.1 - 1000.0).abs())).unwrap();
        let b_8k = bands.iter().min_by(|a, b| (a.1 - 8000.0).abs().total_cmp(&(b.1 - 8000.0).abs())).unwrap();
        let (f_1k, p_1k) = (b_1k.1, b_1k.3);
        let (f_8k, p_8k) = (b_8k.1, b_8k.3);
        let band_drop_db = 20.0 * det::ln(p_1k / p_8k) / core::f64::consts::LN_10;
        let psd_drop_db = 10.0 * det::ln((p_1k * p_1k / f_1k) / (p_8k * p_8k / f_8k)) / core::f64::consts::LN_10;
        assert!(band_drop_db > 10.0, "expected > 10 dB third-octave rolloff: {band_drop_db:.2} dB (p_1k={p_1k}, p_8k={p_8k})");
        assert!(psd_drop_db > 20.0, "expected > 20 dB PSD rolloff: {psd_drop_db:.2} dB (f_1k={f_1k}, f_8k={f_8k})");

        // Instantaneous Oldham scales exactly linearly with dp at fixed jet speed & sigma, and silences at closure.
        let mut j1 = ConstrictionNoise::new(card, dt).unwrap();
        let mut j2 = ConstrictionNoise::new(card, dt).unwrap();
        j1.record(u);
        j2.record(u);
        let sigma = a_lip / a_cup;
        for _ in 0..64 {
            let s1 = j1.pressure_pa_jet_scaled(1000.0, 45.0, sigma);
            let s2 = j2.pressure_pa_jet_scaled(4000.0, 45.0, sigma);
            assert!((s2 - 4.0 * s1).abs() <= 1.0e-12 * s2.abs().max(1.0), "s1={s1}, s2={s2}");
        }
        j1.record(0.0);
        assert_eq!(j1.pressure_pa_jet_scaled(4000.0, 45.0, sigma), 0.0);
        assert_eq!(fast.pressure_pa_stevens_scaled(0.0, 0.0, a_cup), 0.0);
    }
}
