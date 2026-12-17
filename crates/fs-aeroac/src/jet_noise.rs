//! Deterministic player-channel inspiration / breath noise generator
//! (bead `frankensim-brass-realism-qbn7x.5` deliverable 3).
//!
//! # Player-Channel / Audition-Only Boundary (Operating Rule 2)
//! This module synthesizes **upstream player inspiration noise** during
//! inter-phrase breath windows emitted by `data/instruments/descriptions/brass_phrase.py`
//! (`sidecar["breaths"]`). Outputs are tagged `player_channel = true` and
//! `audition_only = true` and MUST remain strictly separate from graded
//! steady-note anechoic instrument pressure in `data/instruments/grade-ledger.jsonl`.

#![allow(missing_docs)]

use core::f64::consts::TAU;
use fs_math::det;

/// Maximum admitted sample rate [Hz] (RULE 1.1 memory bound).
pub const MAX_SAMPLE_RATE_HZ: u32 = 384_000;

/// Fail-closed validation error for [`PlayerBreathNoise`] and [`BreathWindow`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BreathNoiseError {
    pub detail: String,
}

impl BreathNoiseError {
    fn new(detail: impl Into<String>) -> Self {
        Self { detail: detail.into() }
    }
}

impl core::fmt::Display for BreathNoiseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for BreathNoiseError {}

/// One inter-phrase inspiration window (`[start_s, end_s)`), matching
/// `frankensim.brass-phrase-sidecar.v1` `breaths[]` rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BreathWindow {
    pub start_s: f64,
    pub end_s: f64,
    /// Peak inhalation volume flow `U_inhale` [m^3/s] (typical brass player: `1.0e-3 .. 3.5e-3` m^3/s).
    pub peak_flow_m3_s: f64,
}

impl BreathWindow {
    pub fn validate(&self) -> Result<(), BreathNoiseError> {
        if !(self.start_s.is_finite() && self.end_s.is_finite() && self.start_s >= 0.0 && self.end_s > self.start_s) {
            return Err(BreathNoiseError::new("breath window requires 0 <= start_s < end_s"));
        }
        if !(self.peak_flow_m3_s.is_finite() && self.peak_flow_m3_s >= 0.0) {
            return Err(BreathNoiseError::new("peak_flow_m3_s must be finite non-negative"));
        }
        Ok(())
    }

    /// Smooth C¹ asymmetric sinusoidal-power inhalation flow `U_inhale(t)` [m^3/s]
    /// (faster rise into open oral aperture, gentle deceleration into embouchure set;
    /// identically `0.0` outside `(start_s, end_s)`).
    #[must_use]
    pub fn flow_at(&self, t_s: f64) -> f64 {
        if t_s <= self.start_s || t_s >= self.end_s || self.peak_flow_m3_s <= 0.0 {
            return 0.0;
        }
        let u = (t_s - self.start_s) / (self.end_s - self.start_s);
        let env = det::sin(core::f64::consts::PI * det::pow(u, 0.72));
        self.peak_flow_m3_s * env * env
    }
}

/// Physical oral/glottal airway inspiration noise parameters (authored-estimate scales).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BreathNoiseSpec {
    /// Effective oral/lip-corner inhale constriction area [m^2] (e.g. `1.2e-4` = 1.2 cm^2).
    pub airway_area_m2: f64,
    /// Air density [kg/m^3] (e.g. `1.204` at 293.15 K).
    pub rho_kg_m3: f64,
    /// Dimensionless dipole pressure coupling fraction `xi >= 0` (`p_rms ~ xi * 0.5 * rho * u_jet^2`).
    pub dipole_fraction: f64,
    /// Upper turbulent airway low-pass cutoff scale `St_hi` (dimensionless, typically `~0.35`).
    pub strouhal_hi: f64,
    /// Ratio of lower high-pass cutoff to upper cutoff in `(0, 1)`.
    pub band_ratio: f64,
}

impl BreathNoiseSpec {
    /// Nominal authored-estimate human brass inspiration scale (separated player-channel audio).
    #[must_use]
    pub const fn nominal_brass_inhale() -> Self {
        Self {
            airway_area_m2: 1.2e-4,
            rho_kg_m3: 1.204,
            dipole_fraction: 8.0e-4,
            strouhal_hi: 0.35,
            band_ratio: 0.22,
        }
    }

    pub fn validate(&self) -> Result<(), BreathNoiseError> {
        if !(self.airway_area_m2.is_finite() && self.airway_area_m2 > 0.0) {
            return Err(BreathNoiseError::new("airway_area_m2 must be positive finite"));
        }
        if !(self.rho_kg_m3.is_finite() && self.rho_kg_m3 > 0.0) {
            return Err(BreathNoiseError::new("rho_kg_m3 must be positive finite"));
        }
        if !(self.dipole_fraction.is_finite() && self.dipole_fraction >= 0.0) {
            return Err(BreathNoiseError::new("dipole_fraction must be finite non-negative"));
        }
        if !(self.strouhal_hi.is_finite() && self.strouhal_hi > 0.0) {
            return Err(BreathNoiseError::new("strouhal_hi must be positive finite"));
        }
        if !(self.band_ratio.is_finite() && self.band_ratio > 0.0 && self.band_ratio < 1.0) {
            return Err(BreathNoiseError::new("band_ratio must be in (0, 1)"));
        }
        Ok(())
    }
}

/// Provenance receipt ensuring inspiration noise is never confused with graded bore radiation.
#[derive(Debug, Clone, PartialEq)]
pub struct BreathReceipt {
    pub player_channel: bool,
    pub audition_only: bool,
    pub sample_rate_hz: u32,
    pub seed: u64,
    pub window_count: usize,
    pub peak_pressure_pa: f64,
    pub provenance: String,
}

/// Stateful deterministic SplitMix64 + band-passed player inspiration noise generator.
#[derive(Debug, Clone)]
pub struct PlayerBreathNoise {
    spec: BreathNoiseSpec,
    state: u64,
    lp: f64,
    hp: f64,
    prev_in: f64,
}

impl PlayerBreathNoise {
    pub fn new(spec: BreathNoiseSpec, seed: u64) -> Result<Self, BreathNoiseError> {
        spec.validate()?;
        Ok(Self {
            spec,
            state: seed ^ 0xA076_1D64_78BD_642F,
            lp: 0.0,
            hp: 0.0,
            prev_in: 0.0,
        })
    }

    fn next_normal(&mut self) -> f64 {
        let mut next_u = || {
            self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64))
        };
        let u1 = (1.0 - next_u()).max(1e-15);
        let u2 = next_u();
        det::sqrt(-2.0 * det::ln(u1)) * det::cos(TAU * u2)
    }

    /// Advance one sample of player-channel inspiration pressure [Pa] for unsigned `inhale_flow_m3_s >= 0`.
    /// Returns exact `0.0` when `inhale_flow_m3_s == 0.0` (clearing filter tail cleanly between breaths).
    pub fn step(&mut self, inhale_flow_m3_s: f64, dt_s: f64) -> Result<f64, BreathNoiseError> {
        if !(inhale_flow_m3_s.is_finite() && inhale_flow_m3_s >= 0.0) {
            return Err(BreathNoiseError::new("inhale_flow_m3_s must be finite non-negative"));
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(BreathNoiseError::new("dt_s must be positive finite"));
        }
        if inhale_flow_m3_s == 0.0 || self.spec.dipole_fraction == 0.0 {
            self.lp = 0.0;
            self.hp = 0.0;
            self.prev_in = 0.0;
            return Ok(0.0);
        }
        let u_jet = inhale_flow_m3_s / self.spec.airway_area_m2;
        let d_eq = 2.0 * det::sqrt(self.spec.airway_area_m2 / core::f64::consts::PI);
        let nyq = 0.45 / dt_s;
        let f_lo = 250.0_f64.min(nyq);
        let fc = (self.spec.strouhal_hi * u_jet / d_eq).clamp(f_lo, nyq);
        let alpha_lp = 1.0 - det::exp(-TAU * fc * dt_s);
        let alpha_hp = det::exp(-TAU * (fc * self.spec.band_ratio).min(nyq) * dt_s);
        let w = self.next_normal();
        let hp_next = alpha_hp * (self.hp + w - self.prev_in);
        self.prev_in = w;
        self.hp = hp_next;
        self.lp += alpha_lp * (hp_next - self.lp);
        let dyn_pa = 0.5 * self.spec.rho_kg_m3 * u_jet * u_jet;
        Ok(self.spec.dipole_fraction * dyn_pa * self.lp)
    }

    /// Render a complete player-channel inspiration stem over `sample_count` samples for `windows`.
    pub fn render_windows(
        spec: BreathNoiseSpec,
        windows: &[BreathWindow],
        sample_rate_hz: u32,
        sample_count: usize,
        seed: u64,
    ) -> Result<(Vec<f64>, BreathReceipt), BreathNoiseError> {
        if sample_rate_hz == 0 || sample_rate_hz > MAX_SAMPLE_RATE_HZ {
            return Err(BreathNoiseError::new("invalid sample_rate_hz"));
        }
        for w in windows {
            w.validate()?;
        }
        let mut noise_gen = Self::new(spec, seed)?;
        let dt = 1.0 / f64::from(sample_rate_hz);
        let mut out = vec![0.0_f64; sample_count];
        let mut peak = 0.0_f64;
        for (i, slot) in out.iter_mut().enumerate() {
            let t = (i as f64) * dt;
            let mut flow = 0.0;
            for w in windows {
                let fw = w.flow_at(t);
                if fw > flow {
                    flow = fw;
                }
            }
            let p = noise_gen.step(flow, dt)?;
            *slot = p;
            peak = peak.max(p.abs());
        }
        Ok((
            out,
            BreathReceipt {
                player_channel: true,
                audition_only: true,
                sample_rate_hz,
                seed,
                window_count: windows.len(),
                peak_pressure_pa: peak,
                provenance: "authored-estimate player-channel inspiration noise (never for grading)".into(),
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn breath_noise_is_strictly_silent_outside_windows_and_deterministic() {
        let spec = BreathNoiseSpec::nominal_brass_inhale();
        let windows = [BreathWindow {
            start_s: 0.10,
            end_s: 0.35,
            peak_flow_m3_s: 2.2e-3,
        }];
        let (a, rec) = PlayerBreathNoise::render_windows(spec, &windows, 16_000, 8_000, 19).unwrap();
        let (b, _) = PlayerBreathNoise::render_windows(spec, &windows, 16_000, 8_000, 19).unwrap();
        assert_eq!(a, b);
        assert!(rec.player_channel && rec.audition_only);
        assert!(rec.peak_pressure_pa > 0.0 && rec.peak_pressure_pa.is_finite());
        // Outside [0.10, 0.35) s = [1600, 5600) samples -> exact zero.
        assert!(a[..1600].iter().all(|&v| v == 0.0));
        assert!(a[5600..].iter().all(|&v| v == 0.0));
        assert!(a[2000..5000].iter().any(|&v| v != 0.0));
    }

    #[test]
    fn breath_noise_scales_quadratically_with_flow_and_fails_closed() {
        let spec = BreathNoiseSpec::nominal_brass_inhale();
        let mut g1 = PlayerBreathNoise::new(spec, 7).unwrap();
        let mut g2 = PlayerBreathNoise::new(spec, 7).unwrap();
        let mut e1 = 0.0;
        let mut e2 = 0.0;
        for _ in 0..512 {
            let v1 = g1.step(1.0e-3, 1.0 / 48_000.0).unwrap();
            let v2 = g2.step(2.0e-3, 1.0 / 48_000.0).unwrap();
            e1 += v1 * v1;
            e2 += v2 * v2;
        }
        assert!(e2 > e1 * 8.0, "expected strong jet dynamic-pressure rise: e1={e1}, e2={e2}");
        assert!(g1.step(-1e-4, 1.0 / 48_000.0).is_err());
        assert!(g1.step(1e-3, 0.0).is_err());
        assert!(g1.step(1e-3, 1.0 / 400.0).unwrap().is_finite());
        assert!(BreathWindow { start_s: 0.5, end_s: 0.5, peak_flow_m3_s: 1e-3 }.validate().is_err());
    }
}
