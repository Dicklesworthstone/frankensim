//! Vocal-tract charts (music bead `frankensim-music-v8-root-3ez8g.8.1`):
//! the tract is `A(x, t)` — tongue and lips ARE the gesture, and the
//! formant structure of /u/ vs /a/ is entirely a property of the area
//! function. This module is the chart side: licensed area functions,
//! the static chart -> characteristic-line realization, yielding
//! tissue walls, and the TIME-VARYING morph at control rate with the
//! D17 carry lift.
//!
//! LICENSED DATA: [`TractChart::assaneo_a`] / [`TractChart::assaneo_u`]
//! transcribe Table 2 of Assaneo, Nichols & Trevisan 2011 (PLoS ONE
//! 6(12):e28317, CC-BY — "Average diameters and lengths for the
//! 10-tube vocal tract approximations", the authors' OWN
//! inverse-reconstructed shapes, no upstream data taint). Caveats
//! recorded: Spanish vowels; ACOUSTICALLY-INVERTED (not MRI) shapes
//! averaged over a solution family, so anatomically non-unique —
//! formant-valid by construction (the paper matched spectra to <= 5%),
//! which is exactly the register a formant fixture needs. The Story
//! 1996 MRI tables remain publisher-copyrighted (hunt recorded on the
//! bead); the Dresden CC0 mesh dataset is the named MRI-grade upgrade
//! vein.
//!
//! D22: fs-duct's TMM on the SAME chart is the FD oracle
//! ([`TractChart::tmm_formants`] — |Z_in| peaks from the glottis end);
//! the characteristic line PLAYS. BOUNDARY: no glottis here (the
//! sibling island bead composes one), no fricative jet. Frequency-domain side
//! branches use the generic duct graph through [`network`]; the playing
//! characteristic-line image remains a series tract (no time-domain network).

/// Chart-to-graph adapter; branch geometry and termination are explicit data.
pub mod network;

use crate::driving_point::{DrivingPointError, characteristic_line_dense};
use fs_duct::{Duct, Segment, Termination};
use fs_material::gas::GasState;
use fs_math::det;
use fs_phs::WallPin;
use fs_vfit::discretize::DelayedFilter;

/// One tract section (a short cylinder of the area chain).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TractSection {
    /// Cross-sectional area [m^2].
    pub area_m2: f64,
    /// Axial length [m].
    pub length_m: f64,
}

/// A validated, licensed area-function chart.
#[derive(Debug, Clone, PartialEq)]
pub struct TractChart {
    sections: Vec<TractSection>,
    source_id: String,
    license: String,
}

/// Typed refusals.
#[derive(Debug)]
pub enum TractError {
    /// Bad chart input, by name.
    Invalid {
        /// What.
        what: &'static str,
    },
    /// Realization refusal.
    Line(DrivingPointError),
    /// TMM refusal.
    Duct(fs_duct::DuctError),
}

impl From<DrivingPointError> for TractError {
    fn from(e: DrivingPointError) -> Self {
        TractError::Line(e)
    }
}
impl From<fs_duct::DuctError> for TractError {
    fn from(e: fs_duct::DuctError) -> Self {
        TractError::Duct(e)
    }
}

const ASSANEO_VOWELS_CARD: &str =
    include_str!("../../../data/instruments/descriptions/voice/assaneo-2011-vowels.preset.tsv");

struct AssaneoPreset {
    a_length_cm: f64,
    a_diameters_cm: [f64; 10],
    u_length_cm: f64,
    u_diameters_cm: [f64; 10],
}

fn assaneo_preset() -> &'static AssaneoPreset {
    static CARD: std::sync::OnceLock<AssaneoPreset> = std::sync::OnceLock::new();
    CARD.get_or_init(|| {
        let mut a = None;
        let mut u = None;
        for line in ASSANEO_VOWELS_CARD.lines().skip(2) {
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() == 7 && cols[0] == "vowel" {
                let nums: Vec<f64> = cols[2]
                    .split(',')
                    .map(|s| s.parse::<f64>().expect("valid Assaneo vowel number"))
                    .collect();
                assert_eq!(nums.len(), 11, "vowel row needs length + 10 diameters");
                let mut d = [0.0; 10];
                d.copy_from_slice(&nums[1..11]);
                match cols[1] {
                    "a" => a = Some((nums[0], d)),
                    "u" => u = Some((nums[0], d)),
                    _ => {}
                }
            }
        }
        let (a_length_cm, a_diameters_cm) = a.expect("missing vowel /a/ in assaneo-2011-vowels.preset.tsv");
        let (u_length_cm, u_diameters_cm) = u.expect("missing vowel /u/ in assaneo-2011-vowels.preset.tsv");
        AssaneoPreset {
            a_length_cm,
            a_diameters_cm,
            u_length_cm,
            u_diameters_cm,
        }
    })
}

fn assaneo_chart(diameters_cm: &[f64; 10], total_cm: f64, vowel: &str) -> TractChart {
    let dx = total_cm / 100.0 / 10.0;
    let sections = diameters_cm
        .iter()
        .map(|&d_cm| {
            let r = d_cm / 200.0;
            TractSection {
                area_m2: core::f64::consts::PI * r * r,
                length_m: dx,
            }
        })
        .collect();
    TractChart {
        sections,
        source_id: format!(
            "assaneo-2011-plos-pone-0028317/table2/{vowel} (CC-BY; Spanish; \
             acoustically-inverted 10-tube, formant-valid register)"
        ),
        license: "CC-BY-4.0".to_string(),
    }
}

impl TractChart {
    /// Admit a chart; unlicensed data refuses (licensing-first).
    ///
    /// # Errors
    /// [`TractError::Invalid`] on empty sections, non-positive
    /// area/length, or a missing/unknown license.
    pub fn try_new(
        sections: Vec<TractSection>,
        source_id: &str,
        license: &str,
    ) -> Result<Self, TractError> {
        if sections.is_empty() {
            return Err(TractError::Invalid {
                what: "a chart needs at least one section",
            });
        }
        for s in &sections {
            if !(s.area_m2.is_finite() && s.area_m2 > 0.0) {
                return Err(TractError::Invalid {
                    what: "section areas must be positive",
                });
            }
            if !(s.length_m.is_finite() && s.length_m > 0.0) {
                return Err(TractError::Invalid {
                    what: "section lengths must be positive",
                });
            }
        }
        if source_id.trim().is_empty() {
            return Err(TractError::Invalid {
                what: "source identity must be recorded",
            });
        }
        if license.trim().is_empty() || license.eq_ignore_ascii_case("unknown") {
            return Err(TractError::Invalid {
                what: "unlicensed data refuses (licensing-first)",
            });
        }
        Ok(Self {
            sections,
            source_id: source_id.to_string(),
            license: license.to_string(),
        })
    }

    /// The licensed /a/ chart.
    #[must_use]
    pub fn assaneo_a() -> TractChart {
        let card = assaneo_preset();
        assaneo_chart(&card.a_diameters_cm, card.a_length_cm, "a")
    }

    /// The licensed /u/ chart.
    #[must_use]
    pub fn assaneo_u() -> TractChart {
        let card = assaneo_preset();
        assaneo_chart(&card.u_diameters_cm, card.u_length_cm, "u")
    }

    /// The sections.
    #[must_use]
    pub fn sections(&self) -> &[TractSection] {
        &self.sections
    }

    /// Source identity.
    #[must_use]
    pub fn source_id(&self) -> &str {
        &self.source_id
    }

    /// Licence of the data.
    #[must_use]
    pub fn license(&self) -> &str {
        &self.license
    }

    /// The shape `fraction` of the way from this chart to `target`, by [`TractVoice::morph_step`]'s law: log area
    /// interpolated, length linear. With equal section counts that law applies section by section, exactly as
    /// `morph_step` applies it. With unequal counts it is read at equal normalized distance from the glottis: both
    /// charts are put onto `n = max(n_self, n_target)` equal sections, each taking its chart's length-weighted mean
    /// area over its span, and every section of the result is `((1 - f) L_self + f L_target) / n` long. `fraction` 0
    /// and 1 return the two charts as written, with no resampling, so a movement starts and ends on the measured
    /// shapes.
    ///
    /// # Errors
    /// A fraction outside `[0, 1]`, by name.
    pub fn log_area_morph(&self, target: &TractChart, fraction: f64) -> Result<TractChart, TractError> {
        if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
            return Err(TractError::Invalid {
                what: "morph fraction must lie in [0, 1]",
            });
        }
        if fraction == 0.0 {
            return Ok(self.clone());
        }
        if fraction == 1.0 {
            return Ok(target.clone());
        }
        let blend = |a: f64, b: f64| det::exp((1.0 - fraction) * det::ln(a) + fraction * det::ln(b));
        let sections = if self.sections.len() == target.sections.len() {
            self.sections
                .iter()
                .zip(&target.sections)
                .map(|(a, b)| TractSection {
                    area_m2: blend(a.area_m2, b.area_m2),
                    length_m: (1.0 - fraction) * a.length_m + fraction * b.length_m,
                })
                .collect()
        } else {
            let n = self.sections.len().max(target.sections.len());
            let length = ((1.0 - fraction) * self.total_length_m() + fraction * target.total_length_m()) / n as f64;
            self.resampled_areas(n)
                .into_iter()
                .zip(target.resampled_areas(n))
                .map(|(a, b)| TractSection {
                    area_m2: blend(a, b),
                    length_m: length,
                })
                .collect()
        };
        let license = if self.license == target.license {
            self.license.clone()
        } else {
            format!("{}; {}", self.license, target.license)
        };
        Ok(TractChart {
            sections,
            source_id: format!(
                "log-area morph {fraction} of the way from ({}) to ({})",
                self.source_id, target.source_id
            ),
            license,
        })
    }

    fn total_length_m(&self) -> f64 {
        self.sections.iter().map(|s| s.length_m).sum()
    }

    /// The chart's areas on `n` equal spans of its own length, each the length-weighted mean of the sections it
    /// overlaps.
    fn resampled_areas(&self, n: usize) -> Vec<f64> {
        let total = self.total_length_m();
        let mut edges = Vec::with_capacity(self.sections.len() + 1);
        let mut at = 0.0;
        edges.push(0.0);
        for s in &self.sections {
            at += s.length_m;
            edges.push(at / total);
        }
        (0..n)
            .map(|k| {
                let (lo, hi) = (k as f64 / n as f64, (k + 1) as f64 / n as f64);
                let (mut weight, mut sum) = (0.0, 0.0);
                for (j, s) in self.sections.iter().enumerate() {
                    let w = edges[j + 1].min(hi) - edges[j].max(lo);
                    if w > 0.0 {
                        weight += w;
                        sum += w * s.area_m2;
                    }
                }
                sum / weight
            })
            .collect()
    }

    /// The duct (test-visible for oracle probes).
    #[must_use]
    pub fn to_duct_for_test(&self) -> Duct {
        self.to_duct()
    }

    pub(crate) fn to_duct(&self) -> Duct {
        Duct {
            segments: self
                .sections
                .iter()
                .map(|s| Segment::Cylinder {
                    radius: (s.area_m2 / core::f64::consts::PI).sqrt(),
                    length: s.length_m,
                })
                .collect(),
        }
    }

    /// The FD oracle (D22): the first `count` formants as |Z_in| peaks
    /// seen from the glottis end (a flow source at a near-closed
    /// glottis peaks the pressure response at the tract resonances),
    /// mouth ideally open, optional yielding wall.
    ///
    /// # Errors
    /// TMM refusals.
    pub fn tmm_formants(
        &self,
        gas: &GasState,
        wall: Option<&WallPin>,
        count: usize,
    ) -> Result<Vec<f64>, TractError> {
        self.tmm_formants_terminated(gas, wall, Termination::IdealOpen, count)
    }

    /// [`TractChart::tmm_formants`] under any mouth load, so the passive
    /// resonances can be read for the exact termination a render uses
    /// (for example the flanged-piston load, which lengthens the tract by its
    /// end correction).
    ///
    /// # Errors
    /// TMM refusals.
    pub fn tmm_formants_terminated(
        &self,
        gas: &GasState,
        wall: Option<&WallPin>,
        termination: Termination,
        count: usize,
    ) -> Result<Vec<f64>, TractError> {
        let duct = self.to_duct();
        Self::impedance_peaks(count, |omega| {
            Ok(fs_duct::input_impedance_wall(
                &duct,
                gas,
                omega,
                fs_duct::LossModel::Bessel,
                termination,
                wall,
            )?
            .impedance)
        })
    }

    /// [`TractChart::tmm_formants_terminated`] under a tabulated mouth load (for
    /// example the head's load at the lips), read on the same 2 Hz scan with
    /// the table's rows linearly interpolated as the table defines.
    ///
    /// # Errors
    /// TMM refusals, or a scan frequency outside the table.
    pub fn tmm_formants_tabulated(
        &self,
        gas: &GasState,
        wall: Option<&WallPin>,
        table: &fs_duct::TabulatedLoad,
        count: usize,
    ) -> Result<Vec<f64>, TractError> {
        let duct = self.to_duct();
        Self::impedance_peaks(count, |omega| {
            Ok(fs_duct::input_impedance_tabulated(&duct, gas, omega, fs_duct::LossModel::Bessel, table, wall)?
                .impedance)
        })
    }

    /// The first `count` peaks of `|Z_in|` on 80..4200 Hz in 2 Hz steps, each
    /// refined by a parabola through the log magnitudes around it.
    fn impedance_peaks(
        count: usize,
        mut impedance_at: impl FnMut(f64) -> Result<fs_math::c64::C64, TractError>,
    ) -> Result<Vec<f64>, TractError> {
        let mut formants = Vec::new();
        let mut prev2 = 0.0f64;
        let mut prev1 = 0.0f64;
        let mut f = 80.0f64;
        while f < 4200.0 && formants.len() < count {
            let omega = core::f64::consts::TAU * f;
            let z = impedance_at(omega)?;
            let mag = (z.re * z.re + z.im * z.im).sqrt();
            if prev1 > prev2 && prev1 > mag && prev2 > 0.0 {
                // Parabolic refine on the log magnitude.
                let (a, b, c) = (prev2.ln(), prev1.ln(), mag.ln());
                let denom = a - 2.0 * b + c;
                let shift = if denom.abs() > 1e-12 {
                    0.5 * (a - c) / denom
                } else {
                    0.0
                };
                formants.push(f - 2.0 + shift * 2.0);
            }
            prev2 = prev1;
            prev1 = mag;
            f += 2.0;
        }
        Ok(formants)
    }
}

/// The playing tract: a characteristic line rebuilt at control rate
/// with the carry lift, driven by a glottal-flow test excitation.
pub struct TractVoice {
    line: DelayedFilter,
    chart: TractChart,
    gas_density: f64,
    gas_sound_speed: f64,
    zc_flow: f64,
    rate: u32,
    p_minus: f64,
    wall: Option<WallPin>,
}

impl TractVoice {
    /// Realize a chart.
    ///
    /// # Errors
    /// Chart or line refusals.
    pub fn new(
        chart: TractChart,
        gas: &GasState,
        rate: u32,
        wall: Option<&WallPin>,
    ) -> Result<Self, TractError> {
        let area0 = chart.sections[0].area_m2;
        let zc_flow = gas.density * gas.sound_speed / area0;
        // WHY THE WALL MATTERS FOR THE REALIZATION ITSELF: with rigid
        // walls and an ideal mouth the tract's Q is unphysical (only
        // Bessel losses), and a fixed 85 ms (4096-tap) realization
        // time-aliased the ringing IR; the closed loop measured ACTIVE
        // (echo energy 5e132). The tissue wall gives formants their real
        // ~50-100 Hz bandwidths. The line is now sized by the convergence
        // ladder (DEF-02): it grows until tail and peaks converge, and a
        // converged line that is not passive on the 4x-oversampled grid
        // refuses instead of being clipped (a firing clip flattens the
        // tract shape, also measured).
        let line = characteristic_line_dense(
            &chart.to_duct(),
            gas,
            Termination::IdealOpen,
            rate,
            8192,
            // VOLUME-normalIZED characteristic impedance (rho c / S at
            // the input): input_impedance returns volume impedance, and
            // an area-free rho*c here compresses the whole tract shape
            // out of the reflectance (R ~ +1 flat; the loop measured a
            // bare-delay comb at 577 Hz instead of the 827 Hz formant).
            zc_flow,
            wall,
            None,
        )?;
        Ok(Self {
            line,
            chart,
            gas_density: gas.density,
            gas_sound_speed: gas.sound_speed,
            zc_flow,
            rate,
            p_minus: 0.0,
            wall: wall.copied(),
        })
    }

    /// Morph the tract toward `target` (log-area interpolation of the
    /// CURRENT chart by `fraction` in [0,1]) and rebuild the line with
    /// the D17 carry lift (the outgoing history replays into the new
    /// realization so the switch is click-free).
    ///
    /// # Errors
    /// Chart/line refusals; mismatched section counts.
    pub fn morph_step(
        &mut self,
        target: &TractChart,
        fraction: f64,
        gas: &GasState,
    ) -> Result<(), TractError> {
        if target.sections.len() != self.chart.sections.len() {
            return Err(TractError::Invalid {
                what: "morph requires matching section counts",
            });
        }
        if !(0.0..=1.0).contains(&fraction) || !fraction.is_finite() {
            return Err(TractError::Invalid {
                what: "morph fraction must lie in [0, 1]",
            });
        }
        let sections: Vec<TractSection> = self
            .chart
            .sections
            .iter()
            .zip(&target.sections)
            .map(|(a, b)| TractSection {
                area_m2: det::exp(
                    (1.0 - fraction) * det::ln(a.area_m2) + fraction * det::ln(b.area_m2),
                ),
                length_m: (1.0 - fraction) * a.length_m + fraction * b.length_m,
            })
            .collect();
        let chart = TractChart {
            sections,
            source_id: format!("morph({} -> {})", self.chart.source_id, target.source_id),
            license: self.chart.license.clone(),
        };
        let gas_state = gas;
        let history = self.line.history();
        // Same convergence ladder and passivity refusal as `new`.
        let line = characteristic_line_dense(
            &chart.to_duct(),
            gas_state,
            Termination::IdealOpen,
            self.rate,
            8192,
            self.gas_density * self.gas_sound_speed / chart.sections[0].area_m2,
            self.wall.as_ref(),
            None,
        )?;
        // Carry: replay the recent outgoing history into the fresh
        // line so its state is primed, not zeroed.
        if history.is_empty() {
            self.line = line;
        } else {
            let mut primed = line;
            for &h in history.iter().rev().take(4096).rev() {
                let _ = primed.push(h);
            }
            self.line = primed;
            // p-minus CONTINUITY: the junction must resume from the
            // replayed line's own present reflection, not the old
            // line's (the mismatch injected a micro-click per rebuild
            // - measured as the morph out-clicking the hard switch).
            self.p_minus = self.line.incoming();
        }
        self.chart = chart;
        self.zc_flow = self.gas_density * self.gas_sound_speed / self.chart.sections[0].area_m2;
        Ok(())
    }

    /// One sample driven by glottal volume flow `u_m3_s` (a TEST
    /// excitation — the glottis island is the sibling bead's object).
    ///
    /// # Errors
    /// Line refusal on non-finite state.
    pub fn step(&mut self, u_m3_s: f64) -> Result<f64, TractError> {
        let p = self.zc_flow * u_m3_s + 2.0 * self.p_minus;
        let p_plus = p - self.p_minus;
        self.p_minus = self.line.push(p_plus).map_err(|_| TractError::Invalid {
            what: "tract line left the finite set",
        })?;
        Ok(p)
    }
}

#[cfg(test)]
mod tract_tests {
    use super::*;
    use fs_material::gas::GasSpec;

    const RATE: u32 = 48_000;

    fn air() -> GasState {
        GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).expect("air")
    }

    /// Tissue wall (AUTHORED Estimate, Ishizaka-class: surface mass
    /// 15 kg/m^2, wall resonance ~120 Hz, moderate resistance).
    fn tissue_wall() -> WallPin {
        WallPin {
            surface_density: 15.0,
            stiffness_per_area: 8.5e6,
            resistance: 1.6e3,
        }
    }

    /// Impulse response of the realized tract (the D22 static probe:
    /// the response spectrum IS the transfer, so its peaks are the
    /// formants — a pulse-train probe measured the SOURCE fundamental
    /// instead of F1(/u/), the harmonic-vs-envelope estimator trap).
    fn impulse_response(chart: TractChart, seconds: f64) -> Vec<f64> {
        let mut voice = TractVoice::new(chart, &air(), RATE, Some(&tissue_wall())).expect("voice");
        let n = (seconds * f64::from(RATE)) as usize;
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let u = if k == 0 { 1.0e-4 } else { 0.0 };
            out.push(voice.step(u).expect("step"));
        }
        out
    }

    #[allow(dead_code)] // retained listening-diagnostic helper (owner-permission rule for deletion)
    fn render(chart: TractChart, seconds: f64, f0: f64) -> Vec<f64> {
        let mut voice = TractVoice::new(chart, &air(), RATE, Some(&tissue_wall())).expect("voice");
        let n = (seconds * f64::from(RATE)) as usize;
        let period = (f64::from(RATE) / f0) as usize;
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            // Rosenberg-ish soft pulse train (test excitation only).
            let phase = (k % period) as f64 / period as f64;
            let u = if phase < 0.4 {
                let x = phase / 0.4;
                1.0e-4 * (3.0 * x * x - 2.0 * x * x * x)
            } else if phase < 0.6 {
                let x = (phase - 0.4) / 0.2;
                1.0e-4 * (1.0 - x)
            } else {
                0.0
            };
            out.push(voice.step(u).expect("step"));
        }
        out
    }

    #[allow(dead_code)] // retained listening-diagnostic helper (owner-permission rule for deletion)
    fn spectral_peak_near(signal: &[f64], expected_hz: f64, half_width_hz: f64) -> f64 {
        use fs_fft::{C64, Fft};
        let n = 1usize << 15;
        let mut buf: Vec<C64> = (0..n)
            .map(|k| {
                let w = 0.5
                    - 0.5
                        * det::cos(
                            core::f64::consts::TAU * k as f64 / (signal.len().min(n) - 1) as f64,
                        );
                C64::new(signal.get(k).copied().unwrap_or(0.0) * w, 0.0)
            })
            .collect();
        let mut scratch = vec![C64::new(0.0, 0.0); n];
        Fft::new(n).forward(&mut buf, &mut scratch);
        let bin = f64::from(RATE) / n as f64;
        let lo = ((expected_hz - half_width_hz) / bin).max(1.0) as usize;
        let hi = ((expected_hz + half_width_hz) / bin) as usize;
        let mut best = lo;
        for k in lo..=hi {
            let m = buf[k].re * buf[k].re + buf[k].im * buf[k].im;
            let b = buf[best].re * buf[best].re + buf[best].im * buf[best].im;
            if m > b {
                best = k;
            }
        }
        best as f64 * bin
    }

    #[test]
    fn vt_001_static_vowels_match_the_tmm_oracle_and_differ() {
        // D22 as a WHOLE-CURVE gate: per-formant peak windows proved
        // brittle under wall damping (edge argmaxes on wall-mode
        // junk), so the char realization's response curve is compared
        // against the TMM |Z_in| curve of the SAME walled chart at the
        // same probe frequencies: log-magnitude correlation plus
        // dominant-resonance agreement, and the /a/-vs-/u/ identity on
        // the dominant peaks.
        use fs_fft::{C64, Fft};
        let gas = air();
        let wall = tissue_wall();
        let freqs: Vec<f64> = (10..120).map(|k| f64::from(k) * 25.0).collect();
        let mut dominant = Vec::new();
        for (chart, name) in [
            (TractChart::assaneo_a(), "a"),
            (TractChart::assaneo_u(), "u"),
        ] {
            // TMM side.
            let duct_curve: Vec<f64> = freqs
                .iter()
                .map(|&f| {
                    let z = fs_duct::input_impedance_wall(
                        &chart.clone().to_duct_for_test(),
                        &gas,
                        core::f64::consts::TAU * f,
                        fs_duct::LossModel::Bessel,
                        Termination::IdealOpen,
                        Some(&wall),
                    )
                    .expect("tmm")
                    .impedance;
                    0.5 * (z.re * z.re + z.im * z.im).ln()
                })
                .collect();
            // Char side: impulse-response spectrum at the same freqs.
            let audio = impulse_response(chart, 0.5);
            let n = 1usize << 15;
            let mut buf: Vec<C64> = (0..n)
                .map(|k| C64::new(audio.get(k).copied().unwrap_or(0.0), 0.0))
                .collect();
            let mut scratch = vec![C64::new(0.0, 0.0); n];
            Fft::new(n).forward(&mut buf, &mut scratch);
            let bin = f64::from(RATE) / n as f64;
            let char_curve: Vec<f64> = freqs
                .iter()
                .map(|&f| {
                    let k = (f / bin).round() as usize;
                    let c = buf[k];
                    0.5 * (c.re * c.re + c.im * c.im).max(1e-30).ln()
                })
                .collect();
            // Correlation of SMOOTHED log curves (formant envelopes):
            // the raw char spectrum carries comb fine-structure from
            // the one-sample realization slip that decorrelates the
            // point-wise comparison (measured 0.82 raw) without
            // moving any formant.
            let smooth = |v: &[f64]| -> Vec<f64> {
                (0..v.len())
                    .map(|i| {
                        let lo = i.saturating_sub(2);
                        let hi = (i + 3).min(v.len());
                        v[lo..hi].iter().sum::<f64>() / (hi - lo) as f64
                    })
                    .collect()
            };
            let duct_curve = smooth(&duct_curve);
            let char_curve = smooth(&char_curve);
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            let (ma, mb) = (mean(&duct_curve), mean(&char_curve));
            let mut num = 0.0;
            let mut da = 0.0;
            let mut db = 0.0;
            for (x, y) in duct_curve.iter().zip(&char_curve) {
                num += (x - ma) * (y - mb);
                da += (x - ma) * (x - ma);
                db += (y - mb) * (y - mb);
            }
            let corr = num / (da.sqrt() * db.sqrt());
            // Measured 2026-08-17: /a/ 0.869, /u/ 0.900; bar with
            // headroom below the floor.
            assert!(
                corr > 0.8,
                "{name}: char-vs-TMM log-curve correlation {corr:.3}"
            );
            // Dominant resonance in the vowel band agrees.
            let band: Vec<usize> = freqs
                .iter()
                .enumerate()
                .filter(|&(_, &f)| (300.0..2600.0).contains(&f))
                .map(|(i, _)| i)
                .collect();
            let arg = |v: &[f64]| -> f64 {
                let mut best = band[0];
                for &i in &band {
                    if v[i] > v[best] {
                        best = i;
                    }
                }
                freqs[best]
            };
            let f_tmm = arg(&duct_curve);
            let f_char = arg(&char_curve);
            assert!(
                (f_char - f_tmm).abs() <= 100.0,
                "{name}: dominant resonance char {f_char:.0} vs TMM {f_tmm:.0} Hz"
            );
            dominant.push(f_char);
            println!(
                "{{\"suite\":\"fs-couple\",\"case\":\"vt-001-{name}\",\"corr\":{corr:.3},\
                 \"dominant_tmm\":{f_tmm:.0},\"dominant_char\":{f_char:.0}}}"
            );
        }
        // Vowel identity: /a/'s dominant resonance sits well above /u/'s.
        assert!(
            dominant[0] > 1.3 * dominant[1],
            "identity: /a/ {:.0} vs /u/ {:.0}",
            dominant[0],
            dominant[1]
        );
    }

    #[test]
    fn vt_002_yielding_walls_raise_the_first_formant() {
        // The classic yielding-wall effect: tissue walls add a
        // compliance/mass shunt that RAISES low formants (and is the
        // reason walls are on the menu at all).
        // The raise is a LOW-F1 effect (the mass-like wall shunt
        // blocks low frequencies — the closed-tract floor): probe it
        // on /u/ whose F1 sits low; on /a/ at 827 Hz a heavily damped
        // wall MEASURED the opposite direction on the first run, which
        // is why the vowel choice is part of the gate's physics.
        let gas = air();
        let chart = TractChart::assaneo_u();
        let rigid = chart.tmm_formants(&gas, None, 1).expect("rigid")[0];
        // The wall shunt adds its OWN low resonance (~120 Hz for the
        // Ishizaka-class pin — it appeared as the first peak on the
        // first run): the formant comparison takes the walled peak
        // NEAREST the rigid F1, not the lowest peak.
        let walled_peaks = chart
            .tmm_formants(&gas, Some(&tissue_wall()), 4)
            .expect("walled");
        let walled = walled_peaks
            .iter()
            .copied()
            .min_by(|x, y| {
                (x - rigid)
                    .abs()
                    .partial_cmp(&(y - rigid).abs())
                    .expect("finite")
            })
            .expect("peaks");
        assert!(
            walled > rigid,
            "yielding walls must raise the low F1 ({walled:.1} vs rigid {rigid:.1} Hz; \
             peaks {walled_peaks:?})"
        );
        println!(
            "{{\"suite\":\"fs-couple\",\"case\":\"vt-002-walls\",\"f1_rigid\":{rigid:.1},\
             \"f1_walled\":{walled:.1}}}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)] // one coherent articulation fixture
    fn vt_003_u_to_a_morph_is_click_free_with_formant_tracks() {
        // The articulation fixture: /u/ -> /a/ over 0.4 s at 100 Hz
        // control rate with the carry lift, against a HARD-SWITCH
        // control. Formant tracks logged per control block from the
        // TMM of the interpolated chart (the oracle tracks the
        // gesture).
        let gas = air();
        let mut voice = TractVoice::new(TractChart::assaneo_u(), &gas, RATE, Some(&tissue_wall()))
            .expect("voice");
        let target = TractChart::assaneo_a();
        let n = (0.8 * f64::from(RATE)) as usize;
        let period = (f64::from(RATE) / 105.0) as usize;
        let control_block = (f64::from(RATE) / 100.0) as usize;
        let morph_start = n / 4;
        let morph_len = (0.4 * f64::from(RATE)) as usize;
        let mut out = Vec::with_capacity(n);
        let mut reflected = Vec::with_capacity(n);
        let mut f1_track = Vec::new();
        let zc0 = 412.0 / TractChart::assaneo_u().sections()[0].area_m2;
        for k in 0..n {
            if k >= morph_start && k < morph_start + morph_len && k % control_block == 0 {
                let frac_now = (k - morph_start) as f64 / morph_len as f64;
                // Incremental refinement toward the target.
                let step_frac = (control_block as f64
                    / (morph_len as f64 * (1.0 - frac_now).max(0.05)))
                .min(1.0);
                voice.morph_step(&target, step_frac, &gas).expect("morph");
                if (k - morph_start).is_multiple_of(4 * control_block) {
                    // RIGID oracle for the TRACK: the walled peak list leads
                    // with the wall's own ~100 Hz mode (measured: the track
                    // followed it), and the gesture log wants the formant.
                    let f1 = voice.chart.tmm_formants(&gas, None, 1).expect("track")[0];
                    f1_track.push(f1);
                }
            }
            let phase = (k % period) as f64 / period as f64;
            let u = if phase < 0.4 {
                let x = phase / 0.4;
                1.0e-4 * (3.0 * x * x - 2.0 * x * x * x)
            } else if phase < 0.6 {
                1.0e-4 * (1.0 - (phase - 0.4) / 0.2)
            } else {
                0.0
            };
            let pv = voice.step(u).expect("step");
            out.push(pv);
            reflected.push(pv - zc0 * u);
        }
        // Click metric on the REFLECTED wave only: the excitation
        // pulses step discontinuously in BOTH arms and saturate a raw
        // metric (measured 0.063 vs 0.057 — indistinguishable); the
        // line's own contribution is where a switch clicks.
        let click = |seg: &[f64]| -> f64 {
            seg.windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0, f64::max)
        };
        let tail_rms = (reflected[n - 4800..].iter().map(|v| v * v).sum::<f64>() / 4800.0).sqrt();
        let morph_click = click(&reflected[morph_start..morph_start + morph_len]) / tail_rms;
        // Hard-switch control: same charts, no carry, one jump.
        let mut hard = TractVoice::new(TractChart::assaneo_u(), &gas, RATE, Some(&tissue_wall()))
            .expect("hard");
        let mut hard_ref = Vec::with_capacity(n);
        // The same gesture as five hard waypoint cuts (fresh voice,
        // no carry, no p-minus continuity) — the honest control.
        let waypoints = 5usize;
        for k in 0..n {
            if k >= morph_start
                && k < morph_start + morph_len
                && (k - morph_start).is_multiple_of(morph_len / waypoints)
            {
                let frac = (k - morph_start) as f64 / morph_len as f64;
                let mixed: Vec<TractSection> = TractChart::assaneo_u()
                    .sections()
                    .iter()
                    .zip(target.sections())
                    .map(|(a, b)| TractSection {
                        area_m2: det::exp(
                            (1.0 - frac) * det::ln(a.area_m2) + frac * det::ln(b.area_m2),
                        ),
                        length_m: (1.0 - frac) * a.length_m + frac * b.length_m,
                    })
                    .collect();
                let chart =
                    TractChart::try_new(mixed, "hard-waypoint", "CC-BY-4.0").expect("waypoint");
                hard = TractVoice::new(chart, &gas, RATE, Some(&tissue_wall())).expect("switch");
            }
            let phase = (k % period) as f64 / period as f64;
            let u = if phase < 0.4 {
                let x = phase / 0.4;
                1.0e-4 * (3.0 * x * x - 2.0 * x * x * x)
            } else if phase < 0.6 {
                1.0e-4 * (1.0 - (phase - 0.4) / 0.2)
            } else {
                0.0
            };
            let pv = hard.step(u).expect("step");
            hard_ref.push(pv - zc0 * u);
        }
        let hard_click = click(&hard_ref[morph_start..morph_start + morph_len]) / tail_rms;
        assert!(
            morph_click < hard_click,
            "the carried morph must click less than the hard switch \
             ({morph_click:.3} vs {hard_click:.3})"
        );
        // The formant track must travel from /u/'s F1 to /a/'s F1.
        let f1_u = TractChart::assaneo_u()
            .tmm_formants(&gas, None, 1)
            .expect("u")[0];
        let f1_a = TractChart::assaneo_a()
            .tmm_formants(&gas, None, 1)
            .expect("a")[0];
        assert!(!f1_track.is_empty());
        let first = f1_track[0];
        let last = *f1_track.last().expect("nonempty");
        assert!(
            (first - f1_u).abs() < 0.25 * f1_u && (last - f1_a).abs() < 0.15 * f1_a,
            "F1 track must travel {f1_u:.0} -> {f1_a:.0} Hz (got {first:.0} -> {last:.0})"
        );
        println!(
            "{{\"suite\":\"fs-couple\",\"case\":\"vt-003-morph\",\"morph_click\":{morph_click:.3},\
             \"hard_click\":{hard_click:.3},\"f1_track\":{f1_track:?}}}"
        );
    }

    #[test]
    fn vt_004_refusals_fire_by_name() {
        let good = TractSection {
            area_m2: 1.0e-4,
            length_m: 0.0164,
        };
        assert!(matches!(
            TractChart::try_new(vec![], "s", "CC-BY-4.0"),
            Err(TractError::Invalid { .. })
        ));
        assert!(matches!(
            TractChart::try_new(
                vec![TractSection {
                    area_m2: 0.0,
                    ..good
                }],
                "s",
                "CC-BY-4.0"
            ),
            Err(TractError::Invalid {
                what: "section areas must be positive"
            })
        ));
        assert!(matches!(
            TractChart::try_new(vec![good], "s", "unknown"),
            Err(TractError::Invalid {
                what: "unlicensed data refuses (licensing-first)"
            })
        ));
        assert!(matches!(
            TractChart::try_new(vec![good], "s", ""),
            Err(TractError::Invalid {
                what: "unlicensed data refuses (licensing-first)"
            })
        ));
        // Morph refusals: mismatched sections, out-of-range fraction.
        let gas = air();
        let mut voice = TractVoice::new(TractChart::assaneo_u(), &gas, RATE, Some(&tissue_wall()))
            .expect("voice");
        let short = TractChart::try_new(vec![good; 4], "s", "CC-BY-4.0").expect("short");
        assert!(matches!(
            voice.morph_step(&short, 0.5, &gas),
            Err(TractError::Invalid { .. })
        ));
        assert!(matches!(
            voice.morph_step(&TractChart::assaneo_a(), 1.5, &gas),
            Err(TractError::Invalid { .. })
        ));
        println!("{{\"suite\":\"fs-couple\",\"case\":\"vt-004-refusals\",\"verdict\":\"pass\"}}");
    }

    #[test]
    fn log_area_morph_keeps_the_ends_and_follows_the_morph_law() {
        let (a, u) = (TractChart::assaneo_a(), TractChart::assaneo_u());
        // The ends are the charts as written, with no resampling.
        assert_eq!(a.log_area_morph(&u, 0.0).expect("f 0"), a);
        assert_eq!(a.log_area_morph(&u, 1.0).expect("f 1"), u);
        // Equal counts: morph_step's law, section by section.
        let f = 0.3;
        let m = a.log_area_morph(&u, f).expect("equal counts");
        assert_eq!(m.sections().len(), 10);
        for ((s, x), y) in m.sections().iter().zip(a.sections()).zip(u.sections()) {
            let area = det::exp((1.0 - f) * det::ln(x.area_m2) + f * det::ln(y.area_m2));
            assert_eq!(s.area_m2, area);
            assert_eq!(s.length_m, (1.0 - f) * x.length_m + f * y.length_m);
        }
        // Unequal counts: n = max, equal sections, and the midpoint of two uniform charts is their geometric mean.
        let four = TractChart::try_new(
            vec![TractSection { area_m2: 1.0e-4, length_m: 0.04 }; 4],
            "four",
            "CC0",
        )
        .expect("four");
        let six = TractChart::try_new(
            vec![TractSection { area_m2: 4.0e-4, length_m: 0.03 }; 6],
            "six",
            "CC0",
        )
        .expect("six");
        let mid = four.log_area_morph(&six, 0.5).expect("unequal counts");
        assert_eq!(mid.sections().len(), 6);
        assert_eq!(mid.license(), "CC0");
        for s in mid.sections() {
            assert!((s.area_m2 - 2.0e-4).abs() < 1e-16, "{}", s.area_m2);
            assert!((s.length_m - 0.17 / 6.0).abs() < 1e-15, "{}", s.length_m);
        }
        // A step in a resampled chart keeps its length-weighted mean: 1 and 3 over halves, read on three spans.
        let step = TractChart::try_new(
            vec![TractSection { area_m2: 1.0e-4, length_m: 0.05 }, TractSection { area_m2: 3.0e-4, length_m: 0.05 }],
            "step",
            "CC0",
        )
        .expect("step");
        let areas = step.resampled_areas(3);
        assert!((areas[0] - 1.0e-4).abs() < 1e-16 && (areas[2] - 3.0e-4).abs() < 1e-16);
        assert!((areas[1] - 2.0e-4).abs() < 1e-16, "{}", areas[1]);
        assert!(matches!(
            a.log_area_morph(&u, 1.5),
            Err(TractError::Invalid { what: "morph fraction must lie in [0, 1]" })
        ));
        assert!(a.log_area_morph(&u, f64::NAN).is_err());
    }
}
