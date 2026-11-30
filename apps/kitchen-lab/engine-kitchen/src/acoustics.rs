//! 48 kHz multiphysics commercial kitchen acoustic synthesizer and ISO 532-1 / DIN 45692
//! psychoacoustic meter.
//!
//! Combines:
//! - [`fs_modal::time::ModalAcousticTimeModel`] for exact ZOH structural modal radiation of
//!   seasoned cast-iron / stainless cookware, hood baffle plenum, and cutting-board impacts
//! - [`fs_aeroac::curle3d::CompactForceObserver`] for Farassat/Curle 3D dipole radiation of
//!   gas burner jet roar, Nukiyama wine-deglaze steam hiss, and combi-oven convection fans
//! - Live physics-coupled tonal & transient layers: induction coil 120/240 Hz + subharmonic
//!   magnetostriction hum, nucleate-boiling bubble crackle vs Leidenfrost dry steam hiss,
//!   Peng-Robinson walk-in compressor 60/120 Hz + condenser fan drone, and chef-knife chop ring
//! - [`fs_psycho`] 28-band ISO 532-1 third-octave filterbank (`loudness_stationary`,
//!   `phon_from_sone`, `sharpness_din`).

use core::f64::consts::TAU;

use fs_aeroac::curle3d::CompactForceObserver;
use fs_material::fluid_acoustics::FluidAcousticState;
use fs_math::c64::C64;
use fs_math::det;
use fs_modal::time::{
    ModalAcousticMode, ModalAcousticTimeBudget, ModalAcousticTimeModel, ModalAcousticWorkspace,
};
use fs_psycho::filter_tables::{FILTER_DIFF, FILTER_GAIN, FILTER_REF};
use fs_psycho::signal::phon_from_sone;
use fs_psycho::{
    AIR_REFERENCE_PRESSURE_PA, N_THIRD_OCTAVE_BANDS, SoundField, loudness_stationary, sharpness_din,
};

/// Audio synthesis sample rate [Hz] (matched to WebAudio AudioWorklet and ISO 532-1 tables).
pub const AUDIO_SAMPLE_RATE_HZ: f64 = 48_000.0;
const MODAL_COUNT: usize = 8;
const METER_TAU_S: f64 = 0.45;

/// Live physical acoustic excitation state pushed from whichever lab is active.
#[derive(Debug, Clone, Copy)]
pub struct KitchenAcousticParams {
    /// Active lab index: `0 = stove`, `1 = oven`, `2 = cold`, `3 = prep/spatial`.
    pub active_lab: u8,
    /// Stovetop burner gas firing intensity `[0, 1.5]`.
    pub gas_jet_intensity: f64,
    /// Induction coil electrical power fraction `[0, 1.5]` (0 when cutout or non-induction).
    pub induction_hum_intensity: f64,
    /// Induction coil acoustic subharmonic buzz frequency [Hz] (e.g. 240–4200 Hz audible whine).
    pub induction_tone_hz: f64,
    /// Nukiyama boiling / searing moisture sizzle intensity `[0, 2.0]`.
    pub sizzle_intensity: f64,
    /// Leidenfrost / deglaze high-frequency steam flash hiss `[0, 2.0]`.
    pub steam_hiss_intensity: f64,
    /// Exhaust hood airflow intensity `[0, 1.5]`.
    pub hood_airflow_intensity: f64,
    /// Combi-oven convection fan speed fraction `[0, 1.5]`.
    pub oven_fan_speed: f64,
    /// Combi-oven steam injection / condensation hiss `[0, 1.5]`.
    pub oven_steam_intensity: f64,
    /// Microwave magnetron 60/120 Hz transformer hum `[0, 1.0]`.
    pub microwave_hum_intensity: f64,
    /// Walk-in refrigeration compressor electrical load normalized `[0, 1.8]`.
    pub compressor_load: f64,
    /// Pending knife-cut / pan-drop modal impulse magnitude `[0, 1.5]` (auto-decays per block).
    pub knife_impact_impulse: f64,
}

impl Default for KitchenAcousticParams {
    fn default() -> Self {
        Self {
            active_lab: 0,
            gas_jet_intensity: 0.0,
            induction_hum_intensity: 0.78,
            induction_tone_hz: 1_850.0,
            sizzle_intensity: 0.35,
            steam_hiss_intensity: 0.05,
            hood_airflow_intensity: 0.65,
            oven_fan_speed: 0.70,
            oven_steam_intensity: 0.30,
            microwave_hum_intensity: 0.0,
            compressor_load: 0.75,
            knife_impact_impulse: 0.0,
        }
    }
}

/// ISO 532-1 28-band third-octave sound-level meter using `fs-psycho` biquad tables.
#[derive(Debug, Clone)]
struct BandMeter {
    coeffs: [[[f64; 6]; 3]; N_THIRD_OCTAVE_BANDS],
    gains: [[f64; 3]; N_THIRD_OCTAVE_BANDS],
    state: [[[f64; 2]; 3]; N_THIRD_OCTAVE_BANDS],
    ms: [f64; N_THIRD_OCTAVE_BANDS],
    ms_total: f64,
    samples_pushed: u64,
    k: f64,
}

impl BandMeter {
    fn new() -> Self {
        let mut coeffs = [[[0.0; 6]; 3]; N_THIRD_OCTAVE_BANDS];
        for (b, band) in coeffs.iter_mut().enumerate() {
            for (stage, c) in band.iter_mut().enumerate() {
                for (i, v) in c.iter_mut().enumerate() {
                    *v = FILTER_REF[stage][i] - FILTER_DIFF[b][stage][i];
                }
            }
        }
        Self {
            coeffs,
            gains: FILTER_GAIN,
            state: [[[0.0; 2]; 3]; N_THIRD_OCTAVE_BANDS],
            ms: [0.0; N_THIRD_OCTAVE_BANDS],
            ms_total: 0.0,
            samples_pushed: 0,
            k: 1.0 - det::exp(-1.0 / (AUDIO_SAMPLE_RATE_HZ * METER_TAU_S)),
        }
    }

    fn reset(&mut self) {
        self.state = [[[0.0; 2]; 3]; N_THIRD_OCTAVE_BANDS];
        self.ms = [0.0; N_THIRD_OCTAVE_BANDS];
        self.ms_total = 0.0;
        self.samples_pushed = 0;
    }

    #[inline]
    fn push(&mut self, p_pa: f64) {
        let k = self.k;
        self.samples_pushed = self.samples_pushed.saturating_add(1);
        self.ms_total += k * (p_pa * p_pa - self.ms_total);
        for b in 0..N_THIRD_OCTAVE_BANDS {
            let mut v = p_pa;
            for stage in 0..3 {
                let c = &self.coeffs[b][stage];
                let st = &mut self.state[b][stage];
                let w0 = v * self.gains[b][stage] - c[4] * st[0] - c[5] * st[1];
                v = c[0] * w0 + c[1] * st[0] + c[2] * st[1];
                st[1] = st[0];
                st[0] = w0;
            }
            self.ms[b] += k * (v * v - self.ms[b]);
        }
    }

    /// Exact zero-start EMA bias correction `1 - (1 - k)^N`, avoiding -10..-16 dB
    /// startup underestimate on short probe blocks while converging to 1.0 in steady streaming.
    #[inline]
    fn bias_correction(&self) -> f64 {
        let n = self.samples_pushed.min(240_000) as f64;
        if n <= 0.0 {
            1.0
        } else {
            (1.0 - det::pow(1.0 - self.k, n)).max(1.0e-6)
        }
    }

    fn level_db(ms: f64) -> f64 {
        let p2 = AIR_REFERENCE_PRESSURE_PA * AIR_REFERENCE_PRESSURE_PA;
        10.0 * det::ln((ms + 1.0e-12) / p2) / core::f64::consts::LN_10
    }
}

#[inline]
fn soft_clip(x: f64) -> f64 {
    const KNEE: f64 = 0.72;
    const ROOM: f64 = 0.25;
    let a = x.abs();
    if a <= KNEE {
        x
    } else {
        x.signum() * (KNEE + ROOM * det::tanh((a - KNEE) / ROOM))
    }
}

/// Real-time 48 kHz commercial kitchen acoustic engine backed by `fs-modal`,
/// `fs-aeroac`, and `fs-psycho`.
#[derive(Debug, Clone)]
pub struct KitchenAcousticSynth {
    modal_model: ModalAcousticTimeModel,
    modal_workspace: ModalAcousticWorkspace,
    plume_observer: CompactForceObserver,
    steam_observer: CompactForceObserver,
    pub mic_gain: f64,
    phase_mains: f64,
    phase_ind: f64,
    phase_fan: f64,
    rng: u64,
    jet_lp1: f64,
    jet_lp2: f64,
    steam_lp1: f64,
    steam_hp: f64,
    prev_jet_force: f64,
    prev_steam_force: f64,
    prev_modal_p: f64,
    meter: BandMeter,
    pub last_peak_pa: f64,
    pub last_rms_pa: f64,
    pub last_spl_db: f64,
    pub last_loudness_sone: f64,
    pub last_loudness_phon: f64,
    pub last_sharpness_acum: f64,
}

impl KitchenAcousticSynth {
    #[must_use]
    pub fn new() -> Self {
        // 8 physical kitchen structural resonances with Rayleigh radiation transfer
        // |H(omega)| = rho_0 * omega * S_eff / (2 * pi * r) [Pa / (m*sqrt(kg)/s)] at r = 1.15 m:
        // - Hood stainless plenum & fan housing (135, 290 Hz)
        // - Maple cutting board fundamental thud (340 Hz, S_eff ~ 0.05 m^2 -> ~17.5 Pa/(m/s))
        // - Seasoned cast-iron / stainless skillet flexural modes (540, 1120, 1980 Hz)
        // - High-carbon chef-knife blade ring modes (3150, 5600 Hz)
        let mode_specs: [(f64, f64, C64); MODAL_COUNT] = [
            (135.0, 0.042, C64::new(14.0, 2.5)),
            (290.0, 0.036, C64::new(15.0, 2.8)),
            (340.0, 0.038, C64::new(17.5, 3.2)),
            (540.0, 0.025, C64::new(16.5, 2.6)),
            (1_120.0, 0.020, C64::new(14.0, 2.2)),
            (1_980.0, 0.016, C64::new(12.5, 1.8)),
            (3_150.0, 0.012, C64::new(13.0, 1.8)),
            (5_600.0, 0.010, C64::new(10.5, 1.5)),
        ];
        let modes: Vec<ModalAcousticMode> = mode_specs
            .iter()
            .map(|&(f_hz, zeta, h)| ModalAcousticMode {
                angular_frequency_rad_s: TAU * f_hz,
                damping_ratio: zeta,
                pressure_per_modal_velocity: h,
            })
            .collect();
        let modal_model = ModalAcousticTimeModel::try_new(
            (AUDIO_SAMPLE_RATE_HZ as u32) / 2,
            modes,
            ModalAcousticTimeBudget::audible_reference(),
        )
        .expect("valid 24 kHz kitchen ModalAcousticTimeModel");
        let modal_workspace = ModalAcousticWorkspace::new(&modal_model);

        let acoustic = FluidAcousticState::try_new(1.184, 344.5).expect("valid air acoustic state");
        let mic = [0.0, 1.55, 1.15]; // Cook's ear ~1.15 m back from cookline
        let plume_observer = CompactForceObserver::new(acoustic, mic, [0.0, 0.92, 0.0])
            .expect("valid burner/hood observer");
        let steam_observer = CompactForceObserver::new(acoustic, mic, [0.08, 0.98, 0.05])
            .expect("valid steam/sizzle observer");

        Self {
            modal_model,
            modal_workspace,
            plume_observer,
            steam_observer,
            mic_gain: 1.0,
            phase_mains: 0.0,
            phase_ind: 0.0,
            phase_fan: 0.0,
            rng: 0x4B49_5443_4845_4E01,
            jet_lp1: 0.0,
            jet_lp2: 0.0,
            steam_lp1: 0.0,
            steam_hp: 0.0,
            prev_jet_force: 0.0,
            prev_steam_force: 0.0,
            prev_modal_p: 0.0,
            meter: BandMeter::new(),
            last_peak_pa: 0.0,
            last_rms_pa: 0.0,
            last_spl_db: 58.0,
            last_loudness_sone: 4.0,
            last_loudness_phon: 60.0,
            last_sharpness_acum: 1.1,
        }
    }

    /// Reset meter and filter accumulators for a fresh zero-allocation steady-state probe.
    pub fn reset_meter(&mut self) {
        self.rng = 0x4B49_5443_4845_4E01;
        self.phase_mains = 0.0;
        self.phase_ind = 0.0;
        self.phase_fan = 0.0;
        self.jet_lp1 = 0.0;
        self.jet_lp2 = 0.0;
        self.steam_lp1 = 0.0;
        self.steam_hp = 0.0;
        self.prev_jet_force = 0.0;
        self.prev_steam_force = 0.0;
        self.prev_modal_p = 0.0;
        self.modal_workspace = ModalAcousticWorkspace::new(&self.modal_model);
        self.meter.reset();
    }

    #[inline]
    fn next_white(&mut self) -> f64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        (x as i64 as f64) * (1.0 / i64::MAX as f64)
    }

    /// Render `out.len()` mono 48 kHz PCM samples in `[-1.0, 1.0]` driven by live kitchen physics.
    pub fn render_block(&mut self, params: &KitchenAcousticParams, out: &mut [f32]) {
        let dt = 1.0 / AUDIO_SAMPLE_RATE_HZ;
        let f_mains = 60.0;
        let f_ind = params.induction_tone_hz.clamp(120.0, 7_500.0);
        let f_fan_bpf = 140.0 + 260.0 * params.oven_fan_speed.clamp(0.0, 1.5);

        let mut peak_pa = 0.0_f64;
        let mut sum_sq_pa = 0.0_f64;
        let mut modal_forces = [0.0_f64; MODAL_COUNT];
        let mut cur_modal_p = self.prev_modal_p;
        let mut impulse_env = params.knife_impact_impulse.clamp(0.0, 2.0);

        for (i, slot) in out.iter_mut().enumerate() {
            self.phase_mains = (self.phase_mains + TAU * f_mains * dt).rem_euclid(TAU);
            self.phase_ind = (self.phase_ind + TAU * f_ind * dt).rem_euclid(TAU);
            self.phase_fan = (self.phase_fan + TAU * f_fan_bpf * dt).rem_euclid(TAU);

            let w1 = self.next_white();
            let w2 = self.next_white();

            // Low-mid turbulent jet/hood roar via fs_aeroac::curle3d::CompactForceObserver
            // Calibrated to realistic commercial-kitchen fluctuating aerodynamic dipole forces [N]
            // at cook's ear (1.15 m): ~58 dB prep idle, ~70 dB walk-in, ~74 dB combi, ~80-87 dB line/deglaze.
            self.jet_lp1 += 0.075 * (w1 - self.jet_lp1);
            self.jet_lp2 += 0.022 * (self.jet_lp1 - self.jet_lp2);
            let jet_drive = match params.active_lab {
                0 => 0.75 * params.gas_jet_intensity + 0.38 * params.hood_airflow_intensity,
                1 => 0.52 * params.oven_fan_speed,
                2 => 0.26 * params.compressor_load,
                _ => 0.08,
            };
            let f_jet = jet_drive * self.jet_lp1;
            let f_jet_dot = (f_jet - self.prev_jet_force) * AUDIO_SAMPLE_RATE_HZ;
            self.prev_jet_force = f_jet;
            let p_jet = self
                .plume_observer
                .pressure_at_retarded([0.0, f_jet, 0.0], [0.0, f_jet_dot, 0.0])
                .unwrap_or(0.0);

            // High-frequency Nukiyama bubble crackle & deglaze/combi steam flash via Curle dipole
            self.steam_lp1 += 0.42 * (w2 - self.steam_lp1);
            self.steam_hp = 0.65 * self.steam_hp + 0.35 * (w2 - w1);
            let crackle_pop = if w1.abs() > 0.965 { w1 * 3.8 } else { 0.0 };
            let steam_drive = match params.active_lab {
                0 => 0.075 * params.steam_hiss_intensity + 0.045 * params.sizzle_intensity,
                1 => 0.045 * params.oven_steam_intensity,
                _ => 0.0,
            };
            let f_steam = steam_drive * (self.steam_lp1 - 0.5 * self.steam_hp);
            let f_steam_dot = (f_steam - self.prev_steam_force) * AUDIO_SAMPLE_RATE_HZ;
            self.prev_steam_force = f_steam;
            let p_steam_curle = self
                .steam_observer
                .pressure_at_retarded([0.0, f_steam, 0.0], [0.0, f_steam_dot, 0.0])
                .unwrap_or(0.0);

            let p_sizzle_direct = if params.active_lab == 0 {
                0.085 * params.sizzle_intensity * (0.45 * (w2 - self.steam_hp) + crackle_pop)
            } else {
                0.0
            };

            // Tonal electrical / mechanical sources
            let p_tonal = match params.active_lab {
                0 => {
                    // Induction coil ferromagnetic pan magnetostriction hum + subtle high-freq whine
                    0.042
                        * params.induction_hum_intensity
                        * (0.75 * det::sin(2.0 * self.phase_mains)
                            + 0.35 * det::sin(4.0 * self.phase_mains)
                            + 0.25 * det::sin(self.phase_ind))
                }
                1 => {
                    // Combi fan BPF + optional 2.45 GHz magnetron transformer 60/120 Hz hum
                    0.032 * params.oven_fan_speed * det::sin(self.phase_fan)
                        + 0.055
                            * params.microwave_hum_intensity
                            * (0.8 * det::sin(self.phase_mains)
                                + 0.55 * det::sin(2.0 * self.phase_mains))
                }
                2 => {
                    // Walk-in Peng-Robinson scroll/hermetic compressor 60/120/180 Hz hum
                    0.068
                        * params.compressor_load
                        * (0.65 * det::sin(self.phase_mains)
                            + 0.80 * det::sin(2.0 * self.phase_mains)
                            + 0.30 * det::sin(3.0 * self.phase_mains))
                }
                _ => 0.004 * det::sin(2.0 * self.phase_mains),
            };

            // 24 kHz structural modal radiation via fs_modal::time::ModalAcousticTimeModel
            let modal_sample = if i % 2 == 0 {
                let imp = impulse_env * (1.0 + 0.35 * w1);
                impulse_env *= 0.90; // Crisp ~0.42 ms maple-board impact contact pulse
                let base_flow = jet_drive * self.jet_lp2;
                modal_forces[0] = base_flow * 1.2 + p_tonal * 0.4;
                modal_forces[1] = base_flow * 0.9 + p_tonal * 0.3;
                modal_forces[2] = imp * 36.0; // Maple cutting board thud (340 Hz)
                modal_forces[3] = p_sizzle_direct * 1.2 + p_tonal * 0.5; // Skillet fundamental
                modal_forces[4] = p_sizzle_direct * 1.0 + imp * 16.0;
                modal_forces[5] = p_sizzle_direct * 0.8 + params.steam_hiss_intensity * w2 * 0.5;
                modal_forces[6] = imp * 26.0; // Chef knife blade ring (3150 Hz)
                modal_forces[7] = imp * 20.0 + params.sizzle_intensity * crackle_pop * 0.4;

                let prev_p = cur_modal_p;
                if let Ok(frame) = self
                    .modal_model
                    .step_into(&modal_forces, &mut self.modal_workspace)
                {
                    cur_modal_p = frame.observer_pressure_pa;
                }
                self.prev_modal_p = cur_modal_p;
                0.5 * (prev_p + cur_modal_p)
            } else {
                cur_modal_p
            };

            let total_pa = p_jet + p_steam_curle + p_sizzle_direct + p_tonal + modal_sample;
            self.meter.push(total_pa);

            let abs_p = total_pa.abs();
            if abs_p > peak_pa {
                peak_pa = abs_p;
            }
            sum_sq_pa += total_pa * total_pa;

            let pcm = soft_clip(total_pa * 1.35 * self.mic_gain);
            *slot = pcm as f32;
        }

        let n = out.len().max(1) as f64;
        let norm = self.meter.bias_correction();
        self.last_peak_pa = peak_pa;
        self.last_rms_pa = det::sqrt(sum_sq_pa / n);
        self.last_spl_db = BandMeter::level_db(self.meter.ms_total / norm);

        let mut band_db = [0.0_f64; N_THIRD_OCTAVE_BANDS];
        for b in 0..N_THIRD_OCTAVE_BANDS {
            band_db[b] = BandMeter::level_db(self.meter.ms[b] / norm).clamp(-20.0, 140.0);
        }
        if let Ok(l) = loudness_stationary(&band_db, SoundField::Free) {
            self.last_loudness_sone = l.sones;
            self.last_loudness_phon = phon_from_sone(l.sones).unwrap_or(0.0);
            self.last_sharpness_acum = sharpness_din(&l.specific).unwrap_or(0.0);
        }
    }
}

impl Default for KitchenAcousticSynth {
    fn default() -> Self {
        Self::new()
    }
}
