//! 48 kHz unified physical modal & contact-impulse acoustic synthesizer coupled
//! to a 3D positionable virtual condenser microphone in the pocket-watch scene.
//!
//! Structural resonance comes from a single authoritative exact ZOH state-space
//! modal engine (`fs_modal::time::ModalAcousticTimeModel`, shared with the
//! convergence kernel's `fs_nlmodal::component::ModalStructure`):
//! - Modes `0..3`: lowest flexural eigenfrequencies of the 18k gold Bassine
//!   case shell solved directly via `fs_plate::shell::{generate_bell_shell,
//!   assemble_shell, modes_shell}` (`fs-modal` inertia-certified Lanczos).
//! - Modes `3..12`: C36000 brass mainplate/bridges, barrel, titanium tourbillon
//!   carriage, steel escape wheel, ruby pallets & sapphire crystal modes.
//! - Live thermal/melt/oil/cavity-air retuning via `SlabThermoelasticBending`
//!   (Zener TED), `plate_viscous_layer` (Stokes air damping), and
//!   `levine_schwinger_impedance` (tourbillon aperture radiation), cached until
//!   the field state changes so steady-state audio blocks skip redundant solves.

use core::f64::consts::TAU;
use std::collections::VecDeque;
use std::sync::OnceLock;

use fs_aeroac::curle3d::CompactForceObserver;
use fs_duct::{LsQuadrature, levine_schwinger_impedance};
use fs_material::fluid_acoustics::FluidAcousticState;
use fs_material::gas::GasState;
use fs_material::visco::slab_ted::SlabThermoelasticBending;
use fs_math::c64::C64;
use fs_modal::SliceOptions;
use fs_modal::time::{
    ModalAcousticMode, ModalAcousticState, ModalAcousticTimeBudget, ModalAcousticTimeModel,
    ModalAcousticWorkspace,
};
use fs_plate::PlateSection;
use fs_plate::shell::{ShellSupport, assemble_shell, generate_bell_shell, modes_shell};
use fs_psycho::filter_tables::{FILTER_DIFF, FILTER_GAIN, FILTER_REF};
use fs_psycho::signal::phon_from_sone;
use fs_psycho::{
    AIR_REFERENCE_PRESSURE_PA, N_THIRD_OCTAVE_BANDS, SoundField, loudness_stationary,
    sharpness_din,
};
use fs_vkplate::air_loss::plate_viscous_layer;

use crate::escapement::ContactKind;
use crate::horology::AcousticEvent;
use crate::materials::{T_REF_K, library};
use crate::multiphysics::MultiphysicsState;

/// Audio synthesis sample rate ($48{,}000\text{ Hz}$).
pub const AUDIO_SAMPLE_RATE_HZ: f64 = 48_000.0;

/// Number of coupled structural modes in the horological resonator bank.
pub const MODAL_COUNT: usize = 12;

/// Spatial attachment group of each structural mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModeGroup {
    Case,
    Plate,
    Barrel,
    Escapement,
}

/// Base modal parameter card `(freq_hz, decay_s_inv, group)` shared between the
/// 48 kHz WebAudio synthesizer and `fs_nlmodal::component::ModalStructure`.
#[derive(Debug, Clone, Copy)]
pub struct WatchModeSpec {
    pub freq_hz: f64,
    pub base_decay_s_inv: f64,
    group: ModeGroup,
}

/// Solved 18k gold Bassine case shell eigenfrequencies and stiffness trace
/// from `fs_plate::shell::{generate_bell_shell, assemble_shell, modes_shell}`.
#[derive(Debug, Clone, Copy)]
pub struct CaseShellSpectrum {
    /// Lowest three distinct flexural shell eigenfrequencies [Hz].
    pub freqs_hz: [f64; 3],
    /// Stiffness matrix diagonal trace [N/m] from `assemble_shell`.
    pub stiffness_trace_n_m: f64,
    /// True when `modes_shell` returned at least three certified eigenmodes.
    pub certified_from_fem: bool,
}

/// Solve (once per process) the lowest flexural eigenfrequencies of the 18k gold
/// Bassine case shell through `fs-plate::shell` + `fs-modal`.
#[must_use]
pub fn bassine_shell_spectrum() -> &'static CaseShellSpectrum {
    static SPECTRUM: OnceLock<CaseShellSpectrum> = OnceLock::new();
    SPECTRUM.get_or_init(|| {
        let bell_profile = [
            (0.018_f64, 0.000_f64),
            (0.0225_f64, 0.0022_f64),
            (0.0252_f64, 0.0055_f64),
            (0.0245_f64, 0.0085_f64),
        ];
        let shell_mesh = generate_bell_shell(&bell_profile, 12);
        let rim_nodes: Vec<usize> = (0..12.min(shell_mesh.node_count())).collect();
        let gold_section = PlateSection::isotropic(79.0e9, 0.42, 1.35e-3, 15_580.0)
            .expect("valid 18k gold Bassine shell section");
        let Ok(shell_model) =
            assemble_shell(&shell_mesh, &gold_section, &rim_nodes, ShellSupport::Pinned)
        else {
            return CaseShellSpectrum {
                freqs_hz: [1_420.0, 2_380.0, 3_890.0],
                stiffness_trace_n_m: 1.25e8,
                certified_from_fem: false,
            };
        };
        let stiffness_trace_n_m: f64 = (0..shell_model.k.nrows())
            .map(|i| shell_model.k.get(i, i))
            .sum();
        let opts = SliceOptions {
            ritz_tol: 1.0e-6,
            ..SliceOptions::default()
        };
        // Search progressively wider audible windows until at least three
        // distinct flexural mode families (skipping degenerate cos/sin pairs)
        // are certified by Sylvester inertia.
        let mut distinct: Vec<f64> = Vec::with_capacity(6);
        for &(f_lo, f_hi) in &[(200.0_f64, 6_000.0), (200.0, 12_000.0), (200.0, 20_000.0)] {
            let w_lo = TAU * f_lo;
            let w_hi = TAU * f_hi;
            if let Ok(report) = modes_shell(&shell_model, (w_lo * w_lo, w_hi * w_hi), &opts) {
                distinct.clear();
                for mode in &report.modes {
                    if mode.lambda > 0.0 {
                        let hz = mode.lambda.sqrt() / TAU;
                        if hz <= 19_500.0
                            && distinct.last().is_none_or(|&prev| (hz - prev).abs() > 25.0)
                        {
                            distinct.push(hz);
                            if distinct.len() == 3 {
                                break;
                            }
                        }
                    }
                }
                if distinct.len() == 3 {
                    return CaseShellSpectrum {
                        freqs_hz: [distinct[0], distinct[1], distinct[2]],
                        stiffness_trace_n_m,
                        certified_from_fem: true,
                    };
                }
            }
        }
        CaseShellSpectrum {
            freqs_hz: [
                distinct.first().copied().unwrap_or(1_420.0),
                distinct.get(1).copied().unwrap_or(2_380.0),
                distinct.get(2).copied().unwrap_or(3_890.0),
            ],
            stiffness_trace_n_m,
            certified_from_fem: false,
        }
    })
}

/// Complete 12-mode structural bank parameters shared by the audio synthesizer
/// and the convergence kernel's `fs_nlmodal::component::ModalStructure`.
#[must_use]
pub fn watch_mode_specs() -> [WatchModeSpec; MODAL_COUNT] {
    let shell = bassine_shell_spectrum();
    [
        // 0..3: 18k Gold Bassine case shell modes (from fs_plate::shell::modes_shell)
        WatchModeSpec {
            freq_hz: shell.freqs_hz[0],
            base_decay_s_inv: (0.095 * shell.freqs_hz[0]).clamp(90.0, 900.0),
            group: ModeGroup::Case,
        },
        WatchModeSpec {
            freq_hz: shell.freqs_hz[1],
            base_decay_s_inv: (0.090 * shell.freqs_hz[1]).clamp(140.0, 1_200.0),
            group: ModeGroup::Case,
        },
        WatchModeSpec {
            freq_hz: shell.freqs_hz[2],
            base_decay_s_inv: (0.085 * shell.freqs_hz[2]).clamp(200.0, 1_500.0),
            group: ModeGroup::Case,
        },
        // 3..6: C36000 Brass Mainplate & Geneva Bridge modes
        WatchModeSpec { freq_hz: 1_860.0, base_decay_s_inv: 240.0, group: ModeGroup::Plate },
        WatchModeSpec { freq_hz: 3_140.0, base_decay_s_inv: 360.0, group: ModeGroup::Plate },
        WatchModeSpec { freq_hz: 4_980.0, base_decay_s_inv: 520.0, group: ModeGroup::Barrel },
        // 6..9: Titanium Tourbillon Carriage, Steel Escape Wheel & Banking Pins
        WatchModeSpec { freq_hz: 4_320.0, base_decay_s_inv: 480.0, group: ModeGroup::Escapement },
        WatchModeSpec { freq_hz: 7_680.0, base_decay_s_inv: 750.0, group: ModeGroup::Escapement },
        WatchModeSpec { freq_hz: 11_250.0, base_decay_s_inv: 1_100.0, group: ModeGroup::Escapement },
        // 9..12: Synthetic Ruby Pallet Stones, Roller Jewel & Sapphire Crystal high-Q modes
        WatchModeSpec { freq_hz: 6_250.0, base_decay_s_inv: 580.0, group: ModeGroup::Escapement },
        WatchModeSpec { freq_hz: 9_450.0, base_decay_s_inv: 890.0, group: ModeGroup::Escapement },
        WatchModeSpec { freq_hz: 13_800.0, base_decay_s_inv: 1_450.0, group: ModeGroup::Escapement },
    ]
}

/// Sound-level meter on the microphone pressure: the ISO 532-1 third-octave
/// filter bank (the standard's three cascaded biquads per band, coefficients
/// from `fs-psycho`) run on every sample, with slow (1 s) exponential
/// mean-square integration per band and overall. Loudness and sharpness are
/// then the clause-5 stationary method on those band levels.
#[derive(Debug, Clone)]
struct BandMeter {
    coeffs: [[[f64; 6]; 3]; N_THIRD_OCTAVE_BANDS],
    gains: [[f64; 3]; N_THIRD_OCTAVE_BANDS],
    state: [[[f64; 2]; 3]; N_THIRD_OCTAVE_BANDS],
    ms: [f64; N_THIRD_OCTAVE_BANDS],
    ms_total: f64,
    k: f64,
}

/// IEC 61672 "Slow" time weighting [s].
const METER_TAU_S: f64 = 1.0;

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
            k: 1.0 - (-1.0 / (AUDIO_SAMPLE_RATE_HZ * METER_TAU_S)).exp(),
        }
    }

    #[inline]
    fn push(&mut self, p_pa: f64) {
        let k = self.k;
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

    fn level_db(ms: f64) -> f64 {
        let p2 = AIR_REFERENCE_PRESSURE_PA * AIR_REFERENCE_PRESSURE_PA;
        10.0 * ((ms + 1.0e-12) / p2).log10()
    }
}

/// Output trim so a tick at the default 1.4x preamp gain peaks near 0.7 FS.
const OUTPUT_TRIM: f64 = 0.55;

/// Linear to 0.7, then a tanh knee that never exceeds 0.98 (slope 1 at the knee).
fn soft_clip(x: f64) -> f64 {
    const KNEE: f64 = 0.7;
    const ROOM: f64 = 0.28;
    let a = x.abs();
    if a <= KNEE { x } else { x.signum() * (KNEE + ROOM * ((a - KNEE) / ROOM).tanh()) }
}

/// Cached multiphysics acoustic sync parameters so steady-state audio blocks
/// avoid re-running Zener TED, viscous boundary-layer, Levine-Schwinger
/// quadrature and ZOH kernel rebuilds on every 21 ms audio frame.
#[derive(Debug, Clone, Copy)]
struct SyncCache {
    case_temp_k: f64,
    case_melt: f64,
    esc_temp_k: f64,
    esc_oil_um: f64,
    immersion: f64,
    p_atm: f64,
    valid: bool,
}

impl Default for SyncCache {
    fn default() -> Self {
        Self {
            case_temp_k: 0.0,
            case_melt: 0.0,
            esc_temp_k: 0.0,
            esc_oil_um: 0.0,
            immersion: 0.0,
            p_atm: 0.0,
            valid: false,
        }
    }
}

fn build_modal_model(
    specs: &[WatchModeSpec; MODAL_COUNT],
    freq_scales: [f64; MODAL_COUNT],
    damp_scales: [f64; MODAL_COUNT],
) -> ModalAcousticTimeModel {
    let max_hz = 0.5 * AUDIO_SAMPLE_RATE_HZ * ModalAcousticTimeBudget::audible_reference().nyquist_guard_fraction - 50.0;
    let defs: Vec<ModalAcousticMode> = (0..MODAL_COUNT)
        .map(|m| {
            let hz = (specs[m].freq_hz * freq_scales[m]).clamp(120.0, max_hz);
            let omega = TAU * hz;
            let decay = (specs[m].base_decay_s_inv * damp_scales[m]).clamp(20.0, 12_000.0);
            let zeta = (decay / omega).clamp(1.0e-4, 0.45);
            ModalAcousticMode {
                angular_frequency_rad_s: omega,
                damping_ratio: zeta,
                pressure_per_modal_velocity: C64::ZERO,
            }
        })
        .collect();
    ModalAcousticTimeModel::try_new(
        AUDIO_SAMPLE_RATE_HZ as u32,
        defs,
        ModalAcousticTimeBudget::audible_reference(),
    )
    .expect("valid 48 kHz unified ModalAcousticTimeModel")
}

/// Real-time 3D virtual microphone and unified physical modal acoustic
/// synthesizer backed by `fs_plate::shell::modes_shell`,
/// `fs_modal::time::ModalAcousticTimeModel`, `SlabThermoelasticBending`,
/// `plate_viscous_layer`, `levine_schwinger_impedance`, `CompactForceObserver`,
/// and `fs_psycho`.
#[derive(Debug, Clone)]
pub struct WatchAcousticSynth {
    specs: [WatchModeSpec; MODAL_COUNT],
    modal_time_model: ModalAcousticTimeModel,
    modal_workspace: ModalAcousticWorkspace,
    sync_cache: SyncCache,
    /// Assembled 18k gold Bassine case shell modal stiffness trace ($\text{N/m}$) from `fs-plate::shell`.
    pub case_shell_stiffness_trace_n_m: f64,
    /// Levine-Schwinger tourbillon aperture acoustic radiation gain from `fs-duct`.
    pub aperture_radiation_gain: f64,
    /// 3D virtual microphone position in watch coordinates ($\text{mm}$).
    pub mic_pos_mm: [f64; 3],
    /// Microphone sensitivity gain multiplier.
    pub mic_gain: f64,
    /// Deterministic PRNG state for blowtorch turbulence and $\text{LN}_2$ Leidenfrost boiling noise.
    rng_state: u64,
    /// Low-pass filter state for blowtorch combustion roar.
    torch_lp1: f64,
    torch_lp2: f64,
    /// High-pass / band-pass state for $\text{LN}_2$ boiling sizzle.
    ln2_bp: f64,
    /// Continuous 48 kHz phase accumulator for the 50 Hz + 100 Hz AC degaussing hum ($\text{rad}$).
    degauss_phase_rad: f64,
    /// Continuous 48 kHz phase accumulator for the 120 Hz + 240 Hz HV plasma arc buzz ($\text{rad}$).
    arc_buzz_phase_rad: f64,
    /// Peak acoustic pressure at the microphone during the last rendered block ($\text{Pa}$).
    pub last_peak_pa: f64,
    /// RMS acoustic pressure at the microphone during the last rendered block ($\text{Pa}$).
    pub last_rms_pa: f64,
    /// Unweighted, slow (1 s) time-weighted sound pressure level at the microphone [dB SPL].
    pub last_spl_db: f64,
    /// ISO 532-1 stationary Zwicker loudness ($\text{sone}$) from `fs-psycho`.
    pub last_loudness_sone: f64,
    /// ISO 532-1 loudness level ($\text{phon}$) from `fs-psycho`.
    pub last_loudness_phon: f64,
    /// DIN 45692 psychoacoustic sharpness ($\text{acum}$) from `fs-psycho`.
    pub last_sharpness_acum: f64,
    meter: BandMeter,
    /// Events waiting for their sample, by lab time.
    queue: VecDeque<AcousticEvent>,
    /// Lab time of the next audio sample (follows the simulation clock).
    audio_clock_s: f64,
    /// Latest simulated lab time the queue has been filled to.
    sim_clock_s: f64,
}

const CASE_POS_MM: [f64; 3] = [0.0, -22.0, 0.0];
const PLATE_POS_MM: [f64; 3] = [0.0, 0.0, 0.0];
const BARREL_POS_MM: [f64; 3] = [0.0, 11.5, 0.8];
const ESC_POS_MM: [f64; 3] = [0.0, -11.0, 1.5];

impl WatchAcousticSynth {
    #[must_use]
    pub fn new() -> Self {
        let shell = bassine_shell_spectrum();
        let specs = watch_mode_specs();
        let modal_time_model = build_modal_model(&specs, [1.0; MODAL_COUNT], [1.0; MODAL_COUNT]);
        let modal_workspace = ModalAcousticWorkspace::new(&modal_time_model);

        Self {
            specs,
            modal_time_model,
            modal_workspace,
            sync_cache: SyncCache::default(),
            case_shell_stiffness_trace_n_m: shell.stiffness_trace_n_m,
            aperture_radiation_gain: 1.0,
            // Default studio close-mic position: 15 mm above the 6 o'clock Tourbillon carriage
            mic_pos_mm: [0.0, -11.0, 15.0],
            mic_gain: 1.0,
            rng_state: 0x853C_49E6_748F_EA9B,
            torch_lp1: 0.0,
            torch_lp2: 0.0,
            ln2_bp: 0.0,
            degauss_phase_rad: 0.0,
            arc_buzz_phase_rad: 0.0,
            last_peak_pa: 0.0,
            last_rms_pa: 0.0,
            last_spl_db: 0.0,
            last_loudness_sone: 0.0,
            last_loudness_phon: 0.0,
            last_sharpness_acum: 0.0,
            meter: BandMeter::new(),
            queue: VecDeque::with_capacity(256),
            audio_clock_s: f64::NAN,
            sim_clock_s: 0.0,
        }
    }

    /// Queue an event to sound at its own lab time.
    pub fn push_event(&mut self, event: AcousticEvent) {
        // While nobody is listening the backlog is bounded: oldest first out.
        while self.queue.len() >= 1024 {
            self.queue.pop_front();
        }
        self.queue.push_back(event);
    }

    /// The simulation has reached `lab_time_s`.
    pub fn advance_sim_clock(&mut self, lab_time_s: f64) {
        self.sim_clock_s = lab_time_s;
    }

    #[inline]
    fn next_white_noise(&mut self) -> f64 {
        // SplitMix64 deterministic PRNG
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    }

    #[inline]
    fn distance_attenuation_from(&self, src_mm: [f64; 3]) -> f64 {
        let dx = self.mic_pos_mm[0] - src_mm[0];
        let dy = self.mic_pos_mm[1] - src_mm[1];
        let dz = self.mic_pos_mm[2] - src_mm[2];
        let dist_mm = (dx * dx + dy * dy + dz * dz).sqrt().max(5.0);
        // Reference close-mic calibration at 15 mm = 1.0
        (15.0 / dist_mm).clamp(0.04, 3.0)
    }

    /// Update the unified exact ZOH modal bank's frequencies and damping when
    /// the thermal, melt, oil, or cavity-air state moves beyond threshold.
    /// Incorporates Norris-Photiadis Zener TED (`SlabThermoelasticBending`),
    /// Landau-Lifshitz Stokes viscous boundary-layer air loss (`plate_viscous_layer`),
    /// and Wiener-Hopf Levine-Schwinger tourbillon aperture impedance (`fs_duct`).
    pub fn sync_multiphysics(&mut self, mp: &MultiphysicsState) {
        let case_melt = mp.case_band_melt_fraction();
        let case_temp = mp.heat_port_temperatures_k()[4];
        let env = &mp.environment;
        let esc_temp = env.escapement.temperature_k;
        let esc_oil_um = env.escapement.oil_m * 1.0e6;
        let immersion =
            ((env.escapement.liquid_gold_m + env.escapement.solid_gold_m) / 1.0e-3).clamp(0.0, 1.0);
        let p_atm = mp.inputs.ambient_pressure_atm.clamp(0.0, 5.0);

        if self.sync_cache.valid
            && (case_temp - self.sync_cache.case_temp_k).abs() < 0.35
            && (case_melt - self.sync_cache.case_melt).abs() < 0.005
            && (esc_temp - self.sync_cache.esc_temp_k).abs() < 0.35
            && (esc_oil_um - self.sync_cache.esc_oil_um).abs() < 0.25
            && (immersion - self.sync_cache.immersion).abs() < 0.005
            && (p_atm - self.sync_cache.p_atm).abs() < 0.02
        {
            return;
        }
        self.sync_cache = SyncCache {
            case_temp_k: case_temp,
            case_melt,
            esc_temp_k: esc_temp,
            esc_oil_um,
            immersion,
            p_atm,
            valid: true,
        };

        let oil_damping = 1.0 + 0.08 * (esc_oil_um - 2.0).max(0.0);

        // Evaluate Norris-Photiadis coupled Zener thermoelastic damping of the 18k Gold shell
        let gold_e_ratio = gold_modulus_ratio(case_temp, case_melt);
        let e_pa = 79.0e9 * gold_e_ratio;
        let nu = 0.42;
        let q_diag = e_pa / (1.0 - nu * nu);
        let q_off = nu * q_diag;
        let q_shear = e_pa / (2.0 * (1.0 + nu));
        let plane_stress_pa = [
            q_diag, q_off, 0.0, q_off, q_diag, 0.0, 0.0, 0.0, q_shear,
        ];
        let ref_case_hz = self.specs[1].freq_hz;
        let shell_h_m: f64 = 1.35e-3;
        let d11_elastic = q_diag * shell_h_m.powi(3) / 12.0;
        let ted_multiplier = SlabThermoelasticBending::new_coupled(
            plane_stress_pa,
            [14.2e-6, 14.2e-6, 0.0],
            case_temp.clamp(70.0, 1400.0),
            15_580.0 * 132.0,
            195.0,
            shell_h_m,
        )
        .and_then(|ted| ted.loss_matrix(TAU * ref_case_hz))
        .map(|loss| {
            let eta_ted = (loss[0] / d11_elastic.max(1.0e-12)).abs();
            (1.0_f64 + 80.0 * eta_ted).clamp(0.85, 2.2)
        })
        .unwrap_or(1.0);

        // Evaluate Stokes viscous air layer loss and Levine-Schwinger aperture impedance
        let gas_temp_k = case_temp.clamp(220.0, 365.0);
        let gas_p_pa = (p_atm * 101_325.0).max(1_000.0);
        let mut air_visc_multiplier = 1.0;
        if let Ok(gas) = GasState::try_new_moist_air(gas_temp_k, gas_p_pa, 0.35) {
            if let Ok(visc) =
                plate_viscous_layer(15_580.0 * 1.35e-3, TAU * ref_case_hz, 0.12, 2, &gas)
            {
                air_visc_multiplier = (1.0 + 400.0 * visc.loss_factor).clamp(0.9, 1.6);
            }
            let ls_q = LsQuadrature { nodes: 32 };
            if let Ok(z_rad) = levine_schwinger_impedance(&gas, 0.0085, TAU * 4_320.0, ls_q) {
                let z0 = gas.density * gas.sound_speed / (core::f64::consts::PI * 0.0085 * 0.0085);
                let norm_re = (z_rad.re / z0.max(1.0)).clamp(0.01, 2.0);
                self.aperture_radiation_gain = (0.88 + 0.35 * norm_re.sqrt()).clamp(0.75, 1.35);
            }
        }

        let case_freq_scale = gold_e_ratio.sqrt().clamp(0.45, 1.08);
        let case_damp_scale =
            (1.0 + 12.0 * case_melt) * oil_damping * ted_multiplier * air_visc_multiplier;
        let steel = &library().carbon_steel_hairspring;
        let esc_freq_scale = (steel.youngs_modulus(esc_temp) / steel.e_ref)
            .sqrt()
            .clamp(0.55, 1.08);

        let mut freq_scales = [1.0; MODAL_COUNT];
        let mut damp_scales = [1.0; MODAL_COUNT];
        for m in 0..MODAL_COUNT {
            match self.specs[m].group {
                ModeGroup::Case => {
                    freq_scales[m] = case_freq_scale;
                    damp_scales[m] = case_damp_scale;
                }
                ModeGroup::Plate | ModeGroup::Barrel => {
                    freq_scales[m] = esc_freq_scale;
                    damp_scales[m] = oil_damping * air_visc_multiplier;
                }
                ModeGroup::Escapement => {
                    freq_scales[m] = esc_freq_scale;
                    damp_scales[m] = oil_damping * (1.0 + 4.0 * immersion) * air_visc_multiplier;
                }
            }
        }

        // Preserve live modal states with elastic-energy-continuous displacement scaling
        // across retuning (`omega_new * q_new = omega_old * q_old`).
        let mut preserved = [ModalAcousticState::default(); MODAL_COUNT];
        let old_modes = self.modal_time_model.modes();
        let old_states = self.modal_time_model.states();
        let mut rebuilt = build_modal_model(&self.specs, freq_scales, damp_scales);
        let new_modes = rebuilt.modes();
        for m in 0..MODAL_COUNT {
            let ratio = old_modes[m].angular_frequency_rad_s / new_modes[m].angular_frequency_rad_s;
            preserved[m] = ModalAcousticState {
                displacement_m_sqrt_kg: old_states[m].displacement_m_sqrt_kg * ratio,
                velocity_m_sqrt_kg_per_s: old_states[m].velocity_m_sqrt_kg_per_s,
            };
        }
        let _ = rebuilt.restore_states(&preserved);
        self.modal_time_model = rebuilt;
    }

    fn excite_pattern(&mut self, weights: [f64; MODAL_COUNT], e: f64) {
        let mut imp = [0.0; MODAL_COUNT];
        for (m, w) in weights.iter().enumerate() {
            if *w != 0.0 {
                imp[m] = (w * e).clamp(-4.0, 4.0);
            }
        }
        let _ = self
            .modal_time_model
            .apply_impulse_into(&imp, &mut self.modal_workspace);
    }

    /// Excite the unified structural modal bank with one contact event. Modal
    /// velocity jumps scale with the contact impulse (normalised to a typical
    /// lock drop, ~1 µN s); which modes ring depends on where the contact is.
    pub fn trigger_event(&mut self, event: AcousticEvent, mp: &MultiphysicsState) {
        let esc_oil_um = mp.environment.escapement.oil_m * 1.0e6;
        // Excess oil cushions the high-frequency ruby/steel impact harmonics.
        let hf_cushion = (1.0 / (1.0 + 0.06 * (esc_oil_um - 2.5).max(0.0))).clamp(0.12, 1.0);
        const LOCK: [f64; MODAL_COUNT] =
            [0.24, 0.32, 0.28, 0.45, 0.52, 0.0, 0.68, 0.75, 0.58, 0.82, 0.64, 0.48];
        const PIN: [f64; MODAL_COUNT] =
            [0.0, 0.0, 0.0, 0.18, 0.0, 0.0, 0.42, 0.55, 0.0, 0.48, 0.35, 0.0];
        const SLIDE: [f64; MODAL_COUNT] =
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.22, 0.0, 0.38, 0.0, 0.30];
        const BANK: [f64; MODAL_COUNT] =
            [0.10, 0.12, 0.0, 0.40, 0.30, 0.0, 0.50, 0.30, 0.25, 0.0, 0.0, 0.0];
        const CLICK: [f64; MODAL_COUNT] =
            [0.30, 0.0, 0.0, 0.0, 0.65, 0.95, 0.0, 0.45, 0.0, 0.0, 0.38, 0.0];
        match event {
            AcousticEvent::Contact { kind, is_lock, impulse_n_s, .. } => {
                let e = (impulse_n_s / 1.0e-6).sqrt().clamp(0.0, 2.5);
                let mut w = match kind {
                    ContactKind::EntryStoneTooth | ContactKind::ExitStoneTooth => {
                        if is_lock { LOCK } else { SLIDE }
                    }
                    ContactKind::PinFork => PIN,
                    ContactKind::Banking => BANK,
                    ContactKind::GuardRoller => SLIDE,
                };
                // Tick and tock: the entry and exit stones load the lever differently.
                if matches!(kind, ContactKind::ExitStoneTooth) {
                    for (m, x) in w.iter_mut().enumerate() {
                        *x *= if m < 6 { 1.10 } else { 0.90 };
                    }
                }
                for x in w.iter_mut().skip(6) {
                    *x *= hf_cushion;
                }
                self.excite_pattern(w, 0.85 * e);
            }
            AcousticEvent::RatchetClick { energy_j, .. } => {
                let e = (energy_j / 1.44e-5).sqrt().clamp(0.0, 2.0);
                self.excite_pattern(CLICK, 0.72 * e);
            }
            AcousticEvent::BridleSlip { energy_j, .. } => {
                let e = (energy_j / 1.0e-4).sqrt().clamp(0.0, 2.0);
                self.excite_pattern([0.4, 0.3, 0.0, 0.5, 0.6, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], e);
            }
            AcousticEvent::Shock { g_peak, .. } => {
                let e = (g_peak / 500.0).sqrt().clamp(0.15, 2.2);
                self.excite_pattern(
                    [1.35, 1.10, 0.85, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65],
                    e,
                );
            }
            AcousticEvent::ArcDischarge { energy_j, .. } => {
                // Sharp high-voltage plasma breakdown snap exciting all structural & crystal modes.
                let e = (energy_j / 2.5).sqrt().clamp(0.35, 2.6);
                self.excite_pattern(
                    [0.95, 1.10, 1.05, 0.85, 0.90, 0.70, 1.15, 1.35, 1.45, 1.30, 1.40, 1.60],
                    e,
                );
            }
            AcousticEvent::SapphireCrack { intensity, .. } => {
                // Razor-sharp crystalline corundum fracture transient dominated by high-Q modes 8..12.
                let e = intensity.sqrt().clamp(0.25, 2.2);
                self.excite_pattern(
                    [0.25, 0.35, 0.40, 0.20, 0.30, 0.15, 0.55, 0.90, 1.45, 1.55, 1.75, 1.95],
                    e,
                );
            }
        }
    }

    /// Synthesize `out.len()` mono audio samples at $48\text{ kHz}$ into `out`.
    pub fn render_samples(&mut self, mp: &MultiphysicsState, out: &mut [f32]) {
        self.sync_multiphysics(mp);
        // Keep the audio clock within a quarter second behind the simulation;
        // during fast-forward the backlog of events is dropped.
        let block_s = out.len() as f64 / AUDIO_SAMPLE_RATE_HZ;
        if !self.audio_clock_s.is_finite() || self.sim_clock_s - self.audio_clock_s > 0.25 + block_s {
            self.audio_clock_s = self.sim_clock_s - block_s;
            let cutoff = self.audio_clock_s - 0.05;
            self.queue.retain(|e| event_time(e) >= cutoff);
        }

        let p_atm = mp.inputs.ambient_pressure_atm.clamp(0.0, 5.0);
        // Airborne acoustic transmission factor (vanishes toward structure-borne floor in a bell-jar vacuum)
        let air_coupling = (0.08 + 0.92 * (p_atm / (p_atm + 0.30))).clamp(0.08, 1.35);

        let atten_case = self.distance_attenuation_from(CASE_POS_MM);
        let atten_plate = self.distance_attenuation_from(PLATE_POS_MM);
        let atten_barrel = self.distance_attenuation_from(BARREL_POS_MM);
        let atten_esc = self.distance_attenuation_from(ESC_POS_MM);
        let atten_torch = self.distance_attenuation_from(mp.inputs.blowtorch_pos_mm);
        let atten_ln2 = self.distance_attenuation_from(mp.inputs.ln2_pos_mm);
        let atten_air = self.distance_attenuation_from(mp.inputs.air_jet_pos_mm);
        let atten_arc = self.distance_attenuation_from(mp.arc_strike_mm);

        let torch_power = mp.inputs.blowtorch_power.clamp(0.0, 1.0);
        let air_power = mp.inputs.air_jet_power.clamp(0.0, 1.0);
        let ln2_boil_level =
            ((mp.ln2_boiling_power_w / 18.0) + 0.6 * mp.inputs.ln2_pour_rate).clamp(0.0, 1.5);
        let degauss_level = mp.degauss_level();
        let arc_level = if mp.arc_active && mp.arc_current_a > 1.0e-3 {
            (mp.arc_current_a / 4.0).sqrt().clamp(0.12, 1.6)
        } else {
            0.0
        };
        let arc_dphase = TAU * 120.0 / AUDIO_SAMPLE_RATE_HZ;

        let mut peak = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        let zero_forces = [0.0; MODAL_COUNT];
        let degauss_dphase = TAU * 50.0 / AUDIO_SAMPLE_RATE_HZ;
        let aperture_gain = self.aperture_radiation_gain;

        // Prepare 3D Farassat retarded dipole observer (fs_aeroac::curle3d::CompactForceObserver)
        // from the blowtorch impingement point to the virtual condenser microphone
        let curle_observer = if torch_power > 1.0e-3 {
            FluidAcousticState::try_new(1.18 * p_atm.max(0.05), 343.2)
                .ok()
                .and_then(|ac| {
                    let obs_m = [
                        self.mic_pos_mm[0] * 1.0e-3,
                        self.mic_pos_mm[1] * 1.0e-3,
                        self.mic_pos_mm[2] * 1.0e-3,
                    ];
                    let src_m = [
                        mp.inputs.blowtorch_pos_mm[0] * 1.0e-3,
                        mp.inputs.blowtorch_pos_mm[1] * 1.0e-3,
                        (mp.inputs.blowtorch_pos_mm[2] - 2.0) * 1.0e-3,
                    ];
                    CompactForceObserver::new(ac, obs_m, src_m).ok()
                })
        } else {
            None
        };

        let dt_sample = 1.0 / AUDIO_SAMPLE_RATE_HZ;
        for sample in out.iter_mut() {
            // 0. Fire the contact events that fall on this sample.
            while let Some(ev) = self.queue.front().copied() {
                if event_time(&ev) > self.audio_clock_s {
                    break;
                }
                self.queue.pop_front();
                self.trigger_event(ev, mp);
            }
            self.audio_clock_s = (self.audio_clock_s + dt_sample).min(self.sim_clock_s);

            // 1. Step the single authoritative fs_modal::time exact ZOH modal bank
            //    and radiate each mode group to the 3D virtual microphone.
            let _ = self
                .modal_time_model
                .step_into(&zero_forces, &mut self.modal_workspace);
            let st = self.modal_time_model.states();
            let m_case = st[0].velocity_m_sqrt_kg_per_s
                + st[1].velocity_m_sqrt_kg_per_s
                + st[2].velocity_m_sqrt_kg_per_s;
            let m_plate = st[3].velocity_m_sqrt_kg_per_s + st[4].velocity_m_sqrt_kg_per_s;
            let m_barrel = st[5].velocity_m_sqrt_kg_per_s;
            let m_esc = st[6].velocity_m_sqrt_kg_per_s
                + st[7].velocity_m_sqrt_kg_per_s
                + st[8].velocity_m_sqrt_kg_per_s
                + st[9].velocity_m_sqrt_kg_per_s
                + st[10].velocity_m_sqrt_kg_per_s
                + st[11].velocity_m_sqrt_kg_per_s;

            let mut sig = air_coupling
                * 0.21
                * (atten_case * m_case
                    + atten_plate * m_plate
                    + atten_barrel * m_barrel
                    + atten_esc * aperture_gain * m_esc);

            // 2. Virtual Blowtorch laminar/subsonic micro-jet hiss + 3D Farassat Curle dipole radiation
            if torch_power > 1.0e-3 {
                let w = self.next_white_noise();
                let prev_lp1 = self.torch_lp1;
                self.torch_lp1 += 0.032 * (w - self.torch_lp1);
                self.torch_lp2 += 0.12 * (w - self.torch_lp2);
                let jet_roar = 0.72 * self.torch_lp1 + 0.28 * (self.torch_lp2 - self.torch_lp1);
                let curle_pa = curle_observer
                    .and_then(|obs| {
                        let f_z = -0.0008 * torch_power * jet_roar;
                        let f_dot_z =
                            -0.0008 * torch_power * (self.torch_lp1 - prev_lp1) * AUDIO_SAMPLE_RATE_HZ;
                        obs.pressure_at_retarded([0.0, 0.0, f_z], [0.0, 0.0, f_dot_z])
                            .ok()
                    })
                    .unwrap_or(0.0)
                    .clamp(-0.12, 0.12);
                sig += air_coupling
                    * atten_torch
                    * (0.018 * torch_power * jet_roar + 0.025 * curle_pa);
            }

            // 2b. Compressed Air Nozzle pneumatic shear hiss
            if air_power > 1.0e-3 {
                let w = self.next_white_noise();
                self.torch_lp2 += 0.24 * (w - self.torch_lp2);
                sig += air_coupling * 0.016 * air_power * atten_air * self.torch_lp2;
            }

            // 3. Liquid Nitrogen (LN2) Leidenfrost vapor-film sizzle & nucleate boiling crackle
            if ln2_boil_level > 1.0e-3 {
                let w = self.next_white_noise();
                let hp = w - self.ln2_bp;
                self.ln2_bp += 0.32 * hp;
                let crackle = if w > 0.965 { (w - 0.965) * 22.0 } else { 0.0 };
                sig += 0.065 * ln2_boil_level * atten_ln2 * (0.55 * hp + crackle);
            }

            // 4. Degauss coil: 50 Hz drive with its 100 Hz magnetostriction hum
            if degauss_level > 1.0e-3 {
                self.degauss_phase_rad = (self.degauss_phase_rad + degauss_dphase) % TAU;
                let hum = 0.045
                    * degauss_level
                    * (self.degauss_phase_rad.sin()
                        + 0.35 * (2.0 * self.degauss_phase_rad).sin());
                sig += hum;
            }

            // 5. High-voltage plasma arc corona buzz (120/240/360 Hz + spiky ionization crackle)
            if arc_level > 1.0e-3 {
                self.arc_buzz_phase_rad = (self.arc_buzz_phase_rad + arc_dphase) % TAU;
                let w = self.next_white_noise();
                let spike = if w.abs() > 0.94 { w * 7.5 } else { 0.35 * w };
                let buzz = 0.45 * self.arc_buzz_phase_rad.sin()
                    + 0.30 * (2.0 * self.arc_buzz_phase_rad).sin()
                    + 0.20 * (3.0 * self.arc_buzz_phase_rad).sin();
                sig += air_coupling * atten_arc * 0.060 * arc_level * (buzz + 0.55 * spike);
            }

            let scaled = soft_clip(sig * self.mic_gain * OUTPUT_TRIM);
            let pa = sig.clamp(-4.0, 4.0) * 0.25;
            peak = peak.max(pa.abs());
            sum_sq += pa * pa;
            self.meter.push(pa);
            *sample = scaled as f32;
        }

        self.last_peak_pa = peak;
        self.last_rms_pa = if out.is_empty() {
            0.0
        } else {
            (sum_sq / (out.len() as f64)).sqrt()
        };

        // 5. Slow-weighted SPL, and ISO 532-1 loudness / DIN 45692 sharpness
        if !out.is_empty() {
            self.last_spl_db = BandMeter::level_db(self.meter.ms_total).clamp(0.0, 140.0);
            let mut levels = [0.0; N_THIRD_OCTAVE_BANDS];
            for (l, ms) in levels.iter_mut().zip(self.meter.ms) {
                *l = BandMeter::level_db(ms);
            }
            if let Ok(loud) = loudness_stationary(&levels, SoundField::Free) {
                self.last_loudness_sone = loud.sones;
                self.last_loudness_phon = phon_from_sone(loud.sones).unwrap_or(0.0);
                self.last_sharpness_acum = sharpness_din(&loud.specific).unwrap_or(0.0);
            }
        }
    }
}

fn event_time(e: &AcousticEvent) -> f64 {
    match *e {
        AcousticEvent::Contact { lab_time_s, .. }
        | AcousticEvent::RatchetClick { lab_time_s, .. }
        | AcousticEvent::BridleSlip { lab_time_s, .. }
        | AcousticEvent::Shock { lab_time_s, .. }
        | AcousticEvent::ArcDischarge { lab_time_s, .. }
        | AcousticEvent::SapphireCrack { lab_time_s, .. } => lab_time_s,
    }
}

/// Young's modulus of the 18k case relative to room temperature: linear
/// softening with homologous temperature (about half at the solidus), and
/// the shell loses its stiffness as it melts.
fn gold_modulus_ratio(t_k: f64, melt: f64) -> f64 {
    let gold = &library().gold;
    let th = ((t_k - T_REF_K) / (gold.t_solidus_k - T_REF_K)).clamp(-0.3, 1.0);
    ((1.0 - 0.5 * th) * (1.0 - melt.clamp(0.0, 1.0))).clamp(0.05, 1.15)
}

impl Default for WatchAcousticSynth {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bassine_shell_eigenmodes_are_certified_from_fem_shell() {
        let spec = bassine_shell_spectrum();
        println!(
            "Bassine 18k gold FEM shell modes: {:?} Hz, k_trace = {:.3e} N/m, certified = {}",
            spec.freqs_hz, spec.stiffness_trace_n_m, spec.certified_from_fem
        );
        assert!(spec.certified_from_fem, "expected FEM-certified Bassine shell modes: {spec:?}");
        assert!(spec.freqs_hz[0] > 200.0 && spec.freqs_hz[0] < spec.freqs_hz[1]);
        assert!(spec.freqs_hz[1] < spec.freqs_hz[2] && spec.freqs_hz[2] < 20_000.0);
        assert!(spec.stiffness_trace_n_m > 1.0e6, "stiffness trace {}", spec.stiffness_trace_n_m);
    }
}
