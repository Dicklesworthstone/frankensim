//! Declarative composable instrument-chain lowerer and renderer
//! (bead `frankensim-rc-1109-root-3gc12.29.57`).
//!
//! No instrument-specific physics module exists here: every part in a
//! `frankensim.instrument-chain.v1` description file lowers directly to the
//! workspace's existing physics owners and composes them across explicit ports:
//!
//! - Mechanical sources:
//!   - `prestressed-string`: stiff-string eigenfrequencies from
//!     [`fs_modal::pinned_span::prestressed_beam_omega`] stepped with exact-ZOH
//!     modal rotors (single owner; transducers read without duplicating state).
//!   - `beating-reed-on-plate`: [`fs_couple::render::ReedBoreVoice`] coupled
//!     through its port graph to a [`fs_couple::thin_plate::PlateBank`] of
//!     [`fs_couple::thin_plate::certified_radiators`] assembled from `fs-plate`
//!     DKT modes.
//! - Transducers:
//!   - `faraday-magnetostatic`: 2-D planar magnetostatic field bake via
//!     [`fs_couple::pickup::field::MaterialPickupMap::compile`] (`fs-em` +
//!     `fs-feec` + `fs-solver`) bound into [`fs_couple::pickup::Pickup`].
//!     Zero magnet remanence runs the same mesh with unmagnetized pole cells and
//!     produces exact `0.0 V` EMF (exact silence).
//! - Electrical stages:
//!   - `cable-tone`: pickup winding inductance/resistance, cable capacitance,
//!     and tone pot/capacitor solved by [`fs_phs::circuit::assemble_circuit`]
//!     and audited per sample via [`fs_phs::circuit::CircuitDae::step_audited`].
//!   - `triode-12ax7`: Koren-class vacuum triode nonlinear island
//!     [`fs_phs::device::TriodeStage`], logging DC supply energy drawn vs
//!     downstream loudspeaker electrical energy.
//!   - `diode-clipper` (optional): [`fs_phs::device::DiodeClipper`] silicon
//!     antiparallel pair.
//! - Electroacoustic & room stages:
//!   - `ts-sealed-cabinet`: [`fs_couple::speaker::TsDriver`] with sealed
//!     cabinet compliance and optional `fs-plate`-derived [`PanelMode`].
//!   - `room` (optional, audition-only): 3-D Allen–Berkley image-source room
//!     ([`crate::room`]), written alongside — never replacing — the calibrated
//!     anechoic 1 m mono WAV graded by `instrgrade`.

use core::f64::consts::{PI, TAU};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use fs_blake3::hash_domain;
use fs_couple::{ModuleWindowAudit, PortedModule};
use fs_couple::pcm_wav::{encode_pcm16_wav, encode_pcm16_wav_interleaved};
use fs_couple::pickup::field::{MaterialPickupMap, PickupFieldConfig, PlanarPickupSpec};
use fs_couple::pickup::{Pickup, PickupPose};
use fs_couple::render::ReedBoreVoice;
use fs_couple::speaker::{PanelMode, TsCard, TsDriver};
use fs_couple::thin_plate::{PlateBank, certified_radiators};
use fs_duct::{Duct, Segment, Termination};
use fs_em::planar::permanent::{PlanarMagneticMaterial, PlanarRecoilMaterial};
use fs_em::winding::WindingConfig;
use fs_evidence::ValidityDomain;
use fs_exec::{CancelGate, Cx};
use fs_feec::weighted::WeightedAssemblyLimits;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::field_storage::permanent::{
    FIELD_STRENGTH_DIMS, FLUX_DENSITY_DIMS, RECOIL_MAXIMUM_PARALLEL_FIELD_PROPERTY,
    RECOIL_MAXIMUM_TRANSVERSE_FIELD_PROPERTY, RECOIL_MINIMUM_PARALLEL_FIELD_PROPERTY,
    RECOIL_PERMEABILITY_PROPERTY, REMANENT_FLUX_DENSITY_PROPERTY, ResolvedRecoilMaterial,
};
use fs_material::field_storage::{MAGNETIC_PERMEABILITY_DIMS, MAGNETIC_PERMEABILITY_PROPERTY};
use fs_material::gas::{GasSpec, GasState};
use fs_material::state_point::{
    MaterialPropertySelection, ResolvedMaterialStatePoint, ScalarAdmissibility,
    ScalarPropertyRequirement, resolve_material_state_point,
};
use fs_math::det;
use fs_modal::pinned_span::prestressed_beam_omega;
use fs_phs::circuit::{Branch, CircuitDae, CircuitGraph, assemble_circuit};
use fs_phs::device::{DiodeClipper, DiodePairCard, TriodeCard, TriodeStage};
use fs_qty::{Density, DynViscosity, Pressure};
use fs_rep_mesh::{Metric2, TriComplex2};
use fs_scenario::{BeatingReed, ThinPlate};
use fs_solver::CheckedCgConfig;

use crate::room::{
    MicPlacement, MicPolar, RoomSpec, SourcePlacement, accumulate_stereo_stem, compute_room_impulse,
};

/// Schema identifier on line 1 of every `.chain` description file.
pub const CHAIN_SCHEMA: &str = "frankensim.instrument-chain.v1";

/// Hash domain matching `apps/instrument-lab/tools/instrgrade/decompose.py`.
pub const MUSIC_RENDER_WAV_DOMAIN: &str = "org.frankensim.fs-couple.music-render-wav.v1";

/// Vacuum magnetic permeability [H/m].
const MU_0: f64 = 4.0e-7 * PI;

/// One note event in a string performance (single note or phrase).
#[derive(Debug, Clone, PartialEq)]
pub struct NoteEvent {
    /// Onset time [s].
    pub onset_s: f64,
    /// Optional note name for provenance / grading (e.g. `"E2"`).
    pub note_name: String,
    /// Speaking length ratio (1.0 = open string; `< 1.0` = fretted shortening
    /// `f0_open / f0_note`, changing physical string length at fixed tension).
    pub freq_hz: f64,
    /// Pluck or strike station as a fraction of active speaking length in `(0, 1)`.
    pub station_frac: f64,
    /// Peak initial string deflection [m] (`0.0` for pure hammer-velocity strike).
    pub pluck_height_m: f64,
    /// Peak initial string velocity [m/s] (`0.0` for pure static release pluck).
    pub strike_velocity_m_s: f64,
    /// Optional exponential hammer/pick rolloff mode index (`<= 0` disables rolloff).
    pub contact_cutoff_mode: f64,
    /// Optional muting/damping time [s] (`None` rings until end or next note).
    pub duration_s: Option<f64>,
}

/// Mechanical string description lowered to `prestressed_beam_omega` + exact-ZOH rotors.
#[derive(Debug, Clone, PartialEq)]
pub struct StringSourceSpec {
    /// Open speaking length [m].
    pub length_m: f64,
    /// String tension [N].
    pub tension_n: f64,
    /// Linear mass density [kg/m].
    pub lin_density_kg_m: f64,
    /// Bending stiffness `E * I` [N m^2].
    pub bending_stiffness_n_m2: f64,
    /// Number of retained modes.
    pub n_modes: usize,
    /// Frequency-independent base damping ratio `zeta_0`.
    pub damping_base: f64,
    /// Frequency-squared damping coefficient `zeta_2` at 1 kHz.
    pub damping_quad_1khz: f64,
    /// Relative magnetic permeability of the string alloy (`1.0` = non-magnetic).
    pub magnetic_mu_r: f64,
    /// Global multiplier on excitation amplitude/speed (default `1.0`).
    pub velocity_scale: f64,
    /// Ordered note events (at least one).
    pub notes: Vec<NoteEvent>,
}

/// Beating-reed-on-plate source description lowered to `ReedBoreVoice` + `certified_radiators`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReedPlateSourceSpec {
    pub duct_length_m: f64,
    pub duct_radius_m: f64,
    pub duct_outlet_radius_m: f64,
    pub reed: BeatingReed,
    pub plate: ThinPlate,
    pub listener_m: f64,
    pub temperature_k: f64,
    pub pressure_pa: f64,
    pub output_channel: ReedPlateOutput,
}

/// Which physical channel of the reed-on-plate coupling is written to the primary WAV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReedPlateOutput {
    /// Exterior radiated pressure (`plate_pa + jet_pa` at `listener_m`).
    Radiated,
    /// Coupled mouthpiece + radiated pressure (`p_bore + plate_pa + jet_pa`).
    Coupled,
}

/// Mechanical source variants supported by the generic chain lowerer.
#[derive(Debug, Clone, PartialEq)]
pub enum SourceSpec {
    PrestressedString(StringSourceSpec),
    BeatingReedOnPlate(ReedPlateSourceSpec),
}

/// Magnetostatic Faraday pickup description lowered to `MaterialPickupMap` + `Pickup`.
#[derive(Debug, Clone, PartialEq)]
pub struct PickupSpec {
    /// Sensing station along open speaking length from nut (0) toward bridge (1).
    pub station_frac: f64,
    /// Rest pole-to-string gap [m].
    pub height_m: f64,
    /// Raised-cosine sensing window width as a fraction of speaking length.
    pub aperture_frac: f64,
    /// Magnet remanent flux density `B_r` [T] (`0.0` = unmagnetized pole -> exact silence).
    pub magnet_remanence_t: f64,
    /// Magnet recoil relative permeability `mu_r` (e.g. `3.5` for Alnico V).
    pub magnet_recoil_mu_r: f64,
    /// Coil turns `N`.
    pub turns: f64,
    /// Polepiece width [m].
    pub pole_width_m: f64,
    /// Effective planar depth along the string [m].
    pub depth_m: f64,
}

/// Passive pickup-coil + cable + volume/tone Kirchhoff network lowered to `fs_phs::circuit`.
#[derive(Debug, Clone, PartialEq)]
pub struct CableToneSpec {
    /// Pickup coil self-inductance [H] (`0.0` omits the series inductor).
    pub coil_inductance_h: f64,
    /// Pickup DC winding resistance [ohm].
    pub coil_resistance_ohm: f64,
    /// Instrument cable capacitance [F].
    pub cable_capacitance_f: f64,
    /// Parallel load resistance (volume pot || amp input) [ohm].
    pub load_resistance_ohm: f64,
    /// Tone potentiometer full resistance [ohm].
    pub tone_pot_ohm: f64,
    /// Tone capacitor [F].
    pub tone_capacitance_f: f64,
    /// Tone knob position in `[0.0, 1.0]` (`1.0` = bright/open, `0.0` = dark/rolled off).
    pub tone_knob: f64,
}

/// One-valve amplifier stage lowered to `fs_phs::device::TriodeStage` (+ optional `DiodeClipper`).
#[derive(Debug, Clone, PartialEq)]
pub struct AmpSpec {
    /// DC B+ supply voltage [V].
    pub supply_v: f64,
    /// Plate load resistor [ohm].
    pub rl_ohm: f64,
    /// Quiescent cathode/grid bias [V] (negative).
    pub bias_v: f64,
    /// Pre-grid volume/drive multiplier (scales cable output voltage into grid).
    pub volume: f64,
    /// Passive output transformer step-down ratio (`u_spk / v_plate_ac`, e.g. `0.01`).
    pub output_transformer_ratio: f64,
    /// Optional series resistance [ohm] for an antiparallel silicon `DiodeClipper`
    /// placed between the cable output and the valve grid (`None` disables).
    pub diode_clipper_r_ohm: Option<f64>,
}

/// Loudspeaker + sealed cabinet lowered to `fs_couple::speaker::TsDriver` + `fs-plate`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerSpec {
    pub card: TsCard,
    /// Optional sealed enclosure volume [m^3].
    pub box_volume_m3: Option<f64>,
    /// Optional cabinet panel (`ThinPlate` lowered via `fs-plate` to `PanelMode`).
    pub cabinet_panel: Option<ThinPlate>,
    /// Ambient air temperature [K].
    pub temperature_k: f64,
    /// Ambient air pressure [Pa].
    pub pressure_pa: f64,
}

/// Audition-only room observer lowered to `fs_instruments::room`.
#[derive(Debug, Clone, PartialEq)]
pub struct RoomObserverSpec {
    pub spec: RoomSpec,
    pub source_m: [f64; 3],
    pub mic_left_m: [f64; 3],
    pub mic_right_m: [f64; 3],
    pub seed: u64,
}

/// Optional grading metadata emitted to `<out>.grade-candidate.json` for `grade_run.py`.
#[derive(Debug, Clone, PartialEq)]
pub struct GradeSpec {
    pub inst: String,
    pub note: String,
    pub dyn_mark: String,
    pub kind: String,
    pub sul: Option<String>,
    pub t0: Option<f64>,
    pub t1: Option<f64>,
}

/// Complete declarative instrument chain parsed from a `.chain` file.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainDescription {
    pub id: String,
    pub family: String,
    pub provenance: String,
    pub sample_rate_hz: u32,
    pub duration_s: f64,
    pub full_scale_pa: Option<f64>,
    pub source: SourceSpec,
    pub pickup: Option<PickupSpec>,
    pub cable_tone: Option<CableToneSpec>,
    pub amp: Option<AmpSpec>,
    pub speaker: Option<SpeakerSpec>,
    pub room: Option<RoomObserverSpec>,
    pub grade: Option<GradeSpec>,
}

/// CLI / programmatic overrides applied cleanly to a parsed [`ChainDescription`].
#[derive(Debug, Clone, Default)]
pub struct ChainOverrides {
    pub pickup_station_frac: Option<f64>,
    pub pickup_height_m: Option<f64>,
    pub magnet_remanence_t: Option<f64>,
    pub volume: Option<f64>,
    pub tone_knob: Option<f64>,
    pub velocity_scale: Option<f64>,
    pub duration_s: Option<f64>,
    pub disable_room: bool,
}

/// Measured signal level at one stage boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct StageLevel {
    pub part: String,
    pub unit: String,
    pub rms: f64,
    pub peak: f64,
}

/// One measured harmonic partial of the output signal.
#[derive(Debug, Clone, PartialEq)]
pub struct PartialLine {
    pub index: usize,
    pub freq_hz: f64,
    pub magnitude_pa: f64,
    pub rel_db: f64,
}

/// Energy balance ledger across electrical and mechanical ports.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChainEnergyLedger {
    /// Total electrical energy drawn from the amplifier B+ supply [J].
    pub amp_supply_energy_j: f64,
    /// Total electrical energy delivered into loudspeaker terminals (`dt * u * i`) [J].
    pub speaker_input_energy_j: f64,
    /// Total energy dissipated inside the loudspeaker pHS (coil + mechanical + rad) [J].
    pub speaker_dissipated_j: f64,
    /// Worst per-sample Kirchhoff energy defect in the cable/tone DAE [J].
    pub cable_dae_worst_defect_j: f64,
    /// Worst per-sample pHS energy defect in the loudspeaker driver [J].
    pub speaker_phs_worst_defect_j: f64,
    /// Whether the reed-on-plate port-graph window energy audit passed (when applicable).
    pub reed_port_graph_green: Option<bool>,
}

/// Complete result of lowering and rendering a [`ChainDescription`].
#[derive(Debug, Clone)]
pub struct ChainRenderResult {
    pub description_id: String,
    pub sample_rate_hz: u32,
    pub anechoic_pa: Vec<f64>,
    pub full_scale_pa: f64,
    pub room_stereo_pa: Option<(Vec<f64>, Vec<f64>)>,
    pub stages: Vec<StageLevel>,
    pub partials: Vec<PartialLine>,
    pub reference_f0_hz: f64,
    pub spectral_centroid_hz: f64,
    pub energy: ChainEnergyLedger,
    pub pickup_flux_gain_v_s_per_m: Option<f64>,
    pub pickup_field_evaluations: Option<usize>,
    pub pickup_mode_gains: Vec<f64>,
    pub plate_mode_frequencies_hz: Vec<f64>,
    pub triode_bias_plate_v: Option<f64>,
    pub triode_worst_residual_a: Option<f64>,
    pub speaker_peak_excursion_m: Option<f64>,
    pub setup_seconds: f64,
    pub render_seconds: f64,
    pub wall_seconds: f64,
    pub audio_seconds: f64,
}

impl ChainRenderResult {
    /// Ratio of simulated audio duration to audio-loop compute time (`> 1.0` is faster than real time).
    #[must_use]
    pub fn realtime_factor(&self) -> f64 {
        let denom = if self.render_seconds > 0.0 {
            self.render_seconds
        } else {
            self.wall_seconds
        };
        if denom > 0.0 {
            self.audio_seconds / denom
        } else {
            f64::INFINITY
        }
    }
}

/// Typed refusal from parsing, lowering, or rendering a chain description.
#[derive(Debug, Clone)]
pub struct ChainError(pub String);

impl core::fmt::Display for ChainError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ChainError {}

fn err(msg: impl Into<String>) -> ChainError {
    ChainError(msg.into())
}

// ---------------------------------------------------------------------------
// Parsing `frankensim.instrument-chain.v1`
// ---------------------------------------------------------------------------

impl ChainDescription {
    /// Parse a tab-separated `frankensim.instrument-chain.v1` description file.
    pub fn from_tsv(text: &str, origin: &str) -> Result<Self, ChainError> {
        let mut lines = text.lines().enumerate();
        let first = loop {
            match lines.next() {
                Some((_, l)) if l.trim().is_empty() || l.trim_start().starts_with('#') => continue,
                Some((_, l)) => break l.trim(),
                None => return Err(err(format!("{origin}: empty description file"))),
            }
        };
        if first != CHAIN_SCHEMA {
            return Err(err(format!(
                "{origin}: first non-comment line must be {CHAIN_SCHEMA:?}, got {first:?}"
            )));
        }

        let mut kv: BTreeMap<String, String> = BTreeMap::new();
        let mut notes: Vec<NoteEvent> = Vec::new();
        for (line_idx, raw) in lines {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols[0] == "key" && cols.get(1) == Some(&"value") {
                continue;
            }
            if cols[0] == "note" {
                // note <onset_s> <note_name> <freq_hz> <station_frac> <pluck_height_m> <strike_vel_m_s> <cutoff_mode> [duration_s|-]
                if cols.len() < 8 {
                    return Err(err(format!(
                        "{origin}:{}: `note` row requires 8..=9 tab-separated columns",
                        line_idx + 1
                    )));
                }
                let parse_c = |idx: usize, name: &str| -> Result<f64, ChainError> {
                    cols[idx].parse::<f64>().map_err(|_| {
                        err(format!(
                            "{origin}:{}: invalid {name} {:?}",
                            line_idx + 1,
                            cols[idx]
                        ))
                    })
                };
                let duration_s = match cols.get(8).copied() {
                    None | Some("-") | Some("") => None,
                    Some(v) => Some(v.parse::<f64>().map_err(|_| {
                        err(format!("{origin}:{}: invalid note duration {v:?}", line_idx + 1))
                    })?),
                };
                notes.push(NoteEvent {
                    onset_s: parse_c(1, "onset_s")?,
                    note_name: cols[2].to_string(),
                    freq_hz: parse_c(3, "freq_hz")?,
                    station_frac: parse_c(4, "station_frac")?,
                    pluck_height_m: parse_c(5, "pluck_height_m")?,
                    strike_velocity_m_s: parse_c(6, "strike_velocity_m_s")?,
                    contact_cutoff_mode: parse_c(7, "contact_cutoff_mode")?,
                    duration_s,
                });
                continue;
            }
            if cols.len() < 2 {
                return Err(err(format!(
                    "{origin}:{}: expected key<TAB>value",
                    line_idx + 1
                )));
            }
            if kv.insert(cols[0].to_string(), cols[1].to_string()).is_some() {
                return Err(err(format!(
                    "{origin}:{}: duplicate key {:?}",
                    line_idx + 1,
                    cols[0]
                )));
            }
        }

        let req_str = |k: &str| -> Result<String, ChainError> {
            kv.get(k)
                .cloned()
                .ok_or_else(|| err(format!("{origin}: missing required key {k:?}")))
        };
        let req_f64 = |k: &str| -> Result<f64, ChainError> {
            let s = req_str(k)?;
            let v = s
                .parse::<f64>()
                .map_err(|_| err(format!("{origin}: key {k:?} invalid f64 {s:?}")))?;
            if !v.is_finite() {
                return Err(err(format!("{origin}: key {k:?} must be finite")));
            }
            Ok(v)
        };
        let opt_f64 = |k: &str| -> Result<Option<f64>, ChainError> {
            match kv.get(k).map(String::as_str) {
                None | Some("-") | Some("none") => Ok(None),
                Some(s) => {
                    let v = s
                        .parse::<f64>()
                        .map_err(|_| err(format!("{origin}: key {k:?} invalid f64 {s:?}")))?;
                    if !v.is_finite() {
                        return Err(err(format!("{origin}: key {k:?} must be finite")));
                    }
                    Ok(Some(v))
                }
            }
        };
        let req_usize = |k: &str| -> Result<usize, ChainError> {
            let s = req_str(k)?;
            s.parse::<usize>()
                .map_err(|_| err(format!("{origin}: key {k:?} invalid usize {s:?}")))
        };

        let id = req_str("description_id")?;
        let family = req_str("family")?;
        let provenance = req_str("provenance")?;
        let sample_rate_hz = req_str("audio.sample_rate_hz")?
            .parse::<u32>()
            .map_err(|_| err(format!("{origin}: invalid audio.sample_rate_hz")))?;
        if sample_rate_hz == 0 || sample_rate_hz > 192_000 {
            return Err(err(format!("{origin}: unsupported sample_rate_hz {sample_rate_hz}")));
        }
        let duration_s = req_f64("audio.duration_s")?;
        if duration_s <= 0.0 || duration_s > 60.0 {
            return Err(err(format!("{origin}: audio.duration_s must lie in (0, 60]")));
        }
        let full_scale_pa = opt_f64("audio.full_scale_pa")?;

        let source_kind = req_str("source.kind")?;
        let source = match source_kind.as_str() {
            "prestressed-string" => {
                if notes.is_empty() {
                    let f0 = req_f64("string.fundamental_hz")?;
                    let note_name = kv
                        .get("string.note")
                        .cloned()
                        .unwrap_or_else(|| "note".to_string());
                    notes.push(NoteEvent {
                        onset_s: 0.0,
                        note_name,
                        freq_hz: f0,
                        station_frac: req_f64("string.pluck_station_frac")?,
                        pluck_height_m: opt_f64("string.pluck_height_m")?.unwrap_or(0.0),
                        strike_velocity_m_s: opt_f64("string.strike_velocity_m_s")?.unwrap_or(0.0),
                        contact_cutoff_mode: opt_f64("string.contact_cutoff_mode")?.unwrap_or(0.0),
                        duration_s: None,
                    });
                }
                SourceSpec::PrestressedString(StringSourceSpec {
                    length_m: req_f64("string.length_m")?,
                    tension_n: req_f64("string.tension_n")?,
                    lin_density_kg_m: req_f64("string.lin_density_kg_m")?,
                    bending_stiffness_n_m2: req_f64("string.bending_stiffness_n_m2")?,
                    n_modes: req_usize("string.n_modes")?,
                    damping_base: req_f64("string.damping_base")?,
                    damping_quad_1khz: req_f64("string.damping_quad_1khz")?,
                    magnetic_mu_r: req_f64("string.magnetic_mu_r")?,
                    velocity_scale: opt_f64("string.velocity_scale")?.unwrap_or(1.0),
                    notes,
                })
            }
            "beating-reed-on-plate" => {
                let plate = parse_thin_plate(&kv, "plate", origin)?;
                let output_channel = match kv.get("reed_plate.output").map(String::as_str) {
                    None | Some("radiated") => ReedPlateOutput::Radiated,
                    Some("coupled") => ReedPlateOutput::Coupled,
                    Some(other) => {
                        return Err(err(format!(
                            "{origin}: unknown reed_plate.output {other:?}"
                        )));
                    }
                };
                SourceSpec::BeatingReedOnPlate(ReedPlateSourceSpec {
                    duct_length_m: req_f64("duct.length_m")?,
                    duct_radius_m: req_f64("duct.radius_m")?,
                    duct_outlet_radius_m: opt_f64("duct.outlet_radius_m")?
                        .unwrap_or(req_f64("duct.radius_m")?),
                    reed: BeatingReed {
                        rest_opening_m: req_f64("reed.rest_opening_m")?,
                        width_m: req_f64("reed.width_m")?,
                        closing_pressure_pa: req_f64("reed.closing_pressure_pa")?,
                        blowing_pressure_pa: req_f64("reed.blowing_pressure_pa")?,
                        attack_s: req_f64("reed.attack_s")?,
                        mass_kg: opt_f64("reed.mass_kg")?.unwrap_or(0.0),
                        stiffness_n_m: opt_f64("reed.stiffness_n_m")?.unwrap_or(0.0),
                        damping_ratio: req_f64("reed.damping_ratio")?,
                    },
                    plate,
                    listener_m: req_f64("observer.listener_m")?,
                    temperature_k: opt_f64("ambient.temperature_k")?.unwrap_or(293.15),
                    pressure_pa: opt_f64("ambient.pressure_pa")?.unwrap_or(101_325.0),
                    output_channel,
                })
            }
            other => {
                return Err(err(format!(
                    "{origin}: unsupported source.kind {other:?}"
                )));
            }
        };

        let pickup = match kv.get("pickup.kind").map(String::as_str) {
            None | Some("none") => None,
            Some("faraday-magnetostatic") => Some(PickupSpec {
                station_frac: req_f64("pickup.station_frac")?,
                height_m: req_f64("pickup.height_m")?,
                aperture_frac: req_f64("pickup.aperture_frac")?,
                magnet_remanence_t: req_f64("pickup.magnet_remanence_t")?,
                magnet_recoil_mu_r: req_f64("pickup.magnet_recoil_mu_r")?,
                turns: req_f64("pickup.turns")?,
                pole_width_m: opt_f64("pickup.pole_width_m")?.unwrap_or(0.005),
                depth_m: opt_f64("pickup.depth_m")?.unwrap_or(0.006),
            }),
            Some(other) => {
                return Err(err(format!("{origin}: unsupported pickup.kind {other:?}")));
            }
        };

        let cable_tone = match kv.get("cable.kind").map(String::as_str) {
            None | Some("none") => None,
            Some("kirchhoff-dae") => Some(CableToneSpec {
                coil_inductance_h: req_f64("cable.coil_inductance_h")?,
                coil_resistance_ohm: req_f64("cable.coil_resistance_ohm")?,
                cable_capacitance_f: req_f64("cable.capacitance_f")?,
                load_resistance_ohm: req_f64("cable.load_resistance_ohm")?,
                tone_pot_ohm: req_f64("cable.tone_pot_ohm")?,
                tone_capacitance_f: req_f64("cable.tone_capacitance_f")?,
                tone_knob: req_f64("cable.tone_knob")?,
            }),
            Some(other) => {
                return Err(err(format!("{origin}: unsupported cable.kind {other:?}")));
            }
        };

        let amp = match kv.get("amp.kind").map(String::as_str) {
            None | Some("none") => None,
            Some("triode-12ax7") => Some(AmpSpec {
                supply_v: req_f64("amp.supply_v")?,
                rl_ohm: req_f64("amp.rl_ohm")?,
                bias_v: req_f64("amp.bias_v")?,
                volume: req_f64("amp.volume")?,
                output_transformer_ratio: req_f64("amp.output_transformer_ratio")?,
                diode_clipper_r_ohm: opt_f64("amp.diode_clipper_r_ohm")?,
            }),
            Some(other) => {
                return Err(err(format!("{origin}: unsupported amp.kind {other:?}")));
            }
        };

        let speaker = match kv.get("speaker.kind").map(String::as_str) {
            None | Some("none") => None,
            Some("ts-sealed-cabinet") => {
                let mut card = TsCard::datasheet_class_6p5();
                if let Some(v) = opt_f64("speaker.re_ohm")? {
                    card.re_ohm = v;
                }
                if let Some(v) = opt_f64("speaker.le_h")? {
                    card.le_h = v;
                }
                if let Some(v) = opt_f64("speaker.bl")? {
                    card.bl = v;
                }
                if let Some(v) = opt_f64("speaker.mms_kg")? {
                    card.mms_kg = v;
                }
                if let Some(v) = opt_f64("speaker.cms_m_per_n")? {
                    card.cms_m_per_n = v;
                }
                if let Some(v) = opt_f64("speaker.rms_n_s_m")? {
                    card.rms_n_s_m = v;
                }
                if let Some(v) = opt_f64("speaker.sd_m2")? {
                    card.sd_m2 = v;
                }
                if let Some(v) = opt_f64("speaker.x_max_m")? {
                    card.x_max_m = v;
                }
                let cabinet_panel = if kv.contains_key("speaker.panel.length_m") {
                    Some(parse_thin_plate(&kv, "speaker.panel", origin)?)
                } else {
                    None
                };
                Some(SpeakerSpec {
                    card,
                    box_volume_m3: opt_f64("speaker.box_volume_m3")?,
                    cabinet_panel,
                    temperature_k: opt_f64("ambient.temperature_k")?.unwrap_or(293.15),
                    pressure_pa: opt_f64("ambient.pressure_pa")?.unwrap_or(101_325.0),
                })
            }
            Some(other) => {
                return Err(err(format!("{origin}: unsupported speaker.kind {other:?}")));
            }
        };

        let room = match kv.get("room.kind").map(String::as_str) {
            None | Some("none") => None,
            Some("small-club") => {
                let mut spec = RoomSpec::small_club();
                if let Some(ir) = opt_f64("room.ir_seconds")? {
                    spec.ir_seconds = ir;
                }
                Some(RoomObserverSpec {
                    spec,
                    source_m: [
                        opt_f64("room.source_x_m")?.unwrap_or(3.0),
                        opt_f64("room.source_y_m")?.unwrap_or(2.2),
                        opt_f64("room.source_z_m")?.unwrap_or(0.8),
                    ],
                    mic_left_m: [
                        opt_f64("room.mic_left_x_m")?.unwrap_or(4.2),
                        opt_f64("room.mic_left_y_m")?.unwrap_or(3.6),
                        opt_f64("room.mic_left_z_m")?.unwrap_or(1.3),
                    ],
                    mic_right_m: [
                        opt_f64("room.mic_right_x_m")?.unwrap_or(4.7),
                        opt_f64("room.mic_right_y_m")?.unwrap_or(3.6),
                        opt_f64("room.mic_right_z_m")?.unwrap_or(1.3),
                    ],
                    seed: kv
                        .get("room.seed")
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(20_261_222),
                })
            }
            Some(other) => {
                return Err(err(format!("{origin}: unsupported room.kind {other:?}")));
            }
        };

        let grade = if let Some(inst) = kv.get("grade.inst").cloned() {
            Some(GradeSpec {
                inst,
                note: req_str("grade.note")?,
                dyn_mark: kv.get("grade.dyn").cloned().unwrap_or_else(|| "mf".into()),
                kind: kv
                    .get("grade.kind")
                    .cloned()
                    .unwrap_or_else(|| "decaying".into()),
                sul: kv.get("grade.sul").cloned(),
                t0: opt_f64("grade.t0")?,
                t1: opt_f64("grade.t1")?,
            })
        } else {
            None
        };

        Ok(Self {
            id,
            family,
            provenance,
            sample_rate_hz,
            duration_s,
            full_scale_pa,
            source,
            pickup,
            cable_tone,
            amp,
            speaker,
            room,
            grade,
        })
    }

    /// Read and parse a `.chain` description from disk.
    pub fn from_path(path: &Path) -> Result<Self, ChainError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| err(format!("{}: {e}", path.display())))?;
        Self::from_tsv(&text, &path.display().to_string())
    }

    /// Apply CLI / programmatic overrides to a clone of this description.
    pub fn with_overrides(&self, ov: &ChainOverrides) -> Result<Self, ChainError> {
        let mut out = self.clone();
        if let Some(d) = ov.duration_s {
            if !(d.is_finite() && d > 0.0 && d <= 60.0) {
                return Err(err(format!("--duration-s must lie in (0, 60], got {d}")));
            }
            out.duration_s = d;
        }
        if let Some(s) = ov.velocity_scale {
            if !(s.is_finite() && s >= 0.0) {
                return Err(err(format!("--velocity-scale must be finite >= 0, got {s}")));
            }
            if let SourceSpec::PrestressedString(ref mut str_spec) = out.source {
                str_spec.velocity_scale *= s;
            }
        }
        if let Some(station) = ov.pickup_station_frac {
            let p = out
                .pickup
                .as_mut()
                .ok_or_else(|| err("--pickup-station requires a chain with a pickup"))?;
            p.station_frac = station;
        }
        if let Some(h) = ov.pickup_height_m {
            let p = out
                .pickup
                .as_mut()
                .ok_or_else(|| err("--pickup-height-m requires a chain with a pickup"))?;
            p.height_m = h;
        }
        if let Some(br) = ov.magnet_remanence_t {
            if !(br.is_finite() && br >= 0.0) {
                return Err(err(format!("--magnet-remanence-t must be >= 0, got {br}")));
            }
            let p = out
                .pickup
                .as_mut()
                .ok_or_else(|| err("--magnet-remanence-t requires a chain with a pickup"))?;
            p.magnet_remanence_t = br;
        }
        if let Some(vol) = ov.volume {
            if !(vol.is_finite() && vol >= 0.0) {
                return Err(err(format!("--volume must be finite >= 0, got {vol}")));
            }
            let a = out
                .amp
                .as_mut()
                .ok_or_else(|| err("--volume requires a chain with an amplifier"))?;
            a.volume = vol;
        }
        if let Some(tone) = ov.tone_knob {
            if !(tone.is_finite() && (0.0..=1.0).contains(&tone)) {
                return Err(err(format!("--tone must lie in [0, 1], got {tone}")));
            }
            let c = out
                .cable_tone
                .as_mut()
                .ok_or_else(|| err("--tone requires a chain with a cable/tone circuit"))?;
            c.tone_knob = tone;
        }
        if ov.disable_room {
            out.room = None;
        }
        Ok(out)
    }
}

fn parse_thin_plate(
    kv: &BTreeMap<String, String>,
    prefix: &str,
    origin: &str,
) -> Result<ThinPlate, ChainError> {
    let get_f64 = |suffix: &str| -> Result<f64, ChainError> {
        let key = format!("{prefix}.{suffix}");
        let s = kv
            .get(&key)
            .ok_or_else(|| err(format!("{origin}: missing required key {key:?}")))?;
        let v = s
            .parse::<f64>()
            .map_err(|_| err(format!("{origin}: key {key:?} invalid f64 {s:?}")))?;
        if !v.is_finite() {
            return Err(err(format!("{origin}: key {key:?} must be finite")));
        }
        Ok(v)
    };
    let get_opt_f64 = |suffix: &str| -> Result<Option<f64>, ChainError> {
        let key = format!("{prefix}.{suffix}");
        match kv.get(&key).map(String::as_str) {
            None | Some("-") => Ok(None),
            Some(s) => s
                .parse::<f64>()
                .map(Some)
                .map_err(|_| err(format!("{origin}: key {key:?} invalid f64 {s:?}"))),
        }
    };
    let n_modes = kv
        .get(&format!("{prefix}.n_modes"))
        .ok_or_else(|| err(format!("{origin}: missing {prefix}.n_modes")))?
        .parse::<usize>()
        .map_err(|_| err(format!("{origin}: invalid {prefix}.n_modes")))?;
    let clamped = match kv.get(&format!("{prefix}.support")).map(String::as_str) {
        None | Some("clamped") => true,
        Some("simply-supported") => false,
        Some(other) => {
            return Err(err(format!(
                "{origin}: {prefix}.support must be clamped or simply-supported, got {other:?}"
            )));
        }
    };
    Ok(ThinPlate {
        length_m: get_f64("length_m")?,
        width_m: get_f64("width_m")?,
        thickness_m: get_f64("thickness_m")?,
        e1_pa: get_f64("e_x_pa")?,
        e2_pa: get_f64("e_y_pa")?,
        g12_pa: get_f64("g_xy_pa")?,
        nu12: get_f64("nu_xy")?,
        density_kg_m3: get_f64("density_kg_m3")?,
        damping_ratio: get_f64("damping_ratio")?,
        clamped,
        n_modes,
        geometric_nonlinearity: false,
        pretension_n_m: get_opt_f64("pretension_n_m")?.unwrap_or(0.0),
        material_angle_rad: 0.0,
        kelvin_voigt_bending: None,
        thermoelastic: None,
    })
}

// ---------------------------------------------------------------------------
// Native 2-D magnetostatic field bake -> `fs_couple::pickup::Pickup`
// ---------------------------------------------------------------------------

fn build_magnetic_material(
    label: &str,
    mu_h_m: f64,
    remanence_t: Option<f64>,
) -> Result<ResolvedMaterialStatePoint, ChainError> {
    let mut values = vec![
        ("density", Density::DIMS, 7800.0),
        ("young_modulus", Pressure::DIMS, 2.0e11),
        ("kelvin_voigt_bending_viscosity", DynViscosity::DIMS, 10.0),
    ];
    if let Some(br) = remanence_t {
        values.extend([
            (RECOIL_PERMEABILITY_PROPERTY, MAGNETIC_PERMEABILITY_DIMS, mu_h_m),
            (REMANENT_FLUX_DENSITY_PROPERTY, FLUX_DENSITY_DIMS, br),
            (
                RECOIL_MINIMUM_PARALLEL_FIELD_PROPERTY,
                FIELD_STRENGTH_DIMS,
                -1.0e7,
            ),
            (
                RECOIL_MAXIMUM_PARALLEL_FIELD_PROPERTY,
                FIELD_STRENGTH_DIMS,
                1.0e7,
            ),
            (
                RECOIL_MAXIMUM_TRANSVERSE_FIELD_PROPERTY,
                FIELD_STRENGTH_DIMS,
                1.0e7,
            ),
        ]);
    } else {
        values.push((
            MAGNETIC_PERMEABILITY_PROPERTY,
            MAGNETIC_PERMEABILITY_DIMS,
            mu_h_m,
        ));
    }
    let mut claims = ClaimSet::new();
    let mut requirements = Vec::new();
    for (name, dims, value) in values {
        let mut validity = ValidityDomain::unconstrained().with("T", 280.0, 320.0);
        if name == "kelvin_voigt_bending_viscosity" {
            validity = validity.with("omega", 0.0, 100_000.0);
        }
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                uncertainty: UncertaintyModel::Unstated,
                observations: vec![],
                provenance: Provenance {
                    source: format!("chain-description magnetic card ({label})"),
                    license: "workspace-authored-estimate".into(),
                    artifact: None,
                },
            })
            .map_err(|e| err(format!("magnetic material claim {name}: {e:?}")))?;
        requirements.push(
            ScalarPropertyRequirement::try_new(name, dims, ScalarAdmissibility::Finite)
                .map_err(|e| err(format!("magnetic requirement {name}: {e:?}")))?,
        );
    }
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: label.to_string(),
            phase: "solid".into(),
            process: "chain-lowered".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .map_err(|e| err(format!("magnetic card assemble ({label}): {e:?}")))?;
    resolve_material_state_point(
        &card,
        &QueryPoint::new()
            .with("T", 293.15)
            .map_err(|e| err(format!("query T: {e:?}")))?
            .with("omega", 1000.0)
            .map_err(|e| err(format!("query omega: {e:?}")))?,
        &requirements,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .map_err(|e| err(format!("magnetic material resolve ({label}): {e:?}")))
}

/// Compile a native 2-D planar magnetostatic flux map for `spec` and bind it
/// onto `n_modes` string modes via [`MaterialPickupMap::compile`].
///
/// When `spec.magnet_remanence_t == 0.0`, the polepiece carries an unmagnetized
/// [`PlanarMagneticMaterial::Linear`] model with the same permeability; the
/// native field solver produces identically zero linkage and zero Faraday EMF.
pub fn compile_magnetostatic_pickup(
    spec: &PickupSpec,
    string_mu_r: f64,
    n_modes: usize,
) -> Result<(Pickup, usize), ChainError> {
    if !(spec.height_m.is_finite() && spec.height_m > 1.0e-4) {
        return Err(err("pickup.height_m must be > 0.1 mm"));
    }
    if !(spec.magnet_remanence_t.is_finite() && spec.magnet_remanence_t >= 0.0) {
        return Err(err("pickup.magnet_remanence_t must be finite >= 0"));
    }
    if !(spec.magnet_recoil_mu_r.is_finite() && spec.magnet_recoil_mu_r > 0.0) {
        return Err(err("pickup.magnet_recoil_mu_r must be positive"));
    }
    if !(string_mu_r.is_finite() && string_mu_r > 0.0) {
        return Err(err("string.magnetic_mu_r must be positive"));
    }
    if !(spec.turns.is_finite() && spec.turns > 0.0) {
        return Err(err("pickup.turns must be positive"));
    }

    let air_mat = PlanarMagneticMaterial::Linear(build_magnetic_material("air", MU_0, None)?);
    let string_mat = PlanarMagneticMaterial::Linear(build_magnetic_material(
        "string-alloy",
        string_mu_r * MU_0,
        None,
    )?);
    let pole_mu = spec.magnet_recoil_mu_r * MU_0;
    let pole_mat = if spec.magnet_remanence_t > 0.0 {
        let recoil = ResolvedRecoilMaterial::try_from_material(build_magnetic_material(
            "pickup-magnet-pole",
            pole_mu,
            Some(spec.magnet_remanence_t),
        )?)
        .map_err(|e| err(format!("recoil material: {e:?}")))?;
        PlanarMagneticMaterial::Recoil(
            PlanarRecoilMaterial::new(recoil, [0.0, 1.0])
                .map_err(|e| err(format!("planar recoil: {e:?}")))?,
        )
    } else {
        // Zero magnet remanence: unmagnetized polepiece with identical permeability.
        PlanarMagneticMaterial::Linear(build_magnetic_material("unmagnetized-pole", pole_mu, None)?)
    };

    // Structured 5x5 grid (36 vertices, 50 triangles):
    //   i=2, j=1: permanent-magnet polepiece (stationary)
    //   i=1, j=1: +J_z coil winding; i=3, j=1: -J_z coil return (stationary)
    //   i=2, j=3: ferromagnetic string cross-section (translates rigidly along +y)
    let half_pole = 0.5 * spec.pole_width_m.clamp(0.002, 0.012);
    let coil_w = 0.0075;
    let outer_x = half_pole + coil_w + 0.012;
    let xs = [
        -outer_x,
        -(half_pole + coil_w),
        -half_pole,
        half_pole,
        half_pole + coil_w,
        outer_x,
    ];
    let y_pole_bot = 0.006;
    let y_pole_top = 0.016;
    let coil_h = y_pole_top - y_pole_bot;
    let string_h = 0.0012;
    let ys = [
        0.0,
        y_pole_bot,
        y_pole_top,
        y_pole_top + spec.height_m,
        y_pole_top + spec.height_m + string_h,
        y_pole_top + 3.0 * spec.height_m + string_h + 0.014,
    ];
    let nx = xs.len() - 1;
    let ny = ys.len() - 1;
    let vid = |i: usize, j: usize| j * (nx + 1) + i;

    let mut vertices = Vec::with_capacity((nx + 1) * (ny + 1));
    for &y in &ys {
        for &x in &xs {
            vertices.push([x, y]);
        }
    }

    let j_density = spec.turns / (coil_w * coil_h);
    let mut faces = Vec::with_capacity(2 * nx * ny);
    let mut materials = Vec::with_capacity(2 * nx * ny);
    let mut winding_profile = Vec::with_capacity(2 * nx * ny);
    let mut sensed_cells = Vec::new();

    for j in 0..ny {
        for i in 0..nx {
            let a = vid(i, j) as u32;
            let b = vid(i + 1, j) as u32;
            let c = vid(i + 1, j + 1) as u32;
            let d = vid(i, j + 1) as u32;
            let (mat, jz) = if i == 2 && j == 1 {
                (pole_mat.clone(), 0.0)
            } else if i == 1 && j == 1 {
                (air_mat.clone(), j_density)
            } else if i == 3 && j == 1 {
                (air_mat.clone(), -j_density)
            } else if i == 2 && j == 3 {
                sensed_cells.extend([faces.len(), faces.len() + 1]);
                (string_mat.clone(), 0.0)
            } else {
                (air_mat.clone(), 0.0)
            };
            faces.extend([[a, b, c], [a, c, d]]);
            materials.extend([mat.clone(), mat]);
            winding_profile.extend([jz, jz]);
        }
    }

    // Only the 4 vertices of the string cell (i=2, j=3) move rigidly along +y.
    let mut motion = vec![[0.0; 2]; vertices.len()];
    for j in [3usize, 4usize] {
        for i in [2usize, 3usize] {
            motion[vid(i, j)] = [0.0, 1.0];
        }
    }
    let prescribed_vertices = (0..vertices.len())
        .filter(|&v| {
            let i = v % (nx + 1);
            let j = v / (nx + 1);
            i == 0 || i == nx || j == 0 || j == ny
        })
        .collect();

    let mesh = TriComplex2::from_indexed_triangles(
        "instrument-chain-pickup-planar",
        vertices,
        faces,
        Metric2::planar(spec.depth_m)
            .map_err(|e| err(format!("pickup planar metric: {e:?}")))?,
    )
    .map_err(|e| err(format!("pickup planar mesh: {e:?}")))?;

    let planar = PlanarPickupSpec {
        mesh,
        reference_gap_m: spec.height_m,
        vertex_gap_directions: motion,
        materials,
        winding_profile_per_m2: winding_profile,
        prescribed_vertices,
        end_inductance_h: 0.0,
        sensed_cells,
    };

    // 5 knots across [0.45 * height, 1.55 * height] cover large string plucks
    // with smooth C1 Hermite accuracy checked at every midpoint.
    let g = spec.height_m;
    let gaps = [0.45 * g, 0.725 * g, g, 1.275 * g, 1.55 * g];
    let config = PickupFieldConfig {
        max_field_evaluations: 128,
        derivative_step_m: (g * 2.0e-3).clamp(1.0e-6, 1.0e-5),
        derivative_tolerance_wb_m: 1.0e-3,
        interpolation_tolerance_wb: 1.0e-4,
        interpolation_slope_tolerance_wb_m: 1.0e-2,
        assembly: WeightedAssemblyLimits {
            max_cells: 1000,
            max_dofs: 2000,
            max_triplets: 9000,
        },
        winding: WindingConfig {
            max_windings: 1,
            max_basis_values: 10_000,
            pairing_tolerance_h: 1.0e-6,
            current_balance_tolerance_turns: 1.0e-6,
            inverse_residual_tolerance: 1.0e-8,
        },
        bias_stationarity_tolerance_wb: 1.0e-5,
        linear: CheckedCgConfig {
            tolerance: 1.0e-11,
            max_iterations: 2000,
            max_corrections: 2,
        },
    };

    let gate = CancelGate::new_clock_free();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    let map = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: 20_261_222,
                kernel_id: 57,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        MaterialPickupMap::compile(&cx, planar, &gaps, config)
    })
    .map_err(|e| err(format!("magnetostatic pickup bake failed: {e}")))?;

    let evals = map.samples().len();
    let pose = PickupPose {
        station_frac: spec.station_frac,
        height_m: spec.height_m,
        aperture_frac: spec.aperture_frac,
    };
    let pickup = map
        .bind(pose, n_modes)
        .map_err(|e| err(format!("pickup bind failed: {e}")))?;
    Ok((pickup, evals))
}

// ---------------------------------------------------------------------------
// Single-owner stiff modal string stepped with exact-ZOH rotors
// ---------------------------------------------------------------------------

struct ModalStringOwner {
    /// Exact-ZOH cosine/sine step per mode.
    rot: Vec<(f64, f64)>,
    /// Complex modal phasor `(q_k, v_k / omega_d_k)` where `q_k = re` [m] and
    /// `v_k = -omega_d_k * im - zeta_k * omega_k * re` [m/s].
    state: Vec<(f64, f64)>,
    omega: Vec<f64>,
    omega_d: Vec<f64>,
    zeta: Vec<f64>,
    /// Preallocated scratch slices exposed strictly read-only to transducers.
    q_buf: Vec<f64>,
    v_buf: Vec<f64>,
}

impl ModalStringOwner {
    fn build(
        spec: &StringSourceSpec,
        note: &NoteEvent,
        sample_rate_hz: u32,
    ) -> Result<Self, ChainError> {
        if !(spec.length_m > 0.0 && spec.tension_n > 0.0 && spec.lin_density_kg_m > 0.0) {
            return Err(err("string length, tension, and linear density must be positive"));
        }
        if spec.n_modes == 0 {
            return Err(err("string.n_modes must be >= 1"));
        }
        if !(note.freq_hz > 0.0 && note.station_frac > 0.0 && note.station_frac < 1.0) {
            return Err(err("note freq_hz > 0 and station_frac in (0, 1) required"));
        }
        let f0_open = prestressed_beam_omega(
            spec.length_m,
            spec.tension_n,
            spec.lin_density_kg_m,
            spec.bending_stiffness_n_m2,
            1,
        ) / TAU;
        if !(f0_open.is_finite() && f0_open > 0.0) {
            return Err(err("invalid open-string fundamental from prestressed_beam_omega"));
        }
        // Active speaking length when fretted at `note.freq_hz` at the same tension.
        let active_length = (spec.length_m * (f0_open / note.freq_hz)).clamp(0.05, 5.0);
        let dt = 1.0 / f64::from(sample_rate_hz);
        let nyquist_omega = PI * f64::from(sample_rate_hz) * 0.92;
        let p = note.station_frac;
        let denom_tri = p * (1.0 - p);

        let mut rot = Vec::with_capacity(spec.n_modes);
        let mut state = Vec::with_capacity(spec.n_modes);
        let mut omega = Vec::with_capacity(spec.n_modes);
        let mut omega_d = Vec::with_capacity(spec.n_modes);
        let mut zeta = Vec::with_capacity(spec.n_modes);

        for k in 1..=spec.n_modes {
            let w = prestressed_beam_omega(
                active_length,
                spec.tension_n,
                spec.lin_density_kg_m,
                spec.bending_stiffness_n_m2,
                k,
            );
            if !w.is_finite() || w <= 0.0 || w >= nyquist_omega {
                rot.push((0.0, 0.0));
                state.push((0.0, 0.0));
                omega.push(0.0);
                omega_d.push(0.0);
                zeta.push(1.0);
                continue;
            }
            let f_khz = (w / TAU) / 1000.0;
            let z = (spec.damping_base + spec.damping_quad_1khz * f_khz * f_khz).clamp(1.0e-7, 0.2);
            let wd = w * det::sqrt((1.0 - z * z).max(1.0e-12));
            let decay = det::exp(-z * w * dt);
            rot.push((decay * det::cos(wd * dt), decay * det::sin(wd * dt)));

            // Physical initial conditions:
            //   Triangular static pluck of height h at station p:
            //     q_k(0) = (2 h / (k^2 pi^2 p (1 - p))) * sin(k pi p)
            //   Localized strike velocity impulse v_0 at station p:
            //     v_k(0) = (2 v_0 / (k pi)) * sin(k pi p) * rolloff(k)
            let kf = k as f64;
            let sin_kp = det::sin(kf * PI * p);
            let rolloff = if note.contact_cutoff_mode > 0.0 {
                let r = kf / note.contact_cutoff_mode;
                1.0 / (1.0 + r * r)
            } else {
                1.0
            };
            let scale = spec.velocity_scale;
            let q0 = scale
                * note.pluck_height_m
                * (2.0 * sin_kp / (kf * kf * PI * PI * denom_tri))
                * rolloff;
            let v0 = scale * note.strike_velocity_m_s * (2.0 * sin_kp / (kf * PI)) * rolloff;
            // q(t) = e^{-z w t} [re cos(wd t) - im sin(wd t)]
            // q(0) = re = q0;  q'(0) = -z w re - wd im = v0 => im = -(v0 + z w q0) / wd
            let im0 = -(v0 + z * w * q0) / wd;
            state.push((q0, im0));
            omega.push(w);
            omega_d.push(wd);
            zeta.push(z);
        }

        let n = spec.n_modes;
        Ok(Self {
            rot,
            state,
            omega,
            omega_d,
            zeta,
            q_buf: vec![0.0; n],
            v_buf: vec![0.0; n],
        })
    }

    /// Advance all string modes by one sample (exact ZOH) and update read-only buffers.
    fn step(&mut self) {
        for i in 0..self.state.len() {
            let (c, s) = self.rot[i];
            let (re, im) = self.state[i];
            let n_re = c * re - s * im;
            let n_im = s * re + c * im;
            self.state[i] = (n_re, n_im);
            self.q_buf[i] = n_re;
            self.v_buf[i] = -self.omega_d[i] * n_im - self.zeta[i] * self.omega[i] * n_re;
        }
    }

    fn displacements(&self) -> &[f64] {
        &self.q_buf
    }

    fn velocities(&self) -> &[f64] {
        &self.v_buf
    }
}

// ---------------------------------------------------------------------------
// Passive Kirchhoff cable + volume/tone DAE (`fs_phs::circuit`)
// ---------------------------------------------------------------------------

struct CableToneRuntime {
    dae: CircuitDae,
    x: Vec<f64>,
    cable_charge_idx: usize,
    cable_cap_f: f64,
    worst_defect_j: f64,
}

impl CableToneRuntime {
    fn new(spec: &CableToneSpec) -> Result<Self, ChainError> {
        if !(spec.coil_resistance_ohm > 0.0
            && spec.cable_capacitance_f > 0.0
            && spec.load_resistance_ohm > 0.0
            && spec.tone_pot_ohm > 0.0
            && spec.tone_capacitance_f > 0.0
            && (0.0..=1.0).contains(&spec.tone_knob))
        {
            return Err(err("cable/tone parameters must be positive and tone_knob in [0, 1]"));
        }
        // Audio-taper tone resistance: knob=0 -> 1 kOhm (treble shunted), knob=1 -> full pot.
        let r_min = 1_000.0_f64.min(0.1 * spec.tone_pot_ohm);
        let r_tone = r_min + spec.tone_knob * spec.tone_knob * (spec.tone_pot_ohm - r_min);
        let graph = if spec.coil_inductance_h > 0.0 {
            // 0: GND, 1: EMF source, 2: after L_coil, 3: cable/amp-input node, 4: tone cap node
            CircuitGraph {
                node_count: 5,
                branches: vec![
                    (1, 0, Branch::VoltageSource { port: 0 }),
                    (
                        1,
                        2,
                        Branch::Inductor {
                            henries: spec.coil_inductance_h,
                        },
                    ),
                    (
                        2,
                        3,
                        Branch::Resistor {
                            ohms: spec.coil_resistance_ohm,
                        },
                    ),
                    (
                        3,
                        0,
                        Branch::Resistor {
                            ohms: spec.load_resistance_ohm,
                        },
                    ),
                    (
                        3,
                        0,
                        Branch::Capacitor {
                            farads: spec.cable_capacitance_f,
                        },
                    ),
                    (3, 4, Branch::Resistor { ohms: r_tone }),
                    (
                        4,
                        0,
                        Branch::Capacitor {
                            farads: spec.tone_capacitance_f,
                        },
                    ),
                ],
                transformers: vec![],
            }
        } else {
            // Pure RC cable + tone network (0: GND, 1: EMF, 2: cable node, 3: tone cap node)
            CircuitGraph {
                node_count: 4,
                branches: vec![
                    (1, 0, Branch::VoltageSource { port: 0 }),
                    (
                        1,
                        2,
                        Branch::Resistor {
                            ohms: spec.coil_resistance_ohm,
                        },
                    ),
                    (
                        2,
                        0,
                        Branch::Resistor {
                            ohms: spec.load_resistance_ohm,
                        },
                    ),
                    (
                        2,
                        0,
                        Branch::Capacitor {
                            farads: spec.cable_capacitance_f,
                        },
                    ),
                    (2, 3, Branch::Resistor { ohms: r_tone }),
                    (
                        3,
                        0,
                        Branch::Capacitor {
                            farads: spec.tone_capacitance_f,
                        },
                    ),
                ],
                transformers: vec![],
            }
        };
        let dae = assemble_circuit(&graph)
            .map_err(|e| err(format!("cable/tone circuit DAE assemble: {e:?}")))?;
        let x0 = vec![0.0; dae.system.state_dim()];
        let x = dae
            .consistent_initial_state(&x0, &[0.0])
            .map_err(|e| err(format!("cable/tone initial state: {e:?}")))?;
        let cable_charge_idx = *dae
            .charge_index
            .first()
            .ok_or_else(|| err("cable/tone DAE missing cable capacitor charge index"))?;
        Ok(Self {
            dae,
            x,
            cable_charge_idx,
            cable_cap_f: spec.cable_capacitance_f,
            worst_defect_j: 0.0,
        })
    }

    fn step(&mut self, emf_v: f64, dt: f64) -> Result<f64, ChainError> {
        let (rec, defect) = self
            .dae
            .step_audited(&self.x, &[emf_v], dt)
            .map_err(|e| err(format!("cable/tone DAE step: {e:?}")))?;
        self.x = rec.x;
        self.worst_defect_j = self.worst_defect_j.max(defect);
        Ok(self.x[self.cable_charge_idx] / self.cable_cap_f)
    }
}

// ---------------------------------------------------------------------------
// Core execution: lower and render any `ChainDescription`
// ---------------------------------------------------------------------------

/// Lower and render a [`ChainDescription`] through the existing workspace owners.
pub fn render_chain(desc: &ChainDescription) -> Result<ChainRenderResult, ChainError> {
    let t_start = Instant::now();
    let rate = desc.sample_rate_hz;
    let dt = 1.0 / f64::from(rate);
    let n_samples = (desc.duration_s * f64::from(rate)).round() as usize;
    if n_samples < 64 {
        return Err(err("audio duration yields fewer than 64 samples"));
    }

    let mut result = match &desc.source {
        SourceSpec::PrestressedString(str_spec) => {
            render_string_chain(desc, str_spec, rate, dt, n_samples)?
        }
        SourceSpec::BeatingReedOnPlate(rp_spec) => {
            render_reed_plate_chain(desc, rp_spec, rate, n_samples)?
        }
    };

    // Optional audition-only room stage (`fs_instruments::room`).
    if let Some(room_cfg) = &desc.room {
        let src = SourcePlacement {
            position_m: room_cfg.source_m,
            directivity: None,
        };
        let left_mic = MicPlacement {
            position_m: room_cfg.mic_left_m,
            polar: MicPolar::omni(),
        };
        let right_mic = MicPlacement {
            position_m: room_cfg.mic_right_m,
            polar: MicPolar::omni(),
        };
        let ir_l = compute_room_impulse(&room_cfg.spec, src, left_mic, rate, room_cfg.seed)
            .map_err(|e| err(format!("room left IR: {e}")))?;
        let ir_r = compute_room_impulse(&room_cfg.spec, src, right_mic, rate, room_cfg.seed ^ 1)
            .map_err(|e| err(format!("room right IR: {e}")))?;
        let out_len = result.anechoic_pa.len() + ir_l.reflected_ir.len();
        let mut left = vec![0.0; out_len];
        let mut right = vec![0.0; out_len];
        accumulate_stereo_stem(
            &result.anechoic_pa,
            &ir_l,
            &ir_r,
            1.0,
            1.0,
            &mut left,
            &mut right,
        );
        let room_rms = rms_of(&left).max(rms_of(&right));
        let room_peak = peak_of(&left).max(peak_of(&right));
        result.stages.push(StageLevel {
            part: "room-audition-stereo".into(),
            unit: "Pa".into(),
            rms: room_rms,
            peak: room_peak,
        });
        result.room_stereo_pa = Some((left, right));
    }

    result.wall_seconds = t_start.elapsed().as_secs_f64();
    result.audio_seconds = n_samples as f64 * dt;
    Ok(result)
}

fn render_string_chain(
    desc: &ChainDescription,
    str_spec: &StringSourceSpec,
    rate: u32,
    dt: f64,
    n_samples: usize,
) -> Result<ChainRenderResult, ChainError> {
    let pickup_spec = desc
        .pickup
        .as_ref()
        .ok_or_else(|| err("prestressed-string chain requires a `pickup` stage"))?;

    let t_setup = Instant::now();
    // 1. Native 2-D magnetostatic field bake -> Faraday pickup port.
    let (pickup, field_evals) =
        compile_magnetostatic_pickup(pickup_spec, str_spec.magnetic_mu_r, str_spec.n_modes)?;
    let flux_gain = pickup.flux_gain_v_s_per_m();
    let mode_gains = pickup.mode_gains().to_vec();

    // 2. Optional passive Kirchhoff cable/tone DAE.
    let mut cable = desc
        .cable_tone
        .as_ref()
        .map(CableToneRuntime::new)
        .transpose()?;

    // 3. Optional valve amplifier (+ optional diode clipper).
    let mut triode = desc
        .amp
        .as_ref()
        .map(|a| {
            TriodeStage::new(TriodeCard::koren_12ax7(), a.supply_v, a.rl_ohm, a.bias_v)
                .map_err(|e| err(format!("triode stage bias admission: {e:?}")))
        })
        .transpose()?;
    let diode = desc
        .amp
        .as_ref()
        .and_then(|a| a.diode_clipper_r_ohm)
        .map(|r_ohm| {
            DiodeClipper::new(DiodePairCard::silicon_class(), r_ohm)
                .map_err(|e| err(format!("diode clipper: {e:?}")))
        })
        .transpose()?;

    // 4. Optional Thiele-Small loudspeaker + sealed cabinet + optional fs-plate panel mode.
    let mut plate_mode_frequencies_hz = Vec::new();
    let mut speaker = if let Some(spk) = &desc.speaker {
        let panel_mode = if let Some(plate) = spk.cabinet_panel {
            let bodies = certified_radiators(plate)
                .map_err(|e| err(format!("cabinet panel fs-plate modes: {e}")))?;
            for b in &bodies {
                plate_mode_frequencies_hz.push(b.omega / TAU);
            }
            bodies.first().map(|b| PanelMode {
                frequency_hz: b.omega / TAU,
                mass_kg: b.mass_kg,
                area_m2: b.area_m2.abs().max(1.0e-4),
                damping_ratio: b.zeta.max(1.0e-3),
            })
        } else {
            None
        };
        let gas = GasState::try_new(
            &GasSpec::dry_air_ussa1976(),
            spk.temperature_k,
            spk.pressure_pa,
        )
        .map_err(|e| err(format!("speaker gas state: {e:?}")))?;
        Some(
            TsDriver::new_with_gas(spk.card, spk.box_volume_m3, panel_mode, gas)
                .map_err(|e| err(format!("speaker driver init: {e:?}")))?,
        )
    } else {
        None
    };

    // Sort note events by onset sample.
    let mut events: Vec<(usize, Option<usize>, &NoteEvent)> = str_spec
        .notes
        .iter()
        .map(|ev| {
            let start = (ev.onset_s.max(0.0) * f64::from(rate)).round() as usize;
            let end = ev
                .duration_s
                .map(|d| start.saturating_add((d.max(0.0) * f64::from(rate)).round() as usize));
            (start, end, ev)
        })
        .collect();
    events.sort_by_key(|(start, _, _)| *start);
    let reference_f0_hz = events.first().map_or(82.4069, |(_, _, ev)| ev.freq_hz);

    // Active string voices (supports overlapping or sequential phrase notes; each
    // voice owns its own modal state and the pickup reads without mutating it).
    let mut active_strings: Vec<(Option<usize>, ModalStringOwner)> = Vec::new();
    let mut next_event = 0usize;

    let mut out_pa = Vec::with_capacity(n_samples);
    let mut emf_sq = 0.0_f64;
    let mut emf_peak = 0.0_f64;
    let mut cable_sq = 0.0_f64;
    let mut cable_peak = 0.0_f64;
    let mut grid_sq = 0.0_f64;
    let mut grid_peak = 0.0_f64;
    let mut plate_ac_sq = 0.0_f64;
    let mut plate_ac_peak = 0.0_f64;
    let mut spk_u_sq = 0.0_f64;
    let mut spk_u_peak = 0.0_f64;
    let mut spk_peak_exc = 0.0_f64;
    let mut triode_worst_res = 0.0_f64;

    let mut energy = ChainEnergyLedger::default();
    let amp_cfg = desc.amp.as_ref();
    let setup_seconds = t_setup.elapsed().as_secs_f64();
    let t_render = Instant::now();

    for sample_idx in 0..n_samples {
        while next_event < events.len() && events[next_event].0 == sample_idx {
            let (_, end_idx, ev) = events[next_event];
            // Monophonic re-fretting on the same string replaces a previous voice
            // if the previous note has no explicit ring duration and overlaps;
            // wait — for realistic phrasing let a gentle crossfade or clean damp occur:
            // keep simultaneous voices if previous had explicit duration, else damp previous.
            if active_strings.len() >= 4 {
                active_strings.remove(0);
            }
            active_strings.push((end_idx, ModalStringOwner::build(str_spec, ev, rate)?));
            next_event += 1;
        }
        active_strings.retain(|(end_idx, _)| end_idx.is_none_or(|e| sample_idx < e));

        // 1. Step string owner(s) and read Faraday EMF (pure read on string state).
        let mut emf_v = 0.0_f64;
        for (_, voice) in &mut active_strings {
            voice.step();
            let v_emf = pickup
                .emf_at_v(voice.displacements(), voice.velocities())
                .map_err(|e| err(format!("pickup EMF at sample {sample_idx}: {e:?}")))?;
            emf_v += v_emf;
        }
        emf_sq += emf_v * emf_v;
        emf_peak = emf_peak.max(emf_v.abs());

        // 2. Passive Kirchhoff cable + tone DAE.
        let cable_v = if let Some(c) = cable.as_mut() {
            c.step(emf_v, dt)?
        } else {
            emf_v
        };
        cable_sq += cable_v * cable_v;
        cable_peak = cable_peak.max(cable_v.abs());

        // 3. Amplifier (optional diode clipper + Koren 12AX7 triode stage).
        let spk_u_v = if let (Some(stage), Some(cfg)) = (triode.as_mut(), amp_cfg) {
            let mut grid_in = cfg.volume * cable_v;
            if let Some(clip) = diode.as_ref() {
                let (clipped_v, _, _) = clip
                    .solve(grid_in)
                    .map_err(|e| err(format!("diode clipper at sample {sample_idx}: {e:?}")))?;
                grid_in = clipped_v;
            }
            grid_sq += grid_in * grid_in;
            grid_peak = grid_peak.max(grid_in.abs());

            let plate_v = stage
                .step(grid_in, dt)
                .map_err(|e| err(format!("triode step at sample {sample_idx}: {e:?}")))?;
            triode_worst_res = triode_worst_res.max(stage.telemetry().worst_residual_a);
            let plate_ac = plate_v - stage.bias_plate_v();
            plate_ac_sq += plate_ac * plate_ac;
            plate_ac_peak = plate_ac_peak.max(plate_ac.abs());

            // Exact B+ supply current drawn from DC rail: I_supply = (V_supply - V_plate) / R_L.
            let i_supply = ((cfg.supply_v - plate_v) / cfg.rl_ohm).max(0.0);
            energy.amp_supply_energy_j += cfg.supply_v * i_supply * dt;

            cfg.output_transformer_ratio * plate_ac
        } else {
            cable_v
        };
        spk_u_sq += spk_u_v * spk_u_v;
        spk_u_peak = spk_u_peak.max(spk_u_v.abs());

        // 4. Thiele-Small loudspeaker + sealed cabinet -> 1 m radiated pressure.
        let p_1m = if let Some(drv) = speaker.as_mut() {
            let (rec, pressure_pa) = drv
                .step(spk_u_v, dt)
                .map_err(|e| err(format!("speaker step at sample {sample_idx}: {e:?}")))?;
            energy.speaker_input_energy_j += rec.supplied;
            energy.speaker_dissipated_j += rec.dissipated;
            let phs_defect = (rec.delta_h + rec.dissipated - rec.supplied).abs();
            energy.speaker_phs_worst_defect_j = energy.speaker_phs_worst_defect_j.max(phs_defect);
            spk_peak_exc = spk_peak_exc.max(drv.excursion_m().abs());
            pressure_pa
        } else {
            spk_u_v
        };
        out_pa.push(p_1m);
    }

    let render_seconds = t_render.elapsed().as_secs_f64();
    if let Some(c) = cable.as_ref() {
        energy.cable_dae_worst_defect_j = c.worst_defect_j;
    }

    // Physical passivity guard: an unphysical output stage cannot deliver more
    // electrical energy to the loudspeaker than the amplifier drew from its supply.
    if triode.is_some()
        && speaker.is_some()
        && energy.speaker_input_energy_j > energy.amp_supply_energy_j
    {
        return Err(err(format!(
            "passivity violation: speaker input energy ({:.4e} J) exceeded amplifier supply draw ({:.4e} J); lower amp.output_transformer_ratio",
            energy.speaker_input_energy_j, energy.amp_supply_energy_j
        )));
    }

    let inv_n = 1.0 / n_samples as f64;
    let mut stages = vec![StageLevel {
        part: "faraday-pickup".into(),
        unit: "V".into(),
        rms: det::sqrt(emf_sq * inv_n),
        peak: emf_peak,
    }];
    if cable.is_some() {
        stages.push(StageLevel {
            part: "cable-tone-dae".into(),
            unit: "V".into(),
            rms: det::sqrt(cable_sq * inv_n),
            peak: cable_peak,
        });
    }
    if triode.is_some() {
        stages.push(StageLevel {
            part: "amp-grid".into(),
            unit: "V".into(),
            rms: det::sqrt(grid_sq * inv_n),
            peak: grid_peak,
        });
        stages.push(StageLevel {
            part: "amp-triode-plate-ac".into(),
            unit: "V".into(),
            rms: det::sqrt(plate_ac_sq * inv_n),
            peak: plate_ac_peak,
        });
    }
    if speaker.is_some() {
        stages.push(StageLevel {
            part: "speaker-terminal".into(),
            unit: "V".into(),
            rms: det::sqrt(spk_u_sq * inv_n),
            peak: spk_u_peak,
        });
        stages.push(StageLevel {
            part: "speaker-1m-anechoic".into(),
            unit: "Pa".into(),
            rms: rms_of(&out_pa),
            peak: peak_of(&out_pa),
        });
    }

    // Analyze partials on the first note window (or full clip for single note).
    let analysis_end = events
        .get(1)
        .map_or(n_samples, |(next_start, _, _)| (*next_start).min(n_samples));
    let analysis_slice = &out_pa[..analysis_end.max(64).min(n_samples)];
    let (partials, spectral_centroid_hz) =
        measure_partials(analysis_slice, rate, reference_f0_hz, 24);

    let peak_out = peak_of(&out_pa);
    let full_scale_pa = desc
        .full_scale_pa
        .unwrap_or_else(|| (peak_out * 1.25).max(1.0e-3));

    Ok(ChainRenderResult {
        description_id: desc.id.clone(),
        sample_rate_hz: rate,
        anechoic_pa: out_pa,
        full_scale_pa,
        room_stereo_pa: None,
        stages,
        partials,
        reference_f0_hz,
        spectral_centroid_hz,
        energy,
        pickup_flux_gain_v_s_per_m: Some(flux_gain),
        pickup_field_evaluations: Some(field_evals),
        pickup_mode_gains: mode_gains,
        plate_mode_frequencies_hz,
        triode_bias_plate_v: triode.as_ref().map(TriodeStage::bias_plate_v),
        triode_worst_residual_a: triode.as_ref().map(|_| triode_worst_res),
        speaker_peak_excursion_m: speaker.as_ref().map(|_| spk_peak_exc),
        setup_seconds,
        render_seconds,
        wall_seconds: 0.0,
        audio_seconds: 0.0,
    })
}

fn render_reed_plate_chain(
    desc: &ChainDescription,
    rp: &ReedPlateSourceSpec,
    rate: u32,
    n_samples: usize,
) -> Result<ChainRenderResult, ChainError> {
    let t_setup = Instant::now();
    let gas = GasState::try_new(
        &GasSpec::dry_air_ussa1976(),
        rp.temperature_k,
        rp.pressure_pa,
    )
    .map_err(|e| err(format!("reed-plate gas state: {e:?}")))?;

    let bodies = certified_radiators(rp.plate)
        .map_err(|e| err(format!("certified_radiators (fs-plate): {e}")))?;
    let plate_mode_frequencies_hz: Vec<f64> = bodies.iter().map(|b| b.omega / TAU).collect();
    let reference_f0_hz = plate_mode_frequencies_hz
        .first()
        .copied()
        .unwrap_or(220.0);

    let mut plates = PlateBank::default();
    plates.linear = bodies;

    let duct = Duct {
        segments: vec![if (rp.duct_outlet_radius_m - rp.duct_radius_m).abs() < 1.0e-9 {
            Segment::Cylinder {
                radius: rp.duct_radius_m,
                length: rp.duct_length_m,
            }
        } else {
            Segment::Cone {
                inlet_radius: rp.duct_radius_m,
                outlet_radius: rp.duct_outlet_radius_m,
                length: rp.duct_length_m,
            }
        }],
    };

    let mut voice = ReedBoreVoice::new(
        &duct,
        &gas,
        rp.reed,
        Termination::UnflangedOpen,
        plates,
        rp.listener_m,
        rate,
        n_samples,
        None,
    )
    .map_err(|e| err(format!("ReedBoreVoice init: {e}")))?;
    voice
        .enable_port_graph()
        .map_err(|e| err(format!("ReedBoreVoice port graph: {e:?}")))?;

    let mut coupled_pa = Vec::with_capacity(n_samples);
    let mut radiated_pa = Vec::with_capacity(n_samples);
    let mut internal_pa = Vec::with_capacity(n_samples);
    let mut sample_buf = [0.0_f64; 1];
    let setup_seconds = t_setup.elapsed().as_secs_f64();
    let t_render = Instant::now();

    for _ in 0..n_samples {
        voice
            .step_block(&mut sample_buf)
            .map_err(|e| err(format!("ReedBoreVoice step: {e}")))?;
        let parts = voice.last_observer_parts();
        coupled_pa.push(sample_buf[0]);
        internal_pa.push(parts.internal_pa);
        radiated_pa.push(parts.radiated_pa);
    }

    let render_seconds = t_render.elapsed().as_secs_f64();
    let port_graph_green = match voice.audit_last_window() {
        Ok(ModuleWindowAudit::Available(report)) => Some(report.is_green()),
        _ => None,
    };

    let primary = match rp.output_channel {
        ReedPlateOutput::Radiated => radiated_pa.clone(),
        ReedPlateOutput::Coupled => coupled_pa.clone(),
    };

    // Measure spectrum around the reed oscillation fundamental and plate modes.
    let f_est = estimate_dominant_hz(&primary, rate, 60.0, 2000.0).unwrap_or(reference_f0_hz);
    let (partials, spectral_centroid_hz) = measure_partials(&primary, rate, f_est, 8);

    let peak_out = peak_of(&primary);
    let full_scale_pa = desc
        .full_scale_pa
        .unwrap_or_else(|| (peak_out * 1.25).max(1.0e-3));

    let stages = vec![
        StageLevel {
            part: "reed-bore-internal".into(),
            unit: "Pa".into(),
            rms: rms_of(&internal_pa),
            peak: peak_of(&internal_pa),
        },
        StageLevel {
            part: "plate-radiated-exterior".into(),
            unit: "Pa".into(),
            rms: rms_of(&radiated_pa),
            peak: peak_of(&radiated_pa),
        },
        StageLevel {
            part: "reed-plate-coupled".into(),
            unit: "Pa".into(),
            rms: rms_of(&coupled_pa),
            peak: peak_of(&coupled_pa),
        },
    ];

    Ok(ChainRenderResult {
        description_id: desc.id.clone(),
        sample_rate_hz: rate,
        anechoic_pa: primary,
        full_scale_pa,
        room_stereo_pa: None,
        stages,
        partials,
        reference_f0_hz: f_est,
        spectral_centroid_hz,
        energy: ChainEnergyLedger {
            reed_port_graph_green: port_graph_green,
            ..Default::default()
        },
        pickup_flux_gain_v_s_per_m: None,
        pickup_field_evaluations: None,
        pickup_mode_gains: Vec::new(),
        plate_mode_frequencies_hz,
        triode_bias_plate_v: None,
        triode_worst_residual_a: None,
        speaker_peak_excursion_m: None,
        setup_seconds,
        render_seconds,
        wall_seconds: 0.0,
        audio_seconds: 0.0,
    })
}

// ---------------------------------------------------------------------------
// Spectral & level helpers (deterministic `fs_math::det`)
// ---------------------------------------------------------------------------

/// Single-frequency DFT projection amplitude over `signal` (normalized to peak amplitude).
#[must_use]
pub fn line_amplitude(signal: &[f64], sample_rate_hz: u32, freq_hz: f64) -> f64 {
    if signal.is_empty() || freq_hz <= 0.0 {
        return 0.0;
    }
    let omega = TAU * freq_hz / f64::from(sample_rate_hz);
    let (mut re, mut im) = (0.0_f64, 0.0_f64);
    let n = signal.len() as f64;
    for (i, &v) in signal.iter().enumerate() {
        // Hann window minimizes cross-partial leakage on finite-duration notes.
        let w = 0.5 - 0.5 * det::cos(TAU * i as f64 / n);
        let x = v * w;
        let phi = omega * i as f64;
        re += x * det::cos(phi);
        im -= x * det::sin(phi);
    }
    4.0 * det::hypot(re, im) / n
}

fn measure_partials(
    signal: &[f64],
    rate: u32,
    f0_hz: f64,
    n_harmonics: usize,
) -> (Vec<PartialLine>, f64) {
    let mut mags = Vec::with_capacity(n_harmonics);
    let nyquist = 0.49 * f64::from(rate);
    for k in 1..=n_harmonics {
        let f = f0_hz * k as f64;
        if f >= nyquist {
            break;
        }
        mags.push((k, f, line_amplitude(signal, rate, f)));
    }
    let strongest = mags
        .iter()
        .map(|(_, _, m)| *m)
        .fold(0.0_f64, f64::max)
        .max(1.0e-30);
    let sum_m: f64 = mags.iter().map(|(_, _, m)| *m).sum();
    let centroid = if sum_m > 0.0 {
        mags.iter().map(|(_, f, m)| f * m).sum::<f64>() / sum_m
    } else {
        0.0
    };
    let lines = mags
        .into_iter()
        .map(|(index, freq_hz, magnitude_pa)| {
            let ratio = (magnitude_pa / strongest).max(1.0e-12);
            PartialLine {
                index,
                freq_hz,
                magnitude_pa,
                rel_db: 20.0 * det::ln(ratio) / det::ln(10.0),
            }
        })
        .collect();
    (lines, centroid)
}

fn estimate_dominant_hz(signal: &[f64], rate: u32, f_min: f64, f_max: f64) -> Option<f64> {
    if signal.len() < 128 {
        return None;
    }
    // Coarse-to-fine deterministic search over steady portion.
    let slice = if signal.len() > 8192 {
        &signal[signal.len() / 4..(signal.len() / 4 + 8192).min(signal.len())]
    } else {
        signal
    };
    let mut best_f = f_min;
    let mut best_a = 0.0_f64;
    let steps = 160usize;
    for i in 0..=steps {
        let frac = i as f64 / steps as f64;
        let f = f_min * det::exp(frac * det::ln(f_max / f_min));
        let a = line_amplitude(slice, rate, f);
        if a > best_a {
            best_a = a;
            best_f = f;
        }
    }
    if best_a <= 0.0 {
        return None;
    }
    // Local quadratic refinement around `best_f`.
    let lo = (best_f * 0.94).max(f_min);
    let hi = (best_f * 1.06).min(f_max);
    for i in 0..=40 {
        let f = lo + (hi - lo) * (i as f64 / 40.0);
        let a = line_amplitude(slice, rate, f);
        if a > best_a {
            best_a = a;
            best_f = f;
        }
    }
    Some(best_f)
}

fn rms_of(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    det::sqrt(x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64)
}

fn peak_of(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
}

// ---------------------------------------------------------------------------
// Artifact emission & CLI entry point
// ---------------------------------------------------------------------------

/// Files written by [`write_chain_outputs`].
#[derive(Debug, Clone)]
pub struct WrittenChainOutputs {
    pub wav_path: PathBuf,
    pub provenance_path: PathBuf,
    pub receipt_path: PathBuf,
    pub room_wav_path: Option<PathBuf>,
    pub grade_candidate_path: Option<PathBuf>,
    pub wav_blake3: String,
    pub clipped_samples: usize,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Write WAV, `frankensim-music-render-provenance-v1` sidecar, structured JSON
/// receipt, optional audition-only room stereo WAV, and optional `grade_run.py`
/// candidate descriptor.
pub fn write_chain_outputs(
    desc: &ChainDescription,
    res: &ChainRenderResult,
    wav_path: &Path,
) -> Result<WrittenChainOutputs, ChainError> {
    if let Some(parent) = wav_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| err(format!("create output dir {}: {e}", parent.display())))?;
    }

    let (wav_bytes, clipped) =
        encode_pcm16_wav(&res.anechoic_pa, res.sample_rate_hz, res.full_scale_pa)
            .map_err(|e| err(format!("encode PCM16 WAV: {e}")))?;
    let wav_blake3 = hash_domain(MUSIC_RENDER_WAV_DOMAIN, &wav_bytes).to_hex();
    std::fs::write(wav_path, &wav_bytes)
        .map_err(|e| err(format!("write {}: {e}", wav_path.display())))?;

    // Sidecar matching `apps/instrument-lab/tools/instrgrade/decompose.py`.
    let provenance_path = wav_path.with_extension("provenance.json");
    let provenance_json = format!(
        "{{\n  \"schema\": \"frankensim-music-render-provenance-v1\",\n  \"fixture\": {},\n  \"family\": {},\n  \"sample_rate_hz\": {},\n  \"samples\": {},\n  \"full_scale_pa\": {:.17e},\n  \"clipped_samples\": {},\n  \"peak_pa\": {:.17e},\n  \"rms_pa\": {:.17e},\n  \"wav_blake3\": {},\n  \"encoder\": \"fs_couple::pcm_wav (mono PCM16, never peak-normalized)\",\n  \"audition_only\": false\n}}\n",
        json_escape(&desc.id),
        json_escape(&desc.family),
        res.sample_rate_hz,
        res.anechoic_pa.len(),
        res.full_scale_pa,
        clipped,
        peak_of(&res.anechoic_pa),
        rms_of(&res.anechoic_pa),
        json_escape(&wav_blake3),
    );
    std::fs::write(&provenance_path, provenance_json)
        .map_err(|e| err(format!("write {}: {e}", provenance_path.display())))?;

    // Optional audition-only stereo room WAV (never used for grading).
    let room_wav_path = if let Some((left, right)) = &res.room_stereo_pa {
        let stem = wav_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("render");
        let rpath = wav_path.with_file_name(format!("{stem}-room.wav"));
        let mut interleaved = Vec::with_capacity(left.len() * 2);
        for (&l, &r) in left.iter().zip(right.iter()) {
            interleaved.push(l);
            interleaved.push(r);
        }
        let room_fs = (peak_of(&interleaved) * 1.25).max(1.0e-3);
        let (rwav, _) =
            encode_pcm16_wav_interleaved(&interleaved, res.sample_rate_hz, 2, room_fs)
                .map_err(|e| err(format!("encode room stereo WAV: {e}")))?;
        std::fs::write(&rpath, rwav)
            .map_err(|e| err(format!("write {}: {e}", rpath.display())))?;
        Some(rpath)
    } else {
        None
    };

    // Full structured receipt (part, level, partials, energy, realtime factor).
    let receipt_path = wav_path.with_extension("receipt.json");
    let mut stages_json = String::from("[");
    for (i, s) in res.stages.iter().enumerate() {
        if i > 0 {
            stages_json.push(',');
        }
        let _ = write!(
            stages_json,
            "{{\"part\":{},\"unit\":{},\"rms\":{:.6e},\"peak\":{:.6e}}}",
            json_escape(&s.part),
            json_escape(&s.unit),
            s.rms,
            s.peak
        );
    }
    stages_json.push(']');

    let mut partials_json = String::from("[");
    for (i, p) in res.partials.iter().enumerate() {
        if i > 0 {
            partials_json.push(',');
        }
        let _ = write!(
            partials_json,
            "{{\"k\":{},\"freq_hz\":{:.3},\"magnitude_pa\":{:.6e},\"rel_db\":{:.2}}}",
            p.index, p.freq_hz, p.magnitude_pa, p.rel_db
        );
    }
    partials_json.push(']');

    let eff = if res.energy.amp_supply_energy_j > 0.0 {
        res.energy.speaker_input_energy_j / res.energy.amp_supply_energy_j
    } else {
        0.0
    };
    let receipt_json = format!(
        "{{\n  \"schema\": \"frankensim.instrument-chain-receipt.v1\",\n  \"description_id\": {},\n  \"family\": {},\n  \"provenance\": {},\n  \"sample_rate_hz\": {},\n  \"samples\": {},\n  \"wav\": {},\n  \"wav_blake3\": {},\n  \"clipped_samples\": {},\n  \"full_scale_pa\": {:.17e},\n  \"reference_f0_hz\": {:.4},\n  \"spectral_centroid_hz\": {:.2},\n  \"pickup_flux_gain_v_s_per_m\": {},\n  \"pickup_field_evaluations\": {},\n  \"triode_bias_plate_v\": {},\n  \"triode_worst_residual_a\": {},\n  \"speaker_peak_excursion_m\": {},\n  \"plate_mode_frequencies_hz\": [{}],\n  \"stages\": {},\n  \"partials\": {},\n  \"energy\": {{\n    \"amp_supply_energy_j\": {:.9e},\n    \"speaker_input_energy_j\": {:.9e},\n    \"speaker_dissipated_j\": {:.9e},\n    \"speaker_to_supply_ratio\": {:.6e},\n    \"cable_dae_worst_defect_j\": {:.6e},\n    \"speaker_phs_worst_defect_j\": {:.6e},\n    \"reed_port_graph_green\": {}\n  }},\n  \"timing\": {{\n    \"audio_seconds\": {:.4},\n    \"setup_seconds\": {:.4},\n    \"render_seconds\": {:.4},\n    \"wall_seconds\": {:.4},\n    \"realtime_factor\": {:.3}\n  }},\n  \"room_audition_wav\": {}\n}}\n",
        json_escape(&desc.id),
        json_escape(&desc.family),
        json_escape(&desc.provenance),
        res.sample_rate_hz,
        res.anechoic_pa.len(),
        json_escape(&wav_path.display().to_string()),
        json_escape(&wav_blake3),
        clipped,
        res.full_scale_pa,
        res.reference_f0_hz,
        res.spectral_centroid_hz,
        opt_num_json(res.pickup_flux_gain_v_s_per_m),
        res.pickup_field_evaluations
            .map_or_else(|| "null".into(), |n| n.to_string()),
        opt_num_json(res.triode_bias_plate_v),
        opt_num_json(res.triode_worst_residual_a),
        opt_num_json(res.speaker_peak_excursion_m),
        res.plate_mode_frequencies_hz
            .iter()
            .map(|f| format!("{f:.3}"))
            .collect::<Vec<_>>()
            .join(", "),
        stages_json,
        partials_json,
        res.energy.amp_supply_energy_j,
        res.energy.speaker_input_energy_j,
        res.energy.speaker_dissipated_j,
        eff,
        res.energy.cable_dae_worst_defect_j,
        res.energy.speaker_phs_worst_defect_j,
        res.energy
            .reed_port_graph_green
            .map_or_else(|| "null".into(), |b| b.to_string()),
        res.audio_seconds,
        res.setup_seconds,
        res.render_seconds,
        res.wall_seconds,
        res.realtime_factor(),
        room_wav_path
            .as_ref()
            .map_or_else(|| "null".into(), |p| json_escape(&p.display().to_string())),
    );
    std::fs::write(&receipt_path, receipt_json)
        .map_err(|e| err(format!("write {}: {e}", receipt_path.display())))?;

    // Optional `grade_run.py` candidate file so Command 2 is one line.
    let grade_candidate_path = if let Some(g) = &desc.grade {
        let abs_wav = std::fs::canonicalize(wav_path).unwrap_or_else(|_| wav_path.to_path_buf());
        let gpath = wav_path.with_extension("grade-candidate.json");
        let mut entry = format!(
            "[\n  {{\n    \"id\": {},\n    \"label\": {},\n    \"wav\": {},\n    \"inst\": {},\n    \"note\": {},\n    \"dyn\": {},\n    \"art\": \"\",\n    \"kind\": {}",
            json_escape(&desc.id),
            json_escape(&desc.family),
            json_escape(&abs_wav.display().to_string()),
            json_escape(&g.inst),
            json_escape(&g.note),
            json_escape(&g.dyn_mark),
            json_escape(&g.kind),
        );
        if let Some(sul) = &g.sul {
            let _ = write!(entry, ",\n    \"sul\": {}", json_escape(sul));
        }
        if let (Some(t0), Some(t1)) = (g.t0, g.t1) {
            let _ = write!(entry, ",\n    \"t0\": {t0:.6},\n    \"t1\": {t1:.6}");
        }
        entry.push_str("\n  }\n]\n");
        std::fs::write(&gpath, entry)
            .map_err(|e| err(format!("write {}: {e}", gpath.display())))?;
        Some(gpath)
    } else {
        None
    };

    Ok(WrittenChainOutputs {
        wav_path: wav_path.to_path_buf(),
        provenance_path,
        receipt_path,
        room_wav_path,
        grade_candidate_path,
        wav_blake3,
        clipped_samples: clipped,
    })
}

fn opt_num_json(v: Option<f64>) -> String {
    v.map_or_else(|| "null".into(), |x| format!("{x:.9e}"))
}

/// CLI entry point:
/// `instrument_chain DESC.chain OUT.wav [--pickup-station F] [--pickup-height-m H] [--magnet-remanence-t B] [--volume V] [--tone T] [--velocity-scale S] [--duration-s D] [--no-room]`
pub fn run_cli(args: &[String]) -> Result<(), ChainError> {
    let mut positional = Vec::new();
    let mut ov = ChainOverrides::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next_f64 = |idx: &mut usize, flag: &str| -> Result<f64, ChainError> {
            *idx += 1;
            let raw = args
                .get(*idx)
                .ok_or_else(|| err(format!("{flag} requires a numeric argument")))?;
            raw.parse::<f64>()
                .map_err(|_| err(format!("{flag}: invalid number {raw:?}")))
        };
        match a {
            "--pickup-station" => ov.pickup_station_frac = Some(next_f64(&mut i, a)?),
            "--pickup-height-m" => ov.pickup_height_m = Some(next_f64(&mut i, a)?),
            "--magnet-remanence-t" => ov.magnet_remanence_t = Some(next_f64(&mut i, a)?),
            "--volume" => ov.volume = Some(next_f64(&mut i, a)?),
            "--tone" => ov.tone_knob = Some(next_f64(&mut i, a)?),
            "--velocity-scale" => ov.velocity_scale = Some(next_f64(&mut i, a)?),
            "--duration-s" => ov.duration_s = Some(next_f64(&mut i, a)?),
            "--no-room" => ov.disable_room = true,
            flag if flag.starts_with('-') => {
                return Err(err(format!("unknown option {flag:?}")));
            }
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }
    let [desc_arg, out_arg] = positional.as_slice() else {
        return Err(err(
            "usage: instrument_chain DESC.chain OUT.wav [--pickup-station F] [--pickup-height-m H] [--magnet-remanence-t B] [--volume V] [--tone T] [--velocity-scale S] [--duration-s D] [--no-room]",
        ));
    };

    let base = ChainDescription::from_path(Path::new(desc_arg))?;
    let desc = base.with_overrides(&ov)?;
    let res = render_chain(&desc)?;
    let written = write_chain_outputs(&desc, &res, Path::new(out_arg))?;

    // Structured log: part, level, partials, and energy.
    println!(
        "{{\"suite\":\"instrument-chain\",\"id\":{},\"wav\":{},\"wav_blake3\":{},\"samples\":{},\"clipped\":{},\"f0_hz\":{:.3},\"centroid_hz\":{:.1},\"amp_supply_j\":{:.6e},\"speaker_in_j\":{:.6e},\"realtime_factor\":{:.2}}}",
        json_escape(&desc.id),
        json_escape(&written.wav_path.display().to_string()),
        json_escape(&written.wav_blake3),
        res.anechoic_pa.len(),
        written.clipped_samples,
        res.reference_f0_hz,
        res.spectral_centroid_hz,
        res.energy.amp_supply_energy_j,
        res.energy.speaker_input_energy_j,
        res.realtime_factor(),
    );
    for s in &res.stages {
        println!(
            "  part={:<24} rms={:.4e} {}  peak={:.4e} {}",
            s.part, s.rms, s.unit, s.peak, s.unit
        );
    }
    for p in &res.partials {
        println!(
            "  partial k={}  f={:7.2} Hz  mag={:.4e} Pa  ({:+6.2} dB)",
            p.index, p.freq_hz, p.magnitude_pa, p.rel_db
        );
    }
    if let Some(gc) = &written.grade_candidate_path {
        println!("  grade_candidate={}", gc.display());
    }
    Ok(())
}
