//! Browser surface (wasm-bindgen). Typed refusals become JS exceptions at
//! construction; hot-path failures poison continuation and are readable via lastError.
use crate::{Config, Description, LivePiano, PianoAudio};
use crate::preparation::{self, PreparationReport, Tuning};
use crate::preparation::materials::{self, StringMaterials};
use fs_material::gas_species::input::GasRecord;
use std::sync::Arc;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = error)]
    fn console_error(message: &str);
}

/// A panic aborts the wasm instance; say why on the console first.
#[wasm_bindgen(start)]
pub fn install_panic_report() {
    std::panic::set_hook(Box::new(|info| console_error(&format!("fs-impact-strings panic: {info}"))));
}

/// Compile-time cryptographic build attestation JSON for freshness verification.
#[wasm_bindgen]
pub fn build_attestation() -> String {
    crate::build_attestation()
}

#[wasm_bindgen]
pub struct PianoEngine {
    piano: Playback,
    snap: Vec<f32>,
    preparation: Option<PreparationReport>,
    // Keep the same source models and receipts through timed/playback copies.
    // Physics consumes their frozen, coherently evaluated state at preparation.
    atmosphere: Option<Arc<GasRecord>>,
}

// Keep the legacy single-rate path, including its recoverable note refusals.
// The opt-in multirate adapter has a stricter partial-packet failure policy;
// routing old constructors through it would change default overload behavior.
#[derive(Clone)]
enum Playback { Single(LivePiano), Multirate(PianoAudio) }
impl Playback {
    fn new(desc: &Description, cfg: Config, substeps: usize) -> Result<Self, String> {
        if substeps == 1 { LivePiano::new(desc, cfg).map(Self::Single) }
        else { PianoAudio::new(desc, cfg, substeps).map(Self::Multirate) }
    }
    fn piano(&self) -> &LivePiano {
        match self { Self::Single(p) => p, Self::Multirate(a) => a.piano() }
    }
    fn info(&self) -> String {
        match self { Self::Single(p) => crate::describe(p), Self::Multirate(a) => crate::describe_audio(a) }
    }
    fn note_on(&mut self, midi: u8, speed: f64) -> Result<(), String> {
        match self { Self::Single(p) => p.note_on(midi, speed), Self::Multirate(a) => a.note_on(midi, speed) }
    }
    fn silent_key_down(&mut self, midi: u8) -> Result<(), String> {
        match self { Self::Single(p) => p.silent_key_down(midi), Self::Multirate(a) => a.silent_key_down(midi) }
    }
    fn note_off(&mut self, midi: u8) {
        match self { Self::Single(p) => p.note_off(midi), Self::Multirate(a) => a.note_off(midi) }
    }
    fn all_notes_off(&mut self) {
        match self { Self::Single(p) => p.all_notes_off(), Self::Multirate(a) => a.all_notes_off() }
    }
    fn set_sustain(&mut self, value: f64) -> Result<(), String> {
        match self { Self::Single(p) => p.set_sustain(value), Self::Multirate(a) => a.set_sustain(value) }
    }
    fn set_sostenuto(&mut self, on: bool) -> Result<(), String> {
        match self { Self::Single(p) => { p.set_sostenuto(on); Ok(()) } Self::Multirate(a) => a.set_sostenuto(on) }
    }
    fn set_una_corda(&mut self, on: bool) -> Result<(), String> {
        match self { Self::Single(p) => { p.set_una_corda(on); Ok(()) } Self::Multirate(a) => a.set_una_corda(on) }
    }
    fn set_quality(&mut self, modes: usize, band: f64, total: usize) -> Result<(), String> {
        match self { Self::Single(p) => p.set_quality(modes, band, total),
            Self::Multirate(a) => a.set_quality(modes, band, total) }
    }
    fn render(&mut self, out: &mut [f32]) {
        match self { Self::Single(p) => p.render(out), Self::Multirate(a) => {
            let _ = a.render(out); // retained diagnostic; failed suffix is silent
        } }
    }
    fn snapshot(&mut self, out: &mut Vec<f32>) {
        match self { Self::Single(p) => p.snapshot(out), Self::Multirate(a) => a.snapshot(out) }
    }
    fn take_error(&mut self) -> Option<String> {
        match self { Self::Single(p) => p.take_error(), Self::Multirate(a) => a.take_error() }
    }
    fn is_poisoned(&self) -> bool { matches!(self, Self::Multirate(a) if a.is_poisoned()) }
    fn audio_stats(&self) -> (u64, f64, u64) {
        match self { Self::Single(p) => (p.counters.samples, p.counters.peak_pa, p.counters.clipped_samples),
            Self::Multirate(a) => (a.frames(), a.peak_pa(), a.clipped_frames()) }
    }
}

const BANK_HZ: f64 = 600.0;

fn config(sample_rate: u32, course_mode_budget: usize, max_dynamic_modes: usize,
    full_scale_pa: f64) -> Config {
    let mut cfg = Config::live(sample_rate);
    // The browser plays the published RT-0425 string losses and the estimated felt card
    // (crush and Prony relaxation). The felt pack's measured Stulov hammers
    // (Config::felt_pack_hammers) stay a native option: the owner preferred the estimated
    // card by ear, in the offline Satie and in the plugin (2026-11-25).
    cfg.rt0425_string_damping = true;
    cfg.damper_guide = Some(crate::concert_guide());
    // The silent strings move: every partial to 600 Hz of every string not sounding
    // (671 partials; frankensim-ie2zx). The board and mode cap are timed with them.
    cfg.silent_bank_hz = BANK_HZ;
    // Dormancy amplitude gate for plain-steel longitudinal string waves (frankensim-9117h):
    // quiet/sympathetic/decaying segments below dT/T = 1e-6 sleep with exact energy booking.
    cfg.stretch_dormancy_ratio = 1.0e-6;
    // Keep the shipping build unchanged while comparing the restored receiver
    // and coefficient cache against the same current physical model.
    cfg.partitioned_receiver = cfg!(feature = "cpu-backports");
    cfg.active_coefficients = cfg!(feature = "cpu-backports");
    if course_mode_budget > 0 { cfg.course_mode_budget = course_mode_budget; }
    if max_dynamic_modes > 0 { cfg.max_dynamic_modes = max_dynamic_modes.min(1 << 24); }
    if full_scale_pa > 0.0 { cfg.full_scale_pa = full_scale_pa; }
    cfg
}

/// One cold lowering path for authored scales, tuning, canonical sections and
/// acoustic gases. Every source enters before the original live Bank is built.
#[allow(clippy::too_many_arguments)]
fn prepared_engine(sample_rate: u32, board: &[u8], board_coordinates: usize,
    course_mode_budget: usize, max_dynamic_modes: usize, full_scale_pa: f64,
    substeps: usize, scale_csv: &str, tuning: &[f64], atmosphere: GasRecord,
    explicit_atmosphere: bool, materials: Option<Arc<StringMaterials>>,
    string_stretching: Option<String>, damper_specification: Option<String>)
    -> Result<PianoEngine, JsError> {
    if let Some(text) = &string_stretching {
        if text.trim().is_empty() || text.len() > 64 * 1024 {
            return Err(JsError::new("stringStretching must be nonempty reference specification text of at most 64 KiB"));
        }
    }
    if let Some(text) = &damper_specification {
        if text.trim().is_empty() || text.len() > 1024 * 1024 {
            return Err(JsError::new("damperSpecification must be nonempty reference specification text of at most 1 MiB"));
        }
    }
    let gas = *atmosphere.state();
    let policy = Tuning::from_values(tuning).map_err(|e| JsError::new(&e))?;
    if !board.is_empty() && board_coordinates != 0 {
        return Err(JsError::new("supplied board preparation requires board_coordinates = 0"));
    }
    let mut desc = if board.is_empty() { Description::embedded() }
        else { Description::from_board(board) }.map_err(|e| JsError::new(&e))?;
    if board_coordinates > 0 && board_coordinates < desc.board.len() {
        desc = desc.truncated(board_coordinates).map_err(|e| JsError::new(&e))?;
    }
    let report = preparation::prepare_with_materials(&mut desc,
        if scale_csv.is_empty() { None } else { Some(scale_csv) }, policy, materials.as_deref())
        .map_err(|e| JsError::new(&e))?;
    let mut cfg = config(sample_rate, course_mode_budget, max_dynamic_modes, full_scale_pa);
    // The native owner validates complete key coverage and prepares the same
    // strain, storage, axial modes and bridge reaction before the first strike.
    // Timing copies and both playback clocks retain this original specification.
    cfg.string_stretching = string_stretching;
    // The shared damper owner admits every final course and supplies both the
    // active and sympathetic banks before any runtime pedal action.
    cfg.damper_specification = damper_specification;
    // Only bind per-surface-point viscothermal propagation when the caller
    // explicitly selected an atmosphere or source-backed string/gas setup.
    // `withPreparation` (scale, tuning, string stretching, dampers on standard
    // room air) keeps the same direct Rayleigh receiver and sub-second startup
    // as the default constructors.
    if explicit_atmosphere {
        cfg.atmospheric_propagation = Some(fs_couple::pcm_wav::baffled::gas::GasPropagation::classical(
            fs_couple::pcm_wav::baffled::gas::GasPropagationLimits::surface_reference()));
    }
    // Published per-key string losses describe the original Model D strings.
    // Imported sections supply their own physical loss; an authored CSV keeps
    // the original reference reader's authored law. Tension-only tuning of the
    // built-in scale preserves its published losses.
    cfg.rt0425_string_damping = scale_csv.is_empty() && materials.is_none();
    let piano = match (substeps, materials) {
        (1, Some(materials)) => LivePiano::new_with_materials(&desc, cfg, gas, materials).map(Playback::Single),
        (_, Some(materials)) => PianoAudio::new_with_materials(&desc, cfg, substeps, gas, materials).map(Playback::Multirate),
        (1, None) => LivePiano::new_with_gas(&desc, cfg, gas).map(Playback::Single),
        (_, None) => PianoAudio::new_with_gas(&desc, cfg, substeps, gas).map(Playback::Multirate),
    }.map_err(|e| JsError::new(&e))?;
    Ok(PianoEngine { piano, snap: Vec::with_capacity(4096), preparation: Some(report),
        atmosphere: Some(Arc::new(atmosphere)) })
}

impl PianoEngine {
    fn press(&mut self, midi: u8, digit: u8, intent: crate::touch::Intent, kind: u8) -> Vec<f64> {
        use crate::touch::Approach;
        let approach = match kind {
            0 => Approach::Natural,
            1 => Approach::Pressed,
            2 => Approach::Struck,
            _ => return Vec::new(),
        };
        let solved = match &mut self.piano {
            Playback::Single(p) => p.articulate(midi, digit.into(), intent, approach),
            Playback::Multirate(a) => a.articulate(midi, digit.into(), intent, approach),
        };
        let Ok(t) = solved else { return Vec::new(); };
        vec![t.hammer_m_s, t.elapsed_s, t.motor_m_s, t.peak_normal_n,
            t.peak_flexor_n, t.peak_extensor_n, t.peak_compression_m, t.depth_m, t.approach_m_s]
    }
}

#[wasm_bindgen]
impl PianoEngine {
    /// Older bindings ignore extra JavaScript arguments. The shared browser
    /// factory checks this before selecting nonlinear string physics, so an
    /// older binary cannot silently play linear strings for that request.
    #[wasm_bindgen(js_name = supportsStringStretching)]
    pub fn supports_string_stretching() -> bool { true }

    /// Complete reference `--string-stretching` specification for the built-in
    /// Model D scale: longitudinal waves (10 kHz axial band, zeta 0.01) for all
    /// 68 plain-steel keys (MIDI 41-108, EA = E*A from scale EI) and linear rows
    /// for the 20 wound bass keys (MIDI 21-40) whose wound axial rigidity is not
    /// in the scale.
    #[wasm_bindgen(js_name = plainSteelWavesSpec)]
    pub fn plain_steel_waves_spec() -> Result<String, JsError> {
        let courses = crate::refmods::geometry::read_scale(crate::kernel::SCALE_CSV)
            .map_err(|e| JsError::new(&e))?;
        Ok(crate::stretch::plain_steel_waves_spec(&courses, 10_000.0, 0.01, 0.05))
    }

    /// Require an explicit capability before a caller supplies per-key pads;
    /// older bindings otherwise ignore the extra argument silently.
    #[wasm_bindgen(js_name = supportsDamperSpecification)]
    pub fn supports_damper_specification() -> bool { true }

    /// The same for the last two arguments of the paired constructor: the
    /// measured felt of voiced concert hammers, and per-key damper pads.
    #[wasm_bindgen(js_name = supportsVoicedFelt)]
    pub fn supports_voiced_felt() -> bool { true }

    /// Original single-rate constructor: embedded board or its exact low prefix.
    /// Pass 0 for a numeric quality argument to take the live default.
    #[wasm_bindgen(constructor)]
    pub fn new(sample_rate: u32, board_coordinates: usize, course_mode_budget: usize, max_dynamic_modes: usize,
        full_scale_pa: f64) -> Result<PianoEngine, JsError> {
        Self::with_oversampling(sample_rate, board_coordinates, course_mode_budget,
            max_dynamic_modes, full_scale_pa, 1)
    }

    /// Run the original mechanics and Rayleigh observer at 1x, 2x or 4x the
    /// host rate, then anti-alias every pressure substep before host output.
    /// The output partial band and physical source values are unchanged.
    /// This is not interpolation of a low-rate piano recording.
    #[wasm_bindgen(js_name = withOversampling)]
    pub fn with_oversampling(sample_rate: u32, board_coordinates: usize, course_mode_budget: usize,
        max_dynamic_modes: usize, full_scale_pa: f64, substeps: usize) -> Result<PianoEngine, JsError> {
        Self::embedded(sample_rate, board_coordinates, course_mode_budget, max_dynamic_modes,
            full_scale_pa, substeps, BANK_HZ)
    }

    /// Select the explicit frequency span of undriven strings before
    /// lowering the embedded board. Frequencies in Hz. Zero retains the
    /// static loading alone. Held keys, including silently depressed ones,
    /// still have the normal dynamic budget. Never change this basis mid-note.
    pub fn embedded(sample_rate: u32, board_coordinates: usize, course_mode_budget: usize,
        max_dynamic_modes: usize, full_scale_pa: f64, substeps: usize, bank_hz: f64)
        -> Result<PianoEngine, JsError> {
        if !(0.0..=BANK_HZ).contains(&bank_hz) {
            return Err(JsError::new("embedded silent bank band must lie in [0, 600] Hz"));
        }
        let mut cfg = config(sample_rate, course_mode_budget, max_dynamic_modes, full_scale_pa);
        cfg.silent_bank_hz = bank_hz;
        let mut desc = Description::embedded().map_err(|e| JsError::new(&e))?;
        if board_coordinates > 0 && board_coordinates < desc.board.len() {
            desc = desc.truncated(board_coordinates).map_err(|e| JsError::new(&e))?;
        }
        let piano = Playback::new(&desc, cfg, substeps).map_err(|e| JsError::new(&e))?;
        Ok(Self { piano, snap: Vec::with_capacity(4096), preparation: None, atmosphere: None })
    }

    /// Two direct pressure traces in the board coordinate frame [m].
    /// One mechanical step drives both observers including during warm-up,
    /// timing trials, and a switch back to single-channel reading.
    #[allow(clippy::too_many_arguments)]
    pub fn spaced(sample_rate: u32, board: &[u8], board_coordinates: usize,
        course_mode_budget: usize, max_dynamic_modes: usize, full_scale_pa: f64,
        bank_hz: f64, positions: &[f64], published_felt: bool, scale_csv: &str,
        voiced_felt: Option<bool>, damper_specification: Option<String>)
        -> Result<PianoEngine, JsError> {
        let voiced_felt = voiced_felt.unwrap_or(false);
        if voiced_felt && published_felt {
            return Err(JsError::new("select one felt law"));
        }
        if let Some(text) = &damper_specification
            && (text.trim().is_empty() || text.len() > 1024 * 1024)
        {
            return Err(JsError::new("damperSpecification must be nonempty reference specification text of at most 1 MiB"));
        }
        if !(0.0..=BANK_HZ).contains(&bank_hz) || positions.len() != 6 ||
            !positions.iter().all(|v| v.is_finite()) {
            return Err(JsError::new("need two finite receiver positions and a 0–600 Hz silent bank"));
        }
        if !board.is_empty() && board_coordinates != 0 {
            return Err(JsError::new("supplied board requires board_coordinates = 0"));
        }
        let mut desc = if board.is_empty() { Description::embedded() }
            else { Description::from_board(board) }.map_err(|e| JsError::new(&e))?;
        if board_coordinates > 0 && board_coordinates < desc.board.len() {
            desc = desc.truncated(board_coordinates).map_err(|e| JsError::new(&e))?;
        }
        // A concert scale can replace the CSV to set tension, the number of
        // strings and their offsets, strike points, hammers and duplex
        // lengths on the very same speaking wires. The published per-key
        // loss is that of one wire, so it survives all of these.
        let original = desc.courses.clone();
        let preparation = if scale_csv.is_empty() { None } else {
            Some(preparation::prepare(&mut desc, Some(scale_csv), None).map_err(|e| JsError::new(&e))?)
        };
        let mut cfg = config(sample_rate, course_mode_budget, max_dynamic_modes, full_scale_pa);
        cfg.microphone_m = [positions[0], positions[1], positions[2]];
        cfg.silent_bank_hz = bank_hz;
        cfg.rt0425_hammer_stiffness = published_felt;
        cfg.rt0425_hammer_dissipation = published_felt;
        cfg.compression_series = voiced_felt.then(crate::voiced_felt);
        cfg.damper_specification = damper_specification;
        cfg.rt0425_string_damping = original.len() == desc.courses.len()
            && original.iter().zip(&desc.courses).all(|(a, b)| {
                a.midi == b.midi && a.length_m == b.length_m
                    && a.linear_density_kg_m == b.linear_density_kg_m
                    && a.flexural_rigidity_nm2 == b.flexural_rigidity_nm2
            });
        let model = LivePiano::listening_pair(&desc, cfg, [positions[3], positions[4], positions[5]])
            .map_err(|e| JsError::new(&e))?;
        Ok(Self { piano: Playback::Single(model), snap: Vec::with_capacity(4096),
            preparation, atmosphere: None })
    }

    /// Prepared spatial integral for a pair. Metadata is rate [Hz], air
    /// density [kg/m³], c [m/s], two positions [m], then basis rates [Hz].
    /// Weights are ordered by delay, mode, then receiver.
    pub fn enclose(&mut self, metadata: &[f64], weights: &[f32]) -> Result<(), JsError> {
        let Playback::Single(p) = &mut self.piano else {
            return Err(JsError::new("field requires a single mechanical clock"));
        };
        p.enclose(metadata, weights).map_err(JsError::new)
    }

    /// Original single-rate external-board constructor, unchanged arguments.
    #[wasm_bindgen(js_name = withBoard)]
    pub fn with_board(sample_rate: u32, board: &[u8], course_mode_budget: usize, max_dynamic_modes: usize,
        full_scale_pa: f64) -> Result<PianoEngine, JsError> {
        Self::with_board_oversampling(sample_rate, board, course_mode_budget,
            max_dynamic_modes, full_scale_pa, 1)
    }

    /// The same higher-rate path with a supplied physical board reduction.
    /// Board coordinates, damping and surface fields are not resynthesized.
    #[wasm_bindgen(js_name = withBoardOversampling)]
    pub fn with_board_oversampling(sample_rate: u32, board: &[u8], course_mode_budget: usize,
        max_dynamic_modes: usize, full_scale_pa: f64, substeps: usize) -> Result<PianoEngine, JsError> {
        let cfg = config(sample_rate, course_mode_budget, max_dynamic_modes, full_scale_pa);
        let desc = Description::from_board(board).map_err(|e| JsError::new(&e))?;
        let piano = Playback::new(&desc, cfg, substeps).map_err(|e| JsError::new(&e))?;
        Ok(Self { piano, snap: Vec::with_capacity(4096), preparation: None, atmosphere: None })
    }

    /// Prepare physical courses BEFORE all live string/bridge/hammer lowering.
    /// Empty board bytes select the embedded board and its optional exact prefix;
    /// a supplied board uses its complete basis and requires coordinates = 0.
    /// Empty scale text preserves existing courses. Empty tuning preserves their
    /// tensions; otherwise the packet is A4, bass[4], treble[4], band (0 = none).
    /// Imported CSVs are not retuned unless that packet is explicitly supplied.
    #[wasm_bindgen(js_name = withPreparation)]
    pub fn with_preparation(sample_rate: u32, board: &[u8], board_coordinates: usize,
        course_mode_budget: usize, max_dynamic_modes: usize, full_scale_pa: f64,
        substeps: usize, scale_csv: &str, tuning: &[f64], string_stretching: Option<String>,
        damper_specification: Option<String>)
        -> Result<PianoEngine, JsError> {
        let gas = preparation::resolve_atmosphere_record(crate::refmods::steinway_d::ENVIRONMENT_RECORD.trim())
            .map_err(|e| JsError::new(&e))?;
        prepared_engine(sample_rate, board, board_coordinates, course_mode_budget,
            max_dynamic_modes, full_scale_pa, substeps, scale_csv, tuning, gas, false, None,
            string_stretching, damper_specification)
    }

    /// The same physical preparation in an explicit material atmosphere.
    /// Gas density and sound speed reach the shared Rayleigh receiver at both
    /// single-rate and oversampled clocks. This reduced piano has no gas loading
    /// or gas damping of its mechanics; material names never select a filter.
    #[wasm_bindgen(js_name = withAtmosphere)]
    pub fn with_atmosphere(sample_rate: u32, board: &[u8], board_coordinates: usize,
        course_mode_budget: usize, max_dynamic_modes: usize, full_scale_pa: f64,
        substeps: usize, scale_csv: &str, tuning: &[f64], gas_record: &str,
        string_stretching: Option<String>, damper_specification: Option<String>) -> Result<PianoEngine, JsError> {
        let gas = preparation::resolve_atmosphere_record(gas_record).map_err(|e| JsError::new(&e))?;
        prepared_engine(sample_rate, board, board_coordinates, course_mode_budget,
            max_dynamic_modes, full_scale_pa, substeps, scale_csv, tuning, gas, true, None,
            string_stretching, damper_specification)
    }

    /// Source-backed thermochemical atmosphere for the same preparation and
    /// receiver. Canonical species, NASA-9 and transport triples use the shared
    /// material reader; water identity and phase policy are explicit. Source
    /// models remain owned by the engine and its copies. This freezes the gas
    /// at preparation; it does not introduce gas loading of an effective scale.
    #[wasm_bindgen(js_name = withGasSources)]
    #[allow(clippy::too_many_arguments)]
    pub fn with_gas_sources(sample_rate: u32, board: &[u8], board_coordinates: usize,
        course_mode_budget: usize, max_dynamic_modes: usize, full_scale_pa: f64,
        substeps: usize, scale_csv: &str, tuning: &[f64], gas_record: &str,
        gas_bytes: &[u8], gas_lengths: &[u32], water_species: &str, phase: &str,
        string_stretching: Option<String>, damper_specification: Option<String>)
        -> Result<PianoEngine, JsError> {
        let gas = preparation::resolve_atmosphere_sources(gas_record, gas_bytes, gas_lengths,
            water_species, phase).map_err(|e| JsError::new(&e))?;
        prepared_engine(sample_rate, board, board_coordinates, course_mode_budget,
            max_dynamic_modes, full_scale_pa, substeps, scale_csv, tuning, gas, true, None,
            string_stretching, damper_specification)
    }

    /// Canonical material packs and explicit concentric geometry determine the
    /// actual strings. Source μ/EA/EI/ηI reach active and silent modes, bridge
    /// loading and hammer response before optional physical tension tuning.
    /// Every selected key must be covered. The supplied Kelvin–Voigt property
    /// must support every retained mode; no old per-key damping fallback runs.
    /// Material temperature is fixed here, independently of the acoustic gas.
    #[wasm_bindgen(js_name = withStringMaterials)]
    #[allow(clippy::too_many_arguments)]
    pub fn with_string_materials(sample_rate: u32, board: &[u8], board_coordinates: usize,
        course_mode_budget: usize, max_dynamic_modes: usize, full_scale_pa: f64,
        substeps: usize, scale_csv: &str, tuning: &[f64], gas_record: &str,
        pack_bytes: &[u8], pack_lengths: &[u32], geometry: &str,
        temperature_axis: &str, temperature_k: f64, viscosity_property: &str,
        frequency_axis: &str, frequency_hz: f64, string_stretching: Option<String>,
        damper_specification: Option<String>)
        -> Result<PianoEngine, JsError> {
        let point = materials::operating_point(temperature_axis, temperature_k,
            frequency_axis, frequency_hz).map_err(|e| JsError::new(&e))?;
        let materials = StringMaterials::from_packed_bytes(pack_bytes, pack_lengths,
            geometry, &point, viscosity_property).map_err(|e| JsError::new(&e))?;
        let gas = preparation::resolve_atmosphere_record(gas_record).map_err(|e| JsError::new(&e))?;
        prepared_engine(sample_rate, board, board_coordinates, course_mode_budget,
            max_dynamic_modes, full_scale_pa, substeps, scale_csv, tuning, gas, true,
            Some(Arc::new(materials)), string_stretching, damper_specification)
    }

    /// Bind source-backed strings and gas in one cold preparation. Source gas
    /// transport drives each retained string mode's cylinder resistance, while
    /// the exact same gas density and sound speed drive the Rayleigh receiver.
    /// All original section, tensile-limit, gas and source-domain refusals apply.
    #[wasm_bindgen(js_name = withStringMaterialsAndGasSources)]
    #[allow(clippy::too_many_arguments)]
    pub fn with_string_materials_and_gas_sources(sample_rate: u32, board: &[u8], board_coordinates: usize,
        course_mode_budget: usize, max_dynamic_modes: usize, full_scale_pa: f64,
        substeps: usize, scale_csv: &str, tuning: &[f64], gas_record: &str,
        pack_bytes: &[u8], pack_lengths: &[u32], geometry: &str,
        temperature_axis: &str, temperature_k: f64, viscosity_property: &str,
        frequency_axis: &str, frequency_hz: f64,
        gas_bytes: &[u8], gas_lengths: &[u32], water_species: &str, phase: &str,
        string_stretching: Option<String>, damper_specification: Option<String>)
        -> Result<PianoEngine, JsError> {
        let gas = preparation::resolve_atmosphere_sources(gas_record, gas_bytes, gas_lengths,
            water_species, phase).map_err(|e| JsError::new(&e))?;
        let point = materials::operating_point(temperature_axis, temperature_k,
            frequency_axis, frequency_hz).map_err(|e| JsError::new(&e))?;
        let materials = StringMaterials::from_packed_bytes(pack_bytes, pack_lengths,
            geometry, &point, viscosity_property).map_err(|e| JsError::new(&e))?;
        prepared_engine(sample_rate, board, board_coordinates, course_mode_budget,
            max_dynamic_modes, full_scale_pa, substeps, scale_csv, tuning, gas, true,
            Some(Arc::new(materials)), string_stretching, damper_specification)
    }

    /// Copy the physical engine AND pressure-filter history; a timed copy and
    /// an unplayed copy retain the same selected clock and quality policy.
    pub fn copy(&self) -> PianoEngine {
        PianoEngine { piano: self.piano.clone(), snap: Vec::with_capacity(self.snap.capacity()),
            preparation: self.preparation.clone(), atmosphere: self.atmosphere.clone() }
    }

    /// JSON includes output and mechanical rates and total output-frame latency.
    pub fn info(&self) -> String {
        let mut info = self.piano.info();
        let _ = info.pop();
        info.push_str(&format!(",\"touchStationsMm\":{:?}}}", crate::touch::TOUCH_STATIONS_MM));
        if let Playback::Single(p) = &self.piano {
            if let Some([x,y,z]) = p.partner_m() {
                let _ = info.pop();
                info.push_str(&format!(",\"outputChannels\":2,\"secondMicrophoneM\":[{x},{y},{z}]}}"));
            }
        }
        if let Some(report) = &self.preparation {
            // Both existing description owners produce one complete JSON object.
            let _ = info.pop();
            info.push_str(",\"scalePreparation\":");
            info.push_str(&report.json());
            info.push('}');
        }
        if let Some(GasRecord::Thermochemical(gas)) = self.atmosphere.as_deref() {
            let packs = gas.source_packs().iter().map(|receipt| format!(
                "{{\"species\":\"{}\",\"nasa9\":\"{}\",\"transport\":\"{}\"}}",
                receipt.species_pack.to_hex(), receipt.nasa9_pack.to_hex(), receipt.transport_pack.to_hex()))
                .collect::<Vec<_>>().join(",");
            let _ = info.pop();
            info.push_str(&format!(",\"gasSourcePacks\":[{packs}]}}"));
        }
        info
    }

    /// Strike: POST-ESCAPEMENT hammer velocity in m/s. False when refused.
    #[wasm_bindgen(js_name = noteOn)]
    pub fn note_on(&mut self, midi: u8, hammer_velocity_m_s: f64) -> bool {
        self.piano.note_on(midi, hammer_velocity_m_s).is_ok()
    }
    /// A controller press goes through the same hand and lever as a
    /// score strike. A refusal returns an empty observation and never
    /// substitutes the nominal MIDI speed for the result.
    #[wasm_bindgen(js_name = pressKey)]
    pub fn press_key(&mut self, midi: u8, digit: u8, effort: f64) -> Vec<f64> {
        let mut observation = self.articulate(midi, digit, effort, 0);
        observation.truncate(8);
        observation
    }
    /// 0 natural, 1 pressed, 2 struck. Adds the fingertip arrival speed
    /// to the original eight observations supplied by pressKey.
    pub fn articulate(&mut self, midi: u8, digit: u8, effort: f64, kind: u8) -> Vec<f64> {
        self.press(midi, digit, crate::touch::Intent::Effort(effort), kind)
    }
    /// The same press by a player who has practised it: the contraction is
    /// the one that throws the hammer at this speed [m/s]. MIDI velocity
    /// and a score state the blow, not the effort behind it.
    #[wasm_bindgen(js_name = strikeKey)]
    pub fn strike_key(&mut self, midi: u8, digit: u8, hammer_velocity_m_s: f64, kind: u8) -> Vec<f64> {
        self.press(midi, digit, crate::touch::Intent::Hammer(hammer_velocity_m_s), kind)
    }
    /// Hold a key down without striking it: its dampers lift and its strings, attached
    /// from rest, ring along with what the board drives into them. False when refused.
    #[wasm_bindgen(js_name = silentKeyDown)]
    pub fn silent_key_down(&mut self, midi: u8) -> bool { self.piano.silent_key_down(midi).is_ok() }
    #[wasm_bindgen(js_name = noteOff)]
    pub fn note_off(&mut self, midi: u8) { self.piano.note_off(midi); }
    /// Release speed in m/s at the sliding head.
    #[wasm_bindgen(js_name = releaseKey)]
    pub fn release_key(&mut self, midi: u8, speed_m_s: f64) -> bool {
        match &mut self.piano {
            Playback::Single(p) => p.release_key(midi, speed_m_s),
            Playback::Multirate(a) => a.release_key(midi, speed_m_s),
        }.is_ok()
    }
    /// Upward displacement in metres, indexed from MIDI 21. A bare
    /// string has no head and reports zero displacement.
    #[wasm_bindgen(js_name = damperHeights)]
    pub fn damper_heights(&self) -> Vec<f32> {
        let p = self.piano.piano();
        (21..=108).map(|k| p.damper_height_m(k).unwrap_or(0.0) as f32).collect()
    }
    /// Lever travel at the reference touch point [m], in pitch order.
    #[wasm_bindgen(js_name = keyDips)]
    pub fn key_dips(&self) -> Vec<f32> {
        let p = self.piano.piano();
        (21..=108).map(|k| p.key_dip_m(k).unwrap_or(0.0) as f32).collect()
    }
    /// The loaded pad and key at the snapshot clock, in recital SI layout.
    #[wasm_bindgen(js_name = fingerContact)]
    pub fn finger_contact(&self, midi: u8) -> Vec<f32> {
        self.piano.piano().finger_contact(midi).map(|s| s.fields().to_vec()).unwrap_or_default()
    }
    /// Accepted attack steps: seconds after pickup then eleven contact
    /// fields. Does not step the audio clock or replace a queued stroke.
    #[wasm_bindgen(js_name = fingerAttack)]
    pub fn finger_attack(&self, midi: u8) -> Vec<f32> {
        let samples = self.piano.piano().finger_attack(midi).unwrap_or_default();
        let mut trace = Vec::with_capacity(12 * samples.len());
        for s in samples {
            trace.push(s.elapsed_s as f32);
            trace.extend(s.fields());
        }
        trace
    }
    /// Travel of the lifting rail after lost motion, in [0,1].
    pub fn sustain(&mut self, value: f64) -> bool { self.piano.set_sustain(value).is_ok() }
    /// Sostenuto pedal: pressing it latches the dampers of the keys held down then
    /// (and of all keys while the sustain pedal is fully down); releasing it drops them.
    pub fn sostenuto(&mut self, on: bool) -> bool { self.piano.set_sostenuto(on).is_ok() }
    /// Una corda pedal: strikes that start afterwards miss the last string of each course.
    #[wasm_bindgen(js_name = unaCorda)]
    pub fn una_corda(&mut self, on: bool) -> bool { self.piano.set_una_corda(on).is_ok() }
    #[wasm_bindgen(js_name = allNotesOff)]
    pub fn all_notes_off(&mut self) { self.piano.all_notes_off(); }
    /// Limits for keys that start sounding afterwards, bounded by OUTPUT rate.
    #[wasm_bindgen(js_name = setQuality)]
    pub fn set_quality(&mut self, course_mode_budget: usize, partial_band_hz: f64, max_dynamic_modes: usize) -> bool {
        self.piano.set_quality(course_mode_budget, partial_band_hz, max_dynamic_modes).is_ok()
    }

    /// `frames` host samples of pressure / full scale (mono Float32Array).
    /// A failed suffix is silent and its diagnostic stays in lastError;
    /// reading the diagnostic cannot resume a partially advanced performance.
    pub fn render(&mut self, frames: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; frames.min(8192)];
        self.piano.render(&mut out);
        out
    }

    /// Planar pressure, first the left channel and then the right channel.
    #[wasm_bindgen(js_name = renderPair)]
    pub fn render_pair(&mut self, frames: usize) -> Result<Vec<f32>, JsError> {
        let Playback::Single(p) = &mut self.piano else {
            return Err(JsError::new("paired output requires a spaced receiver"));
        };
        let mut out = vec![0.0_f32; 2 * frames.min(8192)];
        p.render_pair(&mut out).map_err(JsError::new)?;
        Ok(out)
    }

    /// Flat physical-source display snapshot, not a second audio rendering.
    pub fn snapshot(&mut self) -> Vec<f32> {
        let mut snap = std::mem::take(&mut self.snap);
        self.piano.snapshot(&mut snap);
        let copy = snap.clone();
        self.snap = snap;
        copy
    }

    /// `[outputFrames, soundingKeys, dynamicModes, dynamicStrings, outputPeakPa, clippedOutputFrames,`
    /// ` forcedRetirements, retirements, contactFailures, rebuilds, noteOns, refusedNoteOns, stretchOutOfDomain]`.
    /// The first twelve slots are unchanged; acoustic quantities use the host clock.
    /// Extension-domain excursions count sounding-string mechanical steps.
    pub fn stats(&self) -> Vec<f64> {
        let p = self.piano.piano();
        let c = p.counters;
        let (frames, peak, clipped) = self.piano.audio_stats();
        vec![frames as f64, p.sounding_keys() as f64, p.dynamic_modes() as f64,
            p.dynamic_strings() as f64, peak, clipped as f64,
            c.forced_retirements as f64, c.retirements as f64, c.contact_failures as f64,
            c.rebuilds as f64, c.note_ons as f64, c.refused_note_ons as f64,
            c.stretch_out_of_domain as f64]
    }
    #[wasm_bindgen(js_name = lastError)]
    pub fn last_error(&mut self) -> Option<String> { self.piano.take_error() }
    #[wasm_bindgen(js_name = isPoisoned)]
    pub fn is_poisoned(&self) -> bool { self.piano.is_poisoned() }
    /// Soundboard quadrature points, interleaved x,y in metres (for drawing).
    #[wasm_bindgen(js_name = boardSurfaceXY)]
    pub fn board_surface_xy(&self) -> Vec<f32> { self.piano.piano().surface_xy().to_vec() }
    /// Bare soundboard mode shapes at those points, row-major [point][mode].
    #[wasm_bindgen(js_name = boardSurfaceShapes)]
    pub fn board_surface_shapes(&self) -> Vec<f32> { self.piano.piano().surface_shapes().to_vec() }
    #[wasm_bindgen(js_name = boardModeHz)]
    pub fn board_mode_hz(&self) -> Vec<f64> { self.piano.piano().board_frequencies_hz().to_vec() }
    /// Per key: MIDI, length [m], strike fraction, unison count, first partial [Hz].
    #[wasm_bindgen(js_name = keyGeometry)]
    pub fn key_geometry(&self) -> Vec<f64> {
        self.piano.piano().courses().iter().flat_map(|c| [f64::from(c.midi), c.length_m, c.strike_fraction,
            c.unison as f64, c.partial_hz(1, c.tension_n)]).collect()
    }
    /// Stiff-string partial frequencies [Hz] this model retains for a key.
    #[wasm_bindgen(js_name = partialsHz)]
    pub fn partials_hz(&self, midi: u8) -> Vec<f64> { self.piano.piano().partials_hz(midi) }
}
