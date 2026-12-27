//! FrankenSim Commercial Kitchen Digital Twin Engine
//! (Native Rust + `wasm32-unknown-unknown` WebAssembly).
//!
//! Unifies 21 real FrankenSim workspace crates behind a single zero-`unsafe`,
//! clock-free, deterministic `#[wasm_bindgen]` API (`KitchenTwinSim`):
//! - **Lab 1 (`stove_rig`)**: `fs-system::System` + `fs-ports` cookware ledger,
//!   `fs-em::InductionCoilComponent`, `fs-gas::CombustionBurnerComponent` (GRI-Mech 3.0),
//!   `fs-multiphase::BoilingCurveV1` (13% ABV wine NRTL + Schluender-Thome + Leidenfrost),
//!   `fs-porous::PorousSolver1d` (10-cell ALE lean-beef steak + ROS2 protein/Maillard/USDA),
//!   `fs-airflow` (Heskestad plume, ASHRAE 154 C&C, Stokes baffle, ISO 7243 WBGT),
//!   `fs-render::thermal_surface` Planck blackbody chromaticity, and `fs-eproc`;
//! - **Lab 2 (`oven_rig`)**: `fs-porous::PorousSolver1d` (10-cell ALE yeast bread dough
//!   with 51.14% ethanol closure + oven spring + starch gelatinization),
//!   `fs-multiphase::CondensationModelV1` (Nusselt + Colburn-Hougen air-layer degradation),
//!   `fs-em::DielectricHeating1dComponent` (2.45 GHz coherent plane-wave microwave +
//!   `EdgeFocusRefusal`), and `fs-conduction` radiation;
//! - **Lab 3 (`cold_chain_rig`)**: `fs-multiphase::cycle::RefrigerantModelV1` (Péneloux
//!   Peng-Robinson `R-448A` / `R-290` / transcritical `R-744`), `fs-airflow::opening`
//!   Gosney-Olama (`C_d = 0.663`), 6-cell `fs-porous` hotel pan chilling, `fs-surrogate`
//!   5D Q32 pure-`i128` single-load estimates, Gordon-Taylor `T_g`
//!   insulated carrier crispness, and `fs-eproc`;
//! - **Lab 4 (`prep_spatial_rig`)**: `fs-solid::cutting` (Atkins slice-push, Archard dulling,
//!   deterministic `1 -> 2 -> 4 -> 8` `EpochTopologicalSplit`) + `fs-mbd::kitchen_flow`
//!   (36"/48"/54" corridor swept OBB + cook capsule + door-arc zero-penetration dynamics,
//!   coupled Gosney-Olama BTU, max-plus makespan, `Color::Estimated` lumbar torque);
//! - **Acoustics (`acoustics`)**: 48 kHz `fs-modal` + `fs-aeroac` Curle dipole + `fs-psycho`
//!   28-band ISO 532-1 loudness/phon/DIN sharpness;
//! - **Provenance (`matdb_packs`)**: 10 compile-time embedded `data/matdb/kitchen-v1` packs +
//!   live canonical `fs-blake3` state digest.

pub mod acoustics;
pub mod cold_chain_rig;
pub mod matdb_packs;
pub mod oven_rig;
pub mod prep_spatial_rig;
pub mod stove_rig;
pub mod studio_kernel;

use std::sync::OnceLock;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use fs_blake3::DomainHasher;

use crate::acoustics::{KitchenAcousticParams, KitchenAcousticSynth};
use crate::cold_chain_rig::{ColdChainConfig, ColdChainRig, PAN_CELLS, RefrigerantChoice};
use crate::matdb_packs::library;
use crate::oven_rig::{OVEN_CELLS, OvenConfig, OvenRig};
use crate::prep_spatial_rig::{PrepFoodKind, PrepSpatialConfig, PrepSpatialRig};
use crate::stove_rig::{STOVE_CELLS, StoveConfig, StoveHeatSource, StoveRig};

/// Flat `Float64Array` snapshot length returned by [`KitchenTwinSim::snapshot`].
pub const SNAPSHOT_LEN: usize = 128;

/// Sanitize non-finite FFI/JS floats before clamping (`f64::NAN.clamp` returns `NaN` in Rust).
#[inline]
pub(crate) fn sanitize_clamp(v: f64, fallback: f64, lo: f64, hi: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback.clamp(lo, hi)
    }
}

/// Install a structured panic hook once at WASM module initialization (WASM Ten-Law Law #3).
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn wasm_init() {
    std::panic::set_hook(Box::new(|info| {
        let msg = format!("fs-kitchen-engine panic: {info}");
        wasm_bindgen::throw_str(&msg);
    }));
}

/// Execute `f` under a deterministic, clock-free FrankenSim `Cx` safe on both native and `wasm32`.
pub fn with_clock_free_cx<R>(f: impl FnOnce(&fs_exec::Cx<'_>) -> R) -> R {
    static GATE: OnceLock<fs_exec::CancelGate> = OnceLock::new();
    static POOL: OnceLock<fs_alloc::ArenaPool> = OnceLock::new();
    let gate = GATE.get_or_init(fs_exec::CancelGate::new_clock_free);
    let pool = POOL.get_or_init(|| fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default()));
    let arena = pool.arena();
    let cx = fs_exec::Cx::new(
        gate,
        &arena,
        fs_exec::StreamKey {
            seed: 0x4B49_5443_4845_4E01,
            kernel_id: 0x4B44_5457_4153_4D01,
            tile: 0,
            iteration: 0,
        },
        fs_exec::Budget::INFINITE,
        fs_exec::ExecMode::Deterministic,
    );
    f(&cx)
}

/// Top-level unified FrankenSim Commercial Kitchen Digital Twin exported to native Rust & WASM.
#[cfg_attr(all(target_arch = "wasm32", feature = "lab-exports"), wasm_bindgen)]
pub struct KitchenTwinSim {
    active_lab: u8,
    stove: StoveRig,
    oven: OvenRig,
    cold: ColdChainRig,
    prep: PrepSpatialRig,
    acoustics: KitchenAcousticSynth,
    meter_probe: KitchenAcousticSynth,
    snapshot_buf: Vec<f64>,
    audio_buf: Vec<f32>,
    last_error: String,
    step_count: u64,
}

impl Default for KitchenTwinSim {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(all(target_arch = "wasm32", feature = "lab-exports"), wasm_bindgen)]
impl KitchenTwinSim {
    /// Construct a fresh unified 4-lab FrankenSim Commercial Kitchen Digital Twin.
    #[cfg_attr(all(target_arch = "wasm32", feature = "lab-exports"), wasm_bindgen(constructor))]
    #[must_use]
    pub fn new() -> Self {
        let _ = library(); // eagerly validate embedded kitchen-v1 matdb & Planck LUT
        let mut sim = Self {
            active_lab: 0,
            stove: StoveRig::new(StoveConfig::default()),
            oven: OvenRig::new(OvenConfig::default()),
            cold: ColdChainRig::new(ColdChainConfig::default()),
            prep: PrepSpatialRig::new(PrepSpatialConfig::default()),
            acoustics: KitchenAcousticSynth::new(),
            meter_probe: KitchenAcousticSynth::new(),
            snapshot_buf: vec![0.0; SNAPSHOT_LEN],
            audio_buf: vec![0.0; 2048],
            last_error: String::new(),
            step_count: 0,
        };
        sim.pack_snapshot();
        sim.refresh_acoustics_meter();
        sim
    }

    /// Engine version and crate inventory string.
    #[must_use]
    pub fn engine_info(&self) -> String {
        format!(
            "fs-kitchen-engine v{} | 21 FrankenSim crates | {} embedded kitchen-v1 matdb packs ({})",
            env!("CARGO_PKG_VERSION"),
            library().pack_count,
            library().catalog_digest_hex
        )
    }

    /// Select active lab (`0 = stove`, `1 = oven`, `2 = cold`, `3 = prep/spatial`).
    pub fn select_lab(&mut self, lab: u8) {
        let next = lab.min(3);
        if next != self.active_lab {
            self.active_lab = next;
            // Clear prior lab's Curle force-derivative history & BandMeter EMA so switching
            // from loud Lab 1 deglaze to quiet Lab 4 does not pop or bleed stale SPL.
            self.acoustics.reset_meter();
        }
        self.pack_snapshot();
        self.refresh_acoustics_meter();
    }

    /// Reset all 4 labs to initial conditions while retaining current user configurations.
    pub fn reset(&mut self) {
        self.stove.reset();
        self.oven.reset();
        self.cold.reset();
        self.prep.evaluate_cutting_and_split();
        self.prep.run_spatial_corridor();
        self.acoustics = KitchenAcousticSynth::new();
        self.meter_probe.reset_meter();
        self.step_count = 0;
        self.last_error.clear();
        self.pack_snapshot();
        self.refresh_acoustics_meter();
    }

    /// Advance the active lab by `dt_s` seconds (clock-free deterministic FrankenSim solve).
    /// Also exported under `step_frame(dt_s)` for Mode P Law 8 origin verification!
    pub fn step_frame(&mut self, dt_s: f64) -> f64 {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            self.last_error = "dt_s must be finite and positive".to_string();
            return -1.0;
        }
        if let Err(reason) = with_clock_free_cx(|cx| {
            match self.active_lab {
                0 => self.stove.step(dt_s, cx)?,
                1 => self.oven.step(dt_s * 4.0, cx),
                2 => self.cold.step(dt_s * 20.0, cx),
                _ => self.prep.step_replay(dt_s * 2.0),
            }
            Ok::<_, &'static str>(())
        }) {
            self.last_error = reason.to_owned();
            return -1.0;
        }
        self.step_count += 1;
        self.last_error.clear();
        self.pack_snapshot();
        self.active_time_s()
    }

    /// Step all 3 thermal labs simultaneously (useful for multi-lab parity tests).
    pub fn step_all(&mut self, dt_stove_s: f64, dt_oven_s: f64, dt_cold_s: f64) {
        let dt_st = sanitize_clamp(dt_stove_s, 0.5, 1.0e-4, 120.0);
        let dt_ov = sanitize_clamp(dt_oven_s, 2.0, 1.0e-4, 300.0);
        let dt_cd = sanitize_clamp(dt_cold_s, 10.0, 1.0e-4, 600.0);
        if let Err(reason) = with_clock_free_cx(|cx| {
            self.stove.step(dt_st, cx)?;
            self.oven.step(dt_ov, cx);
            self.cold.step(dt_cd, cx);
            self.prep.step_replay(dt_st);
            Ok::<_, &'static str>(())
        }) {
            self.last_error = reason.to_owned();
            return;
        }
        self.last_error.clear();
        self.step_count += 1;
        self.pack_snapshot();
    }

    /// Current simulated time [s] of the active lab.
    #[must_use]
    pub fn active_time_s(&self) -> f64 {
        match self.active_lab {
            0 => self.stove.last.time_s,
            1 => self.oven.last.time_s,
            2 => self.cold.last.time_s,
            _ => self.prep.last.replay_cursor_s,
        }
    }

    /// Last solver error string (empty when healthy).
    #[must_use]
    pub fn last_error(&self) -> String {
        self.last_error.clone()
    }

    // -----------------------------------------------------------------------
    // Interactive Lab Config Setters
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn set_stove_config(
        &mut self,
        source_code: u8,
        pan_id: &str,
        fat_id: &str,
        power_frac: f64,
        steak_mass_g: f64,
        ambient_c: f64,
        ambient_pressure_pa: f64,
        pan_lift_mm: f64,
        hood_cfm: f64,
        crossdraft_m_s: f64,
        reset: bool,
    ) {
        let d = StoveConfig::default();
        let cfg = StoveConfig {
            source: StoveHeatSource::from_code(source_code),
            pan_id: pan_id.to_string(),
            fat_id: fat_id.to_string(),
            power_frac: sanitize_clamp(power_frac, d.power_frac, 0.0, 1.0),
            steak_mass_g: sanitize_clamp(steak_mass_g, d.steak_mass_g, 100.0, 500.0),
            ambient_c: sanitize_clamp(ambient_c, d.ambient_c, 12.0, 45.0),
            ambient_pressure_pa: sanitize_clamp(ambient_pressure_pa, d.ambient_pressure_pa, 70_000.0, 120_000.0),
            pan_lift_mm: sanitize_clamp(pan_lift_mm, d.pan_lift_mm, 1.0, 45.0),
            hood_cfm: sanitize_clamp(hood_cfm, d.hood_cfm, 80.0, 1200.0),
            crossdraft_m_s: sanitize_clamp(crossdraft_m_s, d.crossdraft_m_s, 0.0, 1.5),
        };
        self.stove.reconfigure(cfg, reset);
        self.pack_snapshot();
        self.refresh_acoustics_meter();
    }

    /// Pour `ml` mL of 13% ABV wine into the skillet (triggers real NRTL Nukiyama deglaze quench!).
    pub fn trigger_deglaze(&mut self, ml: f64) {
        self.stove.trigger_deglaze(ml);
        self.pack_snapshot();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_oven_config(
        &mut self,
        cavity_temp_c: f64,
        steam_rh: f64,
        fan_speed: f64,
        hydration: f64,
        initial_mass_g: f64,
        microwave_power_w: f64,
        microwave_pulsed: bool,
        microwave_duty: f64,
        tray_edge_m: f64,
        ambient_pressure_pa: f64,
        reset: bool,
    ) {
        let d = OvenConfig::default();
        let cfg = OvenConfig {
            cavity_temp_c: sanitize_clamp(cavity_temp_c, d.cavity_temp_c, 110.0, 285.0),
            steam_rh: sanitize_clamp(steam_rh, d.steam_rh, 0.0, 0.96),
            fan_speed: sanitize_clamp(fan_speed, d.fan_speed, 0.05, 1.0),
            hydration: sanitize_clamp(hydration, d.hydration, 0.55, 0.85),
            initial_mass_g: sanitize_clamp(initial_mass_g, d.initial_mass_g, 350.0, 1500.0),
            microwave_power_w: sanitize_clamp(microwave_power_w, d.microwave_power_w, 0.0, 1800.0),
            microwave_pulsed,
            microwave_duty: sanitize_clamp(microwave_duty, d.microwave_duty, 0.05, 1.0),
            tray_edge_m: sanitize_clamp(tray_edge_m, d.tray_edge_m, 0.03, 0.45),
            ambient_pressure_pa: sanitize_clamp(ambient_pressure_pa, d.ambient_pressure_pa, 70_000.0, 120_000.0),
        };
        self.oven.reconfigure(cfg, reset);
        self.pack_snapshot();
        self.refresh_acoustics_meter();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_cold_config(
        &mut self,
        pan_count: u32,
        pan_depth_in: f64,
        kitchen_ambient_c: f64,
        kitchen_rh: f64,
        door_open_frac: f64,
        strip_curtain: bool,
        refrigerant_code: u8,
        condenser_fouling: f64,
        carrier_vent_fraction: f64,
        carrier_ambient_c: f64,
        carrier_food_mass_kg: f64,
        use_surrogate: bool,
        reset: bool,
    ) {
        let d = ColdChainConfig::default();
        let cfg = ColdChainConfig {
            pan_count: pan_count.clamp(1, 40),
            pan_depth_in: sanitize_clamp(pan_depth_in, d.pan_depth_in, 1.5, 6.0),
            kitchen_ambient_c: sanitize_clamp(kitchen_ambient_c, d.kitchen_ambient_c, 16.0, 48.0),
            kitchen_rh: sanitize_clamp(kitchen_rh, d.kitchen_rh, 0.15, 0.92),
            door_open_frac: sanitize_clamp(door_open_frac, d.door_open_frac, 0.0, 0.55),
            strip_curtain,
            refrigerant: RefrigerantChoice::from_code(refrigerant_code),
            condenser_fouling: sanitize_clamp(condenser_fouling, d.condenser_fouling, 0.0, 1.5),
            carrier_vent_fraction: sanitize_clamp(carrier_vent_fraction, d.carrier_vent_fraction, 0.0, 1.0),
            carrier_ambient_c: sanitize_clamp(carrier_ambient_c, d.carrier_ambient_c, 0.0, 45.0),
            carrier_food_mass_kg: sanitize_clamp(carrier_food_mass_kg, d.carrier_food_mass_kg, 1.0, 15.0),
            use_surrogate,
        };
        self.cold.reconfigure(cfg, reset);
        self.pack_snapshot();
        self.refresh_acoustics_meter();
    }

    pub fn set_prep_config(
        &mut self,
        food_code: u8,
        slice_push_xi: f64,
        blade_wear_cuts: u32,
        split_stages: u8,
        aisle_width_in: f64,
    ) {
        let d = PrepSpatialConfig::default();
        let cfg = PrepSpatialConfig {
            food: PrepFoodKind::from_code(food_code),
            slice_push_xi: sanitize_clamp(slice_push_xi, d.slice_push_xi, 0.0, 8.0),
            blade_wear_cuts: blade_wear_cuts.min(5000),
            split_stages: split_stages.min(3),
            aisle_width_in: sanitize_clamp(aisle_width_in, d.aisle_width_in, 34.0, 60.0),
        };
        self.prep.reconfigure(cfg);
        self.pack_snapshot();
        self.refresh_acoustics_meter();
    }

    pub fn trigger_knife_cut(&mut self) {
        self.prep.trigger_knife_stroke();
        self.pack_snapshot();
        self.refresh_acoustics_meter();
    }

    // -----------------------------------------------------------------------
    // Flat Zero-Parse Telemetry, Profiles, Audio, and BLAKE3 Provenance
    // -----------------------------------------------------------------------

    /// Flat 128-field `f64` telemetry vector across all 4 labs + ledger + acoustics + Planck RGB.
    #[must_use]
    pub fn snapshot(&self) -> Vec<f64> {
        self.snapshot_buf.clone()
    }

    /// Requested load followed by the optional isolated portion. Each
    /// record contains five query axes, two encoded stages, peak air and
    /// width in tenths F, then peak load in Btu/h. Empty on refusal.
    #[must_use]
    pub fn walkin_screen(&self) -> Vec<f64> {
        let mut detail = Vec::with_capacity(20);
        let cold = &self.cold.last;
        for wave in cold.requested.iter().chain(cold.portion.iter().map(|p| &p.wave)) {
            detail.extend(wave.query.map(|x| x as f64));
            detail.extend(wave.stages.map(|s| s.encode() as f64));
            detail.extend([wave.peak_air_decidegf as f64, wave.half_widths[0] as f64,
                wave.peak_load_btu_hr as f64]);
        }
        detail
    }

    /// Flat 10-cell porous depth profiles (116 floats):
    /// - `[0..10]` stove steak T [°C] (0 = sear face, 5 = core, 9 = top)
    /// - `[10..20]` stove steak dry-basis moisture X_w
    /// - `[20..30]` stove steak myosin denaturation `[0..1]`
    /// - `[30..40]` stove steak actin denaturation `[0..1]`
    /// - `[40..50]` stove steak Maillard progress `[0..1]`
    /// - `[50..60]` oven dough T [°C] (0 = crumb core, 9 = outer crust)
    /// - `[60..70]` oven dough dry-basis moisture X_w
    /// - `[70..80]` oven dough starch gelatinization `[0..1]`
    /// - `[80..90]` oven dough Maillard `[0..1]`
    /// - `[90..100]` oven dough pore gas pressure [kPa]
    /// - `[100..110]` oven microwave volumetric absorption [W/cell]
    /// - `[110..116]` walk-in 6-cell hotel pan T [°C] (0 = pan core, 5 = surface)
    #[must_use]
    pub fn porous_profiles(&self) -> Vec<f64> {
        let mut v = Vec::with_capacity(STOVE_CELLS * 5 + OVEN_CELLS * 6 + PAN_CELLS);
        v.extend_from_slice(&self.stove.last.slice_temps_c);
        v.extend_from_slice(&self.stove.last.slice_moisture_xw);
        v.extend_from_slice(&self.stove.last.slice_myosin);
        v.extend_from_slice(&self.stove.last.slice_actin);
        v.extend_from_slice(&self.stove.last.slice_maillard);
        v.extend_from_slice(&self.oven.last.slice_temps_c);
        v.extend_from_slice(&self.oven.last.slice_moisture_xw);
        v.extend_from_slice(&self.oven.last.slice_starch_gel);
        v.extend_from_slice(&self.oven.last.slice_maillard);
        v.extend_from_slice(&self.oven.last.slice_gas_pressure_kpa);
        v.extend_from_slice(&self.oven.last.slice_mw_watts);
        v.extend_from_slice(&self.cold.last.pan_slice_temps_c);
        v
    }

    fn build_acoustic_params(&self) -> KitchenAcousticParams {
        let s = &self.stove.last;
        let o = &self.oven.last;
        let c = &self.cold.last;
        // The HUD reports local film flux. Drive the sound from the power
        // actually spent on vapor across the pan, including partial dryout.
        let evaporation = self.stove.pan_mean_vaporization_kw_m2;
        let background = if s.smoking { 0.35 } else { 0.04 };

        KitchenAcousticParams {
            active_lab: self.active_lab,
            gas_jet_intensity: if self.stove.config.source == StoveHeatSource::Gas {
                self.stove.config.power_frac
            } else {
                0.0
            },
            induction_hum_intensity: if self.stove.config.source == StoveHeatSource::Induction
                && s.induction_status_code < 2
            {
                (s.net_power_in_w / 3_500.0).clamp(0.0, 1.2)
            } else {
                0.0
            },
            induction_tone_hz: 1_400.0 + 1_200.0 * self.stove.config.power_frac,
            sizzle_intensity: (((s.pan_surface_c - 105.0) / 110.0).clamp(0.0, 1.2)
                + (evaporation / 550.0).clamp(0.0, 1.4))
            .clamp(0.0, 2.0),
            steam_hiss_intensity: (background + evaporation / 400.0).clamp(0.0, 2.0),
            hood_airflow_intensity: (self.stove.config.hood_cfm / 600.0).clamp(0.0, 1.5),
            oven_fan_speed: self.oven.config.fan_speed,
            oven_steam_intensity: (o.condensation_flux_w_m2 / 8_000.0 + 0.25 * self.oven.config.steam_rh)
                .clamp(0.0, 1.5),
            microwave_hum_intensity: (o.microwave_absorbed_w / 1_200.0).clamp(0.0, 1.0),
            compressor_load: (c.compressor_power_w / 1_400.0).clamp(0.0, 1.6),
            knife_impact_impulse: self.prep.pending_knife_impulse,
        }
    }

    /// Recompute unbiased ISO 532-1 SPL / loudness / sharpness on the dedicated probe synth
    /// without disturbing the live WebAudio stream or consuming `pending_knife_impulse`.
    pub fn refresh_acoustics_meter(&mut self) {
        let mut params = self.build_acoustic_params();
        let mut scratch = [0.0_f32; 512];
        self.meter_probe.reset_meter();
        for i in 0..4 {
            if i > 0 {
                // Single physical knife impulse on block 0, followed by natural modal ringdown.
                params.knife_impact_impulse = 0.0;
            }
            self.meter_probe.render_block(&params, &mut scratch);
        }
        self.acoustics.last_spl_db = self.meter_probe.last_spl_db;
        self.acoustics.last_loudness_sone = self.meter_probe.last_loudness_sone;
        self.acoustics.last_loudness_phon = self.meter_probe.last_loudness_phon;
        self.acoustics.last_sharpness_acum = self.meter_probe.last_sharpness_acum;
        self.snapshot_buf[120] = self.acoustics.last_spl_db;
        self.snapshot_buf[121] = self.acoustics.last_loudness_sone;
        self.snapshot_buf[122] = self.acoustics.last_loudness_phon;
        self.snapshot_buf[123] = self.acoustics.last_sharpness_acum;
    }

    /// Render `frames` mono 48 kHz PCM audio samples driven live by active kitchen physics
    /// (`fs-modal` + `fs-aeroac` + `fs-psycho`) and update SPL/loudness/sharpness telemetry!
    pub fn render_audio_block(&mut self, frames: usize) -> Vec<f32> {
        let n = frames.clamp(64, 4096);
        if self.audio_buf.len() != n {
            self.audio_buf.resize(n, 0.0);
        }
        let params = self.build_acoustic_params();
        self.acoustics.render_block(&params, &mut self.audio_buf);
        self.prep.pending_knife_impulse = 0.0;
        self.snapshot_buf[120] = self.acoustics.last_spl_db;
        self.snapshot_buf[121] = self.acoustics.last_loudness_sone;
        self.snapshot_buf[122] = self.acoustics.last_loudness_phon;
        self.snapshot_buf[123] = self.acoustics.last_sharpness_acum;
        self.audio_buf.clone()
    }

    /// Canonical BLAKE3 hex digest of the current 128-field physics state (native <-> WASM parity).
    #[must_use]
    pub fn state_digest_hex(&self) -> String {
        let mut h = DomainHasher::new("fs-kitchen-engine.state-digest.v1");
        h.update(&self.step_count.to_le_bytes());
        h.update(&[self.active_lab]);
        // Hash canonical physics fields [0..120] (excluding audio meter jitter)
        for &v in &self.snapshot_buf[..120] {
            let bits = if v == 0.0 { 0u64 } else { v.to_bits() };
            h.update(&bits.to_le_bytes());
        }
        let digest = h.finalize();
        let mut out = String::with_capacity(64);
        for b in digest.as_bytes() {
            use core::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    /// Embedded `data/matdb/kitchen-v1` catalog BLAKE3 prefix digest.
    #[must_use]
    pub fn matdb_catalog_digest(&self) -> String {
        library().catalog_digest_hex.clone()
    }

    /// BLAKE3 digest of the most recent `EpochTopologicalSplit` cutting work transfer record.
    #[must_use]
    pub fn split_receipt_hex(&self) -> String {
        self.prep.last.split_receipt_hex.clone()
    }

    fn pack_snapshot(&mut self) {
        let out = &mut self.snapshot_buf;
        out.fill(0.0);

        // [0..44] Lab 1: Stovetop Micro-Lab
        let s = &self.stove.last;
        out[0] = f64::from(self.active_lab);
        out[1] = s.time_s;
        out[2] = s.pan_bottom_c;
        out[3] = s.pan_surface_c;
        out[4] = s.core_temp_c;
        out[5] = s.sear_face_temp_c;
        out[6] = s.steak_mass_g;
        out[7] = s.maillard_progress;
        out[8] = s.myosin_denat_core;
        out[9] = s.actin_denat_core;
        out[10] = s.collagen_gelatin_surf;
        out[11] = s.usda_log10_reduction;
        out[12] = s.volume_ratio;
        out[13] = s.cook_yield_ppm as f64;
        out[14] = s.deglaze_liquid_g;
        out[15] = s.vapor_released_g;
        out[16] = s.fond_dissolved;
        out[17] = s.energy_input_kj;
        out[18] = s.net_power_in_w;
        out[19] = if s.smoking { 1.0 } else { 0.0 };
        out[20] = s.smoke_point_c;
        out[21] = s.oil_ffa_pct;
        out[22] = f64::from(s.induction_status_code);
        out[23] = s.induction_skin_depth_mm;
        out[24] = s.induction_reflected_ohm;
        out[25] = s.induction_coupling_eff;
        out[26] = s.induction_coil_temp_c;
        out[27] = s.gas_flame_temp_c;
        out[28] = s.gas_efficiency;
        out[29] = s.gas_equiv_ratio;
        out[30] = s.gas_co_ppm;
        out[31] = f64::from(s.boiling_regime_code);
        out[32] = s.boiling_flux_kw_m2;
        out[33] = s.boiling_chf_kw_m2;
        out[34] = s.boiling_leidenfrost_c;
        out[35] = s.wine_suppression_factor;
        out[36] = s.plume_velocity_m_s;
        out[37] = s.hood_capture_eff;
        out[38] = s.baffle_grease_eff;
        out[39] = s.cook_wbgt_c;
        out[40] = s.cook_globe_c;
        out[41] = s.ledger_energy_residual_j;
        out[42] = s.ledger_entropy_gen_j_k;
        out[43] = s.porous_mass_defect;
        out[44] = s.porous_enthalpy_defect;
        out[45] = s.eproc_log_e;
        out[46] = if s.eproc_alarm { 1.0 } else { 0.0 };
        out[47] = s.burner_glow_rgb[0];
        out[48] = s.burner_glow_rgb[1];
        out[49] = s.burner_glow_rgb[2];
        out[50] = s.pan_glow_rgb[0];
        out[51] = s.pan_glow_rgb[1];
        out[52] = s.pan_glow_rgb[2];

        // [53..74] Lab 2: Combi Oven & Yeast Baking + 2.45 GHz Microwave
        let o = &self.oven.last;
        out[53] = o.time_s;
        out[54] = o.crust_temp_c;
        out[55] = o.core_temp_c;
        out[56] = o.mass_g;
        out[57] = o.oven_spring_ratio;
        out[58] = o.crust_set_frac;
        out[59] = o.maillard_progress;
        out[60] = o.starch_gelatinization_core;
        out[61] = o.yeast_viability_core;
        out[62] = o.ethanol_retained_g;
        out[63] = o.co2_retained_g;
        out[64] = o.cook_yield_ppm as f64;
        out[65] = o.effective_h_w_m2_k;
        out[66] = o.condensation_h_w_m2_k;
        out[67] = o.condensation_flux_w_m2;
        out[68] = f64::from(o.condensation_regime_code);
        out[69] = o.dew_point_c;
        out[70] = o.microwave_absorbed_w;
        out[71] = o.microwave_penetration_mm;
        out[72] = o.microwave_reflected_frac;
        out[73] = if o.microwave_edge_refusal { 1.0 } else { 0.0 };
        out[74] = o.porous_mass_defect;
        out[75] = o.porous_enthalpy_defect;
        out[76] = o.crust_tg_c;
        out[77] = o.eproc_log_e;

        // [78..106] Lab 3: Walk-In PR-EOS + Gosney-Olama + Q32 Surrogate + Carrier
        let c = &self.cold.last;
        out[78] = c.time_s;
        out[79] = c.box_air_c;
        out[80] = c.peak_box_air_c;
        out[81] = c.pan_core_c;
        out[82] = c.frost_mass_kg;
        out[83] = c.frost_ua_factor;
        out[84] = c.infiltration_w;
        out[85] = c.pan_load_w;
        out[86] = c.evap_cooling_w;
        out[87] = if c.box_excursion_41f { 1.0 } else { 0.0 };
        out[88] = c.cop_cooling;
        out[89] = c.cop_carnot;
        out[90] = c.p_evap_bar;
        out[91] = c.p_high_bar;
        out[92] = c.evap_glide_k;
        out[93] = if c.is_supercritical_co2 { 1.0 } else { 0.0 };
        out[94] = c.fldt_stub_avg_btu_hr;
        // Retain the 128-value snapshot. The former day assignments stay
        // empty. The full conditional query travels in walkin_screen().
        out[95..=103].fill(-1.0);
        out[99] = 1.0;
        out[101..=102].fill(0.0);
        if let Some(wave) = &c.requested {
            out[95] = wave.peak_air_decidegf as f64 / 10.0;
            out[96] = wave.half_widths[0] as f64 / 10.0;
            out[97] = wave.stages[0].encode() as f64;
            out[98] = wave.peak_load_btu_hr as f64;
            out[99] = 0.0;
        }
        if let Some(portion) = &c.portion {
            out[100] = portion.wave.query[1] as f64 / 10.0;
            out[103] = portion.wave.peak_upper_decidegf() as f64 / 10.0;
        }
        out[104] = c.carrier_food_c;
        out[105] = c.carrier_headspace_rh;
        out[106] = c.carrier_crust_moisture_w;
        out[107] = c.carrier_crust_tg_c;
        out[108] = c.carrier_crispness_index;
        out[109] = c.carrier_minutes_until_soggy;
        out[110] = c.carrier_minutes_until_135f;

        // [111..127] Lab 4 (Prep + Spatial) & 48 kHz Acoustics
        let p = &self.prep.last;
        out[111] = p.push_force_n;
        out[112] = p.blade_edge_radius_um;
        out[113] = if p.blunt_crushing_regime { 1.0 } else { 0.0 };
        out[114] = p.bruised_moisture_mg;
        out[115] = p.cook_time_speedup_x;
        out[116] = p.aisle_yield_s;
        out[117] = p.door_infiltration_btu;
        out[118] = p.max_penetration_mm;
        out[119] = p.peak_lumbar_torque_nm;
        out[120] = self.acoustics.last_spl_db;
        out[121] = self.acoustics.last_loudness_sone;
        out[122] = self.acoustics.last_loudness_phon;
        out[123] = self.acoustics.last_sharpness_acum;
        out[124] = p.cook0_xy_yaw[0];
        out[125] = p.cook1_xy_yaw[0];
        out[126] = p.rack0_xy_yaw[0];
        out[127] = p.combi_door_open_frac;
    }

    /// Live spatial animation pose vector `[cook0_x, cook0_y, cook0_yaw, cook1_x, cook1_y, cook1_yaw, rack0_x, rack0_y, rack0_yaw, door_open, aisle_in, cursor_s, dur_s, makespan_s, door_conflict_s, split_pieces, fracture_j, friction_j, closure_res_j, steps_per_100]`.
    #[must_use]
    pub fn prep_spatial_detail(&self) -> Vec<f64> {
        let p = &self.prep.last;
        vec![
            p.cook0_xy_yaw[0],
            p.cook0_xy_yaw[1],
            p.cook0_xy_yaw[2],
            p.cook1_xy_yaw[0],
            p.cook1_xy_yaw[1],
            p.cook1_xy_yaw[2],
            p.rack0_xy_yaw[0],
            p.rack0_xy_yaw[1],
            p.rack0_xy_yaw[2],
            p.combi_door_open_frac,
            p.aisle_width_in,
            p.replay_cursor_s,
            p.replay_duration_s,
            p.critical_path_makespan_s,
            p.door_conflict_dwell_s,
            f64::from(p.split_piece_count),
            p.fracture_work_j,
            p.friction_heat_j,
            p.energy_closure_residual_j,
            p.steps_per_100_meals,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lab1_stove_proves_real_induction_cutout_gas_denver_nukiyama_wine_and_ledger_closure() {
        // 1. Cast iron on induction delivers real skin-depth eddy power & closes fs-system::Ledger!
        // Sear a 25 mm (1-inch) steak for 180 s (3 min, realistic Fourier penetration depth ~10 mm).
        let mut sim = KitchenTwinSim::new();
        for _ in 0..90 {
            assert!(sim.step_frame(2.0) > 0.0);
        }
        let s = sim.snapshot();
        assert!(s[18] > 1_800.0, "cast iron induction power must be > 1.8 kW, got {}", s[18]);
        assert!(s[23] > 0.05 && s[23] < 2.0, "cast iron skin depth mm expected 0.05..2.0, got {}", s[23]);
        assert!(s[4] > 20.0, "10-cell ALE steak core must heat above 20 C, got {}", s[4]);
        assert!(s[5] > s[4] + 20.0, "sear face ({}) must lead core ({})", s[5], s[4]);
        assert!(s[41].abs() < 1.0e-5, "fs-system::Ledger energy residual too large: {}", s[41]);
        assert!(s[42] > 0.0, "Second-Law entropy generation must be > 0, got {}", s[42]);
        assert!(s[43] < 1.0e-10 && s[44] < 1.0e-10, "porous conservation defects: {}, {}", s[43], s[44]);
        assert!(s[37] > 0.5 && s[37] <= 1.0, "hood capture efficiency {}", s[37]);
        assert!(s[39] > 15.0 && s[39] < 45.0, "line-cook indoor WBGT {} C", s[39]);

        // 2. Deglaze with 120 mL 13% ABV wine -> real NRTL Schluender-Thome boiling quench!
        let pan_before_deglaze = s[3];
        sim.trigger_deglaze(120.0);
        for _ in 0..6 {
            sim.step_frame(0.5);
        }
        let s_deg = sim.snapshot();
        assert!(s_deg[15] > 5.0, "wine deglaze must flash steam > 5 g, got {}", s_deg[15]);
        assert!(s_deg[3] < pan_before_deglaze, "deglaze quench must cool pan surface");
        assert!(s_deg[35] < 0.90, "13% ABV wine NRTL must suppress nucleate boiling (<0.90), got {}", s_deg[35]);

        // 3. Pure Aluminum on Induction genuinely trips CutoutLowImpedance -> 0 W!
        sim.set_stove_config(0, "aluminum", "canola", 0.85, 220.0, 24.0, 101_325.0, 4.0, 450.0, 0.15, true);
        for _ in 0..4 {
            sim.step_frame(0.5);
        }
        let s_al = sim.snapshot();
        assert_eq!(s_al[22] as u8, 3, "Pure Al must trigger CutoutLowImpedance (code 3), got {}", s_al[22]);
        assert_eq!(s_al[18], 0.0, "Pure Al induction power must cut to 0 W");

        // 4. Pan lift > 20 mm genuinely trips CutoutPanLift -> 0 W!
        sim.set_stove_config(0, "cast_iron", "canola", 0.85, 220.0, 24.0, 101_325.0, 26.0, 450.0, 0.15, true);
        for _ in 0..4 {
            sim.step_frame(0.5);
        }
        let s_lift = sim.snapshot();
        assert_eq!(s_lift[22] as u8, 2, "26 mm pan lift must trigger CutoutPanLift (code 2)");
        assert_eq!(s_lift[18], 0.0, "Pan-lift cutout power must be 0 W");

        // 5. Gas GRI-Mech 3.0 burner: emergent ASTM F1521 efficiency + Denver altitude derating!
        sim.set_stove_config(1, "cast_iron", "canola", 1.0, 220.0, 24.0, 101_325.0, 4.0, 450.0, 0.15, true);
        sim.step_frame(0.5);
        let s_sea = sim.snapshot();
        sim.set_stove_config(1, "cast_iron", "canola", 1.0, 220.0, 24.0, 83_400.0, 4.0, 450.0, 0.15, true);
        sim.step_frame(0.5);
        let s_den = sim.snapshot();
        assert!(s_sea[27] > 1_400.0, "GRI-Mech 3.0 flame temp expected > 1400 C, got {}", s_sea[27]);
        assert!(s_sea[28] > 0.20 && s_sea[28] < 0.65, "emergent gas efficiency {}", s_sea[28]);
        assert!(s_den[18] < s_sea[18], "Denver 83.4 kPa must derate gas pan power: {} vs {}", s_den[18], s_sea[18]);
    }

    #[test]
    fn lab2_oven_proves_ale_yeast_spring_colburn_hougen_steam_and_microwave_edge_refusal() {
        let mut sim = KitchenTwinSim::new();
        sim.select_lab(1);
        // 1. Steamed combi bake triggers real Colburn-Hougen condensation boost + ALE oven spring + ethanol
        for _ in 0..25 {
            sim.step_frame(0.5); // 2 s oven steps -> 50 s bake
        }
        let o = sim.snapshot();
        assert!(o[57] > 1.01, "ALE yeast bread must exhibit oven spring > 1.01x, got {}", o[57]);
        assert!(o[62] > 0.0, "Yeast fermentation must produce ethanol (Round-2 #6), got {} g", o[62]);
        assert!(o[65] > 45.0, "Steamed combi h_eff expected > 45 W/m^2-K, got {}", o[65]);
        assert!(o[74] < 1.0e-10 && o[75] < 1.0e-10, "oven porous defects: {}, {}", o[74], o[75]);

        // 2. 2.45 GHz microwave assist on narrow 4 cm tray triggers mandatory EdgeFocusRefusal!
        sim.set_oven_config(215.0, 0.25, 0.70, 0.72, 850.0, 1_200.0, false, 0.75, 0.035, 101_325.0, true);
        sim.step_frame(0.5);
        let o_ref = sim.snapshot();
        assert_eq!(o_ref[73], 1.0, "3.5 cm tray at 2.45 GHz must trigger mandatory EdgeFocusRefusal");

        // Wide 18 cm tray accepts 2.45 GHz dielectric heating with positive absorbed power
        sim.set_oven_config(215.0, 0.25, 0.70, 0.72, 850.0, 1_200.0, false, 0.75, 0.18, 101_325.0, true);
        sim.step_frame(0.5);
        let o_ok = sim.snapshot();
        assert_eq!(o_ok[73], 0.0, "18 cm tray must pass L_edge/D_p >= 4.0");
        assert!(o_ok[70] > 200.0, "microwave absorbed power must be > 200 W, got {}", o_ok[70]);
    }

    #[test]
    fn lab3_cold_chain_proves_peng_robinson_r448a_r744_gosney_olama_and_q32_optimizer() {
        let mut sim = KitchenTwinSim::new();
        sim.select_lab(2);
        for _ in 0..12 {
            sim.step_frame(0.5); // 10 s steps -> 120 s walk-in BTU Wall
        }
        let c = sim.snapshot();
        assert!(c[88] > 1.5 && c[88] < c[89], "R-448A COP {} must be in (1.5, Carnot {})", c[88], c[89]);
        assert!(c[92] > 4.5 && c[92] < 7.5, "R-448A zeotropic glide expected ~6 K, got {}", c[92]);
        assert!(c[84] > 200.0, "Gosney-Olama door infiltration must be > 200 W, got {}", c[84]);
        assert!(c[85] > 500.0, "25 hot 65 C hotel pans must reject > 500 W into the walk-in, got {}", c[85]);
        // Only the isolated portion has a second observed interval.
        assert!(c[95] > 41.0, "Naive 25x4in load must breach 41 F box air, got {} F", c[95]);
        assert!((36.0..=41.0).contains(&c[103]), "single portion peak plus width {}", c[103]);
        assert_eq!(c[100], 2.0, "one portion in shallow hotel pans");
        assert_eq!(&c[101..103], &[0.0, 0.0]);
        let screen = sim.walkin_screen();
        assert_eq!(screen.len(), 20);
        assert_eq!(&screen[..5], &[25.0, 40.0, 1490.0, 7.0, 12000.0]);
        assert!(screen[6] < 0.0 && screen[16] > 0.0);
        assert_eq!(&screen[12..15], &screen[2..5]);
        assert_eq!(c[103], (screen[17] + screen[18]) / 10.0);

        // Switch to R-744 (CO2) at hot 38 C kitchen ambient -> transcritical gas-cooler!
        sim.set_cold_config(25, 4.0, 38.0, 0.55, 0.12, true, 2, 0.0, 0.35, 22.0, 4.5, false, false);
        sim.step_frame(0.5);
        let c_co2 = sim.snapshot();
        assert_eq!(c_co2[93], 1.0, "R-744 at 38 C ambient must operate in transcritical gas-cooler mode");
        assert!(c_co2[84] < c[84] * 0.4, "Vinyl strip curtain must cut Gosney-Olama infiltration > 60%");

        sim.set_cold_config(6, 2.0, 29.0, 0.55, 0.12, false, 0, 0.0, 0.0, 22.0, 4.5, true, true);
        assert!(sim.walkin_screen()[6] > 0.0);
        sim.set_cold_config(25, 4.0, 29.0, 0.55, 0.12, false, 0, 0.0, 0.0, 22.0, 4.5, true, false);
        assert!(sim.walkin_screen()[6] < 0.0);
        sim.cold.screen_at("2027-11-25T00:00:00Z");
        sim.pack_snapshot();
        assert!(sim.walkin_screen().is_empty());
        let expired = sim.snapshot();
        assert_eq!(expired[99], 1.0);
        assert!(expired[97] < 0.0 && expired[103] < 0.0);
        sim.set_cold_config(35, 4.0, 29.0, 0.55, 0.12, false, 0, 0.0, 0.0, 22.0, 4.5, true, false);
        assert!(sim.walkin_screen().is_empty());
    }

    #[test]
    fn lab4_prep_spatial_and_acoustics_prove_atkins_split_aisle_falsifier_and_48khz_audio() {
        let mut sim = KitchenTwinSim::new();
        sim.select_lab(3);
        // 1. Atkins slice-push monotonicity: xi=4.0 cuts with lower push force than xi=0.0!
        sim.set_prep_config(0, 0.0, 0, 3, 36.0);
        let s_push = sim.snapshot();
        let f_push_0 = s_push[111];
        let yield_36 = s_push[116];
        let btu_36 = s_push[117];
        assert!(s_push[118] < 1.0, "36 in aisle must maintain zero-interpenetration < 1.0 mm, got {}", s_push[118]);
        assert!(s_push[115] > 3.5, "1->8 topological split must yield ~4x Fourier cook-time speedup, got {}", s_push[115]);

        sim.set_prep_config(0, 4.0, 0, 3, 48.0);
        let s_slice = sim.snapshot();
        assert!(s_slice[111] < f_push_0, "Atkins F_push must drop with slice-push xi: {} vs {}", s_slice[111], f_push_0);
        assert!(s_slice[116] < yield_36 || s_slice[117] <= btu_36, "48 in aisle must reduce congestion vs 36 in");

        // 2. 48 kHz acoustics + ISO 532-1 loudness
        sim.select_lab(0);
        sim.trigger_deglaze(120.0);
        sim.step_frame(0.5);
        let pcm = sim.render_audio_block(1024);
        assert_eq!(pcm.len(), 1024);
        assert!(pcm.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        let rms = (pcm.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / pcm.len() as f64).sqrt();
        assert!(rms > 1.0e-4, "48 kHz kitchen audio must be physically audible, rms={rms}");
        let snap = sim.snapshot();
        assert!(snap[120] > 30.0 && snap[121] > 0.1, "ISO 532-1 SPL={} dB, sone={}", snap[120], snap[121]);

        // 2b. Dedicated meter_probe updates SPL immediately on lab switch & preserves knife-cut impulse for live WebAudio
        sim.select_lab(3);
        let idle_pcm = sim.render_audio_block(1024);
        let idle_rms = (idle_pcm.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / idle_pcm.len() as f64).sqrt();
        let spl_before_cut = sim.snapshot()[120];
        sim.trigger_knife_cut();
        let spl_after_cut = sim.snapshot()[120];
        assert!(
            spl_after_cut > spl_before_cut + 2.0,
            "trigger_knife_cut must immediately update unbiased meter SPL: {spl_after_cut:.2} vs {spl_before_cut:.2}"
        );
        let cut_pcm = sim.render_audio_block(1024);
        let cut_rms = (cut_pcm.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / cut_pcm.len() as f64).sqrt();
        assert!(
            cut_rms > idle_rms * 2.0,
            "meter probe must preserve pending_knife_impulse so WebAudio plays knife chop: cut_rms={cut_rms} vs idle_rms={idle_rms}"
        );

        // 3. Deterministic BLAKE3 state digest reproducibility
        let mut a = KitchenTwinSim::new();
        let mut b = KitchenTwinSim::new();
        for _ in 0..8 {
            a.step_frame(0.5);
            b.step_frame(0.5);
        }
        assert_eq!(a.state_digest_hex(), b.state_digest_hex(), "BLAKE3 state digest must be bit-identical");

        // 4. Non-finite FFI inputs across all 4 lab setters must sanitize safely without NaN poisoning
        a.set_stove_config(0, "cast_iron", "canola", f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, f64::NAN, f64::NAN, f64::NAN, true);
        a.trigger_deglaze(f64::NAN);
        a.set_oven_config(f64::NAN, f64::INFINITY, f64::NAN, f64::NAN, f64::NAN, f64::NAN, false, f64::NAN, f64::NAN, f64::NAN, true);
        a.set_cold_config(25, f64::NAN, f64::NAN, f64::NAN, f64::NAN, false, 0, f64::NAN, f64::NAN, f64::NAN, f64::NAN, false, true);
        a.set_prep_config(0, f64::NAN, 0, 3, f64::NAN);
        a.step_all(0.5, 2.0, 10.0);
        assert!(
            a.snapshot().iter().all(|v| v.is_finite()),
            "all 128 KitchenTwinSim snapshot fields must remain finite after NaN/Inf FFI inputs"
        );
    }
}
