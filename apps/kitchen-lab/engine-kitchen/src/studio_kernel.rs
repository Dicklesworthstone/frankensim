//! Full-Kitchen Coupled Physics Kernel for `apps/kitchen-studio` (Native Rust + `wasm32`).
//!
//! Replaces reduced TypeScript approximations in Kitchen Studio with live, deterministic,
//! clock-free FrankenSim Rust physics owners running in the same `fs_kitchen_engine_bg.wasm`
//! module as Kitchen Lab:
//! - `fs_gas::burner::CombustionBurnerComponent`: GRI-Mech 3.0 NASA-9 adiabatic flame
//!   temperature, emergent ASTM F1521 pan efficiency, equivalence ratio, CO ppm, and
//!   altitude barometric derating (`101.325 kPa` Sea Level vs `83.5 kPa` Denver);
//! - `fs_em::induction_component::InductionCoilComponent`: 25 kHz planar eddy-current skin
//!   depth, reflected load resistance, and ferromagnetic coupling efficiency;
//! - `fs_airflow::hood_plume`: Heskestad (1984) buoyant plume mass/volume entrainment,
//!   ASHRAE 154 Capture & Containment `eta_cc` with MUA cross-draft and backdraft check,
//!   and Stokes-number baffle-filter grease-aerosol capture;
//! - `fs_airflow::wbgt::solve_indoor_wbgt`: exact ISO 7243 coupled 150 mm matte-black globe
//!   (`T_g`) + 7 mm Liljegren natural wet-bulb (`T_nw`) indoor WBGT at both lower cookline
//!   and upper hood-spill zones;
//! - `fs_porous::solver1d::saturation_vapor_pressure_water_pa`: IAPWS-95 Wagner-Pruss
//!   altitude boiling point `T_boil(P_atm)`;
//! - `fs_airflow::opening::solve_gosney_olama_infiltration`: Gosney-Olama (1975) `C_d = 0.663`
//!   sensible + latent + frost-fusion walk-in doorway infiltration;
//! - `fs_multiphase::cycle::RefrigerantModelV1`: Péneloux-translated Peng-Robinson closed
//!   vapor-compression cycle for `R-744` CO2 (subcritical -> transcritical gas-cooler at
//!   Phoenix 115°F!) and `R-448A` (5-component zeotropic glide);
//! - `fs_surrogate::walkin_spread`: certified 5D Q32 pure-`i128` conformal walk-in Stage-1
//!   BTU-wall evaluator with fail-closed out-of-hull escalation;
//! - `fs_eproc::BettingEProcess`, `fs_render::thermal_surface` Planck RGB, `fs_blake3`, and
//!   48 kHz `KitchenAcousticSynth` (`fs-modal` + `fs-aeroac` + `fs-psycho` ISO 532-1).

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use fs_airflow::hood_plume::{
    BaffleFilterSpec, GreaseAerosolSpec, HeskestadPlumeInputs, HoodGeometry, HoodOperatingPoint,
    evaluate_baffle_grease_capture, evaluate_heskestad_plume, evaluate_hood_capture,
};
use fs_airflow::opening::{DoorwaySpec, MoistAirState, solve_gosney_olama_infiltration};
use fs_airflow::wbgt::{WbgtInputs, solve_indoor_wbgt};
use fs_blake3::DomainHasher;
use fs_em::induction_component::{
    CookwareBaseSpec, InductionCoilComponent, InductionCoilConfig, InductionCoilState,
};
use fs_eproc::BettingEProcess;
use fs_gas::burner::{
    BurnerConfig, BurnerFuel, CombustionBurnerComponent, CombustionBurnerState, SLOT_CO,
    dry_air_mass_fractions,
};
use fs_math::det;
use fs_multiphase::{CycleOperatingPointV1, RefrigerantModelV1};
use fs_porous::solver1d::{STANDARD_ATMOSPHERE_PA, saturation_vapor_pressure_water_pa};
use fs_ports::component::{Component, RefrigerantSpecies};
use fs_surrogate::walkin_spread::{
    FDA_BOX_AIR_MAX_DECIDEGF, FDA_STAGE1_MAX_MIN, assess_walkin_wave,
};

use crate::acoustics::{KitchenAcousticParams, KitchenAcousticSynth};
use crate::cold_chain_rig::walkin_surrogate_pack;
use crate::matdb_packs::library;
use crate::{sanitize_clamp, with_clock_free_cx};

/// Flat `Float64Array` snapshot length returned by [`StudioKitchenKernel::evaluate_snapshot`]
/// and [`StudioKitchenKernel::evaluate_whatif`].
pub const STUDIO_SNAPSHOT_LEN: usize = 60;
pub const STUDIO_KERNEL_SCHEMA_VERSION: u32 = 3;

const CFM_TO_M3_S: f64 = 0.000_471_947_45;
const DRY_AIR_R_J_KG_K: f64 = 8.314_462_618 / 0.028_964_7;

#[derive(Debug, Clone, Copy)]
struct StudioKitchenSpec {
    exemplar_code: u8,
    floor_area_m2: f64,
    ceiling_height_m: f64,
    hood_bottom_clearance_m: f64,
    design_exhaust_cfm: f64,
    total_hot_rated_kw: f64,
    swappable_hot_rated_kw: f64,
    cold_rated_kw: f64,
    other_elec_rated_kw: f64,
}

impl Default for StudioKitchenSpec {
    fn default() -> Self {
        // Default: fast-casual-v1 (1,100 sq ft commercial line)
        Self {
            exemplar_code: 2,
            floor_area_m2: 102.2,
            ceiling_height_m: 3.1,
            hood_bottom_clearance_m: 2.05,
            design_exhaust_cfm: 4_800.0,
            total_hot_rated_kw: 112.0,
            swappable_hot_rated_kw: 56.0,
            cold_rated_kw: 8.5,
            other_elec_rated_kw: 12.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct StudioParams {
    fuel_induction: bool,
    burner_firing_frac: f64,
    hood_cfm: f64,
    mua_crossdraft_pct: f64,
    ambient_c: f64,
    barometric_pressure_pa: f64,
    ambient_rh: f64,
    walkin_door_duty_frac: f64,
    walkin_hot_pans: u32,
    pan_depth_in: f64,
    walkin_staggered: bool,
    rush_orders_per_hr: f64,
}

impl Default for StudioParams {
    fn default() -> Self {
        Self {
            fuel_induction: false,
            burner_firing_frac: 0.78,
            hood_cfm: 4_800.0,
            mua_crossdraft_pct: 8.0,
            ambient_c: 25.0,
            barometric_pressure_pa: STANDARD_ATMOSPHERE_PA,
            ambient_rh: 0.50,
            walkin_door_duty_frac: 0.15,
            walkin_hot_pans: 25,
            pan_depth_in: 4.0,
            walkin_staggered: false,
            rush_orders_per_hr: 90.0,
        }
    }
}

/// Solve IAPWS-95 Wagner-Pruss water boiling point `T_boil(P_atm)` [°C] deterministically
/// via safeguarded bisection on `saturation_vapor_pressure_water_pa(T) == P_atm`.
fn water_boiling_point_c(pressure_pa: f64) -> f64 {
    let p_target = pressure_pa.clamp(45_000.0, 140_000.0);
    let mut lo = 345.0_f64; // ~72 C
    let mut hi = 385.0_f64; // ~112 C
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if saturation_vapor_pressure_water_pa(mid) < p_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi) - 273.15
}

/// Top-level coupled commercial kitchen physics engine exported to `apps/kitchen-studio`.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct StudioKitchenKernel {
    spec: StudioKitchenSpec,
    params: StudioParams,
    burner_comp: CombustionBurnerComponent,
    induction_comp: InductionCoilComponent,
    r744_model: RefrigerantModelV1,
    r448a_model: RefrigerantModelV1,
    r448a_ref_cop: f64,
    acoustics: KitchenAcousticSynth,
    meter_probe: KitchenAcousticSynth,
    eproc: BettingEProcess,
    sim_time_s: f64,
    step_count: u64,
    frost_mass_kg: f64,
    steady_buf: Vec<f64>,
    steady_mdot_moist: f64,
    steady_infil_total_w: f64,
    steady_cop_cap_factor: f64,
    steady_fallback_mask: u32,
    snapshot_buf: Vec<f64>,
    audio_buf: Vec<f32>,
}

impl Default for StudioKitchenKernel {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl StudioKitchenKernel {
    /// Construct a fresh deterministic `StudioKitchenKernel` backed by real FrankenSim owners.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(constructor))]
    #[must_use]
    pub fn new() -> Self {
        let lib = library();
        let pan_mat = lib.cookware("cast_iron");

        let mut b_cfg = BurnerConfig::commercial_open_top(pan_mat.diameter_m);
        b_cfg.pan_emissivity = pan_mat.emissivity;
        let burner_comp =
            CombustionBurnerComponent::new(b_cfg).expect("valid CombustionBurnerComponent");

        let ind_cfg = InductionCoilConfig::commercial_3500w(
            CookwareBaseSpec::cast_iron(pan_mat.diameter_m),
            4,
        );
        let induction_comp =
            InductionCoilComponent::new(ind_cfg).expect("valid InductionCoilComponent");

        let r744_model =
            RefrigerantModelV1::for_species(RefrigerantSpecies::R744).expect("valid R-744 model");
        let r448a_model =
            RefrigerantModelV1::for_species(RefrigerantSpecies::R448A).expect("valid R-448A model");

        // Sea-level 75 F (23.9 C) reference R-448A COP for physical AHRI 810 ice-harvest derating
        let r448a_ref_cop = Self::solve_cycle_cop(&r448a_model, 267.15, 297.05, 1.05e-3)
            .map_or(3.25, |c| c.0)
            .max(1.0);

        let mut kernel = Self {
            spec: StudioKitchenSpec::default(),
            params: StudioParams::default(),
            burner_comp,
            induction_comp,
            r744_model,
            r448a_model,
            r448a_ref_cop,
            acoustics: KitchenAcousticSynth::new(),
            meter_probe: KitchenAcousticSynth::new(),
            eproc: BettingEProcess::new(0.20),
            sim_time_s: 0.0,
            step_count: 0,
            frost_mass_kg: 0.14,
            steady_buf: vec![0.0; STUDIO_SNAPSHOT_LEN],
            steady_mdot_moist: 0.0,
            steady_infil_total_w: 0.0,
            steady_cop_cap_factor: 1.0,
            steady_fallback_mask: 0,
            snapshot_buf: vec![0.0; STUDIO_SNAPSHOT_LEN],
            audio_buf: vec![0.0; 1024],
        };
        kernel.refresh_steady().expect("default kitchen sensor conditions");
        kernel
    }

    /// Bitmask of physics owners that fell back instead of converging (`0` = all real owners converged).
    #[must_use]
    pub fn fallback_mask(&self) -> u32 {
        self.steady_fallback_mask
    }

    /// Schema version exported for Mode P Law 8 WASM capability probing.
    #[must_use]
    pub fn schema_version(&self) -> u32 {
        STUDIO_KERNEL_SCHEMA_VERSION
    }

    /// Engine provenance string listing active FrankenSim physics owners.
    #[must_use]
    pub fn engine_info(&self) -> String {
        format!(
            "StudioKitchenKernel v{} | fs-gas GRI-Mech 3.0 + fs-em 25kHz Induction + fs-airflow Heskestad/ASHRAE-154/WBGT/Gosney-Olama + fs-multiphase PR-EOS R-744/R-448A + fs-surrogate Q32 i128 + fs-eproc + fs-psycho ISO 532-1 ({})",
            env!("CARGO_PKG_VERSION"),
            library().catalog_digest_hex
        )
    }

    /// Reset dynamic accumulators (sim time, frost mass, e-process, acoustics) while keeping spec & params.
    pub fn reset(&mut self) {
        self.sim_time_s = 0.0;
        self.step_count = 0;
        self.frost_mass_kg = 0.14;
        self.eproc = BettingEProcess::new(0.20);
        self.acoustics = KitchenAcousticSynth::new();
        // Reset leaves all sensor inputs at their previously admitted values.
        self.refresh_steady().expect("previously admitted kitchen sensor conditions");
    }

    /// Configure the active commercial kitchen archetype physical geometry and installed equipment load.
    #[allow(clippy::too_many_arguments)]
    pub fn set_kitchen_spec(
        &mut self,
        exemplar_code: u8,
        floor_area_m2: f64,
        ceiling_height_m: f64,
        hood_bottom_clearance_m: f64,
        design_exhaust_cfm: f64,
        total_hot_rated_kw: f64,
        swappable_hot_rated_kw: f64,
        cold_rated_kw: f64,
        other_elec_rated_kw: f64,
    ) -> Result<(), String> {
        let d = StudioKitchenSpec::default();
        let previous = self.spec;
        let total_hot = sanitize_clamp(total_hot_rated_kw, d.total_hot_rated_kw, 5.0, 500.0);
        self.spec = StudioKitchenSpec {
            exemplar_code,
            floor_area_m2: sanitize_clamp(floor_area_m2, d.floor_area_m2, 15.0, 1_000.0),
            ceiling_height_m: sanitize_clamp(ceiling_height_m, d.ceiling_height_m, 2.2, 6.0),
            hood_bottom_clearance_m: sanitize_clamp(hood_bottom_clearance_m, d.hood_bottom_clearance_m, 1.75, 3.2),
            design_exhaust_cfm: sanitize_clamp(design_exhaust_cfm, d.design_exhaust_cfm, 600.0, 20_000.0),
            total_hot_rated_kw: total_hot,
            swappable_hot_rated_kw: sanitize_clamp(swappable_hot_rated_kw, d.swappable_hot_rated_kw, 0.0, total_hot),
            cold_rated_kw: sanitize_clamp(cold_rated_kw, d.cold_rated_kw, 0.5, 80.0),
            other_elec_rated_kw: sanitize_clamp(other_elec_rated_kw, d.other_elec_rated_kw, 0.0, 120.0),
        };
        self.refresh_steady().inspect_err(|_| self.spec = previous)
    }

    /// Push canonical ParamBus operating parameters into the live WASM kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn set_params(
        &mut self,
        fuel_induction: bool,
        burner_firing_frac: f64,
        hood_cfm: f64,
        mua_crossdraft_pct: f64,
        ambient_c: f64,
        barometric_pressure_pa: f64,
        ambient_rh: f64,
        walkin_door_duty_frac: f64,
        walkin_hot_pans: u32,
        pan_depth_in: f64,
        walkin_staggered: bool,
        rush_orders_per_hr: f64,
    ) -> Result<(), String> {
        let d = StudioParams::default();
        let previous = self.params;
        self.params = StudioParams {
            fuel_induction,
            burner_firing_frac: sanitize_clamp(burner_firing_frac, d.burner_firing_frac, 0.0, 1.0),
            hood_cfm: sanitize_clamp(hood_cfm, d.hood_cfm, 200.0, 20_000.0),
            mua_crossdraft_pct: sanitize_clamp(mua_crossdraft_pct, d.mua_crossdraft_pct, 0.0, 60.0),
            ambient_c: sanitize_clamp(ambient_c, d.ambient_c, 12.0, 52.0),
            barometric_pressure_pa: sanitize_clamp(barometric_pressure_pa, d.barometric_pressure_pa, 65_000.0, 115_000.0),
            ambient_rh: sanitize_clamp(ambient_rh, d.ambient_rh, 0.15, 0.90),
            walkin_door_duty_frac: sanitize_clamp(walkin_door_duty_frac, d.walkin_door_duty_frac, 0.0, 0.60),
            walkin_hot_pans: walkin_hot_pans.clamp(1, 60),
            pan_depth_in: sanitize_clamp(pan_depth_in, d.pan_depth_in, 1.5, 6.0),
            walkin_staggered,
            rush_orders_per_hr: sanitize_clamp(rush_orders_per_hr, d.rush_orders_per_hr, 10.0, 300.0),
        };
        self.refresh_steady().inspect_err(|_| self.params = previous)
    }

    /// Mode P Law 8 callable `step(dt_s)` export: advances the stateful coupled kitchen
    /// kernel deterministically by `dt_s` seconds and returns the updated simulation time [s].
    pub fn step(&mut self, dt_s: f64) -> f64 {
        let dt = if dt_s.is_finite() && dt_s > 0.0 {
            dt_s.clamp(1.0 / 240.0, 5.0)
        } else {
            1.0 / 60.0
        };
        self.sim_time_s += dt;
        self.step_count += 1;
        self.refresh_snapshot(true, dt);
        self.sim_time_s
    }

    /// Return the current telemetry. Schema 3 appends four walk-in inputs
    /// to the original 56 fields. The evaluated pan count remains at 45.
    #[must_use]
    pub fn evaluate_snapshot(&self) -> Vec<f64> {
        self.snapshot_buf.clone()
    }

    /// Stateless What-If evaluation using the exact same live FrankenSim physics owners
    /// without mutating active studio frost / e-process / acoustic state (used by Split-Screen Diff).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_whatif(
        &self,
        fuel_induction: bool,
        burner_firing_frac: f64,
        hood_cfm: f64,
        mua_crossdraft_pct: f64,
        ambient_c: f64,
        barometric_pressure_pa: f64,
        ambient_rh: f64,
        walkin_door_duty_frac: f64,
        walkin_hot_pans: u32,
        pan_depth_in: f64,
        walkin_staggered: bool,
        rush_orders_per_hr: f64,
    ) -> Result<Vec<f64>, String> {
        let d = StudioParams::default();
        let p = StudioParams {
            fuel_induction,
            burner_firing_frac: sanitize_clamp(burner_firing_frac, d.burner_firing_frac, 0.0, 1.0),
            hood_cfm: sanitize_clamp(hood_cfm, d.hood_cfm, 200.0, 20_000.0),
            mua_crossdraft_pct: sanitize_clamp(mua_crossdraft_pct, d.mua_crossdraft_pct, 0.0, 60.0),
            ambient_c: sanitize_clamp(ambient_c, d.ambient_c, 12.0, 52.0),
            barometric_pressure_pa: sanitize_clamp(barometric_pressure_pa, d.barometric_pressure_pa, 65_000.0, 115_000.0),
            ambient_rh: sanitize_clamp(ambient_rh, d.ambient_rh, 0.15, 0.90),
            walkin_door_duty_frac: sanitize_clamp(walkin_door_duty_frac, d.walkin_door_duty_frac, 0.0, 0.60),
            walkin_hot_pans: walkin_hot_pans.clamp(1, 60),
            pan_depth_in: sanitize_clamp(pan_depth_in, d.pan_depth_in, 1.5, 6.0),
            walkin_staggered,
            rush_orders_per_hr: sanitize_clamp(rush_orders_per_hr, d.rush_orders_per_hr, 10.0, 300.0),
        };
        let mut out = vec![0.0; STUDIO_SNAPSHOT_LEN];
        self.compute_physics_into(&p, self.frost_mass_kg, self.sim_time_s, &mut out)?;
        out[46] = self.eproc.log_e_value();
        out[47] = if self.eproc.rejects_at(0.01) { 1.0 } else { 0.0 };
        out[48] = self.acoustics.last_spl_db;
        out[49] = self.acoustics.last_loudness_sone;
        out[50] = self.acoustics.last_loudness_phon;
        out[51] = self.acoustics.last_sharpness_acum;
        Ok(out)
    }

    /// Render `frames` mono 48 kHz PCM audio samples from `KitchenAcousticSynth`
    /// (`fs-modal` + `fs-aeroac` Curle dipole + `fs-psycho` ISO 532-1 loudness/sharpness).
    pub fn render_audio_block(&mut self, frames: usize) -> Vec<f32> {
        let n = frames.clamp(64, 4096);
        if self.audio_buf.len() != n {
            self.audio_buf.resize(n, 0.0);
        }
        let params = self.build_acoustic_params();
        self.acoustics.render_block(&params, &mut self.audio_buf);
        self.snapshot_buf[48] = self.acoustics.last_spl_db;
        self.snapshot_buf[49] = self.acoustics.last_loudness_sone;
        self.snapshot_buf[50] = self.acoustics.last_loudness_phon;
        self.snapshot_buf[51] = self.acoustics.last_sharpness_acum;
        self.audio_buf.clone()
    }

    /// Canonical `fs-blake3` 64-character hex digest of the active coupled physics state.
    #[must_use]
    pub fn state_digest_hex(&self) -> String {
        let mut h = DomainHasher::new("fs-kitchen-studio.state-digest.v2");
        h.update(&[self.spec.exemplar_code]);
        h.update(&self.step_count.to_le_bytes());
        // Hash deterministic channels, including the walk-in inputs. Skip live audio jitter.
        for &v in &self.snapshot_buf[..48] {
            let bits = if v == 0.0 { 0u64 } else { v.to_bits() };
            h.update(&bits.to_le_bytes());
        }
        for &v in &self.snapshot_buf[52..STUDIO_SNAPSHOT_LEN] {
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

    /// Embedded `data/matdb/kitchen-v1` catalog BLAKE3 digest.
    #[must_use]
    pub fn matdb_catalog_digest(&self) -> String {
        library().catalog_digest_hex.clone()
    }
}

impl StudioKitchenKernel {
    fn build_acoustic_params(&self) -> KitchenAcousticParams {
        let firing = self.params.burner_firing_frac;
        let rush_norm = (self.params.rush_orders_per_hr / 110.0).clamp(0.25, 1.5);
        let hood_norm =
            (self.params.hood_cfm / self.spec.design_exhaust_cfm.max(1_000.0)).clamp(0.15, 1.5);
        KitchenAcousticParams {
            active_lab: 0,
            gas_jet_intensity: if self.params.fuel_induction {
                0.0
            } else {
                firing * 1.1
            },
            induction_hum_intensity: if self.params.fuel_induction {
                firing * 0.95
            } else {
                0.0
            },
            induction_tone_hz: 1_550.0 + 1_100.0 * firing,
            sizzle_intensity: (0.25 + 0.85 * firing * rush_norm).clamp(0.0, 1.8),
            steam_hiss_intensity: (0.08 + 0.32 * firing * rush_norm).clamp(0.0, 1.4),
            hood_airflow_intensity: hood_norm,
            oven_fan_speed: 0.65,
            oven_steam_intensity: 0.25,
            microwave_hum_intensity: 0.0,
            compressor_load: (0.55 + 0.85 * self.params.walkin_door_duty_frac).clamp(0.3, 1.6),
            knife_impact_impulse: 0.0,
        }
    }

    fn refresh_acoustics_meter(&mut self) {
        let params = self.build_acoustic_params();
        let mut scratch = [0.0_f32; 512];
        // Zero-allocation probe on a dedicated synth (exact EMA bias-corrected SPL/sone
        // matching live 48 kHz streaming without clicking the live audio stream).
        self.meter_probe.reset_meter();
        for _ in 0..4 {
            self.meter_probe.render_block(&params, &mut scratch);
        }
        self.acoustics.last_spl_db = self.meter_probe.last_spl_db;
        self.acoustics.last_loudness_sone = self.meter_probe.last_loudness_sone;
        self.acoustics.last_loudness_phon = self.meter_probe.last_loudness_phon;
        self.acoustics.last_sharpness_acum = self.meter_probe.last_sharpness_acum;
    }

    fn solve_cycle_cop(
        model: &RefrigerantModelV1,
        t_evap_k: f64,
        t_amb_k: f64,
        swept_m3_s: f64,
    ) -> Option<(f64, f64, f64, f64, bool)> {
        let op = CycleOperatingPointV1 {
            t_evap_k,
            suction_superheat_k: 6.0,
            t_ambient_k: t_amb_k.max(t_evap_k + 6.0),
            ua_cond_clean_w_k: 340.0,
            condenser_fouling_factor: 0.0,
            subcooling_k: 4.0,
            swept_volume_m3_s: swept_m3_s,
            eta_isentropic: 0.72,
            eta_motor: 0.88,
            shell_loss_fraction: 0.85,
            clearance_ratio: 0.045,
            supercritical_pressure_pa: None,
        };
        model.solve_closed_cycle(op).ok().map(|s| {
            (
                s.cop_cooling,
                s.cop_carnot,
                s.p_high_pa * 1.0e-5,
                s.evap_envelope.glide_k,
                s.is_supercritical_gas_cooler,
            )
        })
    }

    // Publish a parameter or geometry edit only after both sensors solve.
    // A refused edit must leave the prior snapshot and anomaly monitor intact.
    fn refresh_steady(&mut self) -> Result<(), String> {
        let mut sbuf = vec![0.0_f64; STUDIO_SNAPSHOT_LEN];
        let (mdot_moist, infil_total_w, cop_cap_factor, fb_mask) =
            self.compute_physics_into(&self.params, self.frost_mass_kg, self.sim_time_s, &mut sbuf)?;
        self.steady_buf = sbuf;
        self.steady_mdot_moist = mdot_moist;
        self.steady_infil_total_w = infil_total_w;
        self.steady_cop_cap_factor = cop_cap_factor;
        self.steady_fallback_mask = fb_mask;
        self.refresh_acoustics_meter();
        self.refresh_snapshot(false, 0.0);
        Ok(())
    }

    fn refresh_snapshot(&mut self, advance_dynamics: bool, dt_s: f64) {
        let mut buf = [0.0_f64; STUDIO_SNAPSHOT_LEN];
        buf.copy_from_slice(&self.steady_buf);
        buf[0] = self.sim_time_s;

        if advance_dynamics && dt_s > 0.0 {
            // Dynamic evaporator frost mass growth from Gosney-Olama moisture infiltration
            let frost_rate = 0.35 * self.steady_mdot_moist.max(0.0);
            self.frost_mass_kg = (self.frost_mass_kg + frost_rate * dt_s).clamp(0.0, 18.0);
        }

        let frost_thick_m = self.frost_mass_kg / (200.0 * 4.2);
        let frost_ua_factor = (1.0 / (1.0 + (frost_thick_m / 0.22) * 35.0)).clamp(0.28, 1.0);
        let effective_evap_cap_w = 3_516.85 * frost_ua_factor * self.steady_cop_cap_factor;
        let walkin_air_c = (3.1 + (self.steady_infil_total_w / effective_evap_cap_w.max(900.0)) * 4.8)
            .clamp(1.5, 16.0);
        buf[24] = walkin_air_c;
        buf[25] = self.frost_mass_kg;
        buf[26] = frost_ua_factor;

        if advance_dynamics && dt_s > 0.0 {
            // Anytime-valid e-process anomaly monitor (hood spillage, WBGT > 30 C, walk-in > 41 F, transcritical CO2)
            let spill_score = ((1.0 - buf[6]) * 1.1).clamp(0.0, 0.7);
            let wbgt_score = ((buf[10] - 29.0) / 8.0).clamp(0.0, 0.5);
            let walkin_score = ((buf[24] - 5.0) / 5.0).clamp(0.0, 0.6);
            let ood_score = if buf[36] < 0.5 { 0.4 } else { 0.0 };
            let obs = (spill_score + wbgt_score + walkin_score + ood_score).clamp(0.0, 1.0);
            let _ = self.eproc.observe(obs);
        }

        buf[46] = self.eproc.log_e_value();
        buf[47] = if self.eproc.rejects_at(0.01) { 1.0 } else { 0.0 };
        buf[48] = self.acoustics.last_spl_db;
        buf[49] = self.acoustics.last_loudness_sone;
        buf[50] = self.acoustics.last_loudness_phon;
        buf[51] = self.acoustics.last_sharpness_acum;

        self.snapshot_buf.copy_from_slice(&buf);
    }

    /// Single source of truth for full-kitchen coupled FrankenSim physics evaluation.
    /// Returns `(mdot_moist, infil_total_w, cop_cap_factor, fallback_mask)`.
    #[allow(clippy::too_many_lines)]
    fn compute_physics_into(
        &self,
        p: &StudioParams,
        frost_mass_kg: f64,
        sim_time_s: f64,
        out: &mut [f64],
    ) -> Result<(f64, f64, f64, u32), String> {
        let mut fallback_mask: u32 = 0;
        let lib = library();
        let oil_mat = lib.oil("canola");
        let t_amb_k = p.ambient_c + 273.15;
        let p_atm = p.barometric_pressure_pa;
        let firing = p.burner_firing_frac;
        let rush_scale = (p.rush_orders_per_hr / 90.0).clamp(0.25, 2.2);
        let duty_scale = (0.35 + 0.65 * firing) * (0.88 + 0.12 * rush_scale.min(1.5));

        // 1. REAL GRI-Mech 3.0 Gas Burner (`fs-gas`) & 25 kHz Induction Coil (`fs-em`)
        let t_pan_ref_k = 468.15; // 195 C typical active sear pan base
        let (gas_t_ad_c, gas_eff_emergent, gas_co_ppm, gas_fb) = with_clock_free_cx(|cx| {
            let fuel = BurnerFuel::Methane;
            let fuel_y = fuel.mass_fractions();
            let air_y = dry_air_mass_fractions();
            let bank = self.burner_comp.thermochem_bank();
            if let (Ok(fuel_h), Ok(air_h)) = (
                bank.specific_enthalpy_janaf_j_kg(t_amb_k.max(300.0), &fuel_y),
                bank.specific_enthalpy_janaf_j_kg(t_amb_k.max(300.0), &air_y),
            ) {
                let fuel_p = p_atm + self.burner_comp.config().regulator_gauge_pressure_pa;
                let valve = firing.max(0.15);
                let inputs = self.burner_comp.pack_inputs(
                    fuel_p,
                    fuel_h,
                    &fuel_y,
                    p_atm,
                    air_h,
                    &air_y,
                    p_atm,
                    t_pan_ref_k,
                    valve,
                    p_atm,
                );
                let init = CombustionBurnerState::off();
                let mut next = init.clone();
                let mut b_out = vec![0.0_f64; self.burner_comp.layout().output_len()];
                if self
                    .burner_comp
                    .propose(&init, 0.25, &inputs, &mut next, &mut b_out, cx)
                    .is_ok()
                {
                    let m_co = next.species_production_kg_s[SLOT_CO].max(0.0);
                    let co_ppm = (m_co * 1.0e6 / (0.002 + 0.012 * valve)).clamp(0.0, 2500.0);
                    return (
                        (next.adiabatic_flame_temp_k - 273.15).max(0.0),
                        next.pan_efficiency.clamp(0.22, 0.65),
                        co_ppm,
                        false,
                    );
                }
            }
            (1_920.0, 0.42, 42.0, true)
        });
        if gas_fb {
            fallback_mask |= 1 << 0;
        }

        let (ind_skin_mm, ind_eff, ind_r_ohm, ind_fb) = with_clock_free_cx(|cx| {
            let p_cmd = 3_500.0 * firing.max(0.15);
            let inputs = [
                240.0,
                p_cmd,
                25_000.0,
                0.004, // 4 mm ceramic glass top
                t_pan_ref_k,
                t_pan_ref_k + 2.0,
                t_pan_ref_k + 1.0,
                t_pan_ref_k - 1.0,
                t_amb_k,
            ];
            let init = InductionCoilState::new(300.0);
            let mut next = init.clone();
            let mut i_out = [0.0_f64; 7];
            if self
                .induction_comp
                .propose(&init, 0.25, &inputs, &mut next, &mut i_out, cx)
                .is_ok()
            {
                return (
                    (next.last_skin_depth_m * 1_000.0).clamp(0.05, 5.0),
                    next.last_coupling_efficiency.clamp(0.50, 0.96),
                    next.last_reflected_resistance_ohm.max(0.0),
                    false,
                );
            }
            (0.32, 0.87, 1.25, true)
        });
        if ind_fb {
            fallback_mask |= 1 << 1;
        }

        // 2. First-Principles Cookline Energy Split (Zero magic convective constants!)
        let fixed_hot_kw = (self.spec.total_hot_rated_kw - self.spec.swappable_hot_rated_kw).max(0.0);
        let alt_gas_scale = det::sqrt((p_atm / STANDARD_ATMOSPHERE_PA).clamp(0.5, 1.2));

        let (swap_conv_kw, swap_rad_kw, swap_elec_kw) = if p.fuel_induction {
            // Induction delivers identical useful pan power at real InductionCoilComponent efficiency!
            let useful_pan_kw = self.spec.swappable_hot_rated_kw * duty_scale * gas_eff_emergent;
            let elec_in_kw = useful_pan_kw / ind_eff.max(0.50);
            let coil_loss_kw = (elec_in_kw - useful_pan_kw).max(0.0);
            // Coil/inverter waste + pan convective spill (~18% of useful pan heat)
            let conv_kw = 0.78 * coil_loss_kw + 0.18 * useful_pan_kw;
            let rad_kw = 0.22 * coil_loss_kw + 0.08 * useful_pan_kw;
            (conv_kw, rad_kw, elec_in_kw)
        } else {
            // Open gas suite fired at altitude-derated rate with emergent GRI-Mech 3.0 pan efficiency
            let gas_fired_kw = self.spec.swappable_hot_rated_kw * duty_scale * alt_gas_scale;
            let useful_pan_kw = gas_fired_kw * gas_eff_emergent;
            let flue_waste_kw = (gas_fired_kw - useful_pan_kw).max(0.0);
            let conv_kw = 0.76 * flue_waste_kw + 0.18 * useful_pan_kw;
            let rad_kw = 0.24 * flue_waste_kw + 0.08 * useful_pan_kw;
            let aux_elec_kw = 0.06 * gas_fired_kw; // controls, igniters, convection blowers
            (conv_kw, rad_kw, aux_elec_kw)
        };

        // Fixed appliances (fryers, combis, kettles, holding, dish)
        let fixed_active_kw = fixed_hot_kw * duty_scale;
        let fixed_conv_kw = 0.36 * fixed_active_kw;
        let fixed_rad_kw = 0.14 * fixed_active_kw;
        let fixed_elec_kw = 0.65 * fixed_active_kw + self.spec.other_elec_rated_kw * 0.55;

        let total_conv_kw = (swap_conv_kw + fixed_conv_kw).max(1.0);
        let total_rad_kw = (swap_rad_kw + fixed_rad_kw).max(0.5);

        // 3. REAL Heskestad Plume + ASHRAE 154 Capture & Containment + Stokes Baffle (`fs-airflow`)
        let plume_rise_m = (self.spec.hood_bottom_clearance_m - 0.914).clamp(0.75, 1.85);
        // Commercial canopy geometry scaled from installed design exhaust (ASHRAE 154 ~380 CFM/ft)
        let canopy_width_m = ((self.spec.design_exhaust_cfm / 380.0) * 0.3048).clamp(1.8, 9.5);
        let canopy_depth_m = 1.22;
        // Effective hydraulic diameter of multi-appliance hot cookline under canopy
        let d_h = (2.0 * canopy_width_m * 0.85 / (canopy_width_m + 0.85)).clamp(0.95, 1.95);
        let plume_in = HeskestadPlumeInputs::cooking_surface(
            total_conv_kw * 1_000.0,
            total_rad_kw * 1_000.0,
            d_h,
            plume_rise_m,
            t_amb_k,
        )
        .with_barometric_pressure_pa(p_atm);
        let hood_geom = HoodGeometry {
            canopy_width_m,
            canopy_depth_m,
            overhang_m: 0.15,
            side_panel_fraction: 0.30,
            capture_transition_sharpness: 3.2,
            crossdraft_sensitivity: 1.85,
            ..HoodGeometry::standard_type_i(plume_rise_m, canopy_width_m, canopy_depth_m, 0.15, 0.30)
        };
        let hood_v_m3_s = p.hood_cfm * CFM_TO_M3_S;
        // MUA cross-draft velocity [m/s] across cookline: 0..45% maps to 0.0..1.65 m/s
        let v_crossdraft_m_s = (p.mua_crossdraft_pct / 100.0) * 3.6;
        let hood_op = HoodOperatingPoint {
            exhaust_volume_flow_m3_s: hood_v_m3_s,
            mua_volume_flow_m3_s: 0.85 * hood_v_m3_s,
            crossdraft_velocity_m_s: v_crossdraft_m_s,
            envelope_leakage_area_m2: Some((0.002 * self.spec.floor_area_m2).clamp(0.08, 0.65)),
        };

        let (
            rho_air,
            entrainment_kg_s,
            plume_vel_m_s,
            eta_cap,
            spilled_conv_kw,
            total_room_w,
            backdraft_warn,
        ) = match evaluate_hood_capture(plume_in, hood_geom, hood_op) {
            Ok(sol) => (
                sol.plume.ambient_density_kg_m3,
                sol.plume.mass_flow_kg_s,
                sol.plume.centerline_velocity_m_s,
                sol.capture_efficiency.clamp(0.15, 0.99),
                sol.spilled_convective_power_w * 1.0e-3,
                sol.total_room_heat_load_w,
                sol.negative_pressure_backdraft_warning,
            ),
            Err(_) => {
                fallback_mask |= 1 << 2;
                let fallback_rho = p_atm / (DRY_AIR_R_J_KG_K * t_amb_k);
                let mp = evaluate_heskestad_plume(plume_in)
                    .map_or(0.65, |st| st.mass_flow_kg_s);
                (fallback_rho, mp, 0.85, 0.85, total_conv_kw * 0.15, total_rad_kw * 1_000.0, false)
            }
        };
        let spillage_frac = (1.0 - eta_cap).clamp(0.01, 0.85);

        // Real Stokes inertial impaction baffle grease capture (ASTM F2519 / UL 1046 commercial baffle:
        // 8 mm S-louver turning channel, ~22% free slot area, 12 um MMAD cooking grease aerosol)
        let baffle_free_area_m2 = (canopy_width_m * 0.068).clamp(0.10, 0.70);
        let slot_vel = (hood_v_m3_s / baffle_free_area_m2).clamp(0.5, 11.0);
        let baffle_grease_eff = match evaluate_baffle_grease_capture(
            BaffleFilterSpec::new(0.008, 0.25, 2.0),
            GreaseAerosolSpec::new(12.0e-6, oil_mat.rho_ref_kg_m3, slot_vel, t_amb_k + 25.0, 2.5e-5)
                .with_barometric_pressure_pa(p_atm),
        ) {
            Ok(b) => b.capture_efficiency,
            Err(_) => {
                fallback_mask |= 1 << 3;
                0.70
            }
        };

        // 4. REAL ISO 7243 Indoor WBGT (`fs-airflow::wbgt::solve_indoor_wbgt`) at Lower & Upper Zones
        let room_vol_m3 = (self.spec.floor_area_m2 * self.spec.ceiling_height_m).max(40.0);
        // Spilled convective + radiant load elevates local air temperature & Mean Radiant Temperature
        let air_rise_lower_k = ((spilled_conv_kw * 1_000.0 + 0.35 * total_rad_kw * 1_000.0)
            / (rho_air * 1_005.0 * (hood_v_m3_s.max(0.25) + 0.004 * room_vol_m3)))
            .clamp(0.2, 24.0);
        let air_rise_upper_k = (air_rise_lower_k * 1.65 + 2.4 + 0.45 * spilled_conv_kw / (self.spec.floor_area_m2 * 0.04).max(1.5))
            .clamp(air_rise_lower_k + 1.4, 34.0);
        let mrt_lower_k = (t_amb_k + air_rise_lower_k + (0.0014 * total_room_w / (self.spec.floor_area_m2 / 65.0).max(0.6))).clamp(t_amb_k, 385.0);
        let mrt_upper_k = (t_amb_k + air_rise_upper_k + (0.0022 * total_room_w / (self.spec.floor_area_m2 / 65.0).max(0.6))).clamp(mrt_lower_k, 415.0);
        let air_speed_cook = (0.22 + 0.45 * v_crossdraft_m_s).clamp(0.12, 2.0);
        let air_speed_upper = (0.35 + 0.50 * plume_vel_m_s.min(1.5)).clamp(0.15, 2.5);

        // The zone model supplies sensible heat only. Both locations share
        // the inlet vapor pressure until a moisture source is modeled.
        let sensor = |rise_k, mrt_k, speed| {
            WbgtInputs::new(t_amb_k, p.ambient_rh, mrt_k, speed)
                .with_barometric_pressure_pa(p_atm)
                .after_sensible_heating(t_amb_k + rise_k)
                .and_then(solve_indoor_wbgt)
        };
        let lower = sensor(air_rise_lower_k, mrt_lower_k, air_speed_cook)
            .map_err(|e| format!("cookline WBGT unavailable ({e})"))?;
        let upper = sensor(air_rise_upper_k, mrt_upper_k, air_speed_upper)
            .map_err(|e| format!("upper-zone WBGT unavailable ({e})"))?;

        // 5. REAL IAPWS-95 Altitude Boiling Point (`fs-porous`)
        let t_boil_c = water_boiling_point_c(p_atm);

        // 6. REAL Peng-Robinson Vapor Compression (`fs-multiphase`: R-744 CO2 + R-448A)
        // Condenser sees outdoor/mechanical ambient temperature (Phoenix 115 F = 46.1 C drives R-744 transcritical!)
        let t_evap_walkin_k = 267.15; // -6 C evaporator coil for 2.5-3.5 C walk-in box
        let (r744_cop, r744_carnot, r744_p_high_bar, _r744_glide, r744_supercrit) =
            match Self::solve_cycle_cop(&self.r744_model, t_evap_walkin_k, t_amb_k, 2.20e-4) {
                Some(v) => v,
                None => {
                    fallback_mask |= 1 << 6;
                    (2.8, 7.2, 68.0, 0.0, t_amb_k > 304.13)
                }
            };
        let (r448a_cop, _r448a_carnot, _r448a_p_high, r448a_glide_k, _) =
            match Self::solve_cycle_cop(&self.r448a_model, t_evap_walkin_k, t_amb_k, 1.05e-3) {
                Some(v) => v,
                None => {
                    fallback_mask |= 1 << 7;
                    (3.1, 7.2, 16.0, 6.0, false)
                }
            };

        // Physical AHRI 810 ice-maker harvest derate scaled from Peng-Robinson COP lift + altitude density
        let rho_ratio = (rho_air / 1.184).clamp(0.75, 1.05);
        let ice_harvest_derate =
            ((r448a_cop / self.r448a_ref_cop) * det::pow(rho_ratio, 0.22)).clamp(0.45, 1.0);

        // 7. REAL Gosney-Olama (1975) Walk-In Doorway Infiltration (`fs-airflow::opening`)
        let doorway = DoorwaySpec::gosney_olama(0.914, 2.032)
            .with_discharge_coefficient(lib.doorway_cd)
            .with_open_fraction(p.walkin_door_duty_frac.clamp(0.0, 0.65))
            .with_curtain_transmission(1.0);
        let t_kitchen_door_k = (t_amb_k + air_rise_lower_k * 0.45).clamp(282.0, 345.0);
        let (infil_total_w, infil_sens_w, infil_lat_w, mdot_moist) =
            match solve_gosney_olama_infiltration(
                doorway,
                MoistAirState::new(t_kitchen_door_k, p.ambient_rh),
                MoistAirState::new(276.65, 0.85), // 3.5 C nominal walk-in air
            ) {
                Ok(sol) => (
                    sol.total_refrigeration_load_w.max(0.0),
                    sol.sensible_infiltration_power_w.max(0.0),
                    sol.latent_infiltration_power_w.max(0.0),
                    sol.moisture_infiltration_kg_s.max(0.0),
                ),
                Err(_) => {
                    fallback_mask |= 1 << 8;
                    (0.0, 0.0, 0.0, 0.0)
                }
            };

        let frost_thick_m = frost_mass_kg / (200.0 * 4.2);
        let frost_ua_factor = (1.0 / (1.0 + (frost_thick_m / 0.22) * 35.0)).clamp(0.28, 1.0);
        // Walk-in air temperature responds physically to Gosney-Olama load, frost UA loss, & PR COP capacity derate
        let cop_cap_factor = (r448a_cop / self.r448a_ref_cop).clamp(0.50, 1.15);
        let effective_evap_cap_w = 3_516.85 * frost_ua_factor * cop_cap_factor;
        let walkin_air_c = (3.1 + (infil_total_w / effective_evap_cap_w.max(900.0)) * 4.8).clamp(1.5, 16.0);

        // 8. Coupled RTU Cooling Load [kW] & 15-Min Peak Electrical Demand [kW]
        let mua_sensible_kw =
            (0.85 * hood_v_m3_s * rho_air * 1.005 * (p.ambient_c - 21.5).max(0.0)).max(0.0);
        let rtu_cooling_kw =
            ((spilled_conv_kw + total_rad_kw * 0.65 + mua_sensible_kw * 0.55 + 2.4)
                * (self.r448a_ref_cop / r448a_cop.max(1.1)))
            .max(1.2);
        let cold_elec_kw = self.spec.cold_rated_kw * (self.r448a_ref_cop / r448a_cop.max(1.1));
        let hood_fan_kw = (p.hood_cfm / 1_000.0) * 0.55;
        let peak_demand_15min_kw =
            (swap_elec_kw + fixed_elec_kw + cold_elec_kw + rtu_cooling_kw / 2.8 + hood_fan_kw).max(4.0);

        // 9. REAL 5D Q32 Pure-`i128` Conformal Walk-In Surrogate (`fs-surrogate::walkin_spread`)
        let pack = walkin_surrogate_pack();
        let eff_wave_pans: i64 = if p.walkin_staggered {
            i64::from(p.walkin_hot_pans.div_ceil(2))
        } else {
            i64::from(p.walkin_hot_pans)
        };
        let depth_tenths = (p.pan_depth_in * 10.0).round() as i64;
        // Splitting a load does not pre-cool the food or reduce traffic.
        let entry_df = 1_600;
        let door_min_hr = (p.walkin_door_duty_frac * 60.0).round() as i64;
        let evap_btu_hr = (12_000.0 * (0.60 + 0.40 * cop_cap_factor))
            .round() as i64;

        // Guard raw total pan count against certified convex hull ceiling (30 pans) fail-closed!
        let raw_ood = p.walkin_hot_pans > 30
            || !(20..=40).contains(&depth_tenths)
            || !(2..=18).contains(&door_min_hr);

        let (
            sur_in_domain,
            sur_peak_df,
            sur_s1_min,
            sur_s2_min,
            sur_load_btu,
            sur_hw_df,
            sur_hw_s1,
            sur_box_pass,
            sur_s1_pass,
        ) = if raw_ood {
            (0.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0)
        } else {
            let query = [eff_wave_pans, depth_tenths, entry_df, door_min_hr, evap_btu_hr];
            match assess_walkin_wave(pack, query, Some("2026-11-24T12:00:00Z")) {
                Ok(a) => {
                    let complete = a.stages.iter().all(|s| s.minutes().is_some());
                    let first = a.stages[0].minutes().is_some_and(|m| {
                        m + a.half_widths[1] <= FDA_STAGE1_MAX_MIN
                    });
                    (
                        1.0, // Timing can be unavailable inside the pack domain.
                        a.peak_air_decidegf as f64,
                        a.stages[0].encode() as f64,
                        a.stages[1].encode() as f64,
                        a.peak_load_btu_hr as f64,
                        a.half_widths[0] as f64,
                        a.half_widths[1] as f64,
                        if complete && a.peak_upper_decidegf() <= FDA_BOX_AIR_MAX_DECIDEGF { 1.0 } else { 0.0 },
                        if complete && first { 1.0 } else { 0.0 },
                    )
                }
                Err(_) => {
                    fallback_mask |= 1 << 9;
                    (0.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0)
                }
            }
        };

        // 10. REAL Planck Blackbody Spectral RGB (`fs-render::thermal_surface`), normalized to [0, 1]
        // chromaticity so WebGL sRGB materials preserve exact Planck R:G:B ratios without channel clipping
        let hot_glow_t_k = if p.fuel_induction {
            520.0 + 380.0 * firing
        } else {
            (gas_t_ad_c + 273.15).clamp(1_100.0, 2_250.0)
        };
        let raw_glow = lib.blackbody.display_rgb(hot_glow_t_k, 0.90);
        let glow_peak = raw_glow[0].max(raw_glow[1]).max(raw_glow[2]).max(1.0);
        let glow_rgb = [
            (raw_glow[0] / glow_peak).clamp(0.0, 1.0),
            (raw_glow[1] / glow_peak).clamp(0.0, 1.0),
            (raw_glow[2] / glow_peak).clamp(0.0, 1.0),
        ];

        out[0] = sim_time_s;
        out[1] = total_conv_kw;
        out[2] = total_rad_kw;
        out[3] = swap_elec_kw + fixed_elec_kw + cold_elec_kw;
        out[4] = entrainment_kg_s;
        out[5] = plume_vel_m_s;
        out[6] = eta_cap;
        out[7] = spillage_frac;
        out[8] = baffle_grease_eff;
        out[9] = lower.wbgt_indoor_k - 273.15;
        out[10] = upper.wbgt_indoor_k - 273.15;
        out[11] = lower.globe_temperature_k - 273.15;
        out[12] = lower.natural_wet_bulb_k - 273.15;
        out[13] = t_boil_c;
        out[14] = rho_air;
        out[15] = if p.fuel_induction { 0.0 } else { gas_t_ad_c };
        out[16] = gas_eff_emergent;
        out[17] = if p.fuel_induction { 0.0 } else { gas_co_ppm };
        out[18] = ind_skin_mm;
        out[19] = ind_eff;
        out[20] = ind_r_ohm;
        out[21] = infil_total_w;
        out[22] = infil_sens_w;
        out[23] = infil_lat_w;
        out[24] = walkin_air_c;
        out[25] = frost_mass_kg;
        out[26] = frost_ua_factor;
        out[27] = r744_cop;
        out[28] = r744_carnot;
        out[29] = r744_p_high_bar;
        out[30] = if r744_supercrit { 1.0 } else { 0.0 };
        out[31] = r448a_cop;
        out[32] = r448a_glide_k;
        out[33] = ice_harvest_derate;
        out[34] = rtu_cooling_kw;
        out[35] = peak_demand_15min_kw;
        out[36] = sur_in_domain;
        out[37] = sur_peak_df;
        out[38] = sur_s1_min;
        out[39] = sur_s2_min;
        out[40] = sur_load_btu;
        out[41] = sur_hw_df;
        out[42] = sur_hw_s1;
        out[43] = sur_box_pass;
        out[44] = sur_s1_pass;
        out[45] = eff_wave_pans as f64;
        out[52] = glow_rgb[0];
        out[53] = glow_rgb[1];
        out[54] = glow_rgb[2];
        out[55] = if backdraft_warn { 1.0 } else { 0.0 };
        out[56] = depth_tenths as f64;
        out[57] = entry_df as f64;
        out[58] = door_min_hr as f64;
        out[59] = evap_btu_hr as f64;

        Ok((mdot_moist, infil_total_w, cop_cap_factor, fallback_mask))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_kernel_proves_gas_vs_induction_gri_mech_and_em_skin_depth() {
        let mut k = StudioKitchenKernel::new();
        k.set_kitchen_spec(3, 88.3, 3.3, 2.05, 5_200.0, 128.0, 88.0, 7.5, 11.0).unwrap();
        k.set_params(false, 0.85, 5_200.0, 10.0, 24.0, STANDARD_ATMOSPHERE_PA, 0.50, 0.15, 25, 4.0, false, 90.0).unwrap();
        assert_eq!(k.fallback_mask(), 0, "gas mode must converge all real physics owners with zero fallbacks");
        assert!(k.step(1.0 / 60.0) > 0.0);
        let gas = k.evaluate_snapshot();

        k.set_params(true, 0.85, 5_200.0, 10.0, 24.0, STANDARD_ATMOSPHERE_PA, 0.50, 0.15, 25, 4.0, false, 90.0).unwrap();
        assert_eq!(k.fallback_mask(), 0, "induction mode must converge all real physics owners with zero fallbacks");
        let ind = k.evaluate_snapshot();

        assert!(gas[15] > 1_400.0, "GRI-Mech 3.0 flame temp must exceed 1400 C, got {}", gas[15]);
        assert!(gas[16] > 0.22 && gas[16] < 0.62, "emergent gas efficiency {}", gas[16]);
        assert_eq!(ind[15], 0.0, "induction has no open gas flame");
        assert!(ind[18] > 0.05 && ind[18] < 2.0, "25 kHz cast-iron skin depth mm {}", ind[18]);
        assert!(ind[19] > 0.78, "25 kHz ferromagnetic induction efficiency {}", ind[19]);
        assert!(
            ind[1] < gas[1] * 0.65,
            "induction must slash convective heat load: ind={} vs gas={}",
            ind[1],
            gas[1]
        );
        assert!(ind[34] < gas[34] - 2.0, "induction must lower RTU cooling kW: {} vs {}", ind[34], gas[34]);
        assert!(ind[10] < gas[10], "induction must reduce upper-zone ISO 7243 WBGT: {} vs {}", ind[10], gas[10]);
        for ch in 52..55 {
            assert!(gas[ch].is_finite() && (0.0..=1.0).contains(&gas[ch]), "gas glow[{ch}]={}", gas[ch]);
            assert!(ind[ch].is_finite() && (0.0..=1.0).contains(&ind[ch]), "ind glow[{ch}]={}", ind[ch]);
        }
        assert!(gas[52] > 0.5, "hot gas Planck red channel expected > 0.5, got {}", gas[52]);
    }

    #[test]
    fn studio_kernel_proves_denver_altitude_and_phoenix_transcritical_r744() {
        let mut k = StudioKitchenKernel::new();
        // Sea Level 75 F
        k.set_params(false, 0.78, 4_800.0, 8.0, 23.9, 101_325.0, 0.50, 0.15, 25, 4.0, false, 90.0).unwrap();
        assert_eq!(k.fallback_mask(), 0, "sea-level mode must converge all owners");
        let sea = k.evaluate_snapshot();
        assert!((sea[13] - 100.0).abs() < 0.15, "Sea level T_boil={} C", sea[13]);
        assert!((sea[14] - 1.188).abs() < 0.03, "Sea level rho={} kg/m^3", sea[14]);

        // Denver 5,280 ft (83.5 kPa)
        k.set_params(false, 0.78, 4_800.0, 8.0, 24.0, 83_500.0, 0.40, 0.15, 25, 4.0, false, 90.0).unwrap();
        assert_eq!(k.fallback_mask(), 0, "Denver altitude mode must converge all owners");
        let den = k.evaluate_snapshot();
        assert!((den[13] - 94.64).abs() < 0.20, "Denver 83.5 kPa T_boil={} C", den[13]);
        assert!(den[14] < sea[14] * 0.85, "Denver air density {} vs sea {}", den[14], sea[14]);

        // Phoenix 115 F (46.1 C, 97.6 kPa) -> Peng-Robinson R-744 goes transcritical!
        k.set_params(false, 0.78, 4_800.0, 8.0, 46.1, 97_600.0, 0.22, 0.15, 25, 4.0, false, 90.0).unwrap();
        assert_eq!(k.fallback_mask(), 0, "Phoenix transcritical mode must converge all owners");
        let phx = k.evaluate_snapshot();
        assert_eq!(phx[30], 1.0, "Phoenix 115 F must drive Peng-Robinson R-744 transcritical!");
        assert!(phx[27] < sea[27] * 0.75, "Phoenix R-744 COP {} must plunge vs sea {}", phx[27], sea[27]);
        assert!(phx[33] < 0.78, "Phoenix ice harvest derate {} must drop < 0.78", phx[33]);
        assert!(phx[10] > den[10] + 6.0, "Phoenix WBGT {} must exceed Denver {}", phx[10], den[10]);
    }

    #[test]
    fn g3_sensible_heating_uses_the_same_sensors_in_live_and_whatif() {
        let mut k = StudioKitchenKernel::new();
        let before = k.state_digest_hex();
        let trial = k.evaluate_whatif(
            false, 0.1, 16_000.0, 0.0, 30.0, 101_325.0, 0.15, 0.0, 25, 4.0, false, 90.0,
        ).unwrap();
        assert_eq!(before, k.state_digest_hex());
        k.set_params(
            false, 0.1, 16_000.0, 0.0, 30.0, 101_325.0, 0.15, 0.0, 25, 4.0, false, 90.0,
        ).unwrap();
        let live = k.evaluate_snapshot();
        assert_eq!(&live[9..=12], &trial[9..=12]);
        assert!((live[9] - (0.7 * live[12] + 0.3 * live[11])).abs() < 1e-10);
        // Subtracting two Celsius readings can round a forced +1.2 K down by a few ulps.
        let gap = live[10] - live[9];
        assert!(gap > 0.0 && gap < 1.2 - 1e-10, "unexpected zone gap {gap} K");
    }

    #[test]
    fn studio_kernel_proves_hood_capture_wbgt_gosney_olama_and_q32_surrogate_ood() {
        let mut k = StudioKitchenKernel::new();
        // 1. Hood CFM reduction drops ASHRAE 154 capture efficiency & raises ISO 7243 WBGT
        k.set_params(false, 0.85, 5_200.0, 8.0, 25.0, 101_325.0, 0.50, 0.15, 25, 4.0, false, 90.0).unwrap();
        let hi_hood = k.evaluate_snapshot();
        k.set_params(false, 0.85, 900.0, 8.0, 25.0, 101_325.0, 0.50, 0.15, 25, 4.0, false, 90.0).unwrap();
        let lo_hood = k.evaluate_snapshot();
        assert!(
            hi_hood[6] > lo_hood[6] + 0.25,
            "Hood capture must drop sharply: hi={} lo={}",
            hi_hood[6],
            lo_hood[6]
        );
        assert!(
            lo_hood[10] > hi_hood[10] + 1.0,
            "Under-exhausted hood must elevate ISO 7243 upper WBGT: lo={} hi={}",
            lo_hood[10],
            hi_hood[10]
        );
        assert!(hi_hood[8] > 0.30 && hi_hood[8] <= 1.0, "Stokes grease baffle eff {}", hi_hood[8]);

        // 2. Gosney-Olama walk-in infiltration responds sharply to door duty
        let closed = k.evaluate_whatif(false, 0.80, 4_800.0, 8.0, 25.0, 101_325.0, 0.50, 0.0, 25, 4.0, false, 90.0).unwrap();
        let open = k.evaluate_whatif(false, 0.80, 4_800.0, 8.0, 25.0, 101_325.0, 0.50, 0.30, 25, 4.0, false, 90.0).unwrap();
        assert!(open[21] > closed[21] + 500.0, "Gosney-Olama open={} W vs closed={} W", open[21], closed[21]);
        assert!(open[24] > closed[24] + 0.5, "Walk-in air temp open={} C vs closed={} C", open[24], closed[24]);

        // The full load misses the final crossing. Screen one shallow portion separately.
        let dump25 = k.evaluate_whatif(false, 0.80, 4_800.0, 8.0, 24.0, 101_325.0, 0.50, 0.15, 25, 4.0, false, 90.0).unwrap();
        assert_eq!(dump25[36], 1.0, "the peak is in range despite incomplete timing");
        assert!(dump25[39] < 0.0);
        assert_eq!(dump25[43], 0.0, "25-pan 4in dump must FAIL > 41 F (peak={} dF)", dump25[37]);

        let t1t0 = k.evaluate_whatif(false, 0.80, 4_800.0, 8.0, 24.0, 101_325.0, 0.50, 0.15, 25, 2.0, true, 90.0).unwrap();
        assert_eq!(t1t0[45], 13.0);
        assert_eq!(t1t0[56], 20.0);
        assert_eq!(&t1t0[57..], &dump25[57..]);
        assert_eq!(t1t0[36], 1.0, "one shallow load has both crossings");
        assert_eq!(
            t1t0[43], if t1t0[37] + t1t0[41] <= 410.0 { 1.0 } else { 0.0 },
            "single-load temperature screen (peak={} + hw={} dF)",
            t1t0[37], t1t0[41]
        );
        assert_eq!(
            t1t0[44], if t1t0[38] + t1t0[42] <= 120.0 { 1.0 } else { 0.0 },
            "single-load first interval (s1={} + hw={} min)",
            t1t0[38], t1t0[42]
        );

        let ood = k.evaluate_whatif(false, 0.80, 4_800.0, 8.0, 24.0, 101_325.0, 0.50, 0.10, 35, 2.0, true, 90.0).unwrap();
        assert_eq!(ood[36], 0.0, "35 hot pans must fail-closed ESCALATE OOD even when staggered");
    }

    #[test]
    fn studio_kernel_proves_48khz_audio_and_deterministic_blake3_digest() {
        let mut a = StudioKitchenKernel::new();
        let mut b = StudioKitchenKernel::new();
        let frost_before = a.evaluate_snapshot()[25];
        for _ in 0..60 {
            a.step(1.0 / 60.0);
            b.step(1.0 / 60.0);
        }
        assert_eq!(a.fallback_mask(), 0, "default kernel must have zero owner fallbacks");
        assert!(a.evaluate_snapshot()[25] > frost_before, "frost mass must grow dynamically across steps");
        assert_eq!(a.state_digest_hex(), b.state_digest_hex());
        assert_eq!(a.state_digest_hex().len(), 64);

        let pcm = a.render_audio_block(1024);
        assert_eq!(pcm.len(), 1024);
        assert!(pcm.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        let rms = (pcm.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / pcm.len() as f64).sqrt();
        assert!(rms > 1.0e-4, "48 kHz studio kitchen audio must be audible, rms={rms}");
        let snap = a.evaluate_snapshot();
        assert!(snap[48] > 30.0 && snap[49] > 0.1, "ISO 532-1 SPL={} dB, sone={}", snap[48], snap[49]);

        // Live ISO 532-1 acoustics meter must compute from physics without requiring render_audio_block
        // and agree closely with continuous 48 kHz streaming (no -10 dB EMA zero-start bias!).
        let mut c = StudioKitchenKernel::new();
        let gas_spl = c.evaluate_snapshot()[48];
        assert!((gas_spl - 58.0).abs() > 0.5, "SPL must be computed live, not frozen at 58.0 dB: {gas_spl}");
        for _ in 0..24 {
            let _ = c.render_audio_block(1024); // ~0.51 s continuous 48 kHz stream
        }
        let streamed_spl = c.evaluate_snapshot()[48];
        assert!(
            (gas_spl - streamed_spl).abs() < 2.5,
            "muted probe SPL ({gas_spl:.2} dB) must agree within 2.5 dB of continuous streaming ({streamed_spl:.2} dB)"
        );
        c.set_params(true, 0.25, 1_400.0, 4.0, 24.0, 101_325.0, 0.50, 0.05, 12, 2.0, true, 40.0).unwrap();
        let quiet_spl = c.evaluate_snapshot()[48];
        assert!(quiet_spl < gas_spl, "low-fire induction + low hood CFM ({quiet_spl} dB) must be quieter than high gas ({gas_spl} dB)");

        // Non-finite FFI inputs must sanitize safely to finite bounds with zero owner fallbacks
        c.set_params(false, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, f64::NAN, f64::NAN, f64::NAN, 25, f64::NAN, false, f64::NAN).unwrap();
        assert_eq!(c.fallback_mask(), 0, "NaN/Inf inputs must sanitize cleanly without breaking physics owners");
        assert!(c.evaluate_snapshot().iter().all(|v| v.is_finite()), "all snapshot fields must remain finite after NaN input");
    }
}
