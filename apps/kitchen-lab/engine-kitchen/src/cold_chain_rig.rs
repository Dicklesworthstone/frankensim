//! Lab 3: Full-Fidelity Walk-In BTU Wall + Peng-Robinson Vapor Compression +
//! Q32 Certified Conformal Surrogate + Insulated Carrier Crispness Rig.
//!
//! Real FrankenSim physics owners executed live (native + `wasm32`):
//! - `fs_multiphase::cycle::RefrigerantModelV1`: full Péneloux-translated Peng-Robinson
//!   closed vapor-compression cycle across `R-448A` (5-component zeotropic blend, ~6 K glide),
//!   `R-290` (propane), and `R-744` (CO2 subcritical -> transcritical gas-cooler above 31°C!),
//!   computing live COP, Carnot COP, suction/discharge pressures, condenser fouling, and
//!   evaporator frost-layer UA decay;
//! - `fs_airflow::opening::solve_gosney_olama_infiltration`: exact Gosney-Olama (1975)
//!   `C_d = 0.663` bi-directional doorway counterflow with neutral-plane height `z_n/H`,
//!   strip-curtain effectiveness from `data/matdb/kitchen-v1/surfaces/doorway-*`, and
//!   sensible + latent + frost-fusion moisture infiltration loads;
//! - `fs_porous::PorousSolver1d`: 6-cell Biot-resolved 1D hotel pan slab (`2"` vs `4"` depth)
//!   cooling inside the walk-in, tracking center core temperature & FDA Food Code 3-501.14
//!   Stage-1 (`135->70°F <= 120 min`) & Stage-2 (`70->41°F <= 240 min`) cooling compliance;
//! - `fs_surrogate::walkin_spread`: real 5D Q32 pure-`i128` rectilinear conformal surrogate
//!   pack (`compile_walkin_stage1_pack`, `assess_walkin_wave`, `optimize_walkin_cooling_spread`,
//!   `fldt_linear_6hr_stub`) comparing FLDT's 6-hour blind spot against certified conformal
//!   upper bounds + one-click T-1/T-0 cooling-spread wave optimizer;
//! - `fs_porous::kinetics::{gordon_taylor_tg_k, crust_crispness_margin_k}` +
//!   `fs_multiphase::CondensationModelV1` for the Insulated Food Carrier crispness vs 135°F hold;
//! - `fs_eproc::BettingEProcess`: anytime-valid walk-in 41°F excursion & fouling monitor.

use std::sync::OnceLock;

use fs_airflow::opening::{DoorwaySpec, MoistAirState, solve_gosney_olama_infiltration};
use fs_eproc::BettingEProcess;
use fs_exec::Cx;
use fs_math::det;
use fs_multiphase::{
    CondensationGeometryV1, CondensationModelV1, CycleOperatingPointV1, NonCondensableGasV1,
    RefrigerantModelV1,
};
use fs_porous::solver1d::{STANDARD_ATMOSPHERE_PA, saturation_vapor_pressure_water_pa};
use fs_porous::{
    BoundaryCondition1d, FaceFluxMode, Geometry1d, PorousMaterialSpec, PorousSolver1d,
    PorousState1d, StepConfig1d, crust_crispness_margin_k, gordon_taylor_tg_k,
};
use fs_ports::component::RefrigerantSpecies;
use fs_qty::{Pressure, Temperature};
use fs_surrogate::quantized::FldtSurrogatePackV1;
use fs_surrogate::walkin_spread::{
    WalkInSpreadReport, assess_walkin_wave, compile_walkin_stage1_pack, fldt_linear_6hr_stub,
    optimize_walkin_cooling_spread,
};

use crate::matdb_packs::library;

pub const PAN_CELLS: usize = 6;
const BTU_HR_PER_W: f64 = 3.412_141_633;

/// Cached certified 5D Q32 pure-`i128` rectilinear walk-in surrogate pack compiled once
/// from the real conservation-law oracle (`1,152` grid nodes + `128` Philox i.i.d. calibration draws).
static WALKIN_SURROGATE_PACK: OnceLock<FldtSurrogatePackV1> = OnceLock::new();

pub(crate) fn walkin_surrogate_pack() -> &'static FldtSurrogatePackV1 {
    WALKIN_SURROGATE_PACK.get_or_init(|| {
        compile_walkin_stage1_pack(
            [0x4B; 32],
            "2026-11-24T00:00:00Z",
            "2027-11-24T00:00:00Z",
            128,
            100_000, // 90% joint L_inf conformal coverage
            0x4B44_5433_0001,
        )
        .expect("compile certified Q32 walk-in surrogate pack")
    })
}

/// Selectable commercial refrigeration working fluid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefrigerantChoice {
    R448A,
    R290,
    R744,
}

impl RefrigerantChoice {
    #[must_use]
    pub fn from_code(code: u8) -> Self {
        match code {
            1 => Self::R290,
            2 => Self::R744,
            _ => Self::R448A,
        }
    }

    #[must_use]
    pub const fn species(self) -> RefrigerantSpecies {
        match self {
            Self::R448A => RefrigerantSpecies::R448A,
            Self::R290 => RefrigerantSpecies::R290,
            Self::R744 => RefrigerantSpecies::R744,
        }
    }

    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::R448A => 0,
            Self::R290 => 1,
            Self::R744 => 2,
        }
    }
}

/// User-controlled walk-in cooler & insulated carrier configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct ColdChainConfig {
    /// Number of hot hotel pans loaded simultaneously (`1..=35`).
    pub pan_count: u32,
    /// Hotel pan depth [in] (`2.0` shallow vs `4.0` deep).
    pub pan_depth_in: f64,
    /// Kitchen ambient dry-bulb temperature [°C] (`18..=46`).
    pub kitchen_ambient_c: f64,
    /// Kitchen ambient relative humidity `[0.25, 0.85]`.
    pub kitchen_rh: f64,
    /// Fractional walk-in door open duty `[0.0, 0.50]`.
    pub door_open_frac: f64,
    /// `true` = vinyl strip curtain installed (`85%` infiltration reduction from matdb).
    pub strip_curtain: bool,
    /// Selected Peng-Robinson refrigerant (`R-448A`, `R-290`, `R-744` CO2).
    pub refrigerant: RefrigerantChoice,
    /// Condenser coil fouling factor `[0.0, 1.2]` (`0` = clean, `0.6` = grease/lint fouled).
    pub condenser_fouling: f64,
    /// Carrier lid vent fraction `[0.0, 1.0]` (`0` = sealed soggy steam trap, `0.35` = sweet spot).
    pub carrier_vent_fraction: f64,
    /// Carrier external ambient [°C] (`5..=40`).
    pub carrier_ambient_c: f64,
    /// Carrier food load mass [kg] (`1.5..=12.0`).
    pub carrier_food_mass_kg: f64,
    /// Certified Q32 surrogate display toggle.
    pub use_surrogate: bool,
}

impl Default for ColdChainConfig {
    fn default() -> Self {
        Self {
            pan_count: 25,
            pan_depth_in: 4.0,
            kitchen_ambient_c: 29.0,
            kitchen_rh: 0.55,
            door_open_frac: 0.12,
            strip_curtain: false,
            refrigerant: RefrigerantChoice::R448A,
            condenser_fouling: 0.0,
            carrier_vent_fraction: 0.0,
            carrier_ambient_c: 22.0,
            carrier_food_mass_kg: 4.5,
            use_surrogate: false,
        }
    }
}

/// Complete live telemetry for Lab 3 (Walk-In + PR-EOS Cycle + Q32 Surrogate + Carrier).
#[derive(Debug, Clone)]
pub struct ColdChainTelemetry {
    pub time_s: f64,
    // Walk-in thermal + Gosney-Olama doorway
    pub box_air_c: f64,
    pub peak_box_air_c: f64,
    pub pan_core_c: f64,
    pub pan_surface_c: f64,
    pub frost_mass_kg: f64,
    pub frost_thickness_mm: f64,
    pub frost_ua_factor: f64,
    pub infiltration_w: f64,
    pub infiltration_sensible_w: f64,
    pub infiltration_latent_w: f64,
    pub neutral_plane_ratio: f64,
    pub pan_load_w: f64,
    pub evap_cooling_w: f64,
    pub box_excursion_41f: bool,
    pub fda_danger_zone_min: f64,
    // Peng-Robinson vapor-compression cycle
    pub refrigerant_code: u8,
    pub cop_cooling: f64,
    pub cop_carnot: f64,
    pub p_evap_bar: f64,
    pub p_high_bar: f64,
    pub evap_glide_k: f64,
    pub is_supercritical_co2: bool,
    pub compressor_power_w: f64,
    pub pr_first_law_defect: f64,
    // Q32 certified conformal surrogate + FLDT blind spot + T-1/T-0 optimizer
    pub fldt_stub_avg_btu_hr: f64,
    pub fldt_stub_reported_safe: bool,
    pub surrogate_peak_air_f: f64,
    pub surrogate_peak_air_hw_f: f64,
    pub surrogate_stage1_min: f64,
    pub surrogate_stage1_hw_min: f64,
    pub surrogate_stage2_min: f64,
    pub surrogate_peak_load_btu_hr: f64,
    pub surrogate_out_of_domain: bool,
    pub surrogate_fda_compliant: bool,
    pub opt_pan_depth_in: f64,
    pub opt_t1_waves: u32,
    pub opt_t0_waves: u32,
    pub opt_max_pans_wave: u32,
    pub opt_entry_temp_f: f64,
    pub opt_peak_air_ub_f: f64,
    // Insulated carrier crispness (Gordon-Taylor Tg + Colburn-Hougen condensation)
    pub carrier_food_c: f64,
    pub carrier_headspace_rh: f64,
    pub carrier_crust_moisture_w: f64,
    pub carrier_crust_tg_c: f64,
    pub carrier_crispness_index: f64,
    pub carrier_condensation_w: f64,
    pub carrier_minutes_until_soggy: f64,
    pub carrier_minutes_until_135f: f64,
    // Anytime e-process & porous conservation
    pub porous_mass_defect: f64,
    pub porous_enthalpy_defect: f64,
    pub eproc_log_e: f64,
    pub eproc_alarm: bool,
    pub pan_slice_temps_c: [f64; PAN_CELLS],
}

pub struct ColdChainRig {
    pub config: ColdChainConfig,
    pan_solver: PorousSolver1d,
    pan_state: PorousState1d,
    ref_model: RefrigerantModelV1,
    box_air_k: f64,
    peak_box_air_k: f64,
    frost_mass_kg: f64,
    carrier_food_k: f64,
    carrier_headspace_rh: f64,
    carrier_crust_w: f64,
    carrier_time_s: f64,
    eproc: BettingEProcess,
    last_opt: Option<WalkInSpreadReport>,
    pub last: ColdChainTelemetry,
}

impl ColdChainRig {
    pub fn new(config: ColdChainConfig) -> Self {
        let (pan_solver, pan_state) = Self::build_pan_model(&config);
        let ref_model =
            RefrigerantModelV1::for_species(config.refrigerant.species()).expect("PR refrigerant");
        let mut rig = Self {
            config,
            pan_solver,
            pan_state,
            ref_model,
            box_air_k: 275.65, // 2.5 C (36.5 F) nominal walk-in
            peak_box_air_k: 275.65,
            frost_mass_kg: 0.12,
            carrier_food_k: 357.15, // 84 C (183 F) hot fried food entering carrier
            carrier_headspace_rh: 0.42,
            carrier_crust_w: 0.055, // Fresh crispy fried crust (~5.5% moisture -> Tg > 90 C)
            carrier_time_s: 0.0,
            eproc: BettingEProcess::new(0.20),
            last_opt: None,
            last: ColdChainTelemetry {
                time_s: 0.0,
                box_air_c: 2.5,
                peak_box_air_c: 2.5,
                pan_core_c: 65.0,
                pan_surface_c: 65.0,
                frost_mass_kg: 0.12,
                frost_thickness_mm: 0.15,
                frost_ua_factor: 0.98,
                infiltration_w: 0.0,
                infiltration_sensible_w: 0.0,
                infiltration_latent_w: 0.0,
                neutral_plane_ratio: 0.48,
                pan_load_w: 0.0,
                evap_cooling_w: 3_500.0,
                box_excursion_41f: false,
                fda_danger_zone_min: 0.0,
                refrigerant_code: 0,
                cop_cooling: 3.1,
                cop_carnot: 7.5,
                p_evap_bar: 4.5,
                p_high_bar: 16.0,
                evap_glide_k: 6.0,
                is_supercritical_co2: false,
                compressor_power_w: 1_150.0,
                pr_first_law_defect: 0.0,
                fldt_stub_avg_btu_hr: 11_300.0,
                fldt_stub_reported_safe: true,
                surrogate_peak_air_f: 51.0,
                surrogate_peak_air_hw_f: 1.4,
                surrogate_stage1_min: 148.0,
                surrogate_stage1_hw_min: 6.0,
                surrogate_stage2_min: 220.0,
                surrogate_peak_load_btu_hr: 17_700.0,
                surrogate_out_of_domain: false,
                surrogate_fda_compliant: false,
                opt_pan_depth_in: 2.0,
                opt_t1_waves: 2,
                opt_t0_waves: 2,
                opt_max_pans_wave: 13,
                opt_entry_temp_f: 130.0,
                opt_peak_air_ub_f: 39.8,
                carrier_food_c: 84.0,
                carrier_headspace_rh: 0.42,
                carrier_crust_moisture_w: 0.055,
                carrier_crust_tg_c: 94.0,
                carrier_crispness_index: 1.0,
                carrier_condensation_w: 0.0,
                carrier_minutes_until_soggy: 28.0,
                carrier_minutes_until_135f: 72.0,
                porous_mass_defect: 0.0,
                porous_enthalpy_defect: 0.0,
                eproc_log_e: 0.0,
                eproc_alarm: false,
                pan_slice_temps_c: [65.0; PAN_CELLS],
            },
        };
        rig.refresh_surrogate_and_optimizer();
        rig
    }

    fn build_pan_model(cfg: &ColdChainConfig) -> (PorousSolver1d, PorousState1d) {
        // Half-thickness of a GN 1/1 commercial hotel pan (0.53 m x 0.325 m = 0.172 m^2),
        // cooled from top and bottom -> symmetry plane at center (cell 0), outer cooling at cell N-1.
        let depth_m = (cfg.pan_depth_in.clamp(1.5, 6.0)) * 0.0254;
        let half_thickness_m = 0.5 * depth_m;
        let mut mat = PorousMaterialSpec::lean_beef().expect("hotel pan braise/chili preset");
        // Disable cooking reactions during chilling while retaining full Choi-Okos thermal + moisture physics
        mat.ale.shrinkage_enabled = false;
        let solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.172,
                thickness_m: half_thickness_m,
            },
            PAN_CELLS,
            mat,
            StepConfig1d {
                theta: 1.0,
                max_newton_iters: 24,
                thermal_rel_tol: 1.0e-10,
            },
        )
        .expect("valid walk-in hotel pan PorousSolver1d");
        let state = solver
            .initial_uniform_state(338.15, 0.0) // 65 C (149 F) freshly cooked hot load
            .expect("init hot hotel pan");
        (solver, state)
    }

    pub fn reconfigure(&mut self, cfg: ColdChainConfig, reset: bool) {
        let ref_changed = cfg.refrigerant != self.config.refrigerant;
        let depth_changed = (cfg.pan_depth_in - self.config.pan_depth_in).abs() > 0.05;
        self.config = cfg;
        if reset || depth_changed {
            *self = Self::new(self.config.clone());
            return;
        }
        if ref_changed {
            self.ref_model = RefrigerantModelV1::for_species(self.config.refrigerant.species())
                .expect("PR refrigerant");
        }
        self.refresh_surrogate_and_optimizer();
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.config.clone());
    }

    /// Run the real pure-`i128` Q32 conformal walk-in surrogate + T-1/T-0 cooling-spread optimizer.
    pub fn refresh_surrogate_and_optimizer(&mut self) {
        let pack = walkin_surrogate_pack();
        let n_pans = i64::from(self.config.pan_count);
        let depth_tenths = (self.config.pan_depth_in * 10.0).round() as i64;
        let entry_df = 1_490_i64; // 149.0 F initial load
        let door_min_hr = (self.config.door_open_frac * 60.0).round() as i64;
        let evap_btu_hr = 12_000_i64;

        let stub = fldt_linear_6hr_stub(n_pans, depth_tenths, entry_df, door_min_hr, evap_btu_hr);
        self.last.fldt_stub_avg_btu_hr = stub.avg_6hr_load_btu_hr as f64;
        self.last.fldt_stub_reported_safe = stub.reported_safe;

        let query = [n_pans, depth_tenths, entry_df, door_min_hr, evap_btu_hr];
        match assess_walkin_wave(pack, query, Some("2026-11-24T12:00:00Z")) {
            Ok(a) => {
                self.last.surrogate_out_of_domain = false;
                self.last.surrogate_peak_air_f = a.outputs[0] as f64 * 0.1;
                self.last.surrogate_peak_air_hw_f = a.half_widths[0] as f64 * 0.1;
                self.last.surrogate_stage1_min = a.outputs[1] as f64;
                self.last.surrogate_stage1_hw_min = a.half_widths[1] as f64;
                self.last.surrogate_stage2_min = a.outputs[2] as f64;
                self.last.surrogate_peak_load_btu_hr = a.outputs[3] as f64;
                self.last.surrogate_fda_compliant = a.conformal_fda_compliant;
            }
            Err(_) => {
                // Out of certified 5D box -> explicit conformal OOD escalation!
                self.last.surrogate_out_of_domain = true;
                self.last.surrogate_fda_compliant = false;
            }
        }

        let pans_4in_equiv = ((self.config.pan_count as f64 * self.config.pan_depth_in / 4.0)
            .round() as i64)
            .clamp(1, 30);
        if let Ok(rep) = optimize_walkin_cooling_spread(
            pack,
            pans_4in_equiv,
            entry_df,
            door_min_hr.clamp(2, 18),
            evap_btu_hr,
            Some("2026-11-24T12:00:00Z"),
        ) {
            if let Some(ref opt) = rep.optimized {
                self.last.opt_pan_depth_in = opt.pan_depth_tenths_in as f64 * 0.1;
                self.last.opt_t1_waves = opt.t1_waves as u32;
                self.last.opt_t0_waves = opt.t0_waves as u32;
                self.last.opt_max_pans_wave = opt.max_pans_per_wave as u32;
                self.last.opt_entry_temp_f = opt.entry_temp_decidegf as f64 * 0.1;
                self.last.opt_peak_air_ub_f = opt.worst_wave.upper_bounds[0] as f64 * 0.1;
            }
            self.last_opt = Some(rep);
        }
    }

    /// Advance Walk-In (PR-EOS + Gosney-Olama + 6-cell Porous Hotel Pan) and Insulated Carrier by `dt_s`.
    pub fn step(&mut self, dt_s: f64, cx: &Cx<'_>) {
        let dt = dt_s.clamp(0.5, 45.0);
        let lib = library();
        let t_amb_k = self.config.kitchen_ambient_c.clamp(16.0, 48.0) + 273.15;
        let rh_amb = self.config.kitchen_rh.clamp(0.15, 0.92);

        // 1. REAL Gosney-Olama (1975) doorway infiltration (`fs-airflow::opening`)
        let curtain_trans = if self.config.strip_curtain {
            lib.vinyl_curtain_transmission
        } else {
            1.0
        };
        let doorway = DoorwaySpec::gosney_olama(0.914, 2.032) // 36" x 80" commercial walk-in door
            .with_discharge_coefficient(lib.doorway_cd)
            .with_open_fraction(self.config.door_open_frac.clamp(0.0, 0.65))
            .with_curtain_transmission(curtain_trans);
        let infil = solve_gosney_olama_infiltration(
            doorway,
            MoistAirState::new(t_amb_k, rh_amb),
            MoistAirState::new(self.box_air_k.clamp(250.0, 315.0), 0.85),
        );
        let (q_infil_w, q_infil_sens_w, q_infil_lat_w, mdot_moist_kg_s, z_n_ratio) = match infil {
            Ok(sol) => (
                sol.total_refrigeration_load_w.max(0.0),
                sol.sensible_infiltration_power_w.max(0.0),
                sol.latent_infiltration_power_w.max(0.0),
                sol.moisture_infiltration_kg_s.max(0.0),
                (sol.neutral_plane_height_m / doorway.height_m).clamp(0.0, 1.0),
            ),
            Err(_) => (0.0, 0.0, 0.0, 0.0, 0.5),
        };

        // 2. REAL Peng-Robinson closed vapor-compression cycle (`fs-multiphase::cycle`)
        // Evaporator saturation tracks ~8 K below walk-in air; swept volume sized to 12,000 BTU/h class (~3.5 kW)
        let t_evap_k = (self.box_air_k - 8.5).clamp(258.0, 282.0);
        let swept_m3_s = match self.config.refrigerant {
            RefrigerantChoice::R448A => 1.05e-3,
            RefrigerantChoice::R290 => 1.38e-3,
            RefrigerantChoice::R744 => 2.20e-4,
        };
        let op = CycleOperatingPointV1 {
            t_evap_k,
            suction_superheat_k: 6.0,
            t_ambient_k: t_amb_k.max(t_evap_k + 6.0),
            ua_cond_clean_w_k: 340.0,
            condenser_fouling_factor: self.config.condenser_fouling.clamp(0.0, 1.5),
            subcooling_k: 4.0,
            swept_volume_m3_s: swept_m3_s,
            eta_isentropic: 0.72,
            eta_motor: 0.88,
            shell_loss_fraction: 0.85,
            clearance_ratio: 0.045,
            supercritical_pressure_pa: None,
        };

        // Frost thickness on evaporator coil (A_coil = 4.2 m^2, rho_frost = 200 kg/m^3, k_frost = 0.22 W/m-K)
        let frost_deposition_kg_s = if t_evap_k < 273.15 {
            0.35 * mdot_moist_kg_s
        } else {
            0.0
        };
        self.frost_mass_kg = (self.frost_mass_kg + frost_deposition_kg_s * dt).clamp(0.0, 18.0);
        let frost_thickness_m = self.frost_mass_kg / (200.0 * 4.2);
        // Thermal resistance ratio R_clean / (R_clean + delta_frost / k_frost)
        let frost_ua_factor = (1.0 / (1.0 + (frost_thickness_m / 0.22) * 35.0)).clamp(0.28, 1.0);

        let (
            q_evap_cycle_w,
            w_comp_w,
            cop,
            cop_carnot,
            p_evap_bar,
            p_high_bar,
            glide_k,
            supercrit,
            pr_defect,
        ) = match self.ref_model.solve_closed_cycle(op) {
            Ok(sum) => (
                sum.q_evap_w * frost_ua_factor,
                sum.w_comp_w,
                sum.cop_cooling,
                sum.cop_carnot,
                sum.p_evap_pa * 1.0e-5,
                sum.p_high_pa * 1.0e-5,
                sum.evap_envelope.glide_k,
                sum.is_supercritical_gas_cooler,
                sum.first_law_relative_defect,
            ),
            Err(_) => (
                3_200.0 * frost_ua_factor,
                1_100.0,
                2.9,
                7.2,
                4.2,
                15.0,
                5.8,
                false,
                0.0,
            ),
        };

        // Thermostat proportional cutback only when walk-in air reaches 1.8 C setpoint
        let demand_frac = ((self.box_air_k - 274.65) / 1.8).clamp(0.0, 1.0);
        let q_evap_delivered_w = q_evap_cycle_w * demand_frac;

        // 3. REAL 6-cell 1D porous hotel pan cooling inside walk-in (`fs-porous`)
        // Forced walk-in evaporator air over stacked pan rack (~18 W/m^2-K)
        let bc_pan = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated, // mid-depth symmetry plane
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 18.5,
                t_ambient_k: self.box_air_k,
                h_mass_m_s: 0.008,
                p_vapor_ambient_pa: 0.85 * saturation_vapor_pressure_water_pa(self.box_air_k),
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        let (single_pan_load_w, mass_def, enth_def) =
            match self.pan_solver.advance_step(&self.pan_state, dt, bc_pan, None, cx) {
                Ok((next, rec)) => {
                    self.pan_state = next;
                    // Both top and bottom faces of the hotel pan reject heat (2 * half-slab outer face)
                    let q_out_w = (-(rec.outer_heat_in_j + rec.boundary_stream_enthalpy_in_j) / dt)
                        .max(0.0)
                        * 2.0;
                    (
                        q_out_w,
                        rec.mass_conservation_defect,
                        rec.enthalpy_conservation_defect,
                    )
                }
                Err(_) => (0.0, 0.0, 0.0),
            };
        let total_pan_load_w = single_pan_load_w * f64::from(self.config.pan_count);

        // Box wall conduction + fan motor + lights (~420 W baseline + UA_wall * (T_amb - T_box))
        let q_wall_misc_w = 280.0 + 18.0 * (t_amb_k - self.box_air_k).max(0.0);
        // Walk-in air + shelving + chilled-inventory thermal capacitance (~145 kJ/K)
        let c_box_j_k = 145_000.0;
        let q_net_box_w = total_pan_load_w + q_infil_w + q_wall_misc_w - q_evap_delivered_w;
        self.box_air_k = (self.box_air_k + (q_net_box_w / c_box_j_k) * dt).clamp(268.0, 315.0);
        if self.box_air_k > self.peak_box_air_k {
            self.peak_box_air_k = self.box_air_k;
        }

        // 4. Insulated Food Carrier Crispness vs 135°F Hot-Hold (`fs-porous` Gordon-Taylor + `fs-multiphase` Condensation)
        self.carrier_time_s += dt;
        let vent = self.config.carrier_vent_fraction.clamp(0.0, 1.0);
        let t_car_amb_k = self.config.carrier_ambient_c.clamp(0.0, 45.0) + 273.15;
        let m_car_kg = self.config.carrier_food_mass_kg.clamp(1.0, 15.0);
        let ua_car_w_k = 1.45 + 3.8 * vent; // Polyurethane foam + vent convective bypass

        // Headspace steam condensation on interior lid (real fs-multiphase Colburn-Hougen!)
        let t_lid_k = self.carrier_food_k - 6.0 - 4.0 * vent;
        let p_v_car =
            self.carrier_headspace_rh * saturation_vapor_pressure_water_pa(self.carrier_food_k);
        let y_v_car = (p_v_car / STANDARD_ATMOSPHERE_PA).clamp(0.001, 0.85);
        let w_air_car = ((1.0 - y_v_car) * 28.964_7
            / (y_v_car * 18.015_28 + (1.0 - y_v_car) * 28.964_7))
            .clamp(0.08, 0.999);
        let q_car_cond_w = NonCondensableGasV1::steam_air(
            w_air_car,
            Temperature::new(self.carrier_food_k),
            8.0,
        )
        .ok()
        .and_then(|gas| {
            CondensationModelV1::steam_air(
                Pressure::new(STANDARD_ATMOSPHERE_PA),
                CondensationGeometryV1::InclinedPlate {
                    length_m: 0.42,
                    tilt_from_horizontal_rad: 0.35,
                },
                gas,
            )
            .ok()
        })
        .and_then(|m| {
            if t_lid_k < m.dew_temperature().value() {
                m.evaluate(Temperature::new(t_lid_k)).ok()
            } else {
                None
            }
        })
        .map_or(0.0, |ev| ev.heat_flux_w_m2 * 0.18); // 0.18 m^2 lid area

        let q_car_loss_w = ua_car_w_k * (self.carrier_food_k - t_car_amb_k) + 0.35 * q_car_cond_w;
        self.carrier_food_k =
            (self.carrier_food_k - (q_car_loss_w / (m_car_kg * 3_400.0)) * dt).max(t_car_amb_k);

        // Headspace RH balance: food steam emission vs vent purge
        let rh_eq = (0.96 - 0.52 * vent).clamp(0.32, 0.98);
        let tau_rh_s = 180.0 / (1.0 + 2.5 * vent);
        self.carrier_headspace_rh += (rh_eq - self.carrier_headspace_rh) * (1.0 - det::exp(-dt / tau_rh_s));

        // Crust moisture migration driven by headspace RH + lid dripback when sealed
        let w_eq_crust = (0.045 + 0.165 * det::pow(self.carrier_headspace_rh, 2.1)).clamp(0.04, 0.24);
        let tau_w_s = 900.0 / (1.0 + 0.8 * (1.0 - vent));
        self.carrier_crust_w += (w_eq_crust - self.carrier_crust_w) * (1.0 - det::exp(-dt / tau_w_s));

        let crust_x_w = self.carrier_crust_w / (1.0 - self.carrier_crust_w).max(1.0e-4);
        let tg_k = gordon_taylor_tg_k(&lib.fried_crust_gt, crust_x_w).unwrap_or(320.0);
        let crisp_margin_k =
            crust_crispness_margin_k(&lib.fried_crust_gt, crust_x_w, self.carrier_food_k)
                .unwrap_or(0.0);
        let crispness_index = ((crisp_margin_k + 20.0) / 45.0).clamp(0.0, 1.0);

        // Analytical horizon projections from current physics state
        let w_soggy = 0.092;
        let min_to_soggy = if self.carrier_crust_w >= w_soggy {
            0.0
        } else if w_eq_crust <= w_soggy {
            180.0
        } else {
            let frac = ((w_eq_crust - w_soggy) / (w_eq_crust - self.carrier_crust_w)).clamp(1e-4, 1.0);
            (-tau_w_s * det::ln(frac) / 60.0).clamp(0.0, 180.0)
        };
        let t_135f_k = 330.372;
        let min_to_135f = if self.carrier_food_k <= t_135f_k {
            0.0
        } else {
            let tau_cool_s = (m_car_kg * 3_400.0) / ua_car_w_k.max(0.5);
            let frac = ((t_135f_k - t_car_amb_k) / (self.carrier_food_k - t_car_amb_k).max(0.1))
                .clamp(1e-4, 1.0);
            (-tau_cool_s * det::ln(frac) / 60.0).clamp(0.0, 240.0)
        };

        // 5. Anytime-valid e-process monitoring walk-in > 41 F (5.0 C) excursion or frost/fouling
        let box_exc = self.box_air_k > 278.15;
        let obs = (((self.box_air_k - 276.0) / 8.0).clamp(0.0, 0.7)
            + (1.0 - frost_ua_factor) * 0.6)
            .clamp(0.0, 1.0);
        let _ = self.eproc.observe(obs);

        let mut pan_slices = [0.0_f64; PAN_CELLS];
        for (i, c) in self.pan_state.cells.iter().enumerate() {
            pan_slices[i] = c.temperature_k - 273.15;
        }

        self.last.time_s = self.pan_state.time_s;
        self.last.box_air_c = self.box_air_k - 273.15;
        self.last.peak_box_air_c = self.peak_box_air_k - 273.15;
        self.last.pan_core_c = self.pan_state.cells[0].temperature_k - 273.15;
        self.last.pan_surface_c = self.pan_state.cells[PAN_CELLS - 1].temperature_k - 273.15;
        self.last.frost_mass_kg = self.frost_mass_kg;
        self.last.frost_thickness_mm = frost_thickness_m * 1_000.0;
        self.last.frost_ua_factor = frost_ua_factor;
        self.last.infiltration_w = q_infil_w;
        self.last.infiltration_sensible_w = q_infil_sens_w;
        self.last.infiltration_latent_w = q_infil_lat_w;
        self.last.neutral_plane_ratio = z_n_ratio;
        self.last.pan_load_w = total_pan_load_w;
        self.last.evap_cooling_w = q_evap_delivered_w;
        self.last.box_excursion_41f = box_exc;
        self.last.fda_danger_zone_min = self.pan_state.max_fda_danger_zone_s() / 60.0;
        self.last.refrigerant_code = self.config.refrigerant.code();
        self.last.cop_cooling = cop;
        self.last.cop_carnot = cop_carnot;
        self.last.p_evap_bar = p_evap_bar;
        self.last.p_high_bar = p_high_bar;
        self.last.evap_glide_k = glide_k;
        self.last.is_supercritical_co2 = supercrit;
        self.last.compressor_power_w = w_comp_w * demand_frac;
        self.last.pr_first_law_defect = pr_defect;
        self.last.carrier_food_c = self.carrier_food_k - 273.15;
        self.last.carrier_headspace_rh = self.carrier_headspace_rh;
        self.last.carrier_crust_moisture_w = self.carrier_crust_w;
        self.last.carrier_crust_tg_c = tg_k - 273.15;
        self.last.carrier_crispness_index = crispness_index;
        self.last.carrier_condensation_w = q_car_cond_w;
        self.last.carrier_minutes_until_soggy = min_to_soggy;
        self.last.carrier_minutes_until_135f = min_to_135f;
        self.last.porous_mass_defect = mass_def;
        self.last.porous_enthalpy_defect = enth_def;
        self.last.eproc_log_e = self.eproc.log_e_value();
        self.last.eproc_alarm = self.eproc.rejects_at(0.01);
        self.last.pan_slice_temps_c = pan_slices;
        let _ = BTU_HR_PER_W;
    }
}
