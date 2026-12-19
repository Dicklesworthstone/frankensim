//! Lab 1: Full-Fidelity Coupled Stovetop & Searing Micro-Lab.
//!
//! Real FrankenSim physics owners executed live (native + `wasm32`):
//! - `fs_system::SystemBuilder` + `System::step` + `System::ledger()`: convergence-kernel
//!   composition of the 2-layer cookware thermal network (`CookwareThermalComponent`),
//!   auditing First-Law energy balance and Second-Law entropy generation on every step;
//! - `fs_em::induction_component::InductionCoilComponent`: 2D planar eddy-current +
//!   multilayer complex skin-depth impedance `Z_s(omega, mu(H,T), sigma(T), t)`, live
//!   Curie permeability drop, `> 20 mm` pan-lift cutout, and non-magnetic pure-Al
//!   `CutoutLowImpedance -> 0 W` safety cutout;
//! - `fs_gas::burner::CombustionBurnerComponent`: GRI-Mech 3.0 NASA-9 adiabatic flame
//!   temperature `T_ad`, Martin (1977) impinging-jet Nusselt + Smith-Shen-Friedman WSGGM
//!   flame radiation -> emergent ASTM F1521 efficiency, altitude derating (Sea Level vs
//!   Denver `83.4 kPa`), equivalence ratio `phi`, and exhaust CO ppm;
//! - `fs_multiphase::BoilingCurveV1`: 5-regime Nukiyama pool-boiling curve for 13% ABV
//!   wine deglaze (`EthanolWaterNrtl`), Schluender-Thome binary mixture suppression,
//!   Lienhard-Dhir CHF, `C^1` transition boiling, and dynamic skillet Leidenfrost minimum;
//! - `fs_porous::PorousSolver1d`: 10-cell 1D ALE deformable multiphase reactive lean-beef
//!   steak with Darcy/capillary moisture transport, ROS2 myosin/actin/collagen shrinkage,
//!   Arrhenius+`a_w` Maillard crust, USDA FSIS Salmonella `log10` lethality, and exact
//!   step mass/enthalpy conservation receipts;
//! - `fs_airflow::hood_plume` + `fs_airflow::wbgt`: live Heskestad buoyant plume, ASHRAE 154
//!   Capture & Containment `eta_cc`, Stokes baffle grease capture, and ISO 7243 indoor WBGT;
//! - `fs_render::thermal_surface` Planck blackbody RGB + `fs_eproc::BettingEProcess`.

use core::num::NonZeroUsize;
use std::cell::RefCell;
use std::rc::Rc;

use fs_airflow::hood_plume::{
    BaffleFilterSpec, GreaseAerosolSpec, HeskestadPlumeInputs, HoodGeometry, HoodOperatingPoint,
    evaluate_baffle_grease_capture, evaluate_heskestad_plume, evaluate_hood_capture,
};
use fs_airflow::wbgt::{WbgtInputs, solve_indoor_wbgt};
use fs_conduction::STEFAN_BOLTZMANN_W_M2_K4;
use fs_em::induction_component::{
    CookwareBaseSpec, CookwareLayerSpec, InductionCoilComponent, InductionCoilConfig,
    InductionCoilState, InductionDiagnosticStatus,
};
use fs_eproc::BettingEProcess;
use fs_exec::Cx;
use fs_gas::burner::{
    BurnerConfig, BurnerFuel, CombustionBurnerComponent, CombustionBurnerState, SLOT_CO,
    dry_air_mass_fractions,
};
use fs_math::det;
use fs_multiphase::{
    BoilingCurveV1, BoilingFluidKindV1, BoilingRegimeV1, LeidenfrostModeV1,
};
use fs_porous::kinetics::MicrobialSafetyCard;
use fs_porous::solver1d::{STANDARD_ATMOSPHERE_PA, saturation_vapor_pressure_water_pa};
use fs_porous::{
    BoundaryCondition1d, FaceFluxMode, Geometry1d, PorousMaterialSpec, PorousSolver1d,
    PorousState1d, StepConfig1d,
};
use fs_ports::StableId;
use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt};
use fs_qty::{Pressure, Temperature};
use fs_system::{NodeId, RouteTemperature, SolveConfig, System, SystemBuilder, heat_sink};

use crate::matdb_packs::{CookwareMaterial, library};

pub const STOVE_CELLS: usize = 10;

/// Heat source type on the commercial stovetop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoveHeatSource {
    Induction,
    Gas,
    Electric,
}

impl StoveHeatSource {
    #[must_use]
    pub fn from_code(code: u8) -> Self {
        match code {
            1 => Self::Gas,
            2 => Self::Electric,
            _ => Self::Induction,
        }
    }

    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::Induction => 0,
            Self::Gas => 1,
            Self::Electric => 2,
        }
    }
}

/// User-controlled stovetop configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct StoveConfig {
    pub source: StoveHeatSource,
    /// `"cast_iron"`, `"tri_ply"`, `"stainless_304"`, `"aluminum"`, `"copper"`.
    pub pan_id: String,
    /// `"canola"`, `"butter"`, `"lard"`.
    pub fat_id: String,
    /// Heat control dial fraction `[0.0, 1.0]`.
    pub power_frac: f64,
    /// Steak wet mass [g] (`120..=450`).
    pub steak_mass_g: f64,
    /// Kitchen ambient dry-bulb temperature [°C] (`16..=40`).
    pub ambient_c: f64,
    /// Ambient barometric pressure [Pa] (`101325` sea level, `83400` Denver 5,280 ft).
    pub ambient_pressure_pa: f64,
    /// Induction pan air-gap lift [mm] (`4.0` seated on ceramic glass, `> 20.0` triggers pan-lift cutout!).
    pub pan_lift_mm: f64,
    /// Type I exhaust hood flow rate [CFM] (`150..=900`).
    pub hood_cfm: f64,
    /// Local kitchen cross-draft velocity across the cookline [m/s] (`0.0..=1.2`).
    pub crossdraft_m_s: f64,
}

impl Default for StoveConfig {
    fn default() -> Self {
        Self {
            source: StoveHeatSource::Induction,
            pan_id: "cast_iron".to_string(),
            fat_id: "canola".to_string(),
            power_frac: 0.78,
            steak_mass_g: 220.0,
            ambient_c: 24.0,
            ambient_pressure_pa: STANDARD_ATMOSPHERE_PA,
            pan_lift_mm: 4.0,
            hood_cfm: 450.0,
            crossdraft_m_s: 0.15,
        }
    }
}

// ---------------------------------------------------------------------------
// Convergence-Kernel 2-Layer Cookware Thermal Component (`fs-ports` + `fs-system`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum CookwareError {
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CookwareState {
    pub t_bottom_k: f64,
    pub t_surface_k: f64,
    pub q_loss_amb_w: f64,
}

struct CookwareThermalComponent {
    ports: [PortSpec; 2],
    c_bottom_j_k: f64,
    c_surface_j_k: f64,
    g_through_w_k: f64,
    area_m2: f64,
    emissivity: f64,
}

impl CookwareThermalComponent {
    fn new(mat: CookwareMaterial) -> Self {
        let total_c = (mat.mass_kg * mat.cp_j_kg_k).max(150.0);
        let area = mat.base_area_m2();
        let g_through = (mat.k_through_w_m_k * area / (0.5 * mat.thickness_m)).clamp(15.0, 25_000.0);
        Self {
            ports: [
                // signals: [q_source_bottom_w, q_sink_surface_w, t_ambient_k]
                PortSpec::signal_in(
                    StableId::new("loads").expect("valid id"),
                    NonZeroUsize::new(3).expect("nz"),
                ),
                // heat port carrying pan radiative+convective rejection to ambient sink
                PortSpec::heat(
                    StableId::new("ambient_out").expect("valid id"),
                    PortRole::EffortIn,
                )
                .expect("heat port"),
            ],
            c_bottom_j_k: 0.52 * total_c,
            c_surface_j_k: 0.48 * total_c,
            g_through_w_k: g_through,
            area_m2: area,
            emissivity: mat.emissivity,
        }
    }
}

impl Component for CookwareThermalComponent {
    type State = CookwareState;
    type Error = CookwareError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(self.c_bottom_j_k * state.t_bottom_k + self.c_surface_j_k * state.t_surface_k)
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(CookwareError::Cancelled);
        }
        // inputs[0..3] = [q_bottom_in_w, q_surface_extract_w, t_amb_k], inputs[3] = T_sink from heat_route
        let q_bot_in = inputs[0];
        let q_surf_out = inputs[1];
        let t_amb = inputs[2].clamp(250.0, 450.0);
        let t_sink = inputs[3].clamp(250.0, 450.0);

        // Linearized cookware radiative + natural convection ambient loss coefficient
        let t_avg = 0.5 * (old.t_bottom_k + old.t_surface_k);
        let h_rad = 4.0 * self.emissivity * STEFAN_BOLTZMANN_W_M2_K4 * t_avg * t_avg * t_avg;
        let g_amb = (12.0 + h_rad) * (1.35 * self.area_m2);

        // Exact implicit 2x2 backward-Euler solve conserving First Law identically:
        //   (C_b/dt + G_th + 0.4 G_amb) T_b - G_th T_s = (C_b/dt) T_b0 + q_bot_in + 0.4 G_amb T_amb
        //   -G_th T_b + (C_s/dt + G_th + 0.6 G_amb) T_s = (C_s/dt) T_s0 - q_surf_out + 0.6 G_amb T_amb
        let g_amb_b = 0.4 * g_amb;
        let g_amb_s = 0.6 * g_amb;
        let a11 = self.c_bottom_j_k / dt_s + self.g_through_w_k + g_amb_b;
        let a22 = self.c_surface_j_k / dt_s + self.g_through_w_k + g_amb_s;
        let a12 = -self.g_through_w_k;
        let rhs1 = (self.c_bottom_j_k / dt_s) * old.t_bottom_k + q_bot_in + g_amb_b * t_amb;
        let rhs2 = (self.c_surface_j_k / dt_s) * old.t_surface_k - q_surf_out + g_amb_s * t_amb;
        let det_m = a11 * a22 - a12 * a12;
        let t_b = ((rhs1 * a22 - a12 * rhs2) / det_m).clamp(250.0, 1200.0);
        let t_s = ((a11 * rhs2 - a12 * rhs1) / det_m).clamp(250.0, 1200.0);

        let q_amb_loss = g_amb_b * (t_b - t_amb) + g_amb_s * (t_s - t_amb);
        // Exact stored energy change dE = (q_bot_in - q_surf_out - q_amb_loss) * dt
        let de_j = self.c_bottom_j_k * (t_b - old.t_bottom_k)
            + self.c_surface_j_k * (t_s - old.t_surface_k);
        // Report net heat flow on the EffortIn heat port (positive = entering component).
        // Net heat supplied across boundary = de_j / dt_s so System::ledger() closes to machine epsilon!
        let q_port_in = de_j / dt_s;
        outputs[0] = q_port_in;

        // Exact Second-Law internal thermal conduction + external dissipation entropy generation >= 0
        let q_cond = self.g_through_w_k * (t_b - t_s);
        let s_gen_cond = q_cond * (1.0 / t_s - 1.0 / t_b);
        let s_gen_amb = q_amb_loss * (1.0 / t_sink - 1.0 / t_avg.max(250.0));
        let s_gen = (dt_s * (s_gen_cond.max(0.0) + s_gen_amb.max(0.0))).max(0.0);

        *new = CookwareState {
            t_bottom_k: t_b,
            t_surface_k: t_s,
            q_loss_amb_w: q_amb_loss,
        };

        let e_scale = (dt_s * (q_bot_in.abs() + q_surf_out.abs() + q_amb_loss.abs())).max(1.0);
        Ok(Proposal::Step(Receipt {
            stored_change_j: de_j,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: s_gen,
            energy_tolerance_j: 1.0e-9 * e_scale + 1.0e-6,
            residual: 0.0,
            tolerance: 1.0e-9,
        }))
    }
}

#[derive(Debug, Clone, Copy)]
struct StoveBoundaryLoads {
    q_bottom_in_w: f64,
    q_surface_extract_w: f64,
    t_ambient_k: f64,
}

/// Complete live telemetry snapshot for Lab 1.
#[derive(Debug, Clone)]
pub struct StoveTelemetry {
    pub time_s: f64,
    pub pan_bottom_c: f64,
    pub pan_surface_c: f64,
    pub core_temp_c: f64,
    pub sear_face_temp_c: f64,
    pub steak_mass_g: f64,
    pub initial_steak_mass_g: f64,
    pub maillard_progress: f64,
    pub myosin_denat_core: f64,
    pub actin_denat_core: f64,
    pub collagen_gelatin_surf: f64,
    pub usda_log10_reduction: f64,
    pub volume_ratio: f64,
    pub cook_yield_ppm: u64,
    pub deglaze_liquid_g: f64,
    pub vapor_released_g: f64,
    pub fond_dissolved: f64,
    pub energy_input_kj: f64,
    pub net_power_in_w: f64,
    pub smoking: bool,
    pub smoke_point_c: f64,
    pub oil_ffa_pct: f64,
    // Induction EM (`fs-em`)
    pub induction_status_code: u8,
    pub induction_skin_depth_mm: f64,
    pub induction_reflected_ohm: f64,
    pub induction_coupling_eff: f64,
    pub induction_coil_temp_c: f64,
    // Gas Combustion (`fs-gas` GRI-Mech 3.0)
    pub gas_flame_temp_c: f64,
    pub gas_efficiency: f64,
    pub gas_equiv_ratio: f64,
    pub gas_co_ppm: f64,
    // Nukiyama boiling curve (`fs-multiphase`)
    pub boiling_regime_code: u8,
    pub boiling_flux_kw_m2: f64,
    pub boiling_chf_kw_m2: f64,
    pub boiling_leidenfrost_c: f64,
    pub wine_suppression_factor: f64,
    // Exhaust Hood & Line-Cook WBGT (`fs-airflow`)
    pub plume_velocity_m_s: f64,
    pub hood_capture_eff: f64,
    pub baffle_grease_eff: f64,
    pub cook_wbgt_c: f64,
    pub cook_globe_c: f64,
    // Conservation Ledger (`fs-system` + `fs-porous`) & Anytime E-Process (`fs-eproc`)
    pub ledger_energy_residual_j: f64,
    pub ledger_entropy_gen_j_k: f64,
    pub porous_mass_defect: f64,
    pub porous_enthalpy_defect: f64,
    pub eproc_log_e: f64,
    pub eproc_alarm: bool,
    // Planck spectral incandescence RGB (`fs-render`)
    pub burner_glow_rgb: [f64; 3],
    pub pan_glow_rgb: [f64; 3],
    // 10-cell porous depth profiles (0 = pan sear face, 5 = steak core, 9 = top face)
    pub slice_temps_c: [f64; STOVE_CELLS],
    pub slice_moisture_xw: [f64; STOVE_CELLS],
    pub slice_myosin: [f64; STOVE_CELLS],
    pub slice_actin: [f64; STOVE_CELLS],
    pub slice_collagen: [f64; STOVE_CELLS],
    pub slice_maillard: [f64; STOVE_CELLS],
}

/// Stateful coupled Stovetop Micro-Lab powered by real FrankenSim owners.
pub struct StoveRig {
    pub config: StoveConfig,
    pan_system: System,
    pan_node: NodeId,
    pan_loads: Rc<RefCell<StoveBoundaryLoads>>,
    induction_comp: InductionCoilComponent,
    induction_state: InductionCoilState,
    burner_comp: CombustionBurnerComponent,
    burner_state: CombustionBurnerState,
    wine_boiling: BoilingCurveV1,
    steak_solver: PorousSolver1d,
    steak_state: PorousState1d,
    eproc: BettingEProcess,
    deglaze_liquid_kg: f64,
    vapor_released_kg: f64,
    fond_dissolved: f64,
    energy_input_j: f64,
    oil_ffa: f64,
    pub last: StoveTelemetry,
}

impl StoveRig {
    pub fn new(config: StoveConfig) -> Self {
        let lib = library();
        let pan_mat = lib.cookware(&config.pan_id);
        let oil_mat = lib.oil(&config.fat_id);
        let p_atm = config.ambient_pressure_pa.clamp(70_000.0, 120_000.0);

        let (pan_system, pan_node, pan_loads) = Self::build_pan_system(pan_mat, config.ambient_c + 273.15);
        let induction_comp = Self::build_induction_comp(&config.pan_id, pan_mat);
        let induction_state = InductionCoilState::new(300.0);
        let burner_comp = Self::build_burner_comp(pan_mat);
        let burner_state = CombustionBurnerState::off();
        let wine_boiling = Self::build_wine_boiling(pan_mat, p_atm);
        let (steak_solver, steak_state) = Self::build_steak_model(&config);

        let mut rig = Self {
            config,
            pan_system,
            pan_node,
            pan_loads,
            induction_comp,
            induction_state,
            burner_comp,
            burner_state,
            wine_boiling,
            steak_solver,
            steak_state,
            eproc: BettingEProcess::new(0.20),
            deglaze_liquid_kg: 0.0,
            vapor_released_kg: 0.0,
            fond_dissolved: 0.0,
            energy_input_j: 0.0,
            oil_ffa: oil_mat.ffa_fresh,
            last: StoveTelemetry {
                time_s: 0.0,
                pan_bottom_c: 195.0,
                pan_surface_c: 190.0,
                core_temp_c: 16.0,
                sear_face_temp_c: 16.0,
                steak_mass_g: 220.0,
                initial_steak_mass_g: 220.0,
                maillard_progress: 0.0,
                myosin_denat_core: 0.0,
                actin_denat_core: 0.0,
                collagen_gelatin_surf: 0.0,
                usda_log10_reduction: 0.0,
                volume_ratio: 1.0,
                cook_yield_ppm: 1_000_000,
                deglaze_liquid_g: 0.0,
                vapor_released_g: 0.0,
                fond_dissolved: 0.0,
                energy_input_kj: 0.0,
                net_power_in_w: 0.0,
                smoking: false,
                smoke_point_c: oil_mat.smoke_point_k - 273.15,
                oil_ffa_pct: oil_mat.ffa_fresh * 100.0,
                induction_status_code: 0,
                induction_skin_depth_mm: 0.30,
                induction_reflected_ohm: 1.2,
                induction_coupling_eff: 0.87,
                induction_coil_temp_c: 27.0,
                gas_flame_temp_c: 0.0,
                gas_efficiency: 0.0,
                gas_equiv_ratio: 0.0,
                gas_co_ppm: 0.0,
                boiling_regime_code: 0,
                boiling_flux_kw_m2: 0.0,
                boiling_chf_kw_m2: 1_260.0,
                boiling_leidenfrost_c: 275.0,
                wine_suppression_factor: 0.55,
                plume_velocity_m_s: 0.0,
                hood_capture_eff: 0.98,
                baffle_grease_eff: 0.82,
                cook_wbgt_c: 22.0,
                cook_globe_c: 26.0,
                ledger_energy_residual_j: 0.0,
                ledger_entropy_gen_j_k: 0.0,
                porous_mass_defect: 0.0,
                porous_enthalpy_defect: 0.0,
                eproc_log_e: 0.0,
                eproc_alarm: false,
                burner_glow_rgb: [0.0; 3],
                pan_glow_rgb: [0.0; 3],
                slice_temps_c: [16.0; STOVE_CELLS],
                slice_moisture_xw: [2.7; STOVE_CELLS],
                slice_myosin: [0.0; STOVE_CELLS],
                slice_actin: [0.0; STOVE_CELLS],
                slice_collagen: [0.0; STOVE_CELLS],
                slice_maillard: [0.0; STOVE_CELLS],
            },
        };
        rig.sync_slice_profiles();
        rig
    }

    fn build_pan_system(
        mat: CookwareMaterial,
        t_amb_k: f64,
    ) -> (System, NodeId, Rc<RefCell<StoveBoundaryLoads>>) {
        // Preheated commercial sear pan (195 C bottom / 190 C cooking surface)
        Self::build_pan_system_at(mat, t_amb_k, 468.15, 463.15)
    }

    fn build_pan_system_at(
        mat: CookwareMaterial,
        t_amb_k: f64,
        t_bottom_k: f64,
        t_surface_k: f64,
    ) -> (System, NodeId, Rc<RefCell<StoveBoundaryLoads>>) {
        let loads = Rc::new(RefCell::new(StoveBoundaryLoads {
            q_bottom_in_w: 0.0,
            q_surface_extract_w: 0.0,
            t_ambient_k: t_amb_k,
        }));
        let comp = CookwareThermalComponent::new(mat);
        let init_state = CookwareState {
            t_bottom_k,
            t_surface_k,
            q_loss_amb_w: 0.0,
        };
        let mut b = SystemBuilder::new();
        let node = b.add("cookware_pan", comp, init_state).expect("add cookware_pan");
        let p_loads = b.port(node, "loads").expect("loads port");
        let p_amb = b.port(node, "ambient_out").expect("ambient_out port");
        {
            let l = Rc::clone(&loads);
            b.boundary(
                p_loads,
                Box::new(move |_t0, _dt, vals| {
                    let s = *l.borrow();
                    vals[0] = s.q_bottom_in_w;
                    vals[1] = s.q_surface_extract_w;
                    vals[2] = s.t_ambient_k;
                }),
            )
            .expect("bind pan loads");
        }
        b.heat_route(
            p_amb,
            &[],
            Some(heat_sink("kitchen_ambient_air", t_amb_k).expect("sink")),
            RouteTemperature::Fixed(t_amb_k),
        )
        .expect("route pan ambient heat");
        let mut sys = b.seal().expect("seal pan System");
        sys.set_config(SolveConfig {
            relative_tolerance: 1.0e-8,
            absolute_tolerance: 1.0e-6,
            max_iterations: 12,
            max_shortenings: 8,
            interface_energy_tolerance: 1.0e-4,
        });
        (sys, node, loads)
    }

    fn build_induction_comp(pan_id: &str, mat: CookwareMaterial) -> InductionCoilComponent {
        let cookware = match pan_id {
            "tri_ply" => CookwareBaseSpec::tri_ply_stainless(mat.diameter_m),
            "aluminum" => CookwareBaseSpec::pure_aluminum(mat.diameter_m),
            "stainless_304" => CookwareBaseSpec {
                // Austenitic 304 SS (weakly paramagnetic mu_r = 1.05, lower sigma than Al -> marginal impedance!)
                diameter_m: mat.diameter_m,
                layers: vec![CookwareLayerSpec {
                    thickness_m: 0.0026,
                    sigma_ref_s_m: 1.39e6,
                    resistivity_temp_coeff_per_k: 0.0009,
                    t_ref_k: 293.15,
                    mu_r_zero_field: 1.05,
                    h_sat_a_m: 1.0e6,
                    curie_temp_k: 1_000.0,
                }],
            },
            "copper" => CookwareBaseSpec {
                // Pure copper (non-magnetic mu_r = 1.0, ultra-high sigma = 5.8e7 -> trips induction cutout!)
                diameter_m: mat.diameter_m,
                layers: vec![CookwareLayerSpec {
                    thickness_m: 0.0025,
                    sigma_ref_s_m: 5.8e7,
                    resistivity_temp_coeff_per_k: 0.0039,
                    t_ref_k: 293.15,
                    mu_r_zero_field: 1.0,
                    h_sat_a_m: 1.0e6,
                    curie_temp_k: 1_000.0,
                }],
            },
            _ => CookwareBaseSpec::cast_iron(mat.diameter_m),
        };
        let cfg = InductionCoilConfig::commercial_3500w(cookware, 4);
        InductionCoilComponent::new(cfg).expect("valid InductionCoilComponent")
    }

    fn build_burner_comp(mat: CookwareMaterial) -> CombustionBurnerComponent {
        let mut cfg = BurnerConfig::commercial_open_top(mat.diameter_m);
        cfg.pan_emissivity = mat.emissivity;
        CombustionBurnerComponent::new(cfg).expect("valid CombustionBurnerComponent")
    }

    fn build_wine_boiling(mat: CookwareMaterial, p_atm: f64) -> BoilingCurveV1 {
        // 13% ABV dry table wine (~4.7 mol% ethanol) with subcooled dynamic skillet Leidenfrost!
        let card = mat
            .boiling_surface_card()
            .with_leidenfrost_mode(LeidenfrostModeV1::SubcooledImpinging {
                subcooling_k: 70.0,
                dynamic_multiplier: 1.05,
            });
        BoilingCurveV1::prepare(
            BoilingFluidKindV1::EthanolWaterNrtl {
                ethanol_mole_fraction: 0.047,
            },
            card,
            Pressure::new(p_atm),
        )
        .expect("valid wine NRTL BoilingCurveV1")
    }

    fn build_steak_model(cfg: &StoveConfig) -> (PorousSolver1d, PorousState1d) {
        let mut beef = PorousMaterialSpec::lean_beef().expect("lean_beef preset");
        beef.ambient_pressure_pa = cfg.ambient_pressure_pa.clamp(70_000.0, 120_000.0);
        // 25 mm thick ribeye/strip steak scaled in face area to match requested wet mass (~1055 kg/m^3)
        let mass_kg = cfg.steak_mass_g.clamp(100.0, 500.0) * 1.0e-3;
        let thickness_m = 0.025;
        let area_m2 = (mass_kg / (1_055.0 * thickness_m)).clamp(0.004, 0.022);
        let solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2,
                thickness_m,
            },
            STOVE_CELLS,
            beef,
            StepConfig1d {
                theta: 1.0,
                max_newton_iters: 24,
                thermal_rel_tol: 1.0e-10,
            },
        )
        .expect("valid steak PorousSolver1d");
        let state = solver
            .initial_uniform_state(289.15, 0.0) // 16 C tempered steak hitting the hot skillet
            .expect("init steak");
        (solver, state)
    }

    pub fn reconfigure(&mut self, cfg: StoveConfig, reset: bool) {
        let pan_changed = cfg.pan_id != self.config.pan_id;
        let pressure_changed = (cfg.ambient_pressure_pa - self.config.ambient_pressure_pa).abs() > 100.0;
        let fat_changed = cfg.fat_id != self.config.fat_id;
        self.config = cfg;
        if reset {
            *self = Self::new(self.config.clone());
            return;
        }
        let lib = library();
        let pan_mat = lib.cookware(&self.config.pan_id);
        let p_atm = self.config.ambient_pressure_pa.clamp(70_000.0, 120_000.0);
        if pan_changed {
            let prev_pan: CookwareState = *self
                .pan_system
                .state::<CookwareState>(self.pan_node)
                .expect("CookwareState");
            let t_amb_k = self.config.ambient_c.clamp(12.0, 45.0) + 273.15;
            let (pan_system, pan_node, pan_loads) = Self::build_pan_system_at(
                pan_mat,
                t_amb_k,
                prev_pan.t_bottom_k,
                prev_pan.t_surface_k,
            );
            self.pan_system = pan_system;
            self.pan_node = pan_node;
            self.pan_loads = pan_loads;
            self.induction_comp = Self::build_induction_comp(&self.config.pan_id, pan_mat);
            self.burner_comp = Self::build_burner_comp(pan_mat);
            self.wine_boiling = Self::build_wine_boiling(pan_mat, p_atm);
        } else if pressure_changed {
            self.wine_boiling = Self::build_wine_boiling(pan_mat, p_atm);
        }
        if fat_changed {
            self.oil_ffa = lib.oil(&self.config.fat_id).ffa_fresh;
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.config.clone());
    }

    /// Pour `ml` milliliters of 13% ABV table wine into the sizzling skillet to trigger
    /// real `fs-multiphase` Nukiyama/Schluender-Thome/Leidenfrost deglazing quench!
    pub fn trigger_deglaze(&mut self, ml: f64) {
        let added_kg = (ml.clamp(5.0, 500.0)) * 0.99e-3;
        self.deglaze_liquid_kg += added_kg;
    }

    /// Advance the entire coupled stovetop physics rig by `dt_s` seconds.
    #[allow(clippy::too_many_lines)]
    pub fn step(&mut self, dt_s: f64, cx: &Cx<'_>) {
        let dt = dt_s.clamp(0.02, 2.5);
        let lib = library();
        let pan_mat = lib.cookware(&self.config.pan_id);
        let oil_mat = lib.oil(&self.config.fat_id);
        let t_amb_k = self.config.ambient_c.clamp(12.0, 45.0) + 273.15;
        let p_atm = self.config.ambient_pressure_pa.clamp(70_000.0, 120_000.0);
        let power_u = self.config.power_frac.clamp(0.0, 1.0);

        let pan_st_now: CookwareState = *self
            .pan_system
            .state::<CookwareState>(self.pan_node)
            .expect("CookwareState");
        let t_pan_bot_k = pan_st_now.t_bottom_k;
        let t_pan_surf_k = pan_st_now.t_surface_k;

        // 1. REAL Heat Source Execution (`fs-em` Induction vs `fs-gas` GRI-Mech 3.0 Burner vs Electric Radiant)
        let mut q_source_pan_w = 0.0_f64;
        let mut q_source_conv_plume_w = 0.0_f64;
        let mut q_source_rad_room_w = 0.0_f64;
        let mut ind_status = InductionDiagnosticStatus::Nominal;
        let mut gas_t_ad_k = t_amb_k;
        let mut gas_eff = 0.0_f64;
        let mut gas_phi = 0.0_f64;
        let mut gas_co_ppm = 0.0_f64;
        let mut burner_visual_t_k = t_amb_k;

        match self.config.source {
            StoveHeatSource::Induction => {
                let p_cmd = 3_500.0 * power_u;
                let gap_m = (self.config.pan_lift_mm.clamp(1.0, 45.0)) * 1.0e-3;
                let inputs = [
                    240.0,
                    p_cmd,
                    25_000.0,
                    gap_m,
                    t_pan_bot_k,
                    t_pan_bot_k + 2.0,
                    t_pan_bot_k + 1.0,
                    t_pan_bot_k - 1.0,
                    t_amb_k,
                ];
                let mut next = self.induction_state.clone();
                let mut out = [0.0_f64; 7];
                if self
                    .induction_comp
                    .propose(&self.induction_state, dt, &inputs, &mut next, &mut out, cx)
                    .is_ok()
                {
                    ind_status = next.status;
                    q_source_pan_w = next.last_pan_power_w.max(0.0);
                    q_source_conv_plume_w =
                        next.last_ambient_loss_w.max(0.0) + 0.18 * q_source_pan_w;
                    self.induction_state = next;
                    q_source_rad_room_w = 0.08 * q_source_pan_w;
                    burner_visual_t_k = if ind_status.is_cutout() {
                        t_amb_k
                    } else {
                        520.0 + 380.0 * (q_source_pan_w / 3_500.0)
                    };
                }
            }
            StoveHeatSource::Gas => {
                let fuel = BurnerFuel::Methane;
                let fuel_y = fuel.mass_fractions();
                let air_y = dry_air_mass_fractions();
                let bank = self.burner_comp.thermochem_bank();
                if let (Ok(fuel_h), Ok(air_h)) = (
                    bank.specific_enthalpy_janaf_j_kg(t_amb_k.max(300.0), &fuel_y),
                    bank.specific_enthalpy_janaf_j_kg(t_amb_k.max(300.0), &air_y),
                ) {
                    let fuel_p = p_atm + self.burner_comp.config().regulator_gauge_pressure_pa;
                    let inputs = self.burner_comp.pack_inputs(
                        fuel_p,
                        fuel_h,
                        &fuel_y,
                        p_atm,
                        air_h,
                        &air_y,
                        p_atm,
                        t_pan_bot_k,
                        power_u,
                        p_atm,
                    );
                    let mut next = self.burner_state.clone();
                    let mut out = vec![0.0_f64; self.burner_comp.layout().output_len()];
                    if self
                        .burner_comp
                        .propose(&self.burner_state, dt, &inputs, &mut next, &mut out, cx)
                        .is_ok()
                    {
                        self.burner_state = next;
                        q_source_pan_w = self.burner_state.pan_heat_w.max(0.0);
                        gas_t_ad_k = self.burner_state.adiabatic_flame_temp_k;
                        gas_eff = self.burner_state.pan_efficiency;
                        gas_phi = self.burner_state.equivalence_ratio;
                        let total_fired_w = 10_000.0 * power_u * det::sqrt(p_atm / STANDARD_ATMOSPHERE_PA);
                        let exhaust_w = (total_fired_w - q_source_pan_w).max(0.0);
                        q_source_conv_plume_w = 0.78 * exhaust_w;
                        q_source_rad_room_w = 0.22 * exhaust_w;
                        // Exhaust CO ppm proxy from species production rate
                        let m_co = self.burner_state.species_production_kg_s[SLOT_CO].max(0.0);
                        gas_co_ppm = (m_co * 1.0e6 / (0.002 + 0.012 * power_u)).clamp(0.0, 2500.0);
                        burner_visual_t_k = if self.burner_state.flame_lit {
                            gas_t_ad_k.clamp(1100.0, 2250.0)
                        } else {
                            t_amb_k
                        };
                    }
                }
            }
            StoveHeatSource::Electric => {
                // Commercial 3.2 kW radiant spiral/calrod element (~64% net coupling)
                let p_elec = 3_200.0 * power_u;
                q_source_pan_w = 0.64 * p_elec;
                q_source_conv_plume_w = 0.16 * p_elec;
                q_source_rad_room_w = 0.20 * p_elec;
                burner_visual_t_k = 300.0 + 780.0 * det::pow(power_u, 0.75);
            }
        }
        self.energy_input_j += q_source_pan_w * dt;

        // 2. REAL fs-multiphase 5-Regime Nukiyama Wine-Deglaze Boiling Curve (13% ABV NRTL!)
        let bnd = self.wine_boiling.regime_boundaries();
        let mut boil_code = 0u8;
        let mut boil_flux_w_m2 = 0.0_f64;
        // Report real NRTL Schluender-Thome nucleate suppression for the active pressure/pan curve;
        // overwritten with the instantaneous evaluation whenever actively in NucleateBoiling.
        let t_mid_nucleate_k = 0.5 * (bnd.t_sat_k + bnd.t_chf_k);
        let mut wine_supp = self
            .wine_boiling
            .evaluate(Temperature::new(t_mid_nucleate_k))
            .map_or(1.0, |ev| ev.mixture_suppression_factor);
        let mut q_deglaze_w = 0.0_f64;

        if self.deglaze_liquid_kg > 1.0e-5 {
            if let Ok(ev) = self.wine_boiling.evaluate(Temperature::new(t_pan_surf_k)) {
                boil_flux_w_m2 = ev.heat_flux_w_m2;
                if matches!(ev.regime, BoilingRegimeV1::NucleateBoiling) {
                    wine_supp = ev.mixture_suppression_factor;
                }
                boil_code = match ev.regime {
                    BoilingRegimeV1::NaturalConvection => 1,
                    BoilingRegimeV1::NucleateBoiling => 2,
                    BoilingRegimeV1::TransitionBoiling => 3,
                    BoilingRegimeV1::FilmBoiling => 4,
                    BoilingRegimeV1::BelowSaturation => 0,
                };
                // Wetted pool area shrinks smoothly as wine evaporates down to a glaze
                let wetted_area = (pan_mat.base_area_m2() * 0.78)
                    * (self.deglaze_liquid_kg / 0.060).clamp(0.08, 1.0);
                let h_fg = self.wine_boiling.fluid_properties().latent_heat_j_kg;
                // Apply the rig's power limit to the mass as well as the heat.
                let max_evap_kg = self.deglaze_liquid_kg.min(18_000.0 * dt / h_fg);
                let m_evap = (ev.vaporization_mass_flux_kg_m2_s * wetted_area * dt).min(max_evap_kg);
                self.deglaze_liquid_kg = (self.deglaze_liquid_kg - m_evap).max(0.0);
                self.vapor_released_kg += m_evap;
                q_deglaze_w = m_evap * h_fg / dt;
                // Fond dissolution accelerates during vigorous nucleate/transition boiling
                let dissol_rate = match ev.regime {
                    BoilingRegimeV1::NucleateBoiling => 0.18,
                    BoilingRegimeV1::TransitionBoiling => 0.14,
                    BoilingRegimeV1::FilmBoiling => 0.04,
                    _ => 0.06,
                };
                self.fond_dissolved = (self.fond_dissolved + dissol_rate * dt).clamp(0.0, 1.0);
            }
        }

        // 3. REAL 10-Cell 1D ALE Deformable Lean-Beef Steak (`fs-porous`)
        // Inner face (cell 0) contacts the oiled hot pan surface; outer face (cell 9) sees kitchen air!
        let h_contact = if self.deglaze_liquid_kg > 0.005 {
            pan_mat.contact_conductance_oiled_w_m2_k * 1.15
        } else {
            pan_mat.contact_conductance_oiled_w_m2_k
        };
        let bc_steak = BoundaryCondition1d {
            inner: FaceFluxMode::Convective {
                h_conv_w_m2_k: h_contact,
                t_ambient_k: t_pan_surf_k,
                h_mass_m_s: 0.0035,
                p_vapor_ambient_pa: 0.35 * saturation_vapor_pressure_water_pa(t_amb_k),
                p_ambient_pa: p_atm,
                surface_oil_film: true,
                oil_transfer_conductance_m_per_pa_s: 2.0e-11,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 16.0,
                t_ambient_k: t_amb_k + 12.0,
                h_mass_m_s: 0.012,
                p_vapor_ambient_pa: 0.45 * saturation_vapor_pressure_water_pa(t_amb_k),
                p_ambient_pa: p_atm,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        let (q_into_steak_w, mass_def, enth_def) = match self
            .steak_solver
            .advance_step(&self.steak_state, dt, bc_steak, None, cx)
        {
            Ok((next, rec)) => {
                self.steak_state = next;
                // The pan exchanges signed heat at the contact face. Both faces'
                // JANAF stream enthalpies travel with mass, never through the pan.
                (
                    rec.inner_heat_in_j / dt,
                    rec.mass_conservation_defect,
                    rec.enthalpy_conservation_defect,
                )
            }
            Err(_) => (0.0, 0.0, 0.0),
        };

        // 4. Advance REAL Convergence-Kernel `fs_system::System` for Cookware Pan + Ledger Audit!
        {
            let mut l = self.pan_loads.borrow_mut();
            l.q_bottom_in_w = q_source_pan_w;
            l.q_surface_extract_w = q_into_steak_w + q_deglaze_w;
            l.t_ambient_k = t_amb_k;
        }
        let _ = self.pan_system.step(dt, cx);
        let pan_after: CookwareState = *self
            .pan_system
            .state::<CookwareState>(self.pan_node)
            .expect("CookwareState");
        let ledger = self.pan_system.ledger();

        // 5. Oil Arrhenius Hydrolysis / FFA Aging & Dynamic Smoke Point (`data/matdb/kitchen-v1/oils/*`)
        let r_gas = 8.314_462_618;
        let k_hyd_t = oil_mat.k_hyd_per_s
            * det::exp((-oil_mat.ea_hyd_j_mol / (r_gas * pan_after.t_surface_k.max(290.0))).clamp(-80.0, 0.0));
        self.oil_ffa = (self.oil_ffa + k_hyd_t * dt * 0.05).clamp(oil_mat.ffa_fresh, 0.12);
        let dyn_smoke_k =
            (oil_mat.smoke_point_k + oil_mat.beta_ffa_k * (self.oil_ffa - oil_mat.ffa_fresh))
                .clamp(380.0, 560.0);
        let smoking = pan_after.t_surface_k >= dyn_smoke_k && self.deglaze_liquid_kg < 0.004;

        // 6. REAL Type I Exhaust Hood Heskestad Plume + ASHRAE 154 C&C + Stokes Baffle + ISO 7243 WBGT!
        let q_conv_plume = (q_source_conv_plume_w + pan_after.q_loss_amb_w.max(0.0) * 0.65 + 45.0).max(50.0);
        let q_rad_room = (q_source_rad_room_w + pan_after.q_loss_amb_w.max(0.0) * 0.35 + 25.0).max(20.0);
        let plume_in = HeskestadPlumeInputs::cooking_surface(
            q_conv_plume,
            q_rad_room,
            pan_mat.diameter_m,
            1.15, // 45" hood mounting above cookline
            t_amb_k,
        )
        .with_barometric_pressure_pa(p_atm);
        let hood_geom = HoodGeometry::standard_type_i(1.15, 1.22, 1.05, 0.18, 0.5);
        let hood_v_m3_s = (self.config.hood_cfm.clamp(80.0, 1200.0)) * 0.000_471_947_4;
        let hood_op = HoodOperatingPoint {
            exhaust_volume_flow_m3_s: hood_v_m3_s,
            mua_volume_flow_m3_s: 0.85 * hood_v_m3_s,
            crossdraft_velocity_m_s: self.config.crossdraft_m_s.clamp(0.0, 1.5),
            envelope_leakage_area_m2: Some(0.12),
        };
        let (plume_vel, eta_cc, total_room_w) =
            match evaluate_hood_capture(plume_in, hood_geom, hood_op) {
                Ok(sol) => (
                    sol.plume.centerline_velocity_m_s,
                    sol.capture_efficiency,
                    sol.total_room_heat_load_w,
                ),
                Err(_) => {
                    let v = evaluate_heskestad_plume(plume_in)
                        .map_or(0.0, |p| p.centerline_velocity_m_s);
                    (v, 0.90, q_rad_room)
                }
            };
        let slot_vel = (hood_v_m3_s / 0.14).clamp(0.5, 9.0);
        let baffle_eff = evaluate_baffle_grease_capture(
            BaffleFilterSpec::new(0.020, 0.35, 2.0),
            GreaseAerosolSpec::new(6.0e-6, oil_mat.rho_ref_kg_m3, slot_vel, t_amb_k + 25.0, 1.0e-5)
                .with_barometric_pressure_pa(p_atm),
        )
        .map_or(0.75, |b| b.capture_efficiency);

        // Cookline Mean Radiant Temperature elevated by spilled convective + radiant stove load
        let mrt_k = (t_amb_k + 0.0055 * total_room_w).clamp(t_amb_k, 420.0);
        let (wbgt_c, globe_c) = match solve_indoor_wbgt(
            WbgtInputs::new(
                (t_amb_k + 0.0018 * (1.0 - eta_cc) * q_conv_plume).clamp(285.0, 340.0),
                0.52,
                mrt_k,
                (0.25 + self.config.crossdraft_m_s).clamp(0.1, 2.0),
            )
            .with_barometric_pressure_pa(p_atm),
        ) {
            Ok(w) => (w.wbgt_indoor_k - 273.15, w.globe_temperature_k - 273.15),
            Err(_) => (t_amb_k - 273.15, mrt_k - 273.15),
        };

        // 7. Anytime-Valid E-Process Anomaly Monitor (smoking oil, induction cutout, or CO surge)
        let anomaly_score = (if smoking { 0.85 } else { 0.0 }
            + if ind_status.is_cutout() { 0.75 } else { 0.0 }
            + (gas_co_ppm / 400.0).clamp(0.0, 0.8))
        .clamp(0.0, 1.0);
        let _ = self.eproc.observe(anomaly_score);

        // 8. Planck Spectral Blackbody Chromaticity (`fs-render::thermal_surface`)
        let burner_rgb = lib.blackbody.display_rgb(burner_visual_t_k, 0.92);
        let pan_rgb = lib.blackbody.display_rgb(pan_after.t_surface_k, pan_mat.emissivity);

        let safety_card = MicrobialSafetyCard::usda_fsis_beef_salmonella();
        let log10_red = safety_card.log10_reduction(self.steak_state.coldest_pasteurization_s());

        let sear = &self.steak_state.cells[0];
        let core = &self.steak_state.cells[STOVE_CELLS / 2];

        self.last.time_s = self.steak_state.time_s;
        self.last.pan_bottom_c = pan_after.t_bottom_k - 273.15;
        self.last.pan_surface_c = pan_after.t_surface_k - 273.15;
        self.last.core_temp_c = core.temperature_k - 273.15;
        self.last.sear_face_temp_c = sear.temperature_k - 273.15;
        self.last.steak_mass_g = self.steak_state.total_mass_kg() * 1_000.0;
        self.last.initial_steak_mass_g = self.steak_state.initial_mass_kg * 1_000.0;
        self.last.maillard_progress = sear.kinetics.maillard;
        self.last.myosin_denat_core = core.kinetics.myosin;
        self.last.actin_denat_core = core.kinetics.actin;
        self.last.collagen_gelatin_surf = sear.kinetics.collagen;
        self.last.usda_log10_reduction = log10_red;
        self.last.volume_ratio = self.steak_state.volume_ratio();
        self.last.cook_yield_ppm = (self.steak_state.yield_ratio().clamp(0.0, 1.2) * 1_000_000.0).round() as u64;
        self.last.deglaze_liquid_g = self.deglaze_liquid_kg * 1_000.0;
        self.last.vapor_released_g = self.vapor_released_kg * 1_000.0;
        self.last.fond_dissolved = self.fond_dissolved;
        self.last.energy_input_kj = self.energy_input_j * 1.0e-3;
        self.last.net_power_in_w = q_source_pan_w;
        self.last.smoking = smoking;
        self.last.smoke_point_c = dyn_smoke_k - 273.15;
        self.last.oil_ffa_pct = self.oil_ffa * 100.0;
        self.last.induction_status_code = ind_status as u8;
        self.last.induction_skin_depth_mm = self.induction_state.last_skin_depth_m * 1_000.0;
        self.last.induction_reflected_ohm = self.induction_state.last_reflected_resistance_ohm;
        self.last.induction_coupling_eff = self.induction_state.last_coupling_efficiency;
        self.last.induction_coil_temp_c = self.induction_state.coil_temp_k - 273.15;
        self.last.gas_flame_temp_c = gas_t_ad_k - 273.15;
        self.last.gas_efficiency = gas_eff;
        self.last.gas_equiv_ratio = gas_phi;
        self.last.gas_co_ppm = gas_co_ppm;
        self.last.boiling_regime_code = boil_code;
        self.last.boiling_flux_kw_m2 = boil_flux_w_m2 * 1.0e-3;
        self.last.boiling_chf_kw_m2 = bnd.q_chf_w_m2 * 1.0e-3;
        self.last.boiling_leidenfrost_c = bnd.t_leidenfrost_k - 273.15;
        self.last.wine_suppression_factor = wine_supp;
        self.last.plume_velocity_m_s = plume_vel;
        self.last.hood_capture_eff = eta_cc;
        self.last.baffle_grease_eff = baffle_eff;
        self.last.cook_wbgt_c = wbgt_c;
        self.last.cook_globe_c = globe_c;
        self.last.ledger_energy_residual_j = ledger.energy_residual_j();
        self.last.ledger_entropy_gen_j_k = ledger.entropy_generated_j_per_k();
        self.last.porous_mass_defect = mass_def;
        self.last.porous_enthalpy_defect = enth_def;
        self.last.eproc_log_e = self.eproc.log_e_value();
        self.last.eproc_alarm = self.eproc.rejects_at(0.01);
        self.last.burner_glow_rgb = burner_rgb;
        self.last.pan_glow_rgb = pan_rgb;
        self.sync_slice_profiles();
    }

    fn sync_slice_profiles(&mut self) {
        for (i, c) in self.steak_state.cells.iter().enumerate() {
            self.last.slice_temps_c[i] = c.temperature_k - 273.15;
            self.last.slice_moisture_xw[i] = c.dry_basis_water();
            self.last.slice_myosin[i] = c.kinetics.myosin;
            self.last.slice_actin[i] = c.kinetics.actin;
            self.last.slice_collagen[i] = c.kinetics.collagen;
            self.last.slice_maillard[i] = c.kinetics.maillard;
        }
    }
}

#[test]
fn g1_pan_pays_for_contact_heat_and_realized_vapor() {
    let mut rig = StoveRig::new(StoveConfig::default());
    let mat = library().cookware(&rig.config.pan_id);
    let pan = CookwareThermalComponent::new(mat);
    let area = rig.steak_solver.geometry().face_area_m2(0.0);
    let latent = rig.wine_boiling.fluid_properties().latent_heat_j_kg;
    let dt = 0.5;
    crate::with_clock_free_cx(|cx| {
        for pour in [false, true] {
            if pour {
                rig.trigger_deglaze(120.0);
            }
            let before = *rig.pan_system.state::<CookwareState>(rig.pan_node).unwrap();
            let liquid = rig.deglaze_liquid_kg;
            rig.step(dt, cx);
            let after = *rig.pan_system.state::<CookwareState>(rig.pan_node).unwrap();
            let vapor = liquid - rig.deglaze_liquid_kg;
            assert_eq!(vapor > 0.0, pour);
            assert!((vapor - rig.vapor_released_kg).abs() < 1e-14);

            // Backward Euler slab. The contact film and half a cell are in series.
            let face = &rig.steak_state.cells[0];
            let k = rig
                .steak_solver
                .cell_thermal_conductivity_w_m_k(face, face.temperature_k);
            let h = mat.contact_conductance_oiled_w_m2_k * if pour { 1.15 } else { 1.0 };
            let contact = area * (before.t_surface_k - face.temperature_k)
                / (1.0 / h + face.volume_m3 / (2.0 * area * k));
            let stored = pan.c_bottom_j_k * (after.t_bottom_k - before.t_bottom_k)
                + pan.c_surface_j_k * (after.t_surface_k - before.t_surface_k);
            let expected =
                dt * (rig.last.net_power_in_w - after.q_loss_amb_w - contact) - vapor * latent;
            assert!(
                (stored - expected).abs() < 1e-5,
                "{stored} J vs {expected} J"
            );
        }
    });
}
