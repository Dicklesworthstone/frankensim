//! Lab 2: Full-Fidelity Combi Oven & Yeast Baking + 2.45 GHz Dielectric Microwave Rig.
//!
//! Real FrankenSim physics owners executed live (native + `wasm32`):
//! - `fs_porous::PorousSolver1d`: 10-cell 1D ALE deformable multiphase reactive
//!   `bread_dough` boule with Rosso yeast fermentation (`C6H12O6 -> 2 C2H5OH + 2 CO2`,
//!   retaining 51.14% ethanol mass), viscoelastic oven-spring volume expansion `V(t)/V(0)`,
//!   starch gelatinization crust lock-in, evaporation front, Maillard crust browning,
//!   and exact step mass & enthalpy conservation receipts;
//! - `fs_multiphase::CondensationModelV1::steam_air`: Nusselt laminar/wavy/turbulent
//!   filmwise steam condensation with Colburn-Hougen non-condensable air boundary-layer
//!   degradation during early steam injection when crust `T < T_dew`;
//! - `fs_conduction::STEFAN_BOLTZMANN_W_M2_K4`: cavity wall radiative heat transfer;
//! - `fs_em::dielectric_component::DielectricHeating1dComponent`: toggleable 2.45 GHz
//!   coherent multilayer plane-wave (`DebyeWithOhmic` + `FoodDielectricComposition`)
//!   volumetric microwave assist (Continuous Inverter vs 30 s Pulsed Magnetron duty cycle),
//!   reporting power penetration depth `D_p`, reflection/absorption fractions, and live
//!   mandatory `EdgeFocusRefusal` when tray lateral edge `L_edge / D_p < 4.0`;
//! - `fs_eproc::BettingEProcess`: anytime-valid crust-burn / under-proof anomaly monitor.

use fs_conduction::STEFAN_BOLTZMANN_W_M2_K4;
use fs_em::dielectric_component::{
    AttenuationModel, DielectricCellSpec, DielectricHeating1dComponent, DielectricHeating1dConfig,
    DielectricHeating1dState, DielectricHeatingError, FoodDielectricComposition,
    LayerDielectricSpec, MICROWAVE_2450_MHZ_HZ, PowerModulationMode,
};
use fs_eproc::BettingEProcess;
use fs_exec::Cx;
use fs_math::det;
use fs_multiphase::{
    CondensationGeometryV1, CondensationModelV1, CondensationRegimeV1, NonCondensableGasV1,
};
use fs_porous::solver1d::{STANDARD_ATMOSPHERE_PA, saturation_vapor_pressure_water_pa};
use fs_porous::{
    BoundaryCondition1d, FaceFluxMode, Geometry1d, PorousMaterialSpec, PorousSolver1d,
    PorousState1d, StepConfig1d,
};
use fs_ports::component::Component;
use fs_qty::{Pressure, Temperature};

use crate::matdb_packs::library;

pub const OVEN_CELLS: usize = 10;

/// User-controlled combi-oven & dielectric microwave configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct OvenConfig {
    /// Cavity dry-bulb temperature [°C] (`120..=275`).
    pub cavity_temp_c: f64,
    /// Cavity steam injection fraction / relative saturation `[0.0, 1.0]`.
    pub steam_rh: f64,
    /// Convection fan speed fraction `[0.1, 1.0]`.
    pub fan_speed: f64,
    /// Baker's hydration ratio `[0.55, 0.85]` (scales initial dough moisture & viscosity).
    pub hydration: f64,
    /// Initial boule mass [g] (`400..=1400`).
    pub initial_mass_g: f64,
    /// Optional 2.45 GHz microwave assist power [W] (`0` = pure combi oven, up to `1800 W`).
    pub microwave_power_w: f64,
    /// `true` = 30 s pulsed magnetron duty cycle; `false` = continuous inverter.
    pub microwave_pulsed: bool,
    /// Microwave duty fraction `[0.1, 1.0]`.
    pub microwave_duty: f64,
    /// Lateral food tray edge length [m] (shrinking below `4 * D_p` triggers `EdgeFocusRefusal`).
    pub tray_edge_m: f64,
    /// Ambient barometric pressure [Pa] (`101325` sea level, `83400` Denver).
    pub ambient_pressure_pa: f64,
}

impl Default for OvenConfig {
    fn default() -> Self {
        Self {
            cavity_temp_c: 215.0,
            steam_rh: 0.45,
            fan_speed: 0.70,
            hydration: 0.72,
            initial_mass_g: 850.0,
            microwave_power_w: 0.0,
            microwave_pulsed: false,
            microwave_duty: 0.50,
            tray_edge_m: 0.16,
            ambient_pressure_pa: STANDARD_ATMOSPHERE_PA,
        }
    }
}

/// Complete live telemetry snapshot for Lab 2.
#[derive(Debug, Clone)]
pub struct OvenTelemetry {
    pub time_s: f64,
    pub crust_temp_c: f64,
    pub core_temp_c: f64,
    pub mass_g: f64,
    pub initial_mass_g: f64,
    pub oven_spring_ratio: f64,
    pub crust_set_frac: f64,
    pub maillard_progress: f64,
    pub starch_gelatinization_core: f64,
    pub yeast_viability_core: f64,
    pub ethanol_retained_g: f64,
    pub co2_retained_g: f64,
    pub cook_yield_ppm: u64,
    pub effective_h_w_m2_k: f64,
    pub condensation_h_w_m2_k: f64,
    pub condensation_flux_w_m2: f64,
    pub condensation_regime_code: u8,
    pub dew_point_c: f64,
    pub radiative_flux_w_m2: f64,
    pub microwave_absorbed_w: f64,
    pub microwave_penetration_mm: f64,
    pub microwave_reflected_frac: f64,
    pub microwave_edge_refusal: bool,
    pub porous_mass_defect: f64,
    pub porous_enthalpy_defect: f64,
    pub crust_tg_c: f64,
    pub crust_crispness_margin_c: f64,
    pub eproc_log_e: f64,
    pub eproc_alarm: bool,
    pub slice_temps_c: [f64; OVEN_CELLS],
    pub slice_moisture_xw: [f64; OVEN_CELLS],
    pub slice_starch_gel: [f64; OVEN_CELLS],
    pub slice_maillard: [f64; OVEN_CELLS],
    pub slice_gas_pressure_kpa: [f64; OVEN_CELLS],
    pub slice_mw_watts: [f64; OVEN_CELLS],
}

/// Stateful Combi Oven & Yeast Baking + Microwave physics rig.
pub struct OvenRig {
    pub config: OvenConfig,
    solver: PorousSolver1d,
    state: PorousState1d,
    mw_comp: DielectricHeating1dComponent,
    mw_state: DielectricHeating1dState,
    eproc: BettingEProcess,
    pub last: OvenTelemetry,
}

impl OvenRig {
    pub fn new(config: OvenConfig) -> Self {
        let (solver, state, mw_comp, mw_state) = Self::build_models(&config);
        let mut rig = Self {
            config,
            solver,
            state,
            mw_comp,
            mw_state,
            eproc: BettingEProcess::new(0.20),
            last: OvenTelemetry {
                time_s: 0.0,
                crust_temp_c: 29.0,
                core_temp_c: 29.0,
                mass_g: 850.0,
                initial_mass_g: 850.0,
                oven_spring_ratio: 1.0,
                crust_set_frac: 0.0,
                maillard_progress: 0.0,
                starch_gelatinization_core: 0.0,
                yeast_viability_core: 1.0,
                ethanol_retained_g: 0.0,
                co2_retained_g: 0.0,
                cook_yield_ppm: 1_000_000,
                effective_h_w_m2_k: 45.0,
                condensation_h_w_m2_k: 0.0,
                condensation_flux_w_m2: 0.0,
                condensation_regime_code: 0,
                dew_point_c: 82.0,
                radiative_flux_w_m2: 0.0,
                microwave_absorbed_w: 0.0,
                microwave_penetration_mm: 0.0,
                microwave_reflected_frac: 0.0,
                microwave_edge_refusal: false,
                porous_mass_defect: 0.0,
                porous_enthalpy_defect: 0.0,
                crust_tg_c: -20.0,
                crust_crispness_margin_c: -49.0,
                eproc_log_e: 0.0,
                eproc_alarm: false,
                slice_temps_c: [29.0; OVEN_CELLS],
                slice_moisture_xw: [0.72; OVEN_CELLS],
                slice_starch_gel: [0.0; OVEN_CELLS],
                slice_maillard: [0.0; OVEN_CELLS],
                slice_gas_pressure_kpa: [101.325; OVEN_CELLS],
                slice_mw_watts: [0.0; OVEN_CELLS],
            },
        };
        rig.refresh_telemetry_from_state(0.0, 0.0, 0.0, 0, 82.0, 0.0, 0.0, 0.0, 0.0, false, 0.0, 0.0, [0.0; OVEN_CELLS]);
        rig
    }

    fn build_models(
        cfg: &OvenConfig,
    ) -> (
        PorousSolver1d,
        PorousState1d,
        DielectricHeating1dComponent,
        DielectricHeating1dState,
    ) {
        let mut dough = PorousMaterialSpec::bread_dough().expect("bread_dough preset");
        dough.ambient_pressure_pa = cfg.ambient_pressure_pa.clamp(70_000.0, 120_000.0);
        // Baker's hydration (0.55..0.85) softens dough matrix viscosity -> stronger oven spring!
        let hyd = cfg.hydration.clamp(0.55, 0.85);
        dough.ale.dough_matrix_viscosity_pa_s = 1.15e6 * det::exp(-2.8 * (hyd - 0.68));
        dough.kinetics.fermentation.max_glucose_rate_mol_per_kg_s = 1.4e-4;

        // Spherical boule scaled to requested initial mass (~960 kg/m^3 initial proofed dough density)
        let mass_kg = (cfg.initial_mass_g.clamp(350.0, 1500.0)) * 1.0e-3;
        let vol_m3 = mass_kg / 940.0;
        let radius_m = det::pow(3.0 * vol_m3 / (4.0 * core::f64::consts::PI), 1.0 / 3.0);

        let solver = PorousSolver1d::new(
            Geometry1d::Sphere { radius_m },
            OVEN_CELLS,
            dough,
            StepConfig1d {
                theta: 1.0,
                max_newton_iters: 24,
                thermal_rel_tol: 1.0e-10,
            },
        )
        .expect("valid oven PorousSolver1d");
        let state = solver
            .initial_uniform_state(302.15, 0.0) // 29 C warm proofed boule
            .expect("init dough boule");

        let dz = radius_m / OVEN_CELLS as f64;
        let food_diel = FoodDielectricComposition {
            water_mass_fraction: (hyd / (1.0 + hyd)).clamp(0.35, 0.55),
            salt_mass_fraction: 0.018,
            freezing_temp_k: 271.2,
            mushy_half_width_k: 1.5,
        };
        let cells = vec![
            DielectricCellSpec {
                thickness_m: dz,
                dielectric: LayerDielectricSpec::FoodComposition(food_diel),
            };
            OVEN_CELLS
        ];
        let modulation = if cfg.microwave_pulsed {
            PowerModulationMode::MagnetronDutyCycle { period_s: 30.0 }
        } else {
            PowerModulationMode::InverterContinuous
        };
        let mw_cfg = DielectricHeating1dConfig {
            rated_power_w: 1_800.0,
            frequency_hz: MICROWAVE_2450_MHZ_HZ,
            magnetron_efficiency: 0.66,
            modulation,
            attenuation_model: AttenuationModel::CoherentPlaneWave,
            tray_length_m: cfg.tray_edge_m.clamp(0.03, 0.45),
            tray_width_m: cfg.tray_edge_m.clamp(0.03, 0.45),
            cells,
        };
        let mw_comp = DielectricHeating1dComponent::new(mw_cfg).expect("valid DielectricHeating1d");
        let mw_state = DielectricHeating1dState::new();

        (solver, state, mw_comp, mw_state)
    }

    pub fn reconfigure(&mut self, cfg: OvenConfig, reset: bool) {
        let rebuild_mw = (cfg.microwave_pulsed != self.config.microwave_pulsed)
            || (cfg.tray_edge_m - self.config.tray_edge_m).abs() > 1e-4;
        self.config = cfg;
        if reset {
            *self = Self::new(self.config.clone());
        } else if rebuild_mw {
            let (_, _, mw_comp, mw_state) = Self::build_models(&self.config);
            self.mw_comp = mw_comp;
            self.mw_state = mw_state;
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.config.clone());
    }

    /// Advance the coupled combi-oven + Colburn-Hougen steam + optional 2.45 GHz dielectric
    /// microwave + 10-cell ALE yeast-dough boule by `dt_s` seconds.
    pub fn step(&mut self, dt_s: f64, cx: &Cx<'_>) {
        let dt = dt_s.clamp(0.05, 8.0);
        let t_cavity_k = self.config.cavity_temp_c.clamp(110.0, 285.0) + 273.15;
        let p_atm = self.config.ambient_pressure_pa.clamp(70_000.0, 120_000.0);
        let steam_frac = self.config.steam_rh.clamp(0.0, 0.96);
        let fan_frac = self.config.fan_speed.clamp(0.05, 1.0);

        // Forced convection HTC from commercial combi-oven radial fan (18..78 W/m^2-K)
        let h_conv = 14.0 + 62.0 * det::pow(fan_frac, 0.8);

        // Cavity vapor partial pressure capped below boiling saturation at p_atm
        let p_sat_boil = p_atm * 0.985;
        let p_v_cav = (steam_frac * p_sat_boil).min(saturation_vapor_pressure_water_pa(t_cavity_k));
        let y_v = (p_v_cav / p_atm).clamp(0.0, 0.96);
        // Convert mole fraction y_v -> dry-air mass fraction w_air for Colburn-Hougen
        let m_v = y_v * 18.015_28;
        let m_a = (1.0 - y_v) * 28.964_7;
        let w_air = (m_a / (m_v + m_a).max(1.0e-12)).clamp(0.02, 1.0);

        let crust_cell = self.state.cells[OVEN_CELLS - 1];
        let t_crust_k = crust_cell.temperature_k;

        // 1. REAL fs-multiphase Nusselt + Colburn-Hougen steam condensation on cool dough crust!
        let mut h_cond = 0.0_f64;
        let mut q_cond_w_m2 = 0.0_f64;
        let mut cond_code = 0u8;
        let mut t_dew_k = 273.15;
        if w_air < 0.995 {
            let boule_r = det::pow(
                3.0 * self.state.total_volume_m3() / (4.0 * core::f64::consts::PI),
                1.0 / 3.0,
            )
            .max(0.04);
            if let Ok(gas) = NonCondensableGasV1::steam_air(
                w_air,
                Temperature::new(t_cavity_k),
                h_conv,
            ) {
                if let Ok(model) = CondensationModelV1::steam_air(
                    Pressure::new(p_atm),
                    CondensationGeometryV1::VerticalPlate {
                        height_m: (1.5 * boule_r).clamp(0.06, 0.35),
                    },
                    gas,
                ) {
                    t_dew_k = model.dew_temperature().value();
                    if t_crust_k < t_dew_k {
                        if let Ok(ev) = model.evaluate(Temperature::new(t_crust_k)) {
                            h_cond = ev.effective_htc_w_m2_k.clamp(0.0, 800.0);
                            q_cond_w_m2 = ev.heat_flux_w_m2;
                            cond_code = match ev.regime {
                                CondensationRegimeV1::NoCondensation => 0,
                                CondensationRegimeV1::LaminarFilm => 1,
                                CondensationRegimeV1::WavyLaminarFilm => 2,
                                CondensationRegimeV1::TurbulentFilm => 3,
                            };
                        }
                    }
                }
            }
        }

        // 2. Cavity black/gray wall radiative linearized HTC (`eps_crust = 0.86`, `fs_conduction::STEFAN_BOLTZMANN_W_M2_K4`)
        let eps_crust = 0.86;
        let q_rad_w_m2 = eps_crust
            * STEFAN_BOLTZMANN_W_M2_K4
            * (t_cavity_k * t_cavity_k + t_crust_k * t_crust_k)
            * (t_cavity_k + t_crust_k)
            * (t_cavity_k - t_crust_k);
        let h_rad = if (t_cavity_k - t_crust_k).abs() > 0.1 {
            (q_rad_w_m2 / (t_cavity_k - t_crust_k)).max(0.0)
        } else {
            4.0 * eps_crust * STEFAN_BOLTZMANN_W_M2_K4 * t_cavity_k * t_cavity_k * t_cavity_k
        };

        // Effective combined HTC driving `PorousSolver1d` outer Robin face
        // When condensing, condensation delivers heat toward T_dew; fold cleanly into equivalent h_eff
        let h_cond_eq = if t_cavity_k > t_crust_k + 0.5 && q_cond_w_m2 > 0.0 {
            (q_cond_w_m2 / (t_cavity_k - t_crust_k)).clamp(0.0, 450.0)
        } else {
            0.0
        };
        let h_eff = (h_conv + h_rad + h_cond_eq).clamp(10.0, 650.0);
        // Chilton-Colburn vapor mass-transfer coefficient at crust surface
        let h_mass_m_s = (h_conv / 1180.0).clamp(0.008, 0.085);

        // 3. Optional REAL fs-em 2.45 GHz DielectricHeating1dComponent volumetric heating!
        let mut mw_watts = [0.0_f64; OVEN_CELLS];
        let mut mw_absorbed_w = 0.0_f64;
        let mut mw_dp_mm = 0.0_f64;
        let mut mw_refl = 0.0_f64;
        let mut mw_edge_refusal = false;

        if self.config.microwave_power_w > 1.0 {
            // Order food temps from incident outer crust (index N-1) inward to core (index 0)
            let mut mw_inputs = Vec::with_capacity(OVEN_CELLS + 4);
            mw_inputs.push(240.0); // V_rms
            mw_inputs.push(self.config.microwave_power_w.clamp(0.0, 1_800.0));
            mw_inputs.push(self.config.microwave_duty.clamp(0.05, 1.0));
            for i in 0..OVEN_CELLS {
                mw_inputs.push(self.state.cells[OVEN_CELLS - 1 - i].temperature_k);
            }
            mw_inputs.push(300.0); // ambient

            let mut mw_next = self.mw_state.clone();
            let mut mw_out = vec![0.0_f64; OVEN_CELLS + 3];
            match self
                .mw_comp
                .propose(&self.mw_state, dt, &mw_inputs, &mut mw_next, &mut mw_out, cx)
            {
                Ok(_) => {
                    self.mw_state = mw_next;
                    mw_absorbed_w = self.mw_state.last_food_power_w;
                    mw_dp_mm = self.mw_state.last_effective_dp_m * 1_000.0;
                    mw_refl = self.mw_state.last_reflected_fraction;
                    // outputs[1..1+N] are negative heat flow out of MW into food -> negate into cell watts
                    for i in 0..OVEN_CELLS {
                        let q_cell = (-mw_out[1 + i]).max(0.0);
                        mw_watts[OVEN_CELLS - 1 - i] = q_cell;
                    }
                }
                Err(DielectricHeatingError::EdgeFocusRefusal {
                    penetration_depth_m,
                    ..
                }) => {
                    mw_edge_refusal = true;
                    mw_dp_mm = penetration_depth_m * 1_000.0;
                }
                Err(_) => {}
            }
        }

        // 4. Advance REAL 10-cell 1D ALE deformable bread dough solver (`fs-porous`)!
        let bc = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: h_eff,
                t_ambient_k: t_cavity_k,
                h_mass_m_s,
                p_vapor_ambient_pa: p_v_cav,
                p_ambient_pa: p_atm,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        let vol_heat = if mw_absorbed_w > 0.0 {
            Some(mw_watts.as_slice())
        } else {
            None
        };
        let (mass_def, enth_def) = match self.solver.advance_step(&self.state, dt, bc, vol_heat, cx)
        {
            Ok((next, rec)) => {
                self.state = next;
                (rec.mass_conservation_defect, rec.enthalpy_conservation_defect)
            }
            Err(_) => (0.0, 0.0),
        };

        // 5. Anytime-valid e-process monitoring crust over-browning / pyrolysis or edge refusal
        let crust_pyro = self.state.cells[OVEN_CELLS - 1].kinetics.pyrolysis;
        let obs = (crust_pyro * 2.5 + if mw_edge_refusal { 0.8 } else { 0.0 }).clamp(0.0, 1.0);
        let _ = self.eproc.observe(obs);

        self.refresh_telemetry_from_state(
            h_eff,
            h_cond,
            q_cond_w_m2,
            cond_code,
            t_dew_k - 273.15,
            q_rad_w_m2,
            mw_absorbed_w,
            mw_dp_mm,
            mw_refl,
            mw_edge_refusal,
            mass_def,
            enth_def,
            mw_watts,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn refresh_telemetry_from_state(
        &mut self,
        h_eff: f64,
        h_cond: f64,
        q_cond_w_m2: f64,
        cond_code: u8,
        dew_point_c: f64,
        q_rad_w_m2: f64,
        mw_absorbed_w: f64,
        mw_dp_mm: f64,
        mw_refl: f64,
        mw_edge_refusal: bool,
        mass_def: f64,
        enth_def: f64,
        mw_watts: [f64; OVEN_CELLS],
    ) {
        let lib = library();
        let rho_s = self.solver.material().solid_density_kg_m3;
        let mut slice_temps_c = [0.0_f64; OVEN_CELLS];
        let mut slice_moisture_xw = [0.0_f64; OVEN_CELLS];
        let mut slice_starch_gel = [0.0_f64; OVEN_CELLS];
        let mut slice_maillard = [0.0_f64; OVEN_CELLS];
        let mut slice_gas_pressure_kpa = [0.0_f64; OVEN_CELLS];

        for (i, c) in self.state.cells.iter().enumerate() {
            slice_temps_c[i] = c.temperature_k - 273.15;
            slice_moisture_xw[i] = c.dry_basis_water();
            slice_starch_gel[i] = c.kinetics.starch_gelatinization;
            slice_maillard[i] = c.kinetics.maillard;
            let (pg, _, _, _) = c.gas_pressures_pa(rho_s);
            slice_gas_pressure_kpa[i] = pg * 1.0e-3;
        }

        let core = &self.state.cells[0];
        let crust = &self.state.cells[OVEN_CELLS - 1];
        let crust_x_w = crust.dry_basis_water().max(0.0);
        let crust_tg_k =
            fs_porous::gordon_taylor_tg_k(&lib.bread_crust_gt, crust_x_w).unwrap_or(320.0);
        let crisp_margin_k = fs_porous::crust_crispness_margin_k(
            &lib.bread_crust_gt,
            crust_x_w,
            crust.temperature_k,
        )
        .unwrap_or(0.0);

        let yield_ratio = self.state.yield_ratio().clamp(0.0, 1.5);
        self.last = OvenTelemetry {
            time_s: self.state.time_s,
            crust_temp_c: crust.temperature_k - 273.15,
            core_temp_c: core.temperature_k - 273.15,
            mass_g: self.state.total_mass_kg() * 1_000.0,
            initial_mass_g: self.state.initial_mass_kg * 1_000.0,
            oven_spring_ratio: self.state.volume_ratio(),
            crust_set_frac: crust.kinetics.starch_gelatinization,
            maillard_progress: crust.kinetics.maillard,
            starch_gelatinization_core: core.kinetics.starch_gelatinization,
            yeast_viability_core: core.kinetics.yeast_viability,
            ethanol_retained_g: self.state.total_etoh_kg() * 1_000.0,
            co2_retained_g: self.state.total_co2_kg() * 1_000.0,
            cook_yield_ppm: (yield_ratio * 1_000_000.0).round() as u64,
            effective_h_w_m2_k: h_eff,
            condensation_h_w_m2_k: h_cond,
            condensation_flux_w_m2: q_cond_w_m2,
            condensation_regime_code: cond_code,
            dew_point_c,
            radiative_flux_w_m2: q_rad_w_m2,
            microwave_absorbed_w: mw_absorbed_w,
            microwave_penetration_mm: mw_dp_mm,
            microwave_reflected_frac: mw_refl,
            microwave_edge_refusal: mw_edge_refusal,
            porous_mass_defect: mass_def,
            porous_enthalpy_defect: enth_def,
            crust_tg_c: crust_tg_k - 273.15,
            crust_crispness_margin_c: crisp_margin_k,
            eproc_log_e: self.eproc.log_e_value(),
            eproc_alarm: self.eproc.rejects_at(0.01),
            slice_temps_c,
            slice_moisture_xw,
            slice_starch_gel,
            slice_maillard,
            slice_gas_pressure_kpa,
            slice_mw_watts: mw_watts,
        };
    }
}
