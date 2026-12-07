//! Composition of the steam turbine simulation on FrankenSim's
//! convergence kernel (`fs_system::SystemBuilder` -> `fs_system::System`).
//!
//! All 12 physics component instances are connected purely through typed `Power`,
//! `Stream` (`water-if97-v1`), `Heat`, and `Signal` connections, stepped atomically via
//! `System::step(dt, &cx)`, and audited every step by `System::ledger()`.

use core::f64::consts::PI;
use std::cell::RefCell;
use std::rc::Rc;

use fs_exec::Cx;
use fs_ports::component::Component;
use fs_system::{NodeId, RouteTemperature, SolveConfig, System, SystemBuilder, heat_sink};

use crate::components::{
    BearingSystemState, CondenserState, GeneratorState, GovernorControlComponent, GovernorState,
    JournalBearingComponent, PlenumState, RotorShaftComponent, RotorShaftState, StageGroupState,
    SteamControlValveComponent, SteamPlenumComponent, SurfaceCondenserComponent,
    SynchronousGeneratorComponent, TH_FRONT_BEARING, TH_LP_HOOD, TH_REAR_BEARING,
    ThermalNetworkState, TurbineCasingThermalComponent, TurbineStageGroupComponent, ValveState,
    stage_flow_scale,
};
use crate::continuum_2d::AxisymmetricContinuum2D;
use crate::geometry::TurbineGeometryCatalog;
use crate::rotordynamics::LateralRotorDynamics;
use crate::stage_meanline::{StageMeanlineReport, TurbineDesignParams, solve_17_stage_meanline};
use crate::steam::{eval_ph, eval_pt, sat_pair_at_p};

/// Polar inertia of the generator field rotor and exciter [kg m^2] (H ~ 2.2 s with the turbine).
pub const GENERATOR_ROTOR_INERTIA_KG_M2: f64 = 2_100.0;

/// Live operator setpoints, boundary conditions, and injectable physical faults shared
/// with the sealed `System` boundary closures.
#[derive(Debug, Clone, Copy)]
pub struct OperatorControls {
    /// Live boiler steam pressure [Pa] (nominal 110 bar = 11.0 MPa; design max 165 bar).
    pub live_steam_p_pa: f64,
    /// Live boiler steam temperature [K] (nominal 525 °C = 798.15 K; design max 565 °C).
    pub live_steam_t_k: f64,
    /// Governor speed reference [rad/s] (nominal 3,000 rpm = 314.159 rad/s).
    pub speed_ref_rad_s: f64,
    /// Load / admission setpoint fraction `[0.0, 1.10]` (nominal 0.78 -> ~50 MW).
    pub load_setpoint: f64,
    /// Controlled 12-bar CHP process extraction valve opening `[0.0, 1.0]` (nominal 0.40).
    pub extraction_demand: f64,
    /// Extraction process header downstream backpressure [Pa] (nominal 10.5 bar = 1.05 MPa).
    pub extraction_header_p_pa: f64,
    /// Condenser cooling-water inlet temperature [K] (nominal 20 °C = 293.15 K).
    pub cw_inlet_temp_k: f64,
    /// Condenser cooling-water pump flow fraction `[0.15, 1.5]` (nominal 1.0).
    pub cw_flow_frac: f64,
    /// Condenser non-condensable air in-leakage mass fraction `[0.0, 0.40]` (nominal 0.0005).
    pub condenser_air_fraction: f64,
    /// Grid tie breaker state (`true` = synchronized to 50 Hz bus; `false` = Load Rejection!).
    pub grid_breaker_closed: bool,
    /// Generator field excitation [pu] (nominal 1.05).
    pub excitation_pu: f64,
    /// Grid electrical frequency [Hz] (nominal 50.0 Hz).
    pub grid_freq_hz: f64,
    /// Lube-oil supply pressure / cooler flow fraction `[0.15, 1.3]` (nominal 1.0).
    pub lube_oil_pressure_frac: f64,
    /// Bearing oil-whip / preload degradation factor `[0.0, 2.5]` (0 = healthy tilting-pad/elliptical).
    pub oil_whip_destabilize: f64,
    /// Rotor mass unbalance [g·mm] (nominal 14,000 g·mm ISO G0.52 precision balance; blade loss up to 350,000 g·mm).
    pub rotor_unbalance_g_mm: f64,
    /// Manual emergency trip button latch.
    pub manual_trip: bool,
    /// Momentary trip reset pulse.
    pub reset_trip_pulse: bool,
    // --- Cached 1-step sampled feedback for actuator/sensor boundaries ---
    pub sampled_omega_rad_s: f64,
    pub sampled_hp_valve_lift: f64,
    pub sampled_ext_valve_lift: f64,
    pub sampled_bearing_max_t_k: f64,
    pub sampled_lp_hood_t_k: f64,
    pub sampled_max_vib_um_pp: f64,
    pub sampled_rub_torque_nm: f64,
    pub sampled_axial_thrust_n: f64,
    /// Peak interior rotor forging thermal-gradient stress [MPa] from the 2-D continuum field.
    pub sampled_rotor_thermal_stress_mpa: f64,
    /// First forward synchronous critical speed [rpm] from the 4-DOF lateral model.
    pub sampled_critical_speed_1_rpm: f64,
    /// Isentropic efficiencies of the HP and IP/LP stage sections, sampled each sub-step from
    /// the 17-stage meanline at the plant's operating point (set when the plant is built).
    pub sampled_eta_hp: f64,
    pub sampled_eta_iplp: f64,
    /// Turbulent convection flow-rate multipliers `stage_flow_scale(m_dot, m_nom)` driving the
    /// star-delta cross-annulus steam-bath conductances in `TurbineCasingThermalComponent`.
    pub sampled_hp_flow_scale: f64,
    pub sampled_iplp_flow_scale: f64,
}

impl Default for OperatorControls {
    fn default() -> Self {
        Self {
            live_steam_p_pa: 11.0e6,        // 110 bar
            live_steam_t_k: 798.15,         // 525 °C
            speed_ref_rad_s: 100.0 * PI,    // 3,000 rpm
            load_setpoint: 0.78,            // ~50 MW condensing/extraction
            extraction_demand: 0.40,        // ~12 bar CHP bleed open 40%
            extraction_header_p_pa: 1.05e6, // 10.5 bar process header
            cw_inlet_temp_k: 293.15,        // 20 °C river/tower water
            cw_flow_frac: 1.0,
            condenser_air_fraction: 0.0005,
            grid_breaker_closed: true,
            excitation_pu: 1.05,
            grid_freq_hz: 50.0,
            lube_oil_pressure_frac: 1.0,
            oil_whip_destabilize: 0.0,
            rotor_unbalance_g_mm: 14_000.0,
            manual_trip: false,
            reset_trip_pulse: false,
            sampled_omega_rad_s: 100.0 * PI,
            sampled_hp_valve_lift: 0.78,
            sampled_ext_valve_lift: 0.40,
            sampled_bearing_max_t_k: 352.0,
            sampled_lp_hood_t_k: 332.0,
            sampled_max_vib_um_pp: 15.0,
            sampled_rub_torque_nm: 0.0,
            sampled_axial_thrust_n: 38_000.0,
            sampled_rotor_thermal_stress_mpa: 0.0,
            sampled_critical_speed_1_rpm: 1_780.0,
            // Not a value: every plant build replaces these with the meanline's own, and a stage
            // section refuses an efficiency outside (0, 1).
            sampled_eta_hp: 0.0,
            sampled_eta_iplp: 0.0,
            sampled_hp_flow_scale: 1.0,
            sampled_iplp_flow_scale: 1.0,
        }
    }
}

/// Node handles into the sealed `fs_system::System` graph for zero-copy state inspection.
#[derive(Debug, Clone, Copy)]
pub struct TurbineNodeIds {
    pub hp_valve: NodeId,
    pub hp_chest: NodeId,
    pub hp_stages: NodeId,
    pub ext_header: NodeId,
    pub ext_valve: NodeId,
    pub ip_lp_stages: NodeId,
    pub condenser: NodeId,
    pub rotor_shaft: NodeId,
    pub bearings: NodeId,
    pub generator: NodeId,
    pub thermal: NodeId,
    pub governor: NodeId,
}

/// Sealed convergence-kernel turbine plant + coupled 4-DOF lateral rotordynamics +
/// 17-stage row-by-row IAPWS-IF97 meanline + 2D axisymmetric `(r, z)` thermal/stress PDE.
pub struct AssembledTurbinePlant {
    pub system: System,
    pub nodes: TurbineNodeIds,
    pub controls: Rc<RefCell<OperatorControls>>,
    pub lateral: LateralRotorDynamics,
    pub design: TurbineDesignParams,
    pub meanline: StageMeanlineReport,
    pub continuum: AxisymmetricContinuum2D,
    pub last_newton_iters: u32,
    pub last_shortenings: u32,
}

impl AssembledTurbinePlant {
    /// Build and seal the complete 12-component `fs_system::System`
    /// using default nominal engineering design parameters.
    pub fn build(geom: &TurbineGeometryCatalog, cold_start: bool) -> Self {
        Self::build_with_design(geom, cold_start, TurbineDesignParams::default())
    }

    /// Build and seal the complete 12-component `fs_system::System`
    /// parameterized by live engineer-editable [`TurbineDesignParams`].
    pub fn build_with_design(
        geom: &TurbineGeometryCatalog,
        cold_start: bool,
        design: TurbineDesignParams,
    ) -> Self {
        let design = design.clamped();
        let mut ctrl = OperatorControls::default();
        if cold_start {
            ctrl.speed_ref_rad_s = 100.0 * PI;
            ctrl.load_setpoint = 0.08;
            ctrl.extraction_demand = 0.0;
            ctrl.grid_breaker_closed = false;
            ctrl.sampled_omega_rad_s = 15.0; // Turning-gear / initial steam roll (~143 rpm)
            ctrl.sampled_hp_valve_lift = 0.08;
            ctrl.sampled_ext_valve_lift = 0.0;
            ctrl.sampled_bearing_max_t_k = 315.0;
            ctrl.sampled_lp_hood_t_k = 302.0;
        }
        let controls = Rc::new(RefCell::new(ctrl));
        let lateral = LateralRotorDynamics::new(geom.rotor_props);
        controls.borrow_mut().sampled_critical_speed_1_rpm = lateral.critical_speeds_rpm[0];
        let (f_front, f_rear) = lateral.static_bearing_loads_n();

        // Initial IF97 states for steam plenums (refined to exact steady state below when warm)
        let live_st = eval_pt(ctrl.live_steam_p_pa, ctrl.live_steam_t_k);
        let mut chest_st = if cold_start {
            eval_ph(0.6e6, live_st.h_j_kg - 250_000.0)
        } else {
            eval_ph(9.6e6, live_st.h_j_kg)
        };
        let mut ext_st = if cold_start {
            eval_ph(0.15e6, chest_st.h_j_kg - 100_000.0)
        } else {
            eval_ph(1.35e6, 3_010_000.0)
        };
        let mut p_cond_init = if cold_start { 12_000.0 } else { 7_500.0 };

        let (mut m_hp_init, m_lp_init) = if cold_start { (4.0, 4.0) } else { (52.0, 44.0) };
        let mut meanline = solve_17_stage_meanline(
            &geom.blade_rows,
            &design,
            chest_st.p_pa,
            chest_st.h_j_kg,
            ext_st.p_pa,
            p_cond_init,
            m_hp_init,
            m_lp_init,
            ctrl.sampled_omega_rad_s,
        );
        let eff0 =
            meanline.section_efficiencies(chest_st.p_pa, chest_st.h_j_kg, m_hp_init, m_lp_init);
        let mut eta_hp_init = eff0
            .hp
            .expect("meanline HP section efficiency at the starting point");
        let mut eta_iplp_init = eff0
            .iplp
            .expect("meanline IP/LP section efficiency at the starting point");

        let omega_init = ctrl.sampled_omega_rad_s;
        // Total shaft polar inertia = exact forged rotor + 17 NURBS blade rows (~515 kg·m²)
        // + 60 MVA 2-pole synchronous generator field rotor & exciter (~2,100 kg·m² -> H ≈ 2.2 s, textbook!).
        let j_total = geom.rotor_props.polar_inertia_kg_m2 + GENERATOR_ROTOR_INERTIA_KG_M2;

        let hp_valve_c = SteamControlValveComponent::new(0.0078, 0.546);
        let hp_chest_c = SteamPlenumComponent::new(0.30);
        let hp_stages_c = TurbineStageGroupComponent::hp_section_with_design(&design);
        let ext_header_c = SteamPlenumComponent::new(0.95);
        let ext_valve_c = SteamControlValveComponent::new(0.024, 0.546);
        let ip_lp_stages_c = TurbineStageGroupComponent::ip_lp_section_with_design(&design);
        // Inner wetted exhaust diffuser hood area is half of the closed two-sided shell surface area.
        let condenser_c =
            SurfaceCondenserComponent::with_hood_area_m2(0.5 * geom.exhaust_diffuser.surface_area_m2);
        let rotor_shaft_c = RotorShaftComponent::new(j_total);
        let bearings_c = JournalBearingComponent::with_design(f_front, f_rear, &design);
        let generator_c = SynchronousGeneratorComponent::new();
        let casing_mass_scale = (design.casing_wall_mm / 95.0).clamp(0.65, 1.65);
        let mut thermal_c = TurbineCasingThermalComponent::new(
            geom.rotor_props.total_mass_kg,
            (geom.outer_hp_ip_casing.mass_props.mass + geom.inner_carrier.mass_props.mass)
                * casing_mass_scale,
            geom.exhaust_diffuser.mass_props.mass,
            &geom.blade_rows,
        );
        thermal_c.hp_ua_wall_w_k = hp_stages_c.ua_wall_w_k;
        thermal_c.iplp_ua_wall_w_k = ip_lp_stages_c.ua_wall_w_k;
        let governor_c = GovernorControlComponent::new();

        let mut hp_valve_init = ValveState::default();
        let mut ext_valve_init = ValveState::default();
        let mut hp_stages_init = StageGroupState::default();
        let mut iplp_stages_init = StageGroupState::default();
        let mut cond_init = CondenserState::at_vacuum_pressure(p_cond_init, 85.0);
        let mut brg_init = bearings_c.initial_state(omega_init);
        let mut th_init = if cold_start {
            TurbineCasingThermalComponent::cold_start_state()
        } else {
            TurbineCasingThermalComponent::warm_nominal_state()
        };
        let mut gen_power_init = if cold_start { 0.0 } else { 48.0e6 };
        let mut hp_fs_init = stage_flow_scale(m_hp_init, hp_stages_c.m_dot_nom_kg_s);
        let mut iplp_fs_init = stage_flow_scale(m_lp_init, ip_lp_stages_c.m_dot_nom_kg_s);
        let mut thrust_init = ctrl.sampled_axial_thrust_n;

        if !cold_start {
            let eq = solve_warm_steady_state(
                geom,
                &design,
                &ctrl,
                live_st,
                &hp_valve_c,
                &hp_stages_c,
                &ext_valve_c,
                &ip_lp_stages_c,
                &condenser_c,
                &bearings_c,
                &thermal_c,
                th_init.temps_k,
                eta_hp_init,
                eta_iplp_init,
            );
            chest_st = eq.chest_st;
            ext_st = eq.ext_st;
            p_cond_init = eq.cond_st.p_cond_pa;
            m_hp_init = eq.hp_st.m_dot_kg_s;
            meanline = eq.meanline;
            eta_hp_init = eq.eta_hp;
            eta_iplp_init = eq.eta_iplp;
            hp_valve_init = eq.hp_valve_st;
            ext_valve_init = eq.ext_valve_st;
            hp_stages_init = eq.hp_st;
            iplp_stages_init = eq.iplp_st;
            cond_init = eq.cond_st;
            brg_init = eq.brg_st;
            th_init = eq.th_st;
            gen_power_init = (eq.hp_st.shaft_power_w + eq.iplp_st.shaft_power_w
                - eq.brg_st.total_heat_w)
                .max(0.0);
            hp_fs_init = eq.hp_flow_scale;
            iplp_fs_init = eq.iplp_flow_scale;
            thrust_init = eq.hp_st.axial_thrust_n + eq.iplp_st.axial_thrust_n;
        }

        {
            let mut c = controls.borrow_mut();
            c.sampled_eta_hp = eta_hp_init;
            c.sampled_eta_iplp = eta_iplp_init;
            c.sampled_hp_flow_scale = hp_fs_init;
            c.sampled_iplp_flow_scale = iplp_fs_init;
            c.sampled_bearing_max_t_k =
                th_init.temps_k[TH_FRONT_BEARING].max(th_init.temps_k[TH_REAR_BEARING]);
            c.sampled_lp_hood_t_k = th_init.temps_k[TH_LP_HOOD];
            c.sampled_axial_thrust_n = thrust_init;
        }

        let gen_init = generator_c.initial_state(omega_init, gen_power_init, ctrl.excitation_pu);
        let gov_init = GovernorControlComponent::initial_state(
            ctrl.sampled_hp_valve_lift,
            ctrl.sampled_ext_valve_lift,
            omega_init,
        );

        let mut b = SystemBuilder::new();
        let hp_valve = b
            .add_with_tangent("hp_valve", hp_valve_c, hp_valve_init)
            .expect("add hp_valve");
        let hp_chest = b
            .add_with_tangent(
                "hp_chest",
                hp_chest_c,
                PlenumState::from_steam_point(chest_st, 0.30),
            )
            .expect("add hp_chest");
        let hp_stages = b
            .add_with_tangent("hp_stages", hp_stages_c, hp_stages_init)
            .expect("add hp_stages");
        let ext_header = b
            .add_with_tangent(
                "ext_header",
                ext_header_c,
                PlenumState::from_steam_point(ext_st, 0.95),
            )
            .expect("add ext_header");
        let ext_valve = b
            .add_with_tangent("ext_valve", ext_valve_c, ext_valve_init)
            .expect("add ext_valve");
        let ip_lp_stages = b
            .add_with_tangent("ip_lp_stages", ip_lp_stages_c, iplp_stages_init)
            .expect("add ip_lp_stages");
        let condenser = b
            .add_with_tangent("condenser", condenser_c, cond_init)
            .expect("add condenser");
        let rotor_shaft = b
            .add_with_tangent(
                "rotor_shaft",
                rotor_shaft_c,
                RotorShaftState {
                    omega_rad_s: omega_init,
                    theta_rad: 0.0,
                    net_torque_nm: 0.0,
                },
            )
            .expect("add rotor_shaft");
        let bearings = b
            .add("bearings", bearings_c, brg_init)
            .expect("add bearings");
        let generator = b
            .add("generator", generator_c, gen_init)
            .expect("add generator");
        let th_hp_eff_guess = thermal_c.hp_effective_wall_k(&th_init.temps_k);
        let th_ip_eff_guess = thermal_c.ip_effective_wall_k(&th_init.temps_k);
        let thermal = b
            .add_with_tangent("thermal", thermal_c, th_init)
            .expect("add thermal");
        let governor = b
            .add("governor", governor_c, gov_init)
            .expect("add governor");

        // --- Port references ---
        let p = |b: &SystemBuilder, n: NodeId, id: &str| b.port(n, id).expect("valid port");
        let hp_v_in = p(&b, hp_valve, "inlet");
        let hp_v_out = p(&b, hp_valve, "outlet");
        let hp_v_lift = p(&b, hp_valve, "lift");
        let chest_st_p = p(&b, hp_chest, "steam");
        let chest_q_p = p(&b, hp_chest, "wall_heat");
        let hp_st_in = p(&b, hp_stages, "inlet");
        let hp_st_out = p(&b, hp_stages, "outlet");
        let hp_st_sh = p(&b, hp_stages, "shaft");
        let hp_st_q = p(&b, hp_stages, "casing_heat");
        let hp_st_eta = p(&b, hp_stages, "eta");
        let ext_st_p = p(&b, ext_header, "steam");
        let ext_q_p = p(&b, ext_header, "wall_heat");
        let ext_v_in = p(&b, ext_valve, "inlet");
        let ext_v_out = p(&b, ext_valve, "outlet");
        let ext_v_lift = p(&b, ext_valve, "lift");
        let iplp_in = p(&b, ip_lp_stages, "inlet");
        let iplp_out = p(&b, ip_lp_stages, "outlet");
        let iplp_sh = p(&b, ip_lp_stages, "shaft");
        let iplp_q = p(&b, ip_lp_stages, "casing_heat");
        let iplp_eta = p(&b, ip_lp_stages, "eta");
        let cond_in = p(&b, condenser, "steam_in");
        let cond_dr = p(&b, condenser, "condensate_out");
        let cond_q = p(&b, condenser, "cooling_heat");
        let cond_hood_q = p(&b, condenser, "hood_heat");
        let cond_ctrl = p(&b, condenser, "controls");
        let shaft_p = p(&b, rotor_shaft, "shaft");
        let brg_sh = p(&b, bearings, "shaft");
        let brg_q = p(&b, bearings, "oil_heat");
        let brg_flt = p(&b, bearings, "faults");
        let gen_sh = p(&b, generator, "shaft");
        let gen_el = p(&b, generator, "grid_elec");
        let gen_q = p(&b, generator, "cooler_heat");
        let gen_ctrl = p(&b, generator, "controls");
        let th_hp_q = p(&b, thermal, "hp_heat");
        let th_iplp_q = p(&b, thermal, "iplp_heat");
        let th_brg_q = p(&b, thermal, "bearing_heat");
        let th_amb_q = p(&b, thermal, "ambient_out");
        let th_lp_hood_q = p(&b, thermal, "lp_hood_heat");
        let th_ctrl = p(&b, thermal, "controls");
        let gov_sense = p(&b, governor, "sense");

        // --- 1. Steam Flowpath Connections (water-if97-v1) ---
        b.common_effort(chest_st_p, &[hp_v_out, hp_st_in])
            .expect("connect hp_chest");
        b.common_effort(ext_st_p, &[hp_st_out, ext_v_in, iplp_in])
            .expect("connect ext_header");
        b.bond(cond_in, iplp_out).expect("connect condenser inlet");

        // --- 2. Common-Flow Mechanical Shaft Junction ---
        b.common_flow(shaft_p, &[hp_st_sh, iplp_sh, brg_sh, gen_sh])
            .expect("connect shaft common_flow");

        // --- 3. Thermal Bonds & External Heat Sink Routes ---
        b.bond(th_hp_q, hp_st_q).expect("bond hp casing heat");
        b.bond(th_iplp_q, iplp_q).expect("bond ip/lp casing heat");
        b.bond(th_brg_q, brg_q).expect("bond bearing oil heat");
        b.bond(th_lp_hood_q, cond_hood_q)
            .expect("bond LP exhaust hood heat");
        b.heat_route(
            th_amb_q,
            &[],
            Some(heat_sink("ambient_and_oil_cooler", 298.15).expect("sink")),
            RouteTemperature::Fixed(298.15),
        )
        .expect("route ambient heat");
        b.heat_route(
            cond_q,
            &[],
            Some(heat_sink("condenser_cooling_water", 293.15).expect("sink")),
            RouteTemperature::Fixed(293.15),
        )
        .expect("route condenser heat");
        b.heat_route(
            gen_q,
            &[],
            Some(heat_sink("generator_cooler", 308.15).expect("sink")),
            RouteTemperature::Fixed(308.15),
        )
        .expect("route generator heat");

        // --- 4. System Boundaries reading shared OperatorControls ---
        {
            let c = Rc::clone(&controls);
            b.boundary(
                hp_v_in,
                Box::new(move |_t0, _dt, vals| {
                    let st_c = c.borrow();
                    let live = eval_pt(st_c.live_steam_p_pa, st_c.live_steam_t_k);
                    vals[0] = live.p_pa;
                    vals[1] = live.h_j_kg;
                    vals[2] = 1.0;
                }),
            )
            .expect("boiler live steam boundary");
        }
        {
            let c = Rc::clone(&controls);
            b.boundary(
                hp_v_lift,
                Box::new(move |_t0, _dt, vals| {
                    vals[0] = c.borrow().sampled_hp_valve_lift;
                }),
            )
            .expect("hp valve lift boundary");
        }
        {
            let c = Rc::clone(&controls);
            b.boundary(
                hp_st_eta,
                Box::new(move |_t0, _dt, vals| {
                    vals[0] = c.borrow().sampled_eta_hp;
                }),
            )
            .expect("hp section efficiency boundary");
        }
        {
            let c = Rc::clone(&controls);
            b.boundary(
                iplp_eta,
                Box::new(move |_t0, _dt, vals| {
                    vals[0] = c.borrow().sampled_eta_iplp;
                }),
            )
            .expect("ip/lp section efficiency boundary");
        }
        {
            let c = Rc::clone(&controls);
            b.boundary(
                ext_v_lift,
                Box::new(move |_t0, _dt, vals| {
                    vals[0] = c.borrow().sampled_ext_valve_lift;
                }),
            )
            .expect("ext valve lift boundary");
        }
        {
            let c = Rc::clone(&controls);
            b.boundary(
                ext_v_out,
                Box::new(move |_t0, _dt, vals| {
                    let p_ext = c.borrow().extraction_header_p_pa.clamp(1.0e5, 6.0e6);
                    vals[0] = p_ext;
                    vals[1] = 2_950_000.0;
                    vals[2] = 1.0;
                }),
            )
            .expect("extraction process header boundary");
        }
        b.boundary(
            cond_dr,
            Box::new(|_t0, _dt, vals| {
                // Hotwell condensate extraction pump sink
                vals[0] = 5_000.0;
                vals[1] = 165_000.0;
                vals[2] = 1.0;
            }),
        )
        .expect("condenser hotwell boundary");
        b.boundary(chest_q_p, Box::new(|_t0, _dt, vals| vals[0] = 0.0))
            .expect("chest adiabatic boundary");
        b.boundary(ext_q_p, Box::new(|_t0, _dt, vals| vals[0] = 0.0))
            .expect("ext header adiabatic boundary");
        b.boundary(gen_el, Box::new(|_t0, _dt, vals| vals[0] = 11_000.0))
            .expect("11 kV grid bus boundary");
        {
            let c = Rc::clone(&controls);
            b.boundary(
                cond_ctrl,
                Box::new(move |_t0, _dt, vals| {
                    let st_c = c.borrow();
                    vals[0] = st_c.cw_inlet_temp_k;
                    vals[1] = st_c.cw_flow_frac;
                    vals[2] = st_c.condenser_air_fraction;
                }),
            )
            .expect("condenser controls boundary");
        }
        {
            let c = Rc::clone(&controls);
            b.boundary(
                brg_flt,
                Box::new(move |_t0, _dt, vals| {
                    let st_c = c.borrow();
                    vals[0] = st_c.lube_oil_pressure_frac;
                    vals[1] = st_c.oil_whip_destabilize;
                    vals[2] = st_c.sampled_rub_torque_nm;
                    vals[3] = st_c.sampled_axial_thrust_n;
                }),
            )
            .expect("bearing faults boundary");
        }
        {
            let c = Rc::clone(&controls);
            b.boundary(
                gen_ctrl,
                Box::new(move |_t0, _dt, vals| {
                    let st_c = c.borrow();
                    vals[0] = if st_c.grid_breaker_closed { 1.0 } else { 0.0 };
                    vals[1] = st_c.excitation_pu;
                    vals[2] = st_c.grid_freq_hz;
                }),
            )
            .expect("generator controls boundary");
        }
        {
            let c = Rc::clone(&controls);
            b.boundary(
                th_ctrl,
                Box::new(move |_t0, _dt, vals| {
                    let st_c = c.borrow();
                    vals[0] = st_c.lube_oil_pressure_frac;
                    vals[1] = st_c.cw_inlet_temp_k;
                    vals[2] = st_c.sampled_hp_flow_scale;
                    vals[3] = st_c.sampled_iplp_flow_scale;
                }),
            )
            .expect("thermal controls boundary");
        }
        {
            let c = Rc::clone(&controls);
            b.boundary(
                gov_sense,
                Box::new(move |_t0, _dt, vals| {
                    let st_c = c.borrow();
                    vals[0] = st_c.sampled_omega_rad_s;
                    vals[1] = st_c.speed_ref_rad_s;
                    vals[2] = st_c.load_setpoint;
                    vals[3] = st_c.extraction_demand;
                    vals[4] = st_c.sampled_bearing_max_t_k;
                    vals[5] = st_c.sampled_lp_hood_t_k;
                    vals[6] = st_c.sampled_max_vib_um_pp;
                    vals[7] = if st_c.manual_trip { 1.0 } else { 0.0 };
                    vals[8] = if st_c.reset_trip_pulse { 1.0 } else { 0.0 };
                    vals[9] = if st_c.grid_breaker_closed { 1.0 } else { 0.0 };
                    vals[10] = st_c.sampled_rotor_thermal_stress_mpa;
                    vals[11] = st_c.sampled_critical_speed_1_rpm;
                }),
            )
            .expect("governor sensor boundary");
        }

        let mut system = b.seal().expect("seal convergence System");
        system.set_config(SolveConfig {
            relative_tolerance: 1.0e-7,
            absolute_tolerance: 1.0e-5,
            max_iterations: 30,
            max_shortenings: 16,
            interface_energy_tolerance: 1.0e-4,
        });

        // Seed positive physical initial guesses for every looped temperature / steam / shaft wire!
        let _ = system.guess(hp_v_out, &[chest_st.p_pa, chest_st.h_j_kg, 1.0]);
        let _ = system.guess(hp_st_in, &[chest_st.p_pa, chest_st.h_j_kg, 1.0]);
        let _ = system.guess(hp_st_out, &[ext_st.p_pa, ext_st.h_j_kg, 1.0]);
        let _ = system.guess(ext_v_in, &[ext_st.p_pa, ext_st.h_j_kg, 1.0]);
        let _ = system.guess(iplp_in, &[ext_st.p_pa, ext_st.h_j_kg, 1.0]);
        let _ = system.guess(iplp_out, &[p_cond_init, 2_570_000.0, 1.0]);
        let _ = system.guess(hp_st_q, &[th_hp_eff_guess]);
        let _ = system.guess(iplp_q, &[th_ip_eff_guess]);
        let _ = system.guess(brg_q, &[0.5 * (th_init.temps_k[5] + th_init.temps_k[6])]);
        let _ = system.guess(cond_hood_q, &[th_init.temps_k[TH_LP_HOOD]]);
        let _ = system.guess(hp_st_sh, &[-omega_init]);
        let _ = system.guess(iplp_sh, &[-omega_init]);
        let _ = system.guess(brg_sh, &[-omega_init]);
        let _ = system.guess(gen_sh, &[-omega_init]);

        let nodes = TurbineNodeIds {
            hp_valve,
            hp_chest,
            hp_stages,
            ext_header,
            ext_valve,
            ip_lp_stages,
            condenser,
            rotor_shaft,
            bearings,
            generator,
            thermal,
            governor,
        };

        let mut continuum = AxisymmetricContinuum2D::new(cold_start, &design);
        if cold_start {
            continuum.step(
                0.02,
                &meanline,
                &design,
                omega_init,
                chest_st.p_pa * 1.0e-5,
                th_init.temps_k[TH_FRONT_BEARING],
                th_init.temps_k[TH_REAR_BEARING],
                0.0,
                m_hp_init,
            );
        } else {
            continuum.settle_steady(
                &meanline,
                &design,
                omega_init,
                chest_st.p_pa * 1.0e-5,
                th_init.temps_k[TH_FRONT_BEARING],
                th_init.temps_k[TH_REAR_BEARING],
                0.0,
                m_hp_init,
            );
        }
        controls.borrow_mut().sampled_rotor_thermal_stress_mpa = continuum.rotor_thermal_stress_mpa;

        Self {
            system,
            nodes,
            controls,
            lateral,
            design,
            meanline,
            continuum,
            last_newton_iters: 0,
            last_shortenings: 0,
        }
    }

    /// Advance the entire coupled `fs_system::System` + 4-DOF gyroscopic `LateralRotorDynamics`
    /// + 17-stage meanline + 2D axisymmetric `(r, z)` thermal/stress PDE over `dt_s`.
    pub fn step(&mut self, dt_s: f64, geom: &TurbineGeometryCatalog, cx: &Cx<'_>) -> Result<(), String> {
        let total = dt_s.clamp(1.0e-5, 2.0);
        let n_sub = ((total / 0.020).ceil() as usize).clamp(1, 100);
        let h = total / n_sub as f64;

        // `System::step(dt_max)` takes ONE step of at most `dt_max` (shorter when a component
        // asks), so keep stepping until the whole interval is covered: every sub-model below
        // then advances by the same simulated time.
        let mut remaining = total;
        let mut taken = 0_usize;
        while remaining > 1.0e-12 * total {
            taken += 1;
            if taken > 16 * n_sub + 64 {
                return Err(format!(
                    "fs_system::System::step kept shortening: {remaining:.3e} s of {total:.3e} s left after {} steps",
                    taken - 1
                ));
            }
            let dt_try = if remaining <= 1.25 * h { remaining } else { h };
            // 1. Atomic convergence-kernel multiphysics step!
            let rep = self
                .system
                .step(dt_try, cx)
                .map_err(|e| format!("fs_system::System::step failed: {e}"))?;
            remaining -= rep.dt_s;
            self.last_newton_iters = rep.iterations;
            self.last_shortenings = rep.shortenings;

            // 2. Read accepted states from the sealed System
            let shaft = *self
                .system
                .state::<RotorShaftState>(self.nodes.rotor_shaft)
                .expect("shaft");
            let hp = *self
                .system
                .state::<StageGroupState>(self.nodes.hp_stages)
                .expect("hp");
            let iplp = *self
                .system
                .state::<StageGroupState>(self.nodes.ip_lp_stages)
                .expect("iplp");
            let brg = *self
                .system
                .state::<BearingSystemState>(self.nodes.bearings)
                .expect("brg");
            let th = *self
                .system
                .state::<ThermalNetworkState>(self.nodes.thermal)
                .expect("thermal");
            let gov = *self
                .system
                .state::<GovernorState>(self.nodes.governor)
                .expect("gov");

            // 3. Advance 4-DOF gyroscopic lateral whirl & Stribeck rub using live bearing (K, C) + Alford Kxy!
            let alford_total = hp.alford_kxy_n_per_m + iplp.alford_kxy_n_per_m;
            let unbal = self.controls.borrow().rotor_unbalance_g_mm;
            self.lateral.step(
                rep.dt_s,
                shaft.theta_rad,
                shaft.omega_rad_s,
                &brg.front,
                &brg.rear,
                alford_total,
                unbal,
                th.diff_expansion_mm,
            );

            // 4. Row-by-row meanline at the accepted state; its section efficiencies drive the
            //    two stage sections over the next sub-step (29 us natively, < 1% of a sub-step).
            let chest = *self
                .system
                .state::<PlenumState>(self.nodes.hp_chest)
                .expect("chest");
            let ext = *self
                .system
                .state::<PlenumState>(self.nodes.ext_header)
                .expect("ext");
            let cond = *self
                .system
                .state::<CondenserState>(self.nodes.condenser)
                .expect("cond");
            self.meanline = solve_17_stage_meanline(
                &geom.blade_rows,
                &self.design,
                chest.p_pa,
                chest.h_j_kg,
                ext.p_pa,
                cond.p_cond_pa,
                hp.m_dot_kg_s,
                iplp.m_dot_kg_s,
                shaft.omega_rad_s,
            );
            let eff = self.meanline.section_efficiencies(
                chest.p_pa,
                chest.h_j_kg,
                hp.m_dot_kg_s,
                iplp.m_dot_kg_s,
            );

            // 5. Push accepted feedback into the sampled sensor/actuator boundary registers
            let mut c = self.controls.borrow_mut();
            if let Some(eta) = eff.hp {
                c.sampled_eta_hp = eta;
            }
            if let Some(eta) = eff.iplp {
                c.sampled_eta_iplp = eta;
            }
            c.sampled_hp_flow_scale = stage_flow_scale(hp.m_dot_kg_s, 52.0);
            c.sampled_iplp_flow_scale = stage_flow_scale(iplp.m_dot_kg_s, 44.0);
            c.sampled_omega_rad_s = shaft.omega_rad_s;
            c.sampled_hp_valve_lift = gov.cv_lift * gov.esv_open;
            c.sampled_ext_valve_lift = gov.ext_lift;
            c.sampled_bearing_max_t_k = th.temps_k[TH_FRONT_BEARING].max(th.temps_k[TH_REAR_BEARING]);
            c.sampled_lp_hood_t_k = th.temps_k[TH_LP_HOOD];
            c.sampled_max_vib_um_pp = self.lateral.front_vib_um_pp.max(self.lateral.rear_vib_um_pp);
            c.sampled_rub_torque_nm = self.lateral.rub_torque_nm;
            c.sampled_axial_thrust_n = hp.axial_thrust_n + iplp.axial_thrust_n;
            c.sampled_critical_speed_1_rpm = self.lateral.critical_speeds_rpm[0];
            c.reset_trip_pulse = false;
        }

        // 6. Step the 64x24 2D axisymmetric thermal/stress PDE once per frame slice
        // (self.meanline was solved after the last sub-step, at this state.)
        let chest = self.hp_chest_state();
        let shaft = self.rotor_shaft_state();
        let th = self.thermal_state();
        let hp_v = self.hp_valve_state();
        let rub_power_w = self.lateral.rub_torque_nm * shaft.omega_rad_s.abs();
        self.continuum.step(
            total,
            &self.meanline,
            &self.design,
            shaft.omega_rad_s,
            chest.p_pa * 1.0e-5,
            th.temps_k[TH_FRONT_BEARING],
            th.temps_k[TH_REAR_BEARING],
            rub_power_w,
            hp_v.m_dot_kg_s.max(0.0),
        );
        self.controls.borrow_mut().sampled_rotor_thermal_stress_mpa =
            self.continuum.rotor_thermal_stress_mpa;

        Ok(())
    }

    // Convenience typed accepted-state accessors
    #[must_use]
    pub fn hp_valve_state(&self) -> ValveState {
        *self.system.state::<ValveState>(self.nodes.hp_valve).expect("hp_valve")
    }
    #[must_use]
    pub fn hp_chest_state(&self) -> PlenumState {
        *self.system.state::<PlenumState>(self.nodes.hp_chest).expect("hp_chest")
    }
    #[must_use]
    pub fn hp_stages_state(&self) -> StageGroupState {
        *self.system.state::<StageGroupState>(self.nodes.hp_stages).expect("hp_stages")
    }
    #[must_use]
    pub fn ext_header_state(&self) -> PlenumState {
        *self.system.state::<PlenumState>(self.nodes.ext_header).expect("ext_header")
    }
    #[must_use]
    pub fn ext_valve_state(&self) -> ValveState {
        *self.system.state::<ValveState>(self.nodes.ext_valve).expect("ext_valve")
    }
    #[must_use]
    pub fn ip_lp_stages_state(&self) -> StageGroupState {
        *self.system.state::<StageGroupState>(self.nodes.ip_lp_stages).expect("ip_lp_stages")
    }
    #[must_use]
    pub fn condenser_state(&self) -> CondenserState {
        *self.system.state::<CondenserState>(self.nodes.condenser).expect("condenser")
    }
    #[must_use]
    pub fn rotor_shaft_state(&self) -> RotorShaftState {
        *self.system.state::<RotorShaftState>(self.nodes.rotor_shaft).expect("rotor_shaft")
    }
    #[must_use]
    pub fn bearing_state(&self) -> BearingSystemState {
        *self.system.state::<BearingSystemState>(self.nodes.bearings).expect("bearings")
    }
    #[must_use]
    pub fn generator_state(&self) -> GeneratorState {
        *self.system.state::<GeneratorState>(self.nodes.generator).expect("generator")
    }
    #[must_use]
    pub fn thermal_state(&self) -> ThermalNetworkState {
        *self.system.state::<ThermalNetworkState>(self.nodes.thermal).expect("thermal")
    }
    #[must_use]
    pub fn governor_state(&self) -> GovernorState {
        *self.system.state::<GovernorState>(self.nodes.governor).expect("governor")
    }
}

struct WarmSteadySolution {
    chest_st: crate::steam::SteamPoint,
    ext_st: crate::steam::SteamPoint,
    hp_valve_st: ValveState,
    ext_valve_st: ValveState,
    hp_st: StageGroupState,
    iplp_st: StageGroupState,
    cond_st: CondenserState,
    brg_st: BearingSystemState,
    th_st: ThermalNetworkState,
    meanline: StageMeanlineReport,
    eta_hp: f64,
    eta_iplp: f64,
    hp_flow_scale: f64,
    iplp_flow_scale: f64,
}

#[allow(clippy::too_many_arguments)]
fn solve_warm_steady_state(
    geom: &TurbineGeometryCatalog,
    design: &TurbineDesignParams,
    ctrl: &OperatorControls,
    live_st: crate::steam::SteamPoint,
    hp_valve_c: &SteamControlValveComponent,
    hp_stages_c: &TurbineStageGroupComponent,
    ext_valve_c: &SteamControlValveComponent,
    ip_lp_stages_c: &TurbineStageGroupComponent,
    condenser_c: &SurfaceCondenserComponent,
    bearings_c: &JournalBearingComponent,
    thermal_c: &TurbineCasingThermalComponent,
    t_seed: [f64; 8],
    eta_hp_seed: f64,
    eta_iplp_seed: f64,
) -> WarmSteadySolution {
    const DT_PROBE: f64 = 0.02;
    const T_AMB: f64 = 298.15;
    let omega = ctrl.sampled_omega_rad_s;
    let cv_lift = ctrl.sampled_hp_valve_lift;
    let ext_lift = ctrl.sampled_ext_valve_lift;
    let p_ext_hdr = ctrl.extraction_header_p_pa.clamp(1.0e5, 6.0e6);

    let eval_valve = |vc: &SteamControlValveComponent,
                      p_in: f64,
                      h_in: f64,
                      p_out: f64,
                      h_out: f64,
                      lift: f64|
     -> ValveState {
        let mut st = ValveState::default();
        let mut out = [0.0_f64; 6];
        let inp = [p_in, h_in, 1.0, p_out, h_out, 1.0, lift];
        let _ = crate::with_clock_free_cx(|cx| {
            vc.propose(&ValveState::default(), DT_PROBE, &inp, &mut st, &mut out, cx)
        });
        st
    };

    let eval_stage = |sc: &TurbineStageGroupComponent,
                      p_in: f64,
                      h_in: f64,
                      p_out: f64,
                      h_out_dn: f64,
                      t_wall: f64,
                      eta: f64|
     -> StageGroupState {
        let mut st = StageGroupState::default();
        let mut out = [0.0_f64; 8];
        let inp = [p_in, h_in, 1.0, p_out, h_out_dn, 1.0, -omega, t_wall, eta];
        let _ = crate::with_clock_free_cx(|cx| {
            sc.propose(&StageGroupState::default(), DT_PROBE, &inp, &mut st, &mut out, cx)
        });
        st
    };

    let eval_brg = |t_brg_mid: f64, thrust_n: f64| -> BearingSystemState {
        let mut st = bearings_c.initial_state(omega);
        let old = st;
        let mut out = [0.0_f64; 2];
        let inp = [
            -omega,
            t_brg_mid,
            ctrl.lube_oil_pressure_frac,
            ctrl.oil_whip_destabilize,
            0.0,
            thrust_n,
        ];
        let _ = crate::with_clock_free_cx(|cx| {
            bearings_c.propose(&old, DT_PROBE, &inp, &mut st, &mut out, cx)
        });
        st
    };

    let solve_p_chest = |p_ext: f64, t_hp_eff: f64, eta_hp: f64| -> f64 {
        let mut lo = (p_ext * 1.0001).min(live_st.p_pa * 0.9999);
        let mut hi = live_st.p_pa * 0.999999;
        let f = |pch: f64| {
            let mv = eval_valve(hp_valve_c, live_st.p_pa, live_st.h_j_kg, pch, live_st.h_j_kg, cv_lift)
                .m_dot_kg_s;
            let ms = eval_stage(hp_stages_c, pch, live_st.h_j_kg, p_ext, 3.0e6, t_hp_eff, eta_hp)
                .m_dot_kg_s;
            mv - ms
        };
        let mut f_lo = f(lo);
        let mut f_hi = f(hi);
        let mut x = 0.5 * (lo + hi);
        for _ in 0..44 {
            if (hi - lo) <= 1.0e-11 * hi.max(1.0) {
                break;
            }
            let cand = if (f_hi - f_lo).abs() > 1.0e-18 {
                lo - f_lo * (hi - lo) / (f_hi - f_lo)
            } else {
                0.5 * (lo + hi)
            };
            x = if cand > lo + 0.05 * (hi - lo) && cand < hi - 0.05 * (hi - lo) {
                cand
            } else {
                0.5 * (lo + hi)
            };
            let fx = f(x);
            if fx.abs() < 1.0e-12 {
                return x;
            }
            if fx > 0.0 {
                lo = x;
                f_lo = fx;
            } else {
                hi = x;
                f_hi = fx;
            }
        }
        x
    };

    let solve_p_ext =
        |p_cond: f64, t_hp_eff: f64, t_ip_eff: f64, eta_hp: f64, eta_iplp: f64| -> (f64, f64) {
            let mut lo = (p_cond * 2.0).max(5.0e4);
            let mut hi = live_st.p_pa * 0.85;
            let eval_res = |pex: f64| {
                let pch = solve_p_chest(pex, t_hp_eff, eta_hp);
                let hp_s =
                    eval_stage(hp_stages_c, pch, live_st.h_j_kg, pex, 3.0e6, t_hp_eff, eta_hp);
                let m_ext =
                    eval_valve(ext_valve_c, pex, hp_s.h_out_j_kg, p_ext_hdr, 2.95e6, ext_lift)
                        .m_dot_kg_s;
                let m_lp = eval_stage(
                    ip_lp_stages_c,
                    pex,
                    hp_s.h_out_j_kg,
                    p_cond,
                    2.57e6,
                    t_ip_eff,
                    eta_iplp,
                )
                .m_dot_kg_s;
                (pch, hp_s.m_dot_kg_s - m_ext - m_lp)
            };
            let (_, mut f_lo) = eval_res(lo);
            let (_, mut f_hi) = eval_res(hi);
            let mut pex = 0.5 * (lo + hi);
            let mut pch = live_st.p_pa * 0.85;
            for _ in 0..44 {
                if (hi - lo) <= 1.0e-11 * hi.max(1.0) {
                    break;
                }
                let cand = if (f_hi - f_lo).abs() > 1.0e-18 {
                    lo - f_lo * (hi - lo) / (f_hi - f_lo)
                } else {
                    0.5 * (lo + hi)
                };
                pex = if cand > lo + 0.05 * (hi - lo) && cand < hi - 0.05 * (hi - lo) {
                    cand
                } else {
                    0.5 * (lo + hi)
                };
                let (c_pch, fx) = eval_res(pex);
                pch = c_pch;
                if fx.abs() < 1.0e-12 {
                    return (pch, pex);
                }
                if fx > 0.0 {
                    lo = pex;
                    f_lo = fx;
                } else {
                    hi = pex;
                    f_hi = fx;
                }
            }
            (pch, pex)
        };

    let mut temps = t_seed;
    let mut eta_hp = eta_hp_seed;
    let mut eta_iplp = eta_iplp_seed;
    let mut p_cond = 7_500.0_f64;
    let mut p_chest = 9.6e6_f64;
    let mut p_ext = 1.35e6_f64;

    for _outer in 0..10 {
        let prev_pc = p_cond;
        let t_hp_eff = thermal_c.hp_effective_wall_k(&temps);
        let t_ip_eff = thermal_c.ip_effective_wall_k(&temps);
        let t_lph = temps[TH_LP_HOOD];

        // 1a. Solve steady chest & extraction pressures at current condenser vacuum.
        let (pch, pex) = solve_p_ext(p_cond, t_hp_eff, t_ip_eff, eta_hp, eta_iplp);
        p_chest = pch;
        p_ext = pex;
        let hp_s =
            eval_stage(hp_stages_c, p_chest, live_st.h_j_kg, p_ext, 3.0e6, t_hp_eff, eta_hp);

        // 1b. Solve condenser vacuum pressure matching steady enthalpy rejection
        //     m_lp*(h_out - h_f) = q_cond + q_hood (LP section is choked at nominal vacuum).
        let mut lo_c = 2_000.0_f64.ln();
        let mut hi_c = 1.2e5_f64.ln();
        for _ in 0..42 {
            let mid_c = 0.5 * (lo_c + hi_c);
            let pc = mid_c.exp();
            let lp_s = eval_stage(
                ip_lp_stages_c,
                p_ext,
                hp_s.h_out_j_kg,
                pc,
                2.57e6,
                t_ip_eff,
                eta_iplp,
            );
            let pair = sat_pair_at_p(pc);
            let h_f = pair.liquid().specific_enthalpy().value();
            let t_sat = pair.vapor().temperature().value();
            let q_cond = condenser_c
                .steady_heat_transfer(
                    pc,
                    t_sat,
                    ctrl.cw_inlet_temp_k,
                    ctrl.cw_flow_frac,
                    ctrl.condenser_air_fraction,
                )
                .0;
            let (q_hood, _, _) =
                condenser_c.hood_convection_partials(lp_s.m_dot_kg_s, t_sat, t_lph);
            let res = lp_s.m_dot_kg_s * (lp_s.h_out_j_kg - h_f) - q_cond - q_hood;
            if res > 0.0 {
                lo_c = mid_c;
            } else {
                hi_c = mid_c;
            }
        }
        p_cond = (0.5 * (lo_c + hi_c)).exp();
        let lp_s = eval_stage(
            ip_lp_stages_c,
            p_ext,
            hp_s.h_out_j_kg,
            p_cond,
            2.57e6,
            t_ip_eff,
            eta_iplp,
        );
        let ml = solve_17_stage_meanline(
            &geom.blade_rows,
            design,
            p_chest,
            live_st.h_j_kg,
            p_ext,
            p_cond,
            hp_s.m_dot_kg_s,
            lp_s.m_dot_kg_s,
            omega,
        );
        let eff = ml.section_efficiencies(
            p_chest,
            live_st.h_j_kg,
            hp_s.m_dot_kg_s,
            lp_s.m_dot_kg_s,
        );
        if let Some(e) = eff.hp {
            eta_hp = e;
        }
        if let Some(e) = eff.iplp {
            eta_iplp = e;
        }
        let hp_fs = stage_flow_scale(hp_s.m_dot_kg_s, hp_stages_c.m_dot_nom_kg_s);
        let iplp_fs = stage_flow_scale(lp_s.m_dot_kg_s, ip_lp_stages_c.m_dot_nom_kg_s);
        let thrust = hp_s.axial_thrust_n + lp_s.axial_thrust_n;
        let t_sat = sat_pair_at_p(p_cond).vapor().temperature().value();

        // 2. Exact 8×8 damped Newton solve for q_node(T) = 0 coupled to stage/condenser/bearing heat fluxes.
        let residual = |t: [f64; 8]| -> [f64; 8] {
            let thp = thermal_c.hp_effective_wall_k(&t);
            let tip = thermal_c.ip_effective_wall_k(&t);
            let tbrg = 0.5 * (t[TH_FRONT_BEARING] + t[TH_REAR_BEARING]);
            let hs = eval_stage(hp_stages_c, p_chest, live_st.h_j_kg, p_ext, 3.0e6, thp, eta_hp);
            let ls = eval_stage(
                ip_lp_stages_c,
                p_ext,
                hs.h_out_j_kg,
                p_cond,
                2.57e6,
                tip,
                eta_iplp,
            );
            let bs = eval_brg(tbrg, thrust);
            let (q_hood, _, _) =
                condenser_c.hood_convection_partials(ls.m_dot_kg_s, t_sat, t[TH_LP_HOOD]);
            thermal_c
                .evaluate_node_balances(
                    t,
                    hs.q_to_metal_w,
                    ls.q_to_metal_w,
                    bs.total_heat_w,
                    q_hood,
                    T_AMB,
                    ctrl.lube_oil_pressure_frac,
                    ctrl.cw_inlet_temp_k,
                    hp_fs,
                    iplp_fs,
                )
                .0
        };

        let mut max_step = 0.0_f64;
        for _it in 0..12 {
            let f0 = residual(temps);
            let f_inf = f0.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if f_inf < 1.0e-7 {
                break;
            }
            let mut jac = [[0.0_f64; 8]; 8];
            let eps = 1.0e-3_f64;
            for col in 0..8 {
                let mut tp = temps;
                tp[col] += eps;
                let fp = residual(tp);
                for row in 0..8 {
                    jac[row][col] = (fp[row] - f0[row]) / eps;
                }
            }
            let rhs = core::array::from_fn(|i| -f0[i]);
            let Some(dx) = solve_dense_8x8(jac, rhs) else {
                break;
            };
            let mut alpha = 1.0_f64;
            let mut accepted = temps;
            for _ls in 0..8 {
                let mut cand = temps;
                for i in 0..8 {
                    cand[i] = (temps[i] + alpha * dx[i]).clamp(280.0, 1_100.0);
                }
                let fc = residual(cand).iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if fc < f_inf || alpha <= 1.0 / 64.0 {
                    accepted = cand;
                    break;
                }
                alpha *= 0.5;
            }
            let step_inf = temps
                .iter()
                .zip(&accepted)
                .map(|(a, b)| (b - a).abs())
                .fold(0.0_f64, f64::max);
            max_step = max_step.max(step_inf);
            temps = accepted;
            if step_inf < 1.0e-9 {
                break;
            }
        }
        if max_step < 1.0e-6 && (p_cond - prev_pc).abs() < 1.0e-5 * p_cond && _outer >= 2 {
            break;
        }
    }

    let t_hp_eff = thermal_c.hp_effective_wall_k(&temps);
    let t_ip_eff = thermal_c.ip_effective_wall_k(&temps);
    let t_brg_mid = 0.5 * (temps[TH_FRONT_BEARING] + temps[TH_REAR_BEARING]);
    let hp_valve_st = eval_valve(
        hp_valve_c,
        live_st.p_pa,
        live_st.h_j_kg,
        p_chest,
        live_st.h_j_kg,
        cv_lift,
    );
    let hp_st = eval_stage(
        hp_stages_c,
        p_chest,
        live_st.h_j_kg,
        p_ext,
        3.0e6,
        t_hp_eff,
        eta_hp,
    );
    let ext_valve_st = eval_valve(
        ext_valve_c,
        p_ext,
        hp_st.h_out_j_kg,
        p_ext_hdr,
        2.95e6,
        ext_lift,
    );
    let iplp_st = eval_stage(
        ip_lp_stages_c,
        p_ext,
        hp_st.h_out_j_kg,
        p_cond,
        2.57e6,
        t_ip_eff,
        eta_iplp,
    );
    let brg_st = eval_brg(t_brg_mid, hp_st.axial_thrust_n + iplp_st.axial_thrust_n);
    let pair = sat_pair_at_p(p_cond);
    let t_sat = pair.vapor().temperature().value();
    let (q_cond, t_wall, t_cw_out, h_cond, h_cw, u_overall) = condenser_c.steady_heat_transfer(
        p_cond,
        t_sat,
        ctrl.cw_inlet_temp_k,
        ctrl.cw_flow_frac,
        ctrl.condenser_air_fraction,
    );
    let (q_hood, _, _) =
        condenser_c.hood_convection_partials(iplp_st.m_dot_kg_s, t_sat, temps[TH_LP_HOOD]);
    let mut cond_st = CondenserState::at_vacuum_pressure(p_cond, condenser_c.vapor_volume_m3);
    cond_st.t_wall_k = t_wall;
    cond_st.t_cw_out_k = t_cw_out;
    cond_st.q_cond_w = q_cond;
    cond_st.h_cond_w_m2_k = h_cond;
    cond_st.h_cw_w_m2_k = h_cw;
    cond_st.u_overall_w_m2_k = u_overall;
    cond_st.m_condensate_kg_s = iplp_st.m_dot_kg_s;
    cond_st.air_mass_fraction = ctrl.condenser_air_fraction;

    let hp_flow_scale = stage_flow_scale(hp_st.m_dot_kg_s, hp_stages_c.m_dot_nom_kg_s);
    let iplp_flow_scale = stage_flow_scale(iplp_st.m_dot_kg_s, ip_lp_stages_c.m_dot_nom_kg_s);
    let (_, q_total_out, _) = thermal_c.evaluate_node_balances(
        temps,
        hp_st.q_to_metal_w,
        iplp_st.q_to_metal_w,
        brg_st.total_heat_w,
        q_hood,
        T_AMB,
        ctrl.lube_oil_pressure_frac,
        ctrl.cw_inlet_temp_k,
        hp_flow_scale,
        iplp_flow_scale,
    );
    let th_st = TurbineCasingThermalComponent::state_from_temps(temps, q_total_out);
    let meanline = solve_17_stage_meanline(
        &geom.blade_rows,
        design,
        p_chest,
        live_st.h_j_kg,
        p_ext,
        p_cond,
        hp_st.m_dot_kg_s,
        iplp_st.m_dot_kg_s,
        omega,
    );
    WarmSteadySolution {
        chest_st: eval_ph(p_chest, live_st.h_j_kg),
        ext_st: eval_ph(p_ext, hp_st.h_out_j_kg),
        hp_valve_st,
        ext_valve_st,
        hp_st,
        iplp_st,
        cond_st,
        brg_st,
        th_st,
        meanline,
        eta_hp,
        eta_iplp,
        hp_flow_scale,
        iplp_flow_scale,
    }
}

fn solve_dense_8x8(mut a: [[f64; 8]; 8], mut b: [f64; 8]) -> Option<[f64; 8]> {
    for k in 0..8 {
        let mut piv = k;
        let mut max_v = a[k][k].abs();
        for r in (k + 1)..8 {
            let v = a[r][k].abs();
            if v > max_v {
                max_v = v;
                piv = r;
            }
        }
        if !(max_v.is_finite() && max_v > 1.0e-18) {
            return None;
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        let akk = a[k][k];
        for r in (k + 1)..8 {
            let f = a[r][k] / akk;
            if f != 0.0 {
                for c in (k + 1)..8 {
                    a[r][c] -= f * a[k][c];
                }
                b[r] -= f * b[k];
            }
        }
    }
    let mut x = [0.0_f64; 8];
    for i in (0..8).rev() {
        let mut s = b[i];
        for c in (i + 1)..8 {
            s -= a[i][c] * x[c];
        }
        let xi = s / a[i][i];
        if !xi.is_finite() {
            return None;
        }
        x[i] = xi;
    }
    Some(x)
}
