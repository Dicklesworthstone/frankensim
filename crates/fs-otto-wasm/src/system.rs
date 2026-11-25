//! Convergence-architecture thermodynamic four-stroke Otto engine (US 194,047).
//!
//! Composes Nikolaus Otto's four-stroke engine as two independently conformant
//! [`fs_ports::component::Component`]s with exact [`PortTangent`]s stepped
//! atomically by [`fs_system::System`] under a persistent [`fs_exec::CancelGate`],
//! [`fs_alloc::ArenaPool`], and [`fs_system::Ledger`] (bead
//! `frankensim-rc-1109-root-3gc12.13.4`):
//!
//! 0. `gas_cylinder` ([`GasCylinderComponent`], `Class::Smooth` + [`PortTangent`]):
//!    four-stroke ideal-gas cylinder cavity coupled to the exact US 194,047
//!    slider-crank geometry (`V(theta)`). Uses an exact logarithmic-mean
//!    discrete-gradient ideal-gas step (`m c_v ΔT = -m R T_mid ln(V1/V0) + Q_comb - Q_loss`)
//!    with smooth Wiebe combustion heat release near compression TDC (`2π`),
//!    convective cylinder-wall cooling, and open-valve exhaust blowdown heat
//!    rejection to ambient (`3π..4π`, `0..π`).
//! 1. `crank_flywheel` ([`SliderCrankFlywheelComponent`], `Class::Smooth` + [`PortTangent`]):
//!    main crank, slider-crank geometry (verified against `fs_mbd::otto::step_otto_topology`),
//!    flywheel rotational inertia `I_flywheel`, bearing viscous drag, and
//!    external Prony-brake load torque. Crankshaft speed emerges strictly from
//!    indicated gas torque vs. inertia and brake/bearing drag — never prescribed.
//!
//! ## Card provenance disclosure
//! US 194,047 (1877) prints the 4-stroke topology and 2:1 valve timing without
//! numerical bore, stroke, flywheel inertia, or heating values.
//! [`OttoEngineCard::nominal_1877_four_stroke`] declares an explicit,
//! user-overridable engineering reference card modeled at ~1 L Deutz stationary
//! gas-engine scale. Thermal efficiency, peak cylinder pressure, indicated work,
//! and steady-state RPM emerge from thermodynamics and dynamics.

use core::cell::RefCell;
use core::f64::consts::{PI, TAU};
use core::fmt;
use core::num::NonZeroUsize;
use std::rc::Rc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_mbd::otto::{OttoTopologyParams, step_otto_topology};
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};
use fs_system::{
    Ledger, NodeId, RouteTemperature, SolveConfig, StepReport, System, SystemBuilder, SystemError,
    heat_sink,
};

/// Four-stroke cycle angle span `4π` [rad].
pub const FOUR_STROKE_RAD: f64 = 2.0 * TAU;

/// Dry-air specific gas constant [J/(kg·K)].
pub const AIR_GAS_CONSTANT_J_KG_K: f64 = 287.058;

/// Standard ambient pressure [Pa].
pub const AMBIENT_PRESSURE_PA: f64 = 101_325.0;

/// Standard ambient temperature [K].
pub const AMBIENT_TEMP_K: f64 = 293.15;

/// Effective adiabatic combustion flame reservoir temperature [K].
pub const COMBUSTION_FLAME_TEMP_K: f64 = 3_400.0;

/// Smooth brake torque regularization angular speed [rad/s].
const BRAKE_V_REG_RAD_S: f64 = 0.25;

/// Default deterministic substep for 4-stroke combustion resolution [s] (2 kHz).
pub const DEFAULT_SUBSTEP_S: f64 = 5.0e-4;

/// Refusal type for the Otto convergence components.
#[derive(Debug, Clone, PartialEq)]
pub enum OttoComponentError {
    /// Execution was cancelled via `Cx`.
    Cancelled,
    /// Non-positive or non-finite step duration [s].
    InvalidStep(f64),
    /// Non-finite wire input.
    NonFiniteInput(&'static str),
    /// Non-positive or non-finite temperature [K].
    InvalidTemperature(f64),
    /// Invalid declared engine card parameter.
    InvalidCard(&'static str),
    /// Internal implicit-midpoint scalar solve failed.
    InnerSolveFailed(&'static str),
}

impl fmt::Display for OttoComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "otto component step cancelled"),
            Self::InvalidStep(dt) => write!(f, "invalid step duration {dt} s"),
            Self::NonFiniteInput(name) => write!(f, "non-finite input `{name}`"),
            Self::InvalidTemperature(t) => write!(f, "invalid temperature {t} K"),
            Self::InvalidCard(msg) => write!(f, "invalid otto engine card: {msg}"),
            Self::InnerSolveFailed(msg) => write!(f, "otto inner midpoint solve failed: {msg}"),
        }
    }
}

impl std::error::Error for OttoComponentError {}

fn sid(name: &str) -> StableId {
    StableId::new(name).expect("valid static StableId")
}

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).expect("non-zero port width")
}

fn check_step_and_inputs(
    dt_s: f64,
    inputs: &[f64],
    cx: &Cx<'_>,
) -> Result<(), OttoComponentError> {
    cx.checkpoint().map_err(|_| OttoComponentError::Cancelled)?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(OttoComponentError::InvalidStep(dt_s));
    }
    if inputs.iter().any(|v| !v.is_finite()) {
        return Err(OttoComponentError::NonFiniteInput("wire"));
    }
    Ok(())
}

/// Cancellation-free `sin(x) / x` with exact value `1.0` at `x = 0`.
#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1.0e-4 {
        let x2 = x * x;
        1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 / 5040.0))
    } else {
        x.sin() / x
    }
}

/// Cancellation-free `ln(1 + u) / u` with exact value `1.0` at `u = 0`.
#[inline]
fn ln1p_over_u(u: f64) -> f64 {
    if u.abs() < 1.0e-4 {
        1.0 - u * (0.5 - u * (1.0 / 3.0 - u * (0.25 - u * 0.2)))
    } else {
        u.ln_1p() / u
    }
}

/// Declared engineering card for the US 194,047 four-stroke Otto gas engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OttoEngineCard {
    /// Cylinder bore diameter [m].
    pub bore_m: f64,
    /// Crank throw radius `r` [m] (piston stroke `S = 2 r`).
    pub crank_radius_m: f64,
    /// Connecting-rod center-to-center length `L > r` [m].
    pub connecting_rod_m: f64,
    /// Geometric compression ratio `r_c = (V_c + V_swept) / V_c > 1`.
    pub compression_ratio: f64,
    /// Ideal-gas heat capacity ratio `gamma = c_p / c_v`.
    pub gamma: f64,
    /// Ambient / intake manifold pressure [Pa].
    pub ambient_pressure_pa: f64,
    /// Ambient / intake charge temperature [K].
    pub ambient_temp_k: f64,
    /// Cylinder wall convective cooling conductance during closed strokes [W/K].
    pub wall_conductance_w_per_k: f64,
    /// Exhaust/scavenge thermal relaxation conductance during open strokes [W/K].
    pub exhaust_conductance_w_per_k: f64,
    /// Chemical combustion heat released per 4-stroke cycle [J] (`0.0` = fuel cutoff).
    pub fuel_energy_per_cycle_j: f64,
    /// Crank cycle angle at start of Wiebe combustion [rad] (near `2π` compression TDC).
    pub combustion_start_rad: f64,
    /// Crank angle duration of Wiebe combustion heat release [rad].
    pub combustion_duration_rad: f64,
    /// Flywheel + crank rotating inertia [kg·m^2].
    pub flywheel_inertia_kg_m2: f64,
    /// Crankshaft + piston viscous friction coefficient [N·m·s/rad].
    pub bearing_viscous_nm_s_per_rad: f64,
    /// External Prony-brake load torque opposing crankshaft rotation [N·m].
    pub prony_brake_torque_nm: f64,
    /// Initial crankshaft speed at start of simulation [RPM].
    pub initial_rpm: f64,
}

impl OttoEngineCard {
    /// Nominal 1877 Deutz-class ~1 L stationary four-stroke gas engine reference card.
    #[must_use]
    pub fn nominal_1877_four_stroke() -> Self {
        Self {
            bore_m: 0.100,
            crank_radius_m: 0.065,
            connecting_rod_m: 0.240,
            compression_ratio: 5.0,
            gamma: 1.4,
            ambient_pressure_pa: AMBIENT_PRESSURE_PA,
            ambient_temp_k: AMBIENT_TEMP_K,
            wall_conductance_w_per_k: 2.5,
            exhaust_conductance_w_per_k: 45.0,
            fuel_energy_per_cycle_j: 420.0,
            combustion_start_rad: TAU - 0.08,
            combustion_duration_rad: 0.36,
            flywheel_inertia_kg_m2: 1.8,
            bearing_viscous_nm_s_per_rad: 0.12,
            prony_brake_torque_nm: 8.0,
            initial_rpm: 180.0,
        }
    }

    /// Piston crown area [m^2].
    #[must_use]
    pub fn piston_area_m2(&self) -> f64 {
        0.25 * PI * self.bore_m * self.bore_m
    }

    /// Swept displacement volume per stroke [m^3].
    #[must_use]
    pub fn swept_volume_m3(&self) -> f64 {
        self.piston_area_m2() * (2.0 * self.crank_radius_m)
    }

    /// Clearance volume at top dead center [m^3].
    #[must_use]
    pub fn clearance_volume_m3(&self) -> f64 {
        self.swept_volume_m3() / (self.compression_ratio - 1.0)
    }

    /// Maximum cylinder volume at bottom dead center [m^3].
    #[must_use]
    pub fn max_volume_m3(&self) -> f64 {
        self.clearance_volume_m3() + self.swept_volume_m3()
    }

    /// Constant-volume specific heat `c_v = R / (gamma - 1)` [J/(kg·K)].
    #[must_use]
    pub fn cv_j_kg_k(&self) -> f64 {
        AIR_GAS_CONSTANT_J_KG_K / (self.gamma - 1.0)
    }

    /// Trapped dry-air charge mass at BDC ambient conditions [kg].
    #[must_use]
    pub fn trapped_mass_kg(&self) -> f64 {
        self.ambient_pressure_pa * self.max_volume_m3()
            / (AIR_GAS_CONSTANT_J_KG_K * self.ambient_temp_k)
    }

    /// Ideal textbook air-standard Otto efficiency `1 - r_c^(1 - gamma)`.
    #[must_use]
    pub fn ideal_otto_efficiency(&self) -> f64 {
        1.0 - self.compression_ratio.powf(1.0 - self.gamma)
    }

    /// Exact slider-crank piston displacement downward from TDC [m] at crank angle `theta` [rad].
    #[must_use]
    pub fn piston_displacement_from_tdc_m(&self, theta_rad: f64) -> f64 {
        let r = self.crank_radius_m;
        let l = self.connecting_rod_m;
        let s = theta_rad.sin();
        let c = theta_rad.cos();
        let rod_x = (l * l - (r * s) * (r * s)).sqrt();
        r * (1.0 - c) + (l - rod_x)
    }

    /// Exact derivative `d(piston_displacement)/d(theta)` [m/rad].
    #[must_use]
    pub fn dpiston_dtheta_m_per_rad(&self, theta_rad: f64) -> f64 {
        let r = self.crank_radius_m;
        let l = self.connecting_rod_m;
        let s = theta_rad.sin();
        let c = theta_rad.cos();
        let rod_x = (l * l - (r * s) * (r * s)).sqrt();
        r * s * (1.0 + (r * c) / rod_x)
    }

    /// Active thermodynamic cavity volume `V_eff(theta)` [m^3].
    ///
    /// During closed-valve compression and expansion (`phi in [π, 3π]`), equals
    /// exact slider-crank cylinder volume `V_c + A * x(theta)`. During open-valve
    /// exhaust and intake (`phi in [0, π)` or `[3π, 4π)`), holds the continuous
    /// BDC manifold reference volume `V_max` so open-valve strokes do zero
    /// spurious trapped-mass work and transition continuously at BDC (`π`, `3π`).
    #[must_use]
    pub fn effective_volume_m3(&self, theta_rad: f64) -> f64 {
        let phi = theta_rad.rem_euclid(FOUR_STROKE_RAD);
        if (PI..3.0 * PI).contains(&phi) {
            self.clearance_volume_m3()
                + self.piston_area_m2() * self.piston_displacement_from_tdc_m(phi)
        } else {
            self.max_volume_m3()
        }
    }

    /// Derivative `d(V_eff)/d(theta)` [m^3/rad].
    #[must_use]
    pub fn deffective_volume_dtheta(&self, theta_rad: f64) -> f64 {
        let phi = theta_rad.rem_euclid(FOUR_STROKE_RAD);
        if (PI..3.0 * PI).contains(&phi) {
            self.piston_area_m2() * self.dpiston_dtheta_m_per_rad(phi)
        } else {
            0.0
        }
    }

    /// Cumulative Wiebe combustion burn fraction `x_b(phi)` in `[0, 1]`.
    #[must_use]
    pub fn wiebe_burn_fraction(&self, phi_rad: f64) -> f64 {
        let phi0 = self.combustion_start_rad;
        let dur = self.combustion_duration_rad;
        if phi_rad <= phi0 {
            0.0
        } else if phi_rad >= phi0 + dur {
            1.0
        } else {
            let u = (phi_rad - phi0) / dur;
            // Normalized Wiebe (a = 5, m = 2 -> reaches 1.0 cleanly at u = 1)
            let norm = 1.0 - (-5.0_f64).exp();
            (1.0 - (-5.0 * u * u * u).exp()) / norm
        }
    }

    /// Derivative `d(x_b)/d(phi)` [1/rad].
    #[must_use]
    pub fn dwiebe_dphi(&self, phi_rad: f64) -> f64 {
        let phi0 = self.combustion_start_rad;
        let dur = self.combustion_duration_rad;
        if phi_rad <= phi0 || phi_rad >= phi0 + dur {
            0.0
        } else {
            let u = (phi_rad - phi0) / dur;
            let norm = 1.0 - (-5.0_f64).exp();
            (15.0 * u * u * (-5.0 * u * u * u).exp()) / (dur * norm)
        }
    }

    /// Validate all card parameters and verify slider-crank closure via `fs-mbd::otto`.
    ///
    /// # Errors
    /// Returns [`OttoComponentError::InvalidCard`] on invalid geometry or thermodynamics.
    pub fn validate(&self) -> Result<(), OttoComponentError> {
        let pos = [
            (self.bore_m, "bore_m"),
            (self.crank_radius_m, "crank_radius_m"),
            (self.connecting_rod_m, "connecting_rod_m"),
            (self.ambient_pressure_pa, "ambient_pressure_pa"),
            (self.ambient_temp_k, "ambient_temp_k"),
            (self.combustion_duration_rad, "combustion_duration_rad"),
            (self.flywheel_inertia_kg_m2, "flywheel_inertia_kg_m2"),
        ];
        for (v, name) in pos {
            if !v.is_finite() || v <= 0.0 {
                return Err(OttoComponentError::InvalidCard(name));
            }
        }
        if !self.compression_ratio.is_finite()
            || self.compression_ratio < 1.5
            || self.compression_ratio > 25.0
        {
            return Err(OttoComponentError::InvalidCard("compression_ratio out of [1.5, 25.0]"));
        }
        if !self.gamma.is_finite() || self.gamma <= 1.05 || self.gamma >= 1.7 {
            return Err(OttoComponentError::InvalidCard("gamma out of (1.05, 1.7)"));
        }
        if self.connecting_rod_m <= self.crank_radius_m * 1.1 {
            return Err(OttoComponentError::InvalidCard("connecting_rod_m <= 1.1 * crank_radius_m"));
        }
        if !self.fuel_energy_per_cycle_j.is_finite()
            || self.fuel_energy_per_cycle_j < 0.0
            || !self.wall_conductance_w_per_k.is_finite()
            || self.wall_conductance_w_per_k < 0.0
            || !self.exhaust_conductance_w_per_k.is_finite()
            || self.exhaust_conductance_w_per_k < 0.0
            || !self.bearing_viscous_nm_s_per_rad.is_finite()
            || self.bearing_viscous_nm_s_per_rad < 0.0
            || !self.prony_brake_torque_nm.is_finite()
            || self.prony_brake_torque_nm < 0.0
            || self.prony_brake_torque_nm > 1_000.0
            || !self.initial_rpm.is_finite()
            || self.initial_rpm < 0.0
        {
            return Err(OttoComponentError::InvalidCard("out-of-domain or non-finite parameter"));
        }
        // Second-Law admissibility: adiabatic peak combustion temperature at nominal charge
        // must remain strictly below the effective combustion flame reservoir temperature.
        let t_comp_adiabatic =
            self.ambient_temp_k * self.compression_ratio.powf(self.gamma - 1.0);
        let dt_fuel_nominal =
            self.fuel_energy_per_cycle_j / (self.trapped_mass_kg() * self.cv_j_kg_k());
        if t_comp_adiabatic + dt_fuel_nominal >= COMBUSTION_FLAME_TEMP_K {
            return Err(OttoComponentError::InvalidCard(
                "adiabatic combustion temperature exceeds flame reservoir",
            ));
        }
        // Verify linkage geometry against fs-mbd's US 194,047 joint owner.
        step_otto_topology(OttoTopologyParams {
            crank_angle_rad: 0.0,
            crank_radius: self.crank_radius_m,
            connecting_rod_length: self.connecting_rod_m,
            engine_rpm: self.initial_rpm.min(600.0),
        })
        .map_err(|_| OttoComponentError::InvalidCard("fs-mbd Otto linkage refused"))?;
        Ok(())
    }
}

// ============================================================================
// 0. GasCylinderComponent (ideal-gas 4-stroke cavity + Wiebe combustion)
// ============================================================================

/// Accepted state of [`GasCylinderComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct GasCylinderState {
    /// Continuous crank angle [rad] (`0` = intake TDC, `π` = BDC, `2π` = ignition TDC, `3π` = power BDC).
    pub theta_rad: f64,
    /// Spatially uniform cylinder gas temperature [K].
    pub temp_k: f64,
    /// Last accepted absolute cylinder pressure [Pa].
    pub pressure_pa: f64,
    /// Indicated work accumulated in the current 4-stroke cycle [J].
    pub cur_cycle_work_j: f64,
    /// Combustion heat added in the current 4-stroke cycle [J].
    pub cur_cycle_heat_in_j: f64,
    /// Indicated work of the most recently completed 4-stroke cycle [J].
    pub last_cycle_work_j: f64,
    /// Combustion heat added in the most recently completed 4-stroke cycle [J].
    pub last_cycle_heat_in_j: f64,
    /// Peak cylinder pressure observed over the run [Pa].
    pub peak_pressure_pa: f64,
    /// Peak cylinder gas temperature observed over the run [K].
    pub peak_temp_k: f64,
    /// Number of completed `4π` four-stroke cycles.
    pub completed_cycles: u64,
    /// Highest 4-stroke cycle index reached so far (prevents backward-rock double counting).
    pub max_cycle_reached: i64,
}

impl GasCylinderState {
    /// Start at compression BDC (`theta = π`) with fresh ambient charge ready to compress.
    #[must_use]
    pub fn fresh_charge_at_bdc(card: &OttoEngineCard) -> Self {
        Self {
            theta_rad: PI,
            temp_k: card.ambient_temp_k,
            pressure_pa: card.ambient_pressure_pa,
            cur_cycle_work_j: 0.0,
            cur_cycle_heat_in_j: 0.0,
            last_cycle_work_j: 0.0,
            last_cycle_heat_in_j: 0.0,
            peak_pressure_pa: card.ambient_pressure_pa,
            peak_temp_k: card.ambient_temp_k,
            completed_cycles: 0,
            max_cycle_reached: 0,
        }
    }

    /// Stored internal + atmospheric-backside energy `m c_v T + P_atm V_eff(theta)` [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &OttoEngineCard) -> f64 {
        let m_cv = card.trapped_mass_kg() * card.cv_j_kg_k();
        m_cv * self.temp_k + card.ambient_pressure_pa * card.effective_volume_m3(self.theta_rad)
    }
}

/// Ideal-gas four-stroke cylinder cavity with exact log-mean discrete-gradient work.
#[derive(Debug, Clone)]
pub struct GasCylinderComponent {
    card: OttoEngineCard,
    ports: [PortSpec; 4],
}

struct GasEval {
    theta1: f64,
    temp1: f64,
    p_end: f64,
    tau_gas: f64,
    q_comb_w: f64,
    q_loss_w: f64, // negative (leaving component into exhaust/wall sink)
    work_j: f64,
    q_comb_j: f64,
    stored_change_j: f64,
    entropy_gen_j_per_k: f64,
    dtau_df_crank: f64,
    dq_comb_df_crank: f64,
    dq_loss_df_crank: f64,
    scale_j: f64,
}

impl GasCylinderComponent {
    /// Build a new four-stroke gas-cylinder component from the declared card.
    #[must_use]
    pub fn new(card: OttoEngineCard) -> Self {
        let ports = [
            PortSpec::power(
                sid("crank"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("gas crank port"),
            PortSpec::heat(sid("combustion_heat"), PortRole::EffortIn)
                .expect("gas combustion_heat port"),
            PortSpec::heat(sid("exhaust_heat"), PortRole::EffortIn)
                .expect("gas exhaust_heat port"),
            PortSpec::signal_in(sid("fuel_scale"), nz(1)),
        ];
        Self { card, ports }
    }

    fn evaluate(
        &self,
        old: &GasCylinderState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<GasEval, OttoComponentError> {
        let f_crank = inputs[0]; // -omega_mid via bond
        let t_flame = inputs[1];
        let t_amb = inputs[2];
        let fuel_scale = inputs[3].clamp(0.0, 2.0);
        if !(t_flame > 0.0) {
            return Err(OttoComponentError::InvalidTemperature(t_flame));
        }
        if !(t_amb > 0.0) {
            return Err(OttoComponentError::InvalidTemperature(t_amb));
        }

        let omega_mid = -f_crank;
        let dtheta = omega_mid * dt_s;
        let th0 = old.theta_rad;
        let th1 = th0 + dtheta;
        let dth1_df = -dt_s;

        let v0 = self.card.effective_volume_m3(th0);
        let v1 = self.card.effective_volume_m3(th1);
        let dv1_dth1 = self.card.deffective_volume_dtheta(th1);
        let dv1_df = dv1_dth1 * dth1_df;

        // Cancellation-free secant `dv / dtheta` when both endpoints lie inside the
        // closed-valve stroke [π, 3π], eliminating catastrophic cancellation as dtheta -> 0.
        let phi0 = th0.rem_euclid(FOUR_STROKE_RAD);
        let phi1_wrapped = th1.rem_euclid(FOUR_STROKE_RAD);
        let both_closed = (PI..3.0 * PI).contains(&phi0)
            && (PI..3.0 * PI).contains(&phi1_wrapped)
            && dtheta.abs() < PI;
        let both_open = !(PI..3.0 * PI).contains(&phi0)
            && !(PI..3.0 * PI).contains(&phi1_wrapped)
            && dtheta.abs() < PI;

        let (dv, dv_over_dtheta) = if both_open {
            (0.0, 0.0)
        } else if both_closed {
            let r = self.card.crank_radius_m;
            let l = self.card.connecting_rod_m;
            let th_mid = 0.5 * (th0 + th1);
            let s0 = th0.sin();
            let s1 = th1.sin();
            let rod0 = (l * l - (r * s0) * (r * s0)).sqrt();
            let rod1 = (l * l - (r * s1) * (r * s1)).sqrt();
            let dx_over_dth = r * th_mid.sin() * sinc(0.5 * dtheta)
                + (r * r) * (th0 + th1).sin() * sinc(dtheta) / (rod0 + rod1);
            let dvdth = self.card.piston_area_m2() * dx_over_dth;
            (dvdth * dtheta, dvdth)
        } else {
            let dv_raw = v1 - v0;
            let dvdth = if dtheta.abs() > 1.0e-12 {
                dv_raw / dtheta
            } else {
                self.card.deffective_volume_dtheta(0.5 * (th0 + th1))
            };
            (dv_raw, dvdth)
        };

        // Exact log-volume ratio ln(V1 / V0) = ln(1 + dv / v0)
        let u_v = dv / v0;
        let ln_v = u_v.ln_1p();
        let inv_v_log = ln1p_over_u(u_v) / v0;
        let dln_v_df = dv1_df / v1;

        // Smooth Wiebe combustion heat released across [phi0, phi1] (forward crank motion).
        let phi1 = phi0 + dtheta; // local unwrapped end angle within step
        let q_fuel_max = self.card.fuel_energy_per_cycle_j * fuel_scale;
        let (q_comb_j, dq_comb_j_df) = if dtheta > 0.0 && q_fuel_max > 0.0 {
            let xb0 = self.card.wiebe_burn_fraction(phi0);
            let xb1 = self.card.wiebe_burn_fraction(phi1);
            let dxb = (xb1 - xb0).max(0.0);
            let dxb_dphi1 = if xb1 > xb0 {
                self.card.dwiebe_dphi(phi1)
            } else {
                0.0
            };
            (q_fuel_max * dxb, q_fuel_max * dxb_dphi1 * dth1_df)
        } else {
            (0.0, 0.0)
        };

        // Wall + smooth C^1 cam-lifted exhaust/intake scavenge thermal conductance.
        // Zero with zero slope at BDC valve closing/opening (π and 3π), peaking at 4π/0.
        let phi_mid = (0.5 * (th0 + th1)).rem_euclid(FOUR_STROKE_RAD);
        let (valve_w, dvalve_dphi) = if (PI..3.0 * PI).contains(&phi_mid) {
            (0.0, 0.0)
        } else {
            let u = (phi_mid - 3.0 * PI).rem_euclid(FOUR_STROKE_RAD);
            (0.5 * (1.0 - u.cos()), 0.5 * u.sin())
        };
        let h_tot = self.card.wall_conductance_w_per_k + self.card.exhaust_conductance_w_per_k * valve_w;
        let g_dt = h_tot * dt_s;
        let dg_dt_df = dt_s * self.card.exhaust_conductance_w_per_k * dvalve_dphi * (-0.5 * dt_s);

        let m = self.card.trapped_mass_kg();
        let c_cap = m * self.card.cv_j_kg_k();
        let m_r = m * AIR_GAS_CONSTANT_J_KG_K;

        // Closed-form exact linear solve for T1:
        // c_cap * (T1 - T0) = -m_r * T_mid * ln(V1/V0) + q_comb_j - g_dt * (T_mid - t_amb)
        let alpha_v = m_r * ln_v;
        let dalpha_df = m_r * dln_v_df;
        let a_den = c_cap + 0.5 * alpha_v + 0.5 * g_dt;
        if !(a_den > 0.0) {
            return Err(OttoComponentError::InnerSolveFailed("non-positive gas thermal denominator"));
        }
        let b_num = (c_cap - 0.5 * alpha_v - 0.5 * g_dt) * old.temp_k + q_comb_j + g_dt * t_amb;
        let temp1 = b_num / a_den;
        if !(temp1.is_finite() && temp1 > 1.0) {
            return Err(OttoComponentError::InnerSolveFailed("non-physical gas temperature"));
        }
        let da_df = 0.5 * (dalpha_df + dg_dt_df);
        let db_df = -0.5 * (dalpha_df + dg_dt_df) * old.temp_k + dq_comb_j_df + dg_dt_df * t_amb;
        let dtemp1_df = (db_df * a_den - b_num * da_df) / (a_den * a_den);

        let t_mid = 0.5 * (old.temp_k + temp1);
        let dtmid_df = 0.5 * dtemp1_df;

        // Exact discrete-gradient work & net gas torque on crankshaft:
        // tau_gas = (m_r * t_mid / V_log - P_atm) * (dv / dtheta),
        // work_j  = tau_gas * dtheta = m_r * t_mid * ln(V1/V0) - P_atm * dv.
        let p_work = m_r * t_mid * inv_v_log;
        let tau_gas = (p_work - self.card.ambient_pressure_pa) * dv_over_dtheta;
        let work_j = m_r * t_mid * ln_v - self.card.ambient_pressure_pa * dv;
        let dwork_df =
            m_r * (dtmid_df * ln_v + t_mid * dln_v_df) - self.card.ambient_pressure_pa * dv1_df;

        let dtau_df_crank = if dtheta.abs() > 1.0e-6 {
            (dwork_df * dtheta - work_j * (-dt_s)) / (dtheta * dtheta)
        } else {
            // Smooth Taylor tangent as dtheta -> 0 (no 1/dtheta^2 cancellation)
            let p_mid = m_r * t_mid / v0;
            let dp_df = (m_r / v0) * dtmid_df - (p_mid / v0) * (0.5 * dv1_df);
            let r = self.card.crank_radius_m;
            let l = self.card.connecting_rod_m;
            let s = th0.sin();
            let c = th0.cos();
            let rod = (l * l - (r * s) * (r * s)).sqrt();
            let d2x_dth2 = if both_closed {
                let d_rod = -(r * r * s * c) / rod;
                let term = 1.0 + (r * c) / rod;
                let d_term = (-r * s * rod - r * c * d_rod) / (rod * rod);
                r * (c * term + s * d_term)
            } else {
                0.0
            };
            let d2v_dth2 = self.card.piston_area_m2() * d2x_dth2;
            dp_df * dv_over_dtheta
                + (p_work - self.card.ambient_pressure_pa) * (0.5 * d2v_dth2 * dth1_df)
        };

        let q_loss_j = g_dt * (t_mid - t_amb);
        let dq_loss_j_df = dg_dt_df * (t_mid - t_amb) + g_dt * dtmid_df;

        let q_comb_w = q_comb_j / dt_s;
        let q_loss_w = -q_loss_j / dt_s;
        let dq_comb_df_crank = dq_comb_j_df / dt_s;
        let dq_loss_df_crank = -dq_loss_j_df / dt_s;

        // Exact endpoint energy difference (matches GasCylinderState::stored_energy_j to ULP)
        let e0 = old.stored_energy_j(&self.card);
        let e1 = c_cap * temp1 + self.card.ambient_pressure_pa * v1;
        let stored_change_j = e1 - e0;

        // Second-Law irreversibility: combustion heat transfer (t_flame -> t_mid)
        // + exhaust/wall heat transfer (t_mid -> t_amb). Never mask a temperature inversion.
        if q_comb_j > 0.0 && t_mid >= t_flame {
            return Err(OttoComponentError::InnerSolveFailed(
                "gas temperature reached or exceeded combustion flame reservoir",
            ));
        }
        let s_comb = if q_comb_j > 0.0 {
            q_comb_j * (t_flame - t_mid) / (t_mid * t_flame)
        } else {
            0.0
        };
        let dt_loss = t_mid - t_amb;
        let s_loss = g_dt * (dt_loss * dt_loss) / (t_amb * t_mid);
        let entropy_gen_j_per_k = s_comb + s_loss;

        let p_end = m_r * temp1 / v1;
        let scale_j = e0.abs().max(e1.abs()).max(1.0)
            + work_j.abs()
            + q_comb_j.abs()
            + q_loss_j.abs();

        Ok(GasEval {
            theta1: th1,
            temp1,
            p_end,
            tau_gas,
            q_comb_w,
            q_loss_w,
            work_j,
            q_comb_j,
            stored_change_j,
            entropy_gen_j_per_k,
            dtau_df_crank,
            dq_comb_df_crank,
            dq_loss_df_crank,
            scale_j,
        })
    }
}

impl Component for GasCylinderComponent {
    type State = GasCylinderState;
    type Error = OttoComponentError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(state.stored_energy_j(&self.card))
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
        check_step_and_inputs(dt_s, inputs, cx)?;
        let ev = self.evaluate(old, dt_s, inputs)?;

        let new_cycle = (ev.theta1 / FOUR_STROKE_RAD).floor() as i64;
        new.theta_rad = ev.theta1;
        new.temp_k = ev.temp1;
        new.pressure_pa = ev.p_end;
        new.peak_pressure_pa = old.peak_pressure_pa.max(ev.p_end);
        new.peak_temp_k = old.peak_temp_k.max(ev.temp1);

        if new_cycle > old.max_cycle_reached {
            new.last_cycle_work_j = old.cur_cycle_work_j + ev.work_j;
            new.last_cycle_heat_in_j = old.cur_cycle_heat_in_j + ev.q_comb_j;
            new.cur_cycle_work_j = 0.0;
            new.cur_cycle_heat_in_j = 0.0;
            new.completed_cycles =
                old.completed_cycles + (new_cycle - old.max_cycle_reached) as u64;
            new.max_cycle_reached = new_cycle;
        } else {
            new.cur_cycle_work_j = old.cur_cycle_work_j + ev.work_j;
            new.cur_cycle_heat_in_j = old.cur_cycle_heat_in_j + ev.q_comb_j;
            new.last_cycle_work_j = old.last_cycle_work_j;
            new.last_cycle_heat_in_j = old.last_cycle_heat_in_j;
            new.completed_cycles = old.completed_cycles;
            new.max_cycle_reached = old.max_cycle_reached;
        }

        outputs[0] = ev.tau_gas;
        outputs[1] = ev.q_comb_w;
        outputs[2] = ev.q_loss_w;

        Ok(Proposal::Step(Receipt {
            stored_change_j: ev.stored_change_j,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: ev.entropy_gen_j_per_k,
            energy_tolerance_j: 512.0 * f64::EPSILON * ev.scale_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for GasCylinderComponent {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        let ev = self.evaluate(old, dt_s, inputs)?;
        let df = d_inputs[0];
        d_outputs[0] = ev.dtau_df_crank * df;
        d_outputs[1] = ev.dq_comb_df_crank * df;
        d_outputs[2] = ev.dq_loss_df_crank * df;
        // Include exact analytic sensitivity wrt t_amb (inputs[2]) and fuel_scale (inputs[3])
        // via tiny central difference only when perturbed (conformance check).
        for idx in [2_usize, 3_usize] {
            if d_inputs[idx] != 0.0 {
                let h = (1.0e-6 * inputs[idx].abs()).max(1.0e-6);
                let mut ip = [inputs[0], inputs[1], inputs[2], inputs[3]];
                let mut im = ip;
                ip[idx] += h;
                im[idx] = if idx == 2 { (im[idx] - h).max(1.0) } else { (im[idx] - h).max(0.0) };
                let denom = ip[idx] - im[idx];
                if denom > 0.0 {
                    let ep = self.evaluate(old, dt_s, &ip)?;
                    let em = self.evaluate(old, dt_s, &im)?;
                    d_outputs[0] += ((ep.tau_gas - em.tau_gas) / denom) * d_inputs[idx];
                    d_outputs[1] += ((ep.q_comb_w - em.q_comb_w) / denom) * d_inputs[idx];
                    d_outputs[2] += ((ep.q_loss_w - em.q_loss_w) / denom) * d_inputs[idx];
                }
            }
        }
        Ok(())
    }

    fn vjp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        let ev = self.evaluate(old, dt_s, inputs)?;
        bar_inputs[0] = bar_outputs[0] * ev.dtau_df_crank
            + bar_outputs[1] * ev.dq_comb_df_crank
            + bar_outputs[2] * ev.dq_loss_df_crank;
        bar_inputs[1] = 0.0;
        bar_inputs[2] = 0.0;
        bar_inputs[3] = 0.0;
        if bar_outputs.iter().any(|&v| v != 0.0) {
            for idx in [2_usize, 3_usize] {
                let h = (1.0e-6 * inputs[idx].abs()).max(1.0e-6);
                let mut ip = [inputs[0], inputs[1], inputs[2], inputs[3]];
                let mut im = ip;
                ip[idx] += h;
                im[idx] = if idx == 2 { (im[idx] - h).max(1.0) } else { (im[idx] - h).max(0.0) };
                let denom = ip[idx] - im[idx];
                if denom > 0.0 {
                    let ep = self.evaluate(old, dt_s, &ip)?;
                    let em = self.evaluate(old, dt_s, &im)?;
                    bar_inputs[idx] = bar_outputs[0] * ((ep.tau_gas - em.tau_gas) / denom)
                        + bar_outputs[1] * ((ep.q_comb_w - em.q_comb_w) / denom)
                        + bar_outputs[2] * ((ep.q_loss_w - em.q_loss_w) / denom);
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// 1. SliderCrankFlywheelComponent (flywheel inertia + bearings + Prony brake)
// ============================================================================

/// Accepted state of [`SliderCrankFlywheelComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct FlywheelState {
    /// Continuous crank angle [rad].
    pub theta_rad: f64,
    /// Crankshaft angular velocity [rad/s].
    pub omega_rad_s: f64,
}

impl FlywheelState {
    /// Start at compression BDC (`theta = π`) with `card.initial_rpm`.
    #[must_use]
    pub fn initial(card: &OttoEngineCard) -> Self {
        Self {
            theta_rad: PI,
            omega_rad_s: card.initial_rpm * TAU / 60.0,
        }
    }

    /// Flywheel rotational kinetic energy `0.5 * I * omega^2` [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &OttoEngineCard) -> f64 {
        0.5 * card.flywheel_inertia_kg_m2 * self.omega_rad_s * self.omega_rad_s
    }
}

/// Rotating crankshaft and flywheel driven by cylinder gas torque against bearing + brake drag.
#[derive(Debug, Clone)]
pub struct SliderCrankFlywheelComponent {
    card: OttoEngineCard,
    ports: [PortSpec; 2],
}

struct FlywheelEval {
    theta1: f64,
    omega1: f64,
    omega_mid: f64,
    q_heat: f64,
    stored_change_j: f64,
    dissipated_j: f64,
    domega_mid_dtau: f64,
    dq_heat_dtau: f64,
    scale_j: f64,
}

impl SliderCrankFlywheelComponent {
    /// Build a new flywheel component from the declared card.
    #[must_use]
    pub fn new(card: OttoEngineCard) -> Self {
        let ports = [
            PortSpec::power(
                sid("gas"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::EffortIn,
                nz(1),
            )
            .expect("flywheel gas port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("flywheel heat port"),
        ];
        Self { card, ports }
    }

    fn drag_torque(&self, w_mid: f64) -> (f64, f64) {
        let x = w_mid / BRAKE_V_REG_RAD_S;
        let th = x.tanh();
        let sech2 = 1.0 - th * th;
        let tau_drag =
            self.card.bearing_viscous_nm_s_per_rad * w_mid + self.card.prony_brake_torque_nm * th;
        let dtau_dw = self.card.bearing_viscous_nm_s_per_rad
            + self.card.prony_brake_torque_nm * sech2 / BRAKE_V_REG_RAD_S;
        (tau_drag, dtau_dw)
    }

    fn evaluate(
        &self,
        old: &FlywheelState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<FlywheelEval, OttoComponentError> {
        let tau_gas = inputs[0];
        let t_sink = inputs[1];
        if !(t_sink > 0.0) {
            return Err(OttoComponentError::InvalidTemperature(t_sink));
        }

        let inertia = self.card.flywheel_inertia_kg_m2;
        let w0 = old.omega_rad_s;

        // Strictly monotone implicit midpoint solve for w1:
        // R(w1) = I * (w1 - w0) / dt - (tau_gas - tau_drag(w_mid)) = 0
        let eval_res = |w_try: f64| -> (f64, f64, f64) {
            let w_mid = 0.5 * (w0 + w_try);
            let (tau_drag, dtau_dw) = self.drag_torque(w_mid);
            let res = inertia * (w_try - w0) / dt_s - tau_gas + tau_drag;
            let dr = inertia / dt_s + 0.5 * dtau_dw;
            let scale = (inertia * (w_try.abs() + w0.abs() + 1.0) / dt_s)
                + tau_gas.abs()
                + tau_drag.abs()
                + 1.0;
            (res, dr, scale)
        };

        let mut w1 = w0;
        let mut lo: Option<f64> = None;
        let mut hi: Option<f64> = None;
        let mut dr_dw1 = inertia / dt_s;
        let mut converged = false;
        for _ in 0..64 {
            let (res, dr, scale) = eval_res(w1);
            dr_dw1 = dr;
            if res.abs() <= 4.0 * f64::EPSILON * scale {
                converged = true;
                break;
            }
            if res < 0.0 {
                if lo.is_none_or(|a| w1 > a) {
                    lo = Some(w1);
                }
            } else if hi.is_none_or(|b| w1 < b) {
                hi = Some(w1);
            }
            let cand = w1 - (res / dr).clamp(-500.0, 500.0);
            w1 = match (lo, hi) {
                (Some(a), Some(b)) if cand > a && cand < b => cand,
                (Some(a), Some(b)) => {
                    if (b - a).abs() <= 1.0e-14 * (a.abs() + b.abs() + 1.0) {
                        w1 = 0.5 * (a + b);
                        dr_dw1 = eval_res(w1).1;
                        converged = true;
                        break;
                    }
                    0.5 * (a + b)
                }
                _ => cand,
            };
        }
        if !converged || !w1.is_finite() {
            return Err(OttoComponentError::InnerSolveFailed("flywheel Newton did not converge"));
        }

        let w_mid = 0.5 * (w0 + w1);
        let theta1 = old.theta_rad + w_mid * dt_s;
        let (tau_drag, dtau_dw) = self.drag_torque(w_mid);
        let e0 = 0.5 * inertia * w0 * w0;
        let e1 = 0.5 * inertia * w1 * w1;
        let stored_change_j = e1 - e0;
        let dissipated_j = (tau_drag * w_mid * dt_s).max(0.0);
        let q_heat = -dissipated_j / dt_s;

        let dw1_dtau = 1.0 / dr_dw1;
        let dwmid_dtau = 0.5 * dw1_dtau;
        let dq_heat_dtau = -(dtau_dw * w_mid + tau_drag) * dwmid_dtau;

        let scale_j = e0.abs().max(e1.abs()).max(1.0)
            + (tau_gas * w_mid * dt_s).abs()
            + dissipated_j;

        Ok(FlywheelEval {
            theta1,
            omega1: w1,
            omega_mid: w_mid,
            q_heat,
            stored_change_j,
            dissipated_j,
            domega_mid_dtau: dwmid_dtau,
            dq_heat_dtau,
            scale_j,
        })
    }
}

impl Component for SliderCrankFlywheelComponent {
    type State = FlywheelState;
    type Error = OttoComponentError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(state.stored_energy_j(&self.card))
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
        check_step_and_inputs(dt_s, inputs, cx)?;
        let ev = self.evaluate(old, dt_s, inputs)?;
        let t_sink = inputs[1];
        new.theta_rad = ev.theta1;
        new.omega_rad_s = ev.omega1;

        outputs[0] = ev.omega_mid;
        outputs[1] = ev.q_heat;

        Ok(Proposal::Step(Receipt {
            stored_change_j: ev.stored_change_j,
            dissipated_j: ev.dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: ev.dissipated_j / t_sink,
            energy_tolerance_j: 256.0 * f64::EPSILON * ev.scale_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for SliderCrankFlywheelComponent {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        let ev = self.evaluate(old, dt_s, inputs)?;
        d_outputs[0] = ev.domega_mid_dtau * d_inputs[0];
        d_outputs[1] = ev.dq_heat_dtau * d_inputs[0];
        Ok(())
    }

    fn vjp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        let ev = self.evaluate(old, dt_s, inputs)?;
        bar_inputs[0] =
            bar_outputs[0] * ev.domega_mid_dtau + bar_outputs[1] * ev.dq_heat_dtau;
        bar_inputs[1] = 0.0;
        Ok(())
    }
}

// ============================================================================
// Sealed OttoFourStrokeSystem facade
// ============================================================================

/// Telemetry snapshot of the convergence-architecture Otto four-stroke engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OttoDynamicSnapshot {
    /// Simulation time [s].
    pub time_s: f64,
    /// Accepted `fs_system::System` steps.
    pub steps: u64,
    /// Continuous crank angle [rad].
    pub crank_angle_rad: f64,
    /// Four-stroke cycle angle in `[0, 4π)`.
    pub cycle_angle_rad: f64,
    /// Emergent crankshaft angular velocity [rad/s].
    pub omega_rad_s: f64,
    /// Emergent engine speed [RPM].
    pub engine_rpm: f64,
    /// Current cylinder gas pressure [Pa].
    pub cylinder_pressure_pa: f64,
    /// Current cylinder gas temperature [K].
    pub cylinder_temp_k: f64,
    /// Current active cylinder volume [m^3].
    pub cylinder_volume_m3: f64,
    /// Peak cylinder pressure observed so far [Pa].
    pub peak_pressure_pa: f64,
    /// Peak cylinder temperature observed so far [K].
    pub peak_temp_k: f64,
    /// Completed `4π` four-stroke cycles.
    pub completed_cycles: u64,
    /// Indicated net work `∮ (P - P_atm) dV` of the last completed cycle [J].
    pub last_cycle_work_j: f64,
    /// Combustion heat released in the last completed cycle [J].
    pub last_cycle_heat_in_j: f64,
    /// Emergent indicated thermal efficiency `W_cycle / Q_in` of last completed cycle.
    pub emergent_thermal_efficiency: f64,
    /// First-Law cumulative energy residual in `fs_system::Ledger` [J].
    pub ledger_energy_residual_j: f64,
    /// Second-Law cumulative entropy generated in `fs_system::Ledger` [J/K].
    pub ledger_entropy_generated_j_per_k: f64,
    /// Cumulative heat delivered by `combustion_flame` sink (negative = delivered into gas) [J].
    pub combustion_sink_heat_j: f64,
    /// Cumulative heat absorbed by `exhaust_and_wall` sink [J].
    pub exhaust_wall_heat_j: f64,
    /// Cumulative mechanical work dissipated in `brake_and_bearings` sink [J].
    pub brake_bearing_heat_j: f64,
}

/// Sealed two-component US 194,047 Otto four-stroke engine stepped by [`fs_system::System`].
pub struct OttoFourStrokeSystem {
    card: OttoEngineCard,
    system: System,
    fuel_scale: Rc<RefCell<f64>>,
    n_gas: NodeId,
    n_fly: NodeId,
    pool: ArenaPool,
    gate: CancelGate,
    step_seq: u64,
}

impl OttoFourStrokeSystem {
    /// Construct and seal a new four-stroke Otto engine on `fs_system::System`.
    ///
    /// # Errors
    /// Returns [`OttoComponentError::InvalidCard`] on invalid geometry or thermodynamics.
    pub fn new(card: OttoEngineCard) -> Result<Self, OttoComponentError> {
        card.validate()?;
        let fuel_scale = Rc::new(RefCell::new(1.0_f64));

        let mut b = SystemBuilder::new();
        let n_gas = b
            .add_with_tangent(
                "gas_cylinder",
                GasCylinderComponent::new(card),
                GasCylinderState::fresh_charge_at_bdc(&card),
            )
            .expect("add gas_cylinder");
        let n_fly = b
            .add_with_tangent(
                "crank_flywheel",
                SliderCrankFlywheelComponent::new(card),
                FlywheelState::initial(&card),
            )
            .expect("add crank_flywheel");

        let p_gas_crank = b.port(n_gas, "crank").expect("gas.crank");
        let p_gas_comb = b.port(n_gas, "combustion_heat").expect("gas.combustion_heat");
        let p_gas_exh = b.port(n_gas, "exhaust_heat").expect("gas.exhaust_heat");
        let p_gas_fuel = b.port(n_gas, "fuel_scale").expect("gas.fuel_scale");

        let p_fly_gas = b.port(n_fly, "gas").expect("fly.gas");
        let p_fly_heat = b.port(n_fly, "heat").expect("fly.heat");

        // Energy-conserving power bond: cylinder gas <-> slider-crank flywheel
        b.bond(p_gas_crank, p_fly_gas).expect("bond gas<->flywheel");

        // Named thermal reservoirs in fs_system::Ledger
        b.heat_route(
            p_gas_comb,
            &[],
            Some(
                heat_sink("combustion_flame", COMBUSTION_FLAME_TEMP_K)
                    .expect("combustion_flame sink"),
            ),
            RouteTemperature::Fixed(COMBUSTION_FLAME_TEMP_K),
        )
        .expect("route combustion_flame");
        b.heat_route(
            p_gas_exh,
            &[],
            Some(heat_sink("exhaust_and_wall", card.ambient_temp_k).expect("exhaust_and_wall sink")),
            RouteTemperature::Fixed(card.ambient_temp_k),
        )
        .expect("route exhaust_and_wall");
        b.heat_route(
            p_fly_heat,
            &[],
            Some(
                heat_sink("brake_and_bearings", card.ambient_temp_k)
                    .expect("brake_and_bearings sink"),
            ),
            RouteTemperature::Fixed(card.ambient_temp_k),
        )
        .expect("route brake_and_bearings");

        {
            let fs = Rc::clone(&fuel_scale);
            b.boundary(p_gas_fuel, Box::new(move |_t0, _dt, out| out[0] = *fs.borrow()))
                .expect("boundary gas.fuel_scale");
        }

        let mut system = b.seal().expect("seal OttoFourStrokeSystem");
        let mut cfg = SolveConfig::default();
        cfg.max_iterations = 32;
        system.set_config(cfg);

        Ok(Self {
            card,
            system,
            fuel_scale,
            n_gas,
            n_fly,
            pool: ArenaPool::new(ArenaConfig::default()),
            gate: CancelGate::new_clock_free(),
            step_seq: 0,
        })
    }

    /// Declared engine card.
    #[must_use]
    pub const fn card(&self) -> &OttoEngineCard {
        &self.card
    }

    /// Set throttle / fuel-admission scale (`0.0` = fuel cutoff, `1.0` = nominal charge).
    pub fn set_fuel_scale(&mut self, scale: f64) {
        if scale.is_finite() {
            *self.fuel_scale.borrow_mut() = scale.clamp(0.0, 2.0);
        }
    }

    /// Cumulative energy and entropy ledger owned by `fs_system::System`.
    #[must_use]
    pub fn ledger(&self) -> &Ledger {
        self.system.ledger()
    }

    /// Tarjan SCC block shape `(total_blocks, looped_blocks)`.
    #[must_use]
    pub fn plan_shape(&self) -> (usize, usize) {
        self.system.plan_shape()
    }

    /// Advance the sealed `fs_system::System` by one step `dt_s` [s].
    ///
    /// # Errors
    /// Propagates any [`SystemError`] from `fs_system::System::step`.
    pub fn step(&mut self, dt_s: f64) -> Result<StepReport, SystemError> {
        let key = StreamKey {
            seed: 0x0770_1877,
            kernel_id: 1,
            tile: 0,
            iteration: self.step_seq,
        };
        let gate = &self.gate;
        let system = &mut self.system;
        let report = self.pool.scope(|arena| {
            let cx = Cx::new(gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            system.step(dt_s, &cx)
        })?;
        self.step_seq += 1;
        Ok(report)
    }

    /// Advance for `duration_s` using deterministic substeps of at most `max_substep_s` [s].
    ///
    /// # Errors
    /// Propagates any [`SystemError`] if `duration_s` is invalid or any substep refuses.
    pub fn advance(&mut self, duration_s: f64, max_substep_s: f64) -> Result<usize, SystemError> {
        if !duration_s.is_finite() || duration_s <= 0.0 {
            return Err(SystemError::Step { dt_s: duration_s });
        }
        let sub = if max_substep_s.is_finite() && max_substep_s > 0.0 {
            max_substep_s
        } else {
            DEFAULT_SUBSTEP_S
        };
        let n = (duration_s / sub).ceil().max(1.0) as usize;
        let dt = duration_s / (n as f64);
        for _ in 0..n {
            self.step(dt)?;
        }
        Ok(n)
    }

    fn sink_heat_j(&self, name: &str) -> f64 {
        self.system
            .ledger()
            .sinks
            .iter()
            .find(|s| s.name == name)
            .map_or(0.0, |s| s.heat_j.value())
    }

    /// Capture a complete telemetry and ledger snapshot.
    #[must_use]
    pub fn snapshot(&self) -> OttoDynamicSnapshot {
        let gas = self
            .system
            .state::<GasCylinderState>(self.n_gas)
            .expect("gas state");
        let fly = self
            .system
            .state::<FlywheelState>(self.n_fly)
            .expect("flywheel state");
        let ledger = self.system.ledger();
        let eta = if gas.last_cycle_heat_in_j > 1.0e-9 {
            gas.last_cycle_work_j / gas.last_cycle_heat_in_j
        } else {
            0.0
        };
        OttoDynamicSnapshot {
            time_s: self.system.time_s(),
            steps: ledger.steps,
            crank_angle_rad: fly.theta_rad,
            cycle_angle_rad: fly.theta_rad.rem_euclid(FOUR_STROKE_RAD),
            omega_rad_s: fly.omega_rad_s,
            engine_rpm: fly.omega_rad_s * 60.0 / TAU,
            cylinder_pressure_pa: gas.pressure_pa,
            cylinder_temp_k: gas.temp_k,
            cylinder_volume_m3: self.card.effective_volume_m3(gas.theta_rad),
            peak_pressure_pa: gas.peak_pressure_pa,
            peak_temp_k: gas.peak_temp_k,
            completed_cycles: gas.completed_cycles,
            last_cycle_work_j: gas.last_cycle_work_j,
            last_cycle_heat_in_j: gas.last_cycle_heat_in_j,
            emergent_thermal_efficiency: eta,
            ledger_energy_residual_j: ledger.energy_residual_j(),
            ledger_entropy_generated_j_per_k: ledger.entropy_generated_j_per_k(),
            combustion_sink_heat_j: self.sink_heat_j("combustion_flame"),
            exhaust_wall_heat_j: self.sink_heat_j("exhaust_and_wall"),
            brake_bearing_heat_j: self.sink_heat_j("brake_and_bearings"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_ports::component::conformance::{Case, check_component, check_port_tangent};

    fn with_cx<F: FnOnce(&Cx<'_>)>(f: F) {
        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();
        let key = StreamKey {
            seed: 1877,
            kernel_id: 2,
            tile: 0,
            iteration: 0,
        };
        pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            f(&cx);
        });
    }

    #[test]
    fn both_otto_components_pass_fs_ports_conformance_and_tangents() {
        let card = OttoEngineCard::nominal_1877_four_stroke();
        with_cx(|cx| {
            let gas = GasCylinderComponent::new(card);
            let gas_stale = GasCylinderState::fresh_charge_at_bdc(&card);
            // Check all four stroke regimes including dead-stop Taylor tangent, active Wiebe burn, and open exhaust.
            let gas_regimes: [(&str, f64, f64, f64, f64); 4] = [
                ("mid-compression", 1.5 * PI, 420.0, 300_000.0, -20.0),
                ("dead-stop-taylor", 1.5 * PI, 420.0, 300_000.0, 0.0),
                ("active-wiebe-combustion", TAU + 0.05, 650.0, 900_000.0, -25.0),
                ("open-valve-exhaust", 3.5 * PI, 900.0, 300_000.0, -25.0),
            ];
            for (label, theta_rad, temp_k, pressure_pa, f_crank) in gas_regimes {
                let gas_s0 = GasCylinderState {
                    theta_rad,
                    temp_k,
                    pressure_pa,
                    cur_cycle_work_j: 0.0,
                    cur_cycle_heat_in_j: 0.0,
                    last_cycle_work_j: 0.0,
                    last_cycle_heat_in_j: 0.0,
                    peak_pressure_pa: pressure_pa,
                    peak_temp_k: temp_k,
                    completed_cycles: 0,
                    max_cycle_reached: 0,
                };
                let gas_in = [f_crank, COMBUSTION_FLAME_TEMP_K, AMBIENT_TEMP_K, 1.0];
                let gas_case = Case {
                    state: &gas_s0,
                    stale: &gas_stale,
                    dt_s: DEFAULT_SUBSTEP_S,
                    inputs: &gas_in,
                };
                check_component(&gas, &gas_case, cx)
                    .unwrap_or_else(|e| panic!("GasCylinderComponent conformance ({label}): {e:?}"));
                check_port_tangent(&gas, &gas_case, 1.0e-5, 1.0e-6, cx)
                    .unwrap_or_else(|e| panic!("GasCylinderComponent PortTangent ({label}): {e:?}"));
            }

            let fly = SliderCrankFlywheelComponent::new(card);
            let fly_s0 = FlywheelState::initial(&card);
            let fly_stale = FlywheelState {
                theta_rad: 0.0,
                omega_rad_s: 5.0,
            };
            let fly_in = [25.0, AMBIENT_TEMP_K];
            let fly_case = Case {
                state: &fly_s0,
                stale: &fly_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &fly_in,
            };
            check_component(&fly, &fly_case, cx).expect("SliderCrankFlywheelComponent conformance");
            check_port_tangent(&fly, &fly_case, 1.0e-5, 1.0e-7, cx)
                .expect("SliderCrankFlywheelComponent PortTangent");
        });
    }

    #[test]
    fn emergent_otto_efficiency_tracks_compression_ratio_and_closes_ledger() {
        // Near-ideal Otto limit (zero wall loss, brief combustion right at TDC):
        // emergent cycle efficiency W_ind / Q_fuel must match 1 - r_c^(1 - gamma).
        for (rc, expected_min, expected_max) in [(4.5_f64, 0.39, 0.46), (8.0_f64, 0.50, 0.57)] {
            let mut card = OttoEngineCard::nominal_1877_four_stroke();
            card.compression_ratio = rc;
            card.wall_conductance_w_per_k = 0.0;
            card.combustion_start_rad = TAU - 0.03;
            card.combustion_duration_rad = 0.08;
            let mut sys = OttoFourStrokeSystem::new(card).expect("build Otto");
            assert_eq!(sys.plan_shape(), (1, 1));
            sys.advance(1.5, DEFAULT_SUBSTEP_S).expect("run 2+ cycles");
            let snap = sys.snapshot();
            assert!(snap.completed_cycles >= 2, "must complete >= 2 cycles: {}", snap.completed_cycles);
            let eta_ideal = card.ideal_otto_efficiency();
            assert!(
                snap.emergent_thermal_efficiency >= expected_min
                    && snap.emergent_thermal_efficiency <= expected_max
                    && (snap.emergent_thermal_efficiency - eta_ideal).abs() < 0.05,
                "r_c={rc}: emergent eta={:.4} vs ideal Otto 1 - r_c^(1-gamma)={:.4}",
                snap.emergent_thermal_efficiency,
                eta_ideal
            );
            assert!(
                snap.ledger_energy_residual_j.abs() < 1.0e-7,
                "First-Law residual at r_c={rc}: {} J",
                snap.ledger_energy_residual_j
            );
            assert!(
                snap.ledger_entropy_generated_j_per_k > 0.5,
                "Second-Law entropy at r_c={rc}: {} J/K",
                snap.ledger_entropy_generated_j_per_k
            );
        }
    }

    #[test]
    fn combustion_sustains_engine_against_brake_while_fuel_cutoff_coasts_down() {
        let card = OttoEngineCard::nominal_1877_four_stroke();
        let mut fired = OttoFourStrokeSystem::new(card).expect("fired Otto");
        let mut cutoff = OttoFourStrokeSystem::new(card).expect("cutoff Otto");
        cutoff.set_fuel_scale(0.0);

        fired.advance(2.0, DEFAULT_SUBSTEP_S).expect("fired run");
        cutoff.advance(2.0, DEFAULT_SUBSTEP_S).expect("cutoff run");

        let sf = fired.snapshot();
        let sc = cutoff.snapshot();

        assert!(
            sf.engine_rpm > 140.0,
            "fired engine must sustain speed against 8 N·m Prony brake: {:.1} RPM",
            sf.engine_rpm
        );
        let p_comp_adiabatic =
            card.ambient_pressure_pa * card.compression_ratio.powf(card.gamma);
        assert!(
            sf.peak_pressure_pa > p_comp_adiabatic * 1.3
                && sf.peak_pressure_pa > sc.peak_pressure_pa * 1.3,
            "combustion must raise peak cylinder pressure well above adiabatic compression ({p_comp_adiabatic:.0} Pa) and cutoff ({:.0} Pa): fired {:.0} Pa",
            sc.peak_pressure_pa,
            sf.peak_pressure_pa
        );
        assert!(
            sf.brake_bearing_heat_j > 300.0,
            "engine must deliver sustained brake work into sink: {:.1} J",
            sf.brake_bearing_heat_j
        );
        assert!(
            sc.engine_rpm < 70.0 && sc.engine_rpm < sf.engine_rpm * 0.4,
            "fuel cutoff must coast down under brake/bearing drag: {:.1} RPM vs fired {:.1} RPM",
            sc.engine_rpm,
            sf.engine_rpm
        );
        assert!(sf.ledger_energy_residual_j.abs() < 1.0e-7);
        assert!(sc.ledger_energy_residual_j.abs() < 1.0e-7);
    }
}
