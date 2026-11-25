//! Convergence-architecture composition kernel for the FS-1903 pocket watch.
//!
//! Composes the pocket watch as seven independently conformant
//! [`fs_ports::component::Component`]s stepped atomically by
//! [`fs_system::System`] under a persistent [`fs_exec::CancelGate`],
//! [`fs_alloc::ArenaPool`], and [`fs_exec::Cx`]:
//!
//! 0. `arc` ([`ElectrothermalArcComponent`], `Class::Smooth`): high-voltage
//!    Paschen air breakdown, capacitor-bank discharge & continuous arc channel,
//!    Joule anode/cathode heating, Ampere transient magnetic field, and Holm
//!    contact micro-spot-welding.
//! 1. `magnetics` ([`MagneticsComponent`], `Class::Smooth`): N42 dipole field,
//!    HV arc Ampere pulse superposition, field gradient, steel pallet-lever
//!    magnetic torque, play-operator hairspring hysteresis, and 50 Hz AC degaussing.
//! 2. `barrel` ([`MainspringBarrelComponent`], `Class::Smooth` + [`PortTangent`]):
//!    preformed spiral mainspring elastic storage, manual crown winding, bridle
//!    slip, coil friction, and Arrhenius over-tempering relaxation.
//! 3. `train` ([`GoingTrainComponent`], `Class::Smooth` + [`PortTangent`]):
//!    4-stage 4,680:1 going train with Buckingham tooth-mesh efficiency and
//!    passive forward/recoil dissipation.
//! 4. `escapement` ([`EscapementBalanceComponent`], `Class::Smooth` + [`PortTangent`]):
//!    contact-dynamics Swiss lever escapement + balance oscillator (`Horology`).
//! 5. `resonator` (`fs_nlmodal::component::ModalStructure`, `Class::Smooth` +
//!    [`PortTangent`]): 12-mode structural resonator whose lowest 3 flexural
//!    eigenmodes come from `fs_plate::shell::modes_shell` on the 18k gold
//!    Bassine case shell.
//! 6. `thermal` ([`ThermalContinuumComponent`], `Class::Smooth`): 64×64
//!    enthalpy/phase-change/shallow-film continuum receiving ALL 6 mechanical,
//!    acoustic, and electrical-arc dissipation `HeatRoute`s and exchanging bench
//!    heat with named [`fs_system::HeatSink`]s (`propane_flame`, `ln2_bath`,
//!    `bench_ambient`, plus `arc_plasma_air`).
//!
//! Block schedule determined automatically by `fs-system` Tarjan SCC:
//! - Block 0 (acyclic): `arc`
//! - Block 1 (acyclic): `magnetics`
//! - Block 2 (3-node mechanical power loop): `barrel` ↔ `train` ↔ `escapement`
//! - Block 3 (acyclic): `resonator` (`ModalStructure`)
//! - Block 4 (acyclic): `thermal` (receives all 6 dissipation heat routes in the same step)

use core::cell::RefCell;
use core::f64::consts::TAU;
use core::fmt;
use core::num::NonZeroUsize;
use std::rc::Rc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_nlmodal::component::{
    ModalAcousticState, ModalAcousticTimeBudget, ModalAttachment, ModalStructure,
};
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};
use fs_system::{
    Checkpoint, CheckpointError, Ledger, NodeId, PortRef, RouteTemperature, SolveConfig,
    StepReport, System, SystemBuilder, SystemError, heat_sink,
};

use crate::acoustics::{AUDIO_SAMPLE_RATE_HZ, MODAL_COUNT, watch_mode_specs};
use crate::horology::{
    AcousticEvent, DELIVERY_WIND, Horology, Mainspring, MovementEnvironment, PartField, train,
    train_efficiency,
};
use crate::materials::{
    G0_M_S2, MU0, P_ATM_PA, T_REF_K, library, paschen_breakdown_voltage_v,
};
use crate::multiphysics::{
    CASE_OUTER_R_MM, DEGAUSS_DECAY_TAU_S, DEGAUSS_PEAK_FIELD_T, DEGAUSS_TOTAL_DURATION_S,
    MultiphysicsState, PerturbationInputs, TOURBILLON_CENTER_MM, n42_dipole_field_t,
    n42_dipole_mag_t, pallet_lever_magnetic_torque_nm,
};

/// Adiabatic air–propane flame reservoir temperature [K].
pub const FLAME_TEMPERATURE_K: f64 = 2_250.0;

/// Atmospheric liquid-nitrogen boiling bath temperature [K].
pub const LN2_BATH_TEMPERATURE_K: f64 = 77.355;

/// Effective atmospheric arc-plasma column reservoir temperature [K].
pub const ARC_PLASMA_TEMPERATURE_K: f64 = 4_000.0;

const R_GAS: f64 = 8.314_462_618;
const ARC_BENCH_SIGNAL_WIDTH: usize = 13;
const ARC_OUT_SIGNAL_WIDTH: usize = 10;
/// Discharge capacitor bank [F] (`1.0 µF` -> `112.5 J` at `15 kV`).
const ARC_CAPACITANCE_F: f64 = 1.0e-6;
/// RC decay time constant of the pulsed capacitive discharge channel [s].
const ARC_CAP_TAU_S: f64 = 0.012;

/// Refusal type shared by the watch's custom `fs_ports::component::Component`s.
#[derive(Debug, Clone, PartialEq)]
pub enum WatchComponentError {
    /// Cancellation was requested on `Cx`.
    Cancelled,
    /// Non-positive or non-finite step duration [s].
    InvalidStep(f64),
    /// Non-finite wire input.
    NonFiniteInput(&'static str),
    /// Non-positive or non-finite port temperature [K].
    InvalidTemperature(f64),
}

impl fmt::Display for WatchComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "watch component step cancelled"),
            Self::InvalidStep(dt) => write!(f, "invalid step duration {dt} s"),
            Self::NonFiniteInput(name) => write!(f, "non-finite input `{name}`"),
            Self::InvalidTemperature(t) => write!(f, "invalid temperature {t} K"),
        }
    }
}

impl std::error::Error for WatchComponentError {}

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
) -> Result<(), WatchComponentError> {
    cx.checkpoint().map_err(|_| WatchComponentError::Cancelled)?;
    if !(dt_s.is_finite() && dt_s > 0.0) {
        return Err(WatchComponentError::InvalidStep(dt_s));
    }
    if !inputs.iter().all(|v| v.is_finite()) {
        return Err(WatchComponentError::NonFiniteInput("port vector"));
    }
    Ok(())
}

// ============================================================================
// 0. ElectrothermalArcComponent (7th Component: Paschen HV Arc + Cap Zap)
// ============================================================================

/// Compute the closest strike point on the watch face/case `[sx, sy, sz]` [mm]
/// and physical spark-gap distance [m] from an HV electrode tip at `probe_mm`.
#[must_use]
pub fn hv_probe_strike_and_gap(probe_mm: [f64; 3]) -> ([f64; 3], f64) {
    let r = probe_mm[0].hypot(probe_mm[1]);
    let (sx, sy) = if r > CASE_OUTER_R_MM {
        let s = CASE_OUTER_R_MM / r;
        (probe_mm[0] * s, probe_mm[1] * s)
    } else {
        (probe_mm[0], probe_mm[1])
    };
    let d_tb = (sx - TOURBILLON_CENTER_MM[0]).hypot(sy - TOURBILLON_CENTER_MM[1]);
    let sz = if d_tb <= 7.5 { 0.8 } else { 2.0 };
    let dx = probe_mm[0] - sx;
    let dy = probe_mm[1] - sy;
    let dz = probe_mm[2] - sz;
    let gap_m = (dx * dx + dy * dy + dz * dz).sqrt().max(0.25) * 1.0e-3;
    ([sx, sy, sz], gap_m)
}

/// Accepted state of [`ElectrothermalArcComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct ElectrothermalArcState {
    /// Stored electrostatic energy in the discharge capacitor bank [J].
    pub cap_energy_j: f64,
    /// Cumulative Holm micro-spot-weld resisting torque on the escapement [N·m].
    pub weld_torque_nm: f64,
    /// Last applied capacitive zap sequence number.
    pub last_zap_seq: u64,
    /// Last applied mechanical shock sequence number (shears light micro-welds).
    pub last_shock_seq: u64,
    /// Whether an arc channel was actively conducting in the last step.
    pub arc_active: bool,
    /// Effective arc current during the last step [A].
    pub arc_current_a: f64,
    /// Total electrical arc power dissipated in the last step [W].
    pub arc_power_w: f64,
    /// Strike point on the watch in watch coordinates [mm].
    pub strike_mm: [f64; 3],
    /// Current Paschen breakdown threshold at probe gap & bell-jar pressure [kV].
    pub paschen_v_bd_kv: f64,
    /// Acoustic snap energy [J] if a discharge ignited or pulsed during this step.
    pub last_step_arc_energy_j: f64,
}

impl Default for ElectrothermalArcState {
    fn default() -> Self {
        let (strike_mm, gap_m) = hv_probe_strike_and_gap([0.0, -11.0, 5.0]);
        Self {
            cap_energy_j: 0.0,
            weld_torque_nm: 0.0,
            last_zap_seq: 0,
            last_shock_seq: 0,
            arc_active: false,
            arc_current_a: 0.0,
            arc_power_w: 0.0,
            strike_mm,
            paschen_v_bd_kv: paschen_breakdown_voltage_v(P_ATM_PA, gap_m) * 1.0e-3,
            last_step_arc_energy_j: 0.0,
        }
    }
}

/// High-voltage Paschen breakdown, capacitor-bank discharge, continuous plasma
/// arc, anode/cathode Joule heating, Ampere transient magnetic field, and Holm
/// contact micro-spot-welding component.
///
/// Ports:
/// - `0: supply` (`Power(MechanicalForceVelocity)`, `FlowIn`, 1): HV bench supply energy boundary
/// - `1: heat` (`Heat`, `EffortIn`, 1): localized Joule heat routed into `thermal.arc_heat`
/// - `2: air_heat` (`Heat`, `EffortIn`, 1): plasma-column radiation & shock heat into `arc_plasma_air`
/// - `3: bench` (`SignalIn`, 13): `[hv_kv, px, py, pz, p_atm, target_rho, zap_seq, zap_kv, zx, zy, zz, shock_seq, shock_g]`
/// - `4: arc_out` (`SignalOut`, 10): `[active, current_a, power_w, sx, sy, sz, v_bd_kv, weld_nm, b_pulse_t, grad_b_t_m]`
#[derive(Debug, Clone)]
pub struct ElectrothermalArcComponent {
    ports: [PortSpec; 5],
}

impl ElectrothermalArcComponent {
    #[must_use]
    pub fn new() -> Self {
        let ports = [
            PortSpec::power(
                sid("supply"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("arc supply port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("arc heat port"),
            PortSpec::heat(sid("air_heat"), PortRole::EffortIn).expect("arc air_heat port"),
            PortSpec::signal_in(sid("bench"), nz(ARC_BENCH_SIGNAL_WIDTH)),
            PortSpec::signal_out(sid("arc_out"), nz(ARC_OUT_SIGNAL_WIDTH)),
        ];
        Self { ports }
    }
}

impl Default for ElectrothermalArcComponent {
    fn default() -> Self {
        Self::new()
    }
}

impl Component for ElectrothermalArcComponent {
    type State = ElectrothermalArcState;
    type Error = WatchComponentError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(state.cap_energy_j)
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
        let v_sup = inputs[0];
        let t_metal_route = inputs[1];
        let t_air_route = inputs[2];
        if !(t_metal_route > 0.0) {
            return Err(WatchComponentError::InvalidTemperature(t_metal_route));
        }
        if !(t_air_route > 0.0) {
            return Err(WatchComponentError::InvalidTemperature(t_air_route));
        }

        let bench = &inputs[3..3 + ARC_BENCH_SIGNAL_WIDTH];
        let hv_kv = bench[0].clamp(0.0, 30.0);
        let probe_pos = [bench[1], bench[2], bench[3]];
        let p_pa = bench[4].max(0.0) * P_ATM_PA;
        let target_rho = bench[5].clamp(1.0e-8, 5.0e-6);
        let zap_seq = bench[6].max(0.0).round() as u64;
        let zap_kv = bench[7].clamp(0.0, 30.0);
        let zap_pos = [bench[8], bench[9], bench[10]];
        let shock_seq = bench[11].max(0.0).round() as u64;
        let shock_g = bench[12].max(0.0);

        let supply_available = v_sup.abs() > 1.0e-15;
        let triggered_zap = zap_seq > old.last_zap_seq && zap_kv > 0.1 && supply_available;
        let active_probe = if triggered_zap || (old.cap_energy_j > 1.0e-12 && hv_kv < 0.1) {
            zap_pos
        } else {
            probe_pos
        };
        let (strike_mm, gap_m) = hv_probe_strike_and_gap(active_probe);
        let v_bd_v = paschen_breakdown_voltage_v(p_pa, gap_m);
        let paschen_v_bd_kv = v_bd_v * 1.0e-3;

        let mut cap_e = old.cap_energy_j.max(0.0);
        let mut e_supply = 0.0_f64;
        if triggered_zap {
            let v_zap = zap_kv * 1.0e3;
            let e_charge = 0.5 * ARC_CAPACITANCE_F * v_zap * v_zap;
            cap_e += e_charge;
            e_supply += e_charge;
        }

        // Exponential capacitor discharge through the ionized spark channel.
        let mut e_cap_out = 0.0_f64;
        let mut i_peak_cap = 0.0_f64;
        if cap_e > 1.0e-12 {
            let frac = 1.0 - (-dt_s / ARC_CAP_TAU_S).exp();
            let rem = cap_e * (1.0 - frac);
            e_cap_out = if rem < 1.0e-6 { cap_e } else { cap_e * frac };
            cap_e = (cap_e - e_cap_out).max(0.0);
            // Peak spark-channel current for Ampere transient magnetic field (R_spark ~ 45 Ω).
            i_peak_cap = (2.0 * e_cap_out / ARC_CAPACITANCE_F).sqrt() / 45.0;
        }

        // Continuous ballast-limited HV probe arc whenever V >= Paschen V_bd.
        let mut e_cont = 0.0_f64;
        let mut i_cont = 0.0_f64;
        if supply_available && hv_kv * 1.0e3 >= v_bd_v && hv_kv > 0.05 {
            i_cont = ((hv_kv * 1.0e3 - 60.0) / 8_000.0).clamp(0.0, 4.0);
            let v_arc = 55.0 + 18.0 * (gap_m * 1.0e3);
            let p_cont = i_cont * v_arc;
            e_cont = p_cont * dt_s;
            e_supply += e_cont;
        }

        let e_diss_total = e_cap_out + e_cont;
        let frac_metal = (0.42 + 0.08 * (target_rho / 1.5e-7).clamp(0.5, 2.5)).clamp(0.38, 0.58);
        let e_metal = e_diss_total * frac_metal;
        let e_air = e_diss_total - e_metal;

        let f_sup = if supply_available {
            e_supply / (dt_s * v_sup)
        } else {
            0.0
        };

        let i_effective = i_cont + if e_cap_out > 0.0 { i_peak_cap * 0.15 } else { 0.0 };
        let i_mag_peak = i_cont + i_peak_cap;
        let arc_active = e_diss_total > 1.0e-9;

        // Ampere's law transient magnetic field & gradient at the tourbillon balance.
        let r_tb_mm = (strike_mm[0] - TOURBILLON_CENTER_MM[0])
            .hypot(strike_mm[1] - TOURBILLON_CENTER_MM[1]);
        let r_tb_m = r_tb_mm.max(2.0) * 1.0e-3;
        let b_pulse_t = if i_mag_peak > 1.0e-6 {
            MU0 * i_mag_peak / (TAU * r_tb_m)
        } else {
            0.0
        };
        let grad_b_pulse_t_m = b_pulse_t / r_tb_m;

        // Holm contact micro-spot-welding when high arc current crosses the escapement zone.
        let mut weld_nm = old.weld_torque_nm.max(0.0);
        if shock_seq > old.last_shock_seq && shock_g >= 200.0 {
            weld_nm = (weld_nm - 4.0e-6 * (shock_g / 500.0)).max(0.0);
        }
        if r_tb_mm < 11.0 && i_mag_peak > 0.5 {
            let prox = (1.0 - r_tb_mm / 11.0).clamp(0.0, 1.0);
            let dweld = prox * prox * (1.2e-6 * e_cap_out + 1.8e-6 * i_cont * i_cont * dt_s);
            weld_nm = (weld_nm + dweld).min(5.0e-5);
        }

        let snap_energy_j = if triggered_zap {
            e_cap_out.max(0.5)
        } else if arc_active && !old.arc_active {
            e_diss_total.max(0.25)
        } else {
            0.0
        };

        let stored_change_j = cap_e - old.cap_energy_j;
        *new = ElectrothermalArcState {
            cap_energy_j: cap_e,
            weld_torque_nm: weld_nm,
            last_zap_seq: old.last_zap_seq.max(zap_seq),
            last_shock_seq: old.last_shock_seq.max(shock_seq),
            arc_active,
            arc_current_a: i_effective,
            arc_power_w: e_diss_total / dt_s,
            strike_mm,
            paschen_v_bd_kv,
            last_step_arc_energy_j: snap_energy_j,
        };

        outputs[0] = f_sup;
        outputs[1] = -e_metal / dt_s;
        outputs[2] = -e_air / dt_s;
        outputs[3] = if arc_active { 1.0 } else { 0.0 };
        outputs[4] = i_effective;
        outputs[5] = e_diss_total / dt_s;
        outputs[6] = strike_mm[0];
        outputs[7] = strike_mm[1];
        outputs[8] = strike_mm[2];
        outputs[9] = paschen_v_bd_kv;
        outputs[10] = weld_nm;
        outputs[11] = b_pulse_t;
        outputs[12] = grad_b_pulse_t_m;

        let scale = old.cap_energy_j.abs() + cap_e.abs() + e_supply.abs() + e_diss_total + 1.0e-12;
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j: e_diss_total,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: e_metal / t_metal_route + e_air / t_air_route,
            energy_tolerance_j: 128.0 * f64::EPSILON * scale,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

// ============================================================================
// 1. MagneticsComponent
// ============================================================================

/// Accepted state of [`MagneticsComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct MagneticsState {
    /// Signed hairspring magnetisation `M / M_s` in `[-1, 1]`.
    pub hairspring_magnetisation: f64,
    /// Elapsed degaussing time [s]; negative when inactive.
    pub degauss_t: f64,
    /// Last applied degauss command sequence number.
    pub last_degauss_seq: u64,
    /// Flux density at the escapement [mT].
    pub b_field_escapement_mt: f64,
    /// Remanent magnetisation of the hairspring [mT].
    pub remanent_magnetization_mt: f64,
}

impl Default for MagneticsState {
    fn default() -> Self {
        Self {
            hairspring_magnetisation: 0.0,
            degauss_t: -1.0,
            last_degauss_seq: 0,
            b_field_escapement_mt: 0.0,
            remanent_magnetization_mt: 0.0,
        }
    }
}

impl MagneticsState {
    /// Instantaneous 50 Hz degauss coil amplitude envelope in `[0, 1]`.
    #[must_use]
    pub fn degauss_level(&self) -> f64 {
        if self.degauss_t >= 0.0 {
            (-self.degauss_t / DEGAUSS_DECAY_TAU_S).exp()
        } else {
            0.0
        }
    }
}

/// N42 NdFeB dipole magnet, HV-arc Ampere pulse superposition, play-operator
/// hairspring hysteresis, AC degauss coil, and steel pallet-lever magnetic torque.
///
/// Ports:
/// - `bench` (`SignalIn`, 9): `[enabled, strength, x_mm, y_mm, z_mm, compensated, degauss_seq, cage_rad, lever_rad]`
/// - `arc_out` (`SignalIn`, 10): telemetry from `arc.arc_out` (`[8] = b_pulse_t`, `[9] = grad_b_t_m`)
/// - `field` (`SignalOut`, 7): `[b_bal_t, grad_b_t_m, hairspring_m, lever_torque_nm, b_esc_mt, rem_mt, degauss_t]`
#[derive(Debug, Clone)]
pub struct MagneticsComponent {
    ports: [PortSpec; 3],
}

impl MagneticsComponent {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ports: [
                PortSpec::signal_in(sid("bench"), nz(9)),
                PortSpec::signal_in(sid("arc_out"), nz(ARC_OUT_SIGNAL_WIDTH)),
                PortSpec::signal_out(sid("field"), nz(7)),
            ],
        }
    }
}

impl Default for MagneticsComponent {
    fn default() -> Self {
        Self::new()
    }
}

impl Component for MagneticsComponent {
    type State = MagneticsState;
    type Error = WatchComponentError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, _state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.0)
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
        let enabled = inputs[0] > 0.5;
        let strength = inputs[1].clamp(0.0, 2.0);
        let m_pos = [inputs[2], inputs[3], inputs[4]];
        let compensated = inputs[5] > 0.5;
        let degauss_seq = inputs[6].max(0.0).round() as u64;
        let cage_angle = inputs[7];
        let lever_angle = inputs[8];
        let b_arc_t = inputs[9 + 8].max(0.0);
        let grad_b_arc_t_m = inputs[9 + 9].max(0.0);

        let mut degauss_t = old.degauss_t;
        if degauss_seq > old.last_degauss_seq {
            degauss_t = 0.0;
        }

        let tc = TOURBILLON_CENTER_MM;
        let p_bal = [tc[0], tc[1], 0.6];
        let b = n42_dipole_field_t(enabled, strength, m_pos, p_bal);
        let b_signed = b[0] + b_arc_t;
        let hs = if compensated {
            &library().nivarox_hairspring
        } else {
            &library().carbon_steel_hairspring
        };
        let h_sat = 5.0 * hs.coercive_a_m;
        let play = |h_field: f64, m: &mut f64| {
            let lo = (h_field - hs.coercive_a_m) / h_sat;
            let hi = (h_field + hs.coercive_a_m) / h_sat;
            *m = m.clamp(lo, hi).clamp(-1.0, 1.0);
        };

        let mut m = old.hairspring_magnetisation;
        if degauss_t >= 0.0 {
            let n = (dt_s / 5.0e-4).ceil().max(1.0) as usize;
            let hstep = dt_s / n as f64;
            for step_i in 0..n {
                if step_i & 31 == 0 {
                    cx.checkpoint().map_err(|_| WatchComponentError::Cancelled)?;
                }
                degauss_t += hstep;
                let amp = DEGAUSS_PEAK_FIELD_T * (-degauss_t / DEGAUSS_DECAY_TAU_S).exp();
                let bac = amp * (TAU * 50.0 * degauss_t).sin();
                play((b_signed + bac) / MU0, &mut m);
            }
            if degauss_t >= DEGAUSS_TOTAL_DURATION_S {
                degauss_t = -1.0;
            }
        } else {
            play(b_signed / MU0, &mut m);
        }

        let b_abs = (b_signed * b_signed + b[1] * b[1] + b[2] * b[2]).sqrt();
        let b_mt = b_abs * 1.0e3;
        let rem_mt = m.abs() * hs.saturation_t * 1.0e3;
        let grad_mag = (if enabled && strength > 0.0 {
            let d = 0.2;
            let gx = (n42_dipole_mag_t(true, strength, m_pos, [p_bal[0] + d, p_bal[1], p_bal[2]])
                - n42_dipole_mag_t(true, strength, m_pos, [p_bal[0] - d, p_bal[1], p_bal[2]]))
                / (2.0 * d * 1.0e-3);
            let gy = (n42_dipole_mag_t(true, strength, m_pos, [p_bal[0], p_bal[1] + d, p_bal[2]])
                - n42_dipole_mag_t(true, strength, m_pos, [p_bal[0], p_bal[1] - d, p_bal[2]]))
                / (2.0 * d * 1.0e-3);
            let gz = (n42_dipole_mag_t(true, strength, m_pos, [p_bal[0], p_bal[1], p_bal[2] + d])
                - n42_dipole_mag_t(true, strength, m_pos, [p_bal[0], p_bal[1], p_bal[2] - d]))
                / (2.0 * d * 1.0e-3);
            (gx * gx + gy * gy + gz * gz).sqrt()
        } else {
            0.0
        }) + grad_b_arc_t_m;
        let lever_tau =
            pallet_lever_magnetic_torque_nm(enabled, strength, m_pos, cage_angle, lever_angle);

        *new = MagneticsState {
            hairspring_magnetisation: m,
            degauss_t,
            last_degauss_seq: old.last_degauss_seq.max(degauss_seq),
            b_field_escapement_mt: b_mt,
            remanent_magnetization_mt: rem_mt,
        };
        outputs[0] = b_abs;
        outputs[1] = grad_mag;
        outputs[2] = m;
        outputs[3] = lever_tau;
        outputs[4] = b_mt;
        outputs[5] = rem_mt;
        outputs[6] = degauss_t;

        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

// ============================================================================
// 2. MainspringBarrelComponent (Component + PortTangent)
// ============================================================================

/// Accepted state of [`MainspringBarrelComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct MainspringBarrelState {
    /// Turns wound up from the let-down state.
    pub turns: f64,
    /// Permanent stress-relaxation set fraction from over-tempering (`0..=0.9`).
    pub set_fraction: f64,
    /// Barrel temperature at which elastic energy is stored [K].
    pub temperature_k: f64,
}

impl MainspringBarrelState {
    /// Default delivery wind at 20 °C.
    #[must_use]
    pub fn delivery_wind() -> Self {
        let proto = Mainspring::pocket_tourbillon();
        Self {
            turns: DELIVERY_WIND * proto.slip_turns(T_REF_K),
            set_fraction: 0.0,
            temperature_k: T_REF_K,
        }
    }
}

/// Preformed spiral mainspring barrel with exact elastic storage, inter-coil
/// friction, slipping bridle, crown winding, and thermal over-tempering.
///
/// Ports:
/// - `0: shaft` (`Power(RotationalTorqueAngularVelocity)`, `FlowIn`, 1): receives `-ω_barrel`, returns `τ_barrel`
/// - `1: crown` (`Power(RotationalTorqueAngularVelocity)`, `FlowIn`, 1): receives `ω_crown`, returns `τ_crown`
/// - `2: heat` (`Heat`, `EffortIn`, 1): receives `T_route`, returns `-P_diss`
/// - `3: thermo_work` (`Power(MechanicalForceVelocity)`, `FlowIn`, 1): unit velocity boundary, returns thermoelastic modulus work rate `ΔE_te / dt`
/// - `4: env` (`SignalIn`, 2): `[T_barrel_k, crown_solid_gold_m]`
/// - `5: state_out` (`SignalOut`, 3): `[turns, set_fraction, tau_static_nm]`
#[derive(Debug, Clone)]
pub struct MainspringBarrelComponent {
    proto: Mainspring,
    ports: [PortSpec; 6],
}

#[derive(Debug, Clone, Copy)]
struct BarrelEval {
    new_turns: f64,
    new_set: f64,
    t_barrel: f64,
    tau_shaft: f64,
    tau_crown: f64,
    q_heat: f64,
    f_te: f64,
    tau_static_new: f64,
    stored_change_j: f64,
    dissipated_j: f64,
    e_old: f64,
    e_new: f64,
    w_shaft_abs: f64,
    w_crown_abs: f64,
    w_te_abs: f64,
    // Exact local partial derivatives wrt f_shaft, f_crown, v_te
    dtau_shaft_df_shaft: f64,
    dtau_crown_df_shaft: f64,
    dq_heat_df_shaft: f64,
    dturns_df_shaft: f64,
    dtau_stat_df_shaft: f64,
    dtau_crown_df_crown: f64,
    dq_heat_df_crown: f64,
    dturns_df_crown: f64,
    dtau_stat_df_crown: f64,
    df_te_dv_te: f64,
}

impl MainspringBarrelComponent {
    #[must_use]
    pub fn new() -> Self {
        let ports = [
            PortSpec::power(
                sid("shaft"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("barrel shaft port"),
            PortSpec::power(
                sid("crown"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("barrel crown port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("barrel heat port"),
            PortSpec::power(
                sid("thermo_work"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("barrel thermo_work port"),
            PortSpec::signal_in(sid("env"), nz(2)),
            PortSpec::signal_out(sid("state_out"), nz(3)),
        ];
        Self {
            proto: Mainspring::pocket_tourbillon(),
            ports,
        }
    }

    fn spring_at(&self, turns: f64, set_fraction: f64) -> Mainspring {
        Mainspring {
            turns,
            set_fraction,
            ..self.proto
        }
    }

    /// Analytic `d(tau_static)/d(turns)` [N·m/turn].
    fn dtau_static_dturns(&self, turns: f64, set_fraction: f64, t_k: f64) -> f64 {
        let n = turns.max(0.0);
        let a = self.proto.peel_turns;
        let np = self.proto.preform_turns;
        let exp_term = (-n / a).exp();
        let d_prod = (1.0 - exp_term) + (n + np) * exp_term / a;
        self.proto.stiffness(t_k) * TAU * (1.0 - set_fraction) * d_prod
    }

    /// Exact cancellation-free elastic energy change `E(n0) - E(n0 - dn)` [J]
    /// for unwinding `dn > 0` (or `-(E(n0 + |dn|) - E(n0))` for winding `dn < 0`),
    /// avoiding catastrophic cancellation when `|dn| << n0`.
    fn delta_energy_drop_j(&self, n0: f64, dn: f64, set_fraction: f64, t_k: f64) -> f64 {
        let a = self.proto.peel_turns;
        let np = self.proto.preform_turns;
        let u = dn / a;
        let em1 = u.exp_m1();
        let em1_minus_u = if u.abs() < 1.0e-4 {
            u * u * (0.5 + u * (1.0 / 6.0 + u * (1.0 / 24.0 + u * (1.0 / 120.0 + u / 720.0))))
        } else {
            em1 - u
        };
        let e0 = (-n0 / a).exp();
        let peel = 1.0 - e0;
        let delta_i = dn * (n0 + np) * peel - 0.5 * dn * dn
            - e0 * (n0 + np + a) * a * em1_minus_u
            + a * e0 * dn * em1;
        self.proto.stiffness(t_k) * TAU * TAU * (1.0 - set_fraction) * delta_i
    }

    /// Exact static unwinding torque prediction for warm-starting `System::guess`.
    #[must_use]
    pub fn predict_shaft_torque(&self, state: &MainspringBarrelState, dt_s: f64, t_barrel: f64) -> f64 {
        let k_set = 1.0e10 * (-1.8e5 / (R_GAS * t_barrel)).exp();
        let new_set = (state.set_fraction
            + (0.9 - state.set_fraction) * (1.0 - (-k_set * dt_s).exp()))
        .min(0.9);
        let sp = self.spring_at(state.turns, new_set);
        sp.torque_at(state.turns, t_barrel) * (1.0 - self.proto.coil_friction)
    }

    fn evaluate(
        &self,
        old: &MainspringBarrelState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<BarrelEval, WatchComponentError> {
        let f_shaft = inputs[0];
        let f_crown = inputs[1];
        let t_route = inputs[2];
        let v_te = inputs[3];
        let t_barrel = inputs[4];
        let crown_gold_m = inputs[5];
        if !(t_route > 0.0) {
            return Err(WatchComponentError::InvalidTemperature(t_route));
        }
        if !(t_barrel > 0.0) {
            return Err(WatchComponentError::InvalidTemperature(t_barrel));
        }

        let fc = self.proto.coil_friction;
        let sp_old = self.spring_at(old.turns, old.set_fraction);
        let e_old = sp_old.stored_energy_j(old.temperature_k);
        let e_t1 = sp_old.stored_energy_j(t_barrel);
        let de_te = e_t1 - e_old;
        let (f_te, df_te_dv_te) = if v_te.abs() > 1.0e-15 {
            let val = de_te / (dt_s * v_te);
            (val, -val / v_te)
        } else {
            (0.0, 0.0)
        };

        // Arrhenius thermal stress relaxation (over-tempering above ~700 K).
        let k_set = 1.0e10 * (-1.8e5 / (R_GAS * t_barrel)).exp();
        let new_set = (old.set_fraction
            + (0.9 - old.set_fraction) * (1.0 - (-k_set * dt_s).exp()))
        .min(0.9);
        let sp_s1 = self.spring_at(old.turns, new_set);
        let e_s1 = sp_s1.stored_energy_j(t_barrel);
        let d_set = (e_t1 - e_s1).max(0.0);

        // Shaft unwinding (f_shaft <= 0) vs recoil (f_shaft > 0).
        // Whenever the spring has enough stored energy (all normal watch operation
        // down to the last fraction of a second), τ_shaft = (1 - f_c) τ_static(n0)
        // is strictly independent of f_shaft (∂τ_shaft/∂f_shaft = 0), which makes
        // the barrel-train-escapement loop Jacobian strictly triangular and lets
        // System::step converge in 0-1 iterations with exact 0.0 residual.
        let n0 = old.turns.max(0.0);
        let tau_stat_0 = sp_s1.torque_at(n0, t_barrel);
        let tau_unwind_const = (1.0 - fc) * tau_stat_0;
        let (n_after_shaft, e_after_shaft, de_shaft_drop, tau_shaft, d_shaft, dtau_shaft_df_shaft, dn_shaft_df_shaft, dd_shaft_df_shaft) =
            if f_shaft < 0.0 {
                let d_theta = -f_shaft * dt_s;
                let d_turns = d_theta / TAU;
                let n1_raw = n0 - d_turns;
                if n1_raw > 0.0 {
                    let sp1 = self.spring_at(n1_raw, new_set);
                    let e1 = sp1.stored_energy_j(t_barrel);
                    let tau_stat_1 = sp1.torque_at(n1_raw, t_barrel);
                    let de_drop = self.delta_energy_drop_j(n0, d_turns, new_set, t_barrel).max(0.0);
                    let w_const = tau_unwind_const * d_theta;
                    if de_drop >= w_const {
                        // Normal operating regime: constant shaft torque, strictly positive coil friction.
                        (
                            n1_raw,
                            e1,
                            de_drop,
                            tau_unwind_const,
                            de_drop - w_const,
                            0.0,
                            dt_s / TAU,
                            (tau_unwind_const - tau_stat_1) * dt_s,
                        )
                    } else {
                        // Extreme near-zero-wind fallback: cap torque by exact mean static torque.
                        let tau_mean = de_drop / d_theta;
                        (
                            n1_raw,
                            e1,
                            de_drop,
                            (1.0 - fc) * tau_mean,
                            fc * de_drop,
                            (1.0 - fc) * (tau_mean - tau_stat_1) / (-f_shaft),
                            dt_s / TAU,
                            -fc * tau_stat_1 * dt_s,
                        )
                    }
                } else {
                    // Unwound completely to 0 turns.
                    let tau_mean = e_s1 / d_theta;
                    (
                        0.0,
                        0.0,
                        e_s1,
                        (1.0 - fc) * tau_mean,
                        fc * e_s1,
                        -(1.0 - fc) * tau_mean / f_shaft,
                        0.0,
                        0.0,
                    )
                }
            } else {
                // Locked (f_shaft == 0) or brief draw recoil (f_shaft > 0): coils
                // do not back-wind; recoil work dissipates in inter-coil friction.
                (
                    n0,
                    e_s1,
                    0.0,
                    tau_unwind_const,
                    tau_unwind_const * f_shaft * dt_s,
                    0.0,
                    0.0,
                    tau_unwind_const * dt_s,
                )
            };

        // Crown winding (f_crown > 0 and pendant not locked in frozen gold).
        let slip_cap = sp_s1.slip_turns(t_barrel);
        let max_turns = slip_cap.max(n_after_shaft);
        let crown_free = crown_gold_m <= 0.4e-3;
        let (
            new_turns,
            e_new,
            de_crown_gain,
            tau_crown,
            d_crown,
            dtau_crown_df_crown,
            dd_crown_df_crown,
            dn_df_crown,
            dtau_crown_dn_in,
            dd_crown_dn_in,
            dn_dn_in,
        ) = if f_crown > 0.0 && crown_free {
            let d_theta_c = f_crown * dt_s;
            let d_turns_c = d_theta_c / TAU;
            let n_raw = n_after_shaft + d_turns_c;
            if n_raw <= max_turns {
                let sp_f = self.spring_at(n_raw, new_set);
                let e_f = sp_f.stored_energy_j(t_barrel);
                let tau_stat_f = sp_f.torque_at(n_raw, t_barrel);
                let tau_stat_in = sp_s1.torque_at(n_after_shaft, t_barrel);
                let de_c = (-self.delta_energy_drop_j(n_after_shaft, -d_turns_c, new_set, t_barrel)).max(0.0);
                let (tau_mean_c, dtau_mean_df_c, dtau_mean_dn_in) = if d_theta_c > 1.0e-11 {
                    let tm = de_c / d_theta_c;
                    (
                        tm,
                        (tau_stat_f - tm) / f_crown,
                        (tau_stat_f - tau_stat_in) * TAU / d_theta_c,
                    )
                } else {
                    let dtau_dn = self.dtau_static_dturns(n_after_shaft, new_set, t_barrel);
                    (
                        tau_stat_in + 0.5 * dtau_dn * d_turns_c,
                        0.5 * dtau_dn * (dt_s / TAU),
                        dtau_dn,
                    )
                };
                (
                    n_raw,
                    e_f,
                    de_c,
                    (1.0 + fc) * tau_mean_c,
                    fc * de_c,
                    (1.0 + fc) * dtau_mean_df_c,
                    fc * tau_stat_f * dt_s,
                    dt_s / TAU,
                    (1.0 + fc) * dtau_mean_dn_in,
                    fc * (tau_stat_f - tau_stat_in) * TAU,
                    1.0,
                )
            } else {
                // Bridle slips past max_turns.
                let already_over = n_after_shaft >= slip_cap;
                let sp_m = self.spring_at(max_turns, new_set);
                let e_m = sp_m.stored_energy_j(t_barrel);
                let tau_stat_in = sp_s1.torque_at(n_after_shaft, t_barrel);
                let dn_gain = (max_turns - n_after_shaft).max(0.0);
                let de_c = (-self.delta_energy_drop_j(n_after_shaft, -dn_gain, new_set, t_barrel)).max(0.0);
                let slipped_rad = (n_raw - max_turns) * TAU;
                let w_c = (1.0 + fc) * de_c + self.proto.slip_torque_nm * slipped_rad;
                let tc = w_c / d_theta_c;
                let d_c = fc * de_c + self.proto.slip_torque_nm * slipped_rad;
                let (dw_c_dn_in, dd_c_dn_in, dn_dn_in) = if already_over {
                    (0.0, 0.0, 1.0)
                } else {
                    (
                        (-(1.0 + fc) * tau_stat_in + self.proto.slip_torque_nm) * TAU,
                        (-fc * tau_stat_in + self.proto.slip_torque_nm) * TAU,
                        0.0,
                    )
                };
                (
                    max_turns,
                    e_m,
                    de_c,
                    tc,
                    d_c,
                    (self.proto.slip_torque_nm - tc) / f_crown,
                    self.proto.slip_torque_nm * dt_s,
                    0.0,
                    dw_c_dn_in / d_theta_c,
                    dd_c_dn_in,
                    dn_dn_in,
                )
            }
        } else if f_crown > 0.0 {
            // Frozen gold locks the crown: applied winding effort dissipates in static drag.
            let tc = (1.0 + fc) * sp_s1.torque_at(n_after_shaft, t_barrel);
            let dtc_dn = (1.0 + fc) * self.dtau_static_dturns(n_after_shaft, new_set, t_barrel);
            let d_c = (tc * f_crown * dt_s).max(0.0);
            let dd_df = tc * dt_s;
            let dd_dn = dtc_dn * f_crown * dt_s;
            (n_after_shaft, e_after_shaft, 0.0, tc, d_c, 0.0, dd_df, 0.0, dtc_dn, dd_dn, 1.0)
        } else {
            // Idle (f_crown == 0) or reverse crown turn (f_crown < 0): the Breguet
            // ratchet clutch freewheels with zero torque and zero energy transfer.
            (n_after_shaft, e_after_shaft, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        };

        let dissipated_j = (d_set + d_shaft + d_crown).max(0.0);
        let q_heat = -dissipated_j / dt_s;
        let tau_static_new = self.spring_at(new_turns, new_set).torque_at(new_turns, t_barrel);
        let dtau_stat_dn_final = self.dtau_static_dturns(new_turns, new_set, t_barrel);

        let dturns_df_shaft = dn_dn_in * dn_shaft_df_shaft;
        let dturns_df_crown = dn_df_crown;
        let dtau_crown_df_shaft = dtau_crown_dn_in * dn_shaft_df_shaft;
        let dq_heat_df_shaft = -(dd_shaft_df_shaft + dd_crown_dn_in * dn_shaft_df_shaft) / dt_s;
        let dq_heat_df_crown = -dd_crown_df_crown / dt_s;

        Ok(BarrelEval {
            new_turns,
            new_set,
            t_barrel,
            tau_shaft,
            tau_crown,
            q_heat,
            f_te,
            tau_static_new,
            stored_change_j: de_te - d_set - de_shaft_drop + de_crown_gain,
            dissipated_j,
            e_old,
            e_new,
            w_shaft_abs: (tau_shaft * f_shaft * dt_s).abs(),
            w_crown_abs: (tau_crown * f_crown * dt_s).abs(),
            w_te_abs: de_te.abs(),
            dtau_shaft_df_shaft,
            dtau_crown_df_shaft,
            dq_heat_df_shaft,
            dturns_df_shaft,
            dtau_stat_df_shaft: dtau_stat_dn_final * dturns_df_shaft,
            dtau_crown_df_crown,
            dq_heat_df_crown,
            dturns_df_crown,
            dtau_stat_df_crown: dtau_stat_dn_final * dturns_df_crown,
            df_te_dv_te,
        })
    }

    fn write_outputs(ev: &BarrelEval, out: &mut [f64]) {
        out[0] = ev.tau_shaft;
        out[1] = ev.tau_crown;
        out[2] = ev.q_heat;
        out[3] = ev.f_te;
        out[4] = ev.new_turns;
        out[5] = ev.new_set;
        out[6] = ev.tau_static_new;
    }

    fn t_barrel_column(
        &self,
        old: &MainspringBarrelState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<[f64; 7], WatchComponentError> {
        let h = (1.0e-6 * inputs[4].abs()).max(1.0e-6);
        let plus = [inputs[0], inputs[1], inputs[2], inputs[3], inputs[4] + h, inputs[5]];
        let minus = [inputs[0], inputs[1], inputs[2], inputs[3], (inputs[4] - h).max(1.0), inputs[5]];
        let denom = plus[4] - minus[4];
        let ep = self.evaluate(old, dt_s, &plus)?;
        let em = self.evaluate(old, dt_s, &minus)?;
        let mut op = [0.0; 7];
        let mut om = [0.0; 7];
        Self::write_outputs(&ep, &mut op);
        Self::write_outputs(&em, &mut om);
        let mut col = [0.0; 7];
        for i in 0..7 {
            col[i] = (op[i] - om[i]) / denom;
        }
        Ok(col)
    }
}

impl Default for MainspringBarrelComponent {
    fn default() -> Self {
        Self::new()
    }
}

impl Component for MainspringBarrelComponent {
    type State = MainspringBarrelState;
    type Error = WatchComponentError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(self
            .spring_at(state.turns, state.set_fraction)
            .stored_energy_j(state.temperature_k))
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
        *new = MainspringBarrelState {
            turns: ev.new_turns,
            set_fraction: ev.new_set,
            temperature_k: ev.t_barrel,
        };
        Self::write_outputs(&ev, outputs);

        let t_route = inputs[2];
        let scale = ev.e_old.abs()
            + ev.e_new.abs()
            + ev.w_shaft_abs
            + ev.w_crown_abs
            + ev.w_te_abs
            + ev.dissipated_j
            + 1.0e-12;
        let receipt = Receipt {
            stored_change_j: ev.stored_change_j,
            dissipated_j: ev.dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: ev.dissipated_j / t_route,
            energy_tolerance_j: 128.0 * f64::EPSILON * scale,
            residual: 0.0,
            tolerance: 0.0,
        };
        Ok(Proposal::Step(receipt))
    }
}

impl PortTangent for MainspringBarrelComponent {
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
        let df_s = d_inputs[0];
        let df_c = d_inputs[1];
        let dv_te = d_inputs[3];
        let dt_b = d_inputs[4];

        d_outputs[0] = ev.dtau_shaft_df_shaft * df_s;
        d_outputs[1] = ev.dtau_crown_df_shaft * df_s + ev.dtau_crown_df_crown * df_c;
        d_outputs[2] = ev.dq_heat_df_shaft * df_s + ev.dq_heat_df_crown * df_c;
        d_outputs[3] = ev.df_te_dv_te * dv_te;
        d_outputs[4] = ev.dturns_df_shaft * df_s + ev.dturns_df_crown * df_c;
        d_outputs[5] = 0.0;
        d_outputs[6] = ev.dtau_stat_df_shaft * df_s + ev.dtau_stat_df_crown * df_c;

        if dt_b != 0.0 {
            let col = self.t_barrel_column(old, dt_s, inputs)?;
            for i in 0..7 {
                d_outputs[i] += col[i] * dt_b;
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
        bar_inputs[0] = ev.dtau_shaft_df_shaft * bar_outputs[0]
            + ev.dtau_crown_df_shaft * bar_outputs[1]
            + ev.dq_heat_df_shaft * bar_outputs[2]
            + ev.dturns_df_shaft * bar_outputs[4]
            + ev.dtau_stat_df_shaft * bar_outputs[6];
        bar_inputs[1] = ev.dtau_crown_df_crown * bar_outputs[1]
            + ev.dq_heat_df_crown * bar_outputs[2]
            + ev.dturns_df_crown * bar_outputs[4]
            + ev.dtau_stat_df_crown * bar_outputs[6];
        bar_inputs[2] = 0.0;
        bar_inputs[3] = ev.df_te_dv_te * bar_outputs[3];
        if bar_outputs.iter().any(|&v| v != 0.0) {
            let col = self.t_barrel_column(old, dt_s, inputs)?;
            let mut sum = 0.0;
            for i in 0..7 {
                sum += col[i] * bar_outputs[i];
            }
            bar_inputs[4] = sum;
        } else {
            bar_inputs[4] = 0.0;
        }
        bar_inputs[5] = 0.0;
        Ok(())
    }
}

// ============================================================================
// 3. GoingTrainComponent (Component + PortTangent)
// ============================================================================

/// Four-stage 4,680:1 going train (barrel → center → third → tourbillon cage →
/// escape pinion) with Buckingham tooth-mesh friction efficiency.
///
/// Ports:
/// - `0: in` (`Power(RotationalTorqueAngularVelocity)`, `EffortIn`, 1): receives `τ_barrel`, returns `ω_barrel`
/// - `1: out` (`Power(RotationalTorqueAngularVelocity)`, `FlowIn`, 1): receives `-ω_esc`, returns `τ_esc`
/// - `2: heat` (`Heat`, `EffortIn`, 1): receives `T_route`, returns `-P_mesh_loss`
#[derive(Debug, Clone)]
pub struct GoingTrainComponent {
    ratio: f64,
    eta: f64,
    ports: [PortSpec; 3],
}

impl GoingTrainComponent {
    #[must_use]
    pub fn new() -> Self {
        let ports = [
            PortSpec::power(
                sid("in"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::EffortIn,
                nz(1),
            )
            .expect("train in port"),
            PortSpec::power(
                sid("out"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("train out port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("train heat port"),
        ];
        Self {
            ratio: train::RATIO,
            eta: train_efficiency(train::MESH_MU),
            ports,
        }
    }

    /// Predict escape-wheel drive torque from barrel torque (for `System::guess`).
    #[must_use]
    pub fn predict_escape_torque(&self, barrel_torque_nm: f64) -> f64 {
        self.eta * barrel_torque_nm / self.ratio
    }
}

impl Default for GoingTrainComponent {
    fn default() -> Self {
        Self::new()
    }
}

impl Component for GoingTrainComponent {
    type State = ();
    type Error = WatchComponentError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, _state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn propose(
        &self,
        _old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        _new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        let tau_in = inputs[0].max(0.0);
        let f_out = inputs[1];
        let t_route = inputs[2];
        if !(t_route > 0.0) {
            return Err(WatchComponentError::InvalidTemperature(t_route));
        }

        let tau_out = self.eta * tau_in / self.ratio;
        let (omega_in, p_loss) = if f_out <= 0.0 {
            // Forward drive or locked: ω_esc = -f_out >= 0.
            let w_in = -f_out / self.ratio;
            let loss = (1.0 - self.eta) * (tau_in / self.ratio) * (-f_out);
            (w_in, loss)
        } else {
            // Brief draw recoil (ω_esc < 0): absorbed in tooth backlash/mesh friction.
            let loss = tau_out * f_out;
            (0.0, loss)
        };
        outputs[0] = omega_in;
        outputs[1] = tau_out;
        outputs[2] = -p_loss;

        let dissipated_j = p_loss * dt_s;
        let scale = (tau_in * omega_in * dt_s).abs() + (tau_out * f_out * dt_s).abs() + 1.0e-15;
        let receipt = Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dissipated_j / t_route,
            energy_tolerance_j: 64.0 * f64::EPSILON * scale,
            residual: 0.0,
            tolerance: 0.0,
        };
        Ok(Proposal::Step(receipt))
    }
}

impl PortTangent for GoingTrainComponent {
    fn jvp(
        &self,
        _old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        let tau_in = inputs[0];
        let f_out = inputs[1];
        let d_tau = if tau_in > 0.0 { d_inputs[0] } else { 0.0 };
        let d_f = d_inputs[1];
        let tau_eff = tau_in.max(0.0);

        d_outputs[1] = (self.eta / self.ratio) * d_tau;
        if f_out <= 0.0 {
            d_outputs[0] = -d_f / self.ratio;
            d_outputs[2] = ((1.0 - self.eta) / self.ratio) * (f_out * d_tau + tau_eff * d_f);
        } else {
            d_outputs[0] = 0.0;
            d_outputs[2] = -(self.eta / self.ratio) * (f_out * d_tau + tau_eff * d_f);
        }
        Ok(())
    }

    fn vjp(
        &self,
        _old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        let tau_in = inputs[0];
        let f_out = inputs[1];
        let tau_eff = tau_in.max(0.0);
        let active = if tau_in > 0.0 { 1.0 } else { 0.0 };

        if f_out <= 0.0 {
            bar_inputs[0] = active
                * ((self.eta / self.ratio) * bar_outputs[1]
                    + ((1.0 - self.eta) * f_out / self.ratio) * bar_outputs[2]);
            bar_inputs[1] = (-1.0 / self.ratio) * bar_outputs[0]
                + ((1.0 - self.eta) * tau_eff / self.ratio) * bar_outputs[2];
        } else {
            bar_inputs[0] = active
                * ((self.eta / self.ratio) * bar_outputs[1]
                    - (self.eta * f_out / self.ratio) * bar_outputs[2]);
            bar_inputs[1] = -(self.eta * tau_eff / self.ratio) * bar_outputs[2];
        }
        bar_inputs[2] = 0.0;
        Ok(())
    }
}

// ============================================================================
// 4. EscapementBalanceComponent
// ============================================================================

/// Accepted state of [`EscapementBalanceComponent`].
#[derive(Debug, Clone)]
pub struct EscapementBalanceState {
    pub horology: Horology,
    pub last_clean_seq: u64,
    pub last_shock_seq: u64,
    pub last_wind_seq: u64,
    pub last_step_events: Vec<AcousticEvent>,
    pub last_step_impact_force_n: f64,
}

impl EscapementBalanceState {
    #[must_use]
    pub fn new(compensated: bool) -> Self {
        let mut horology = Horology::new();
        horology.set_compensated(compensated);
        Self {
            horology,
            last_clean_seq: 0,
            last_shock_seq: 0,
            last_wind_seq: 0,
            last_step_events: Vec::with_capacity(32),
            last_step_impact_force_n: 0.0,
        }
    }

    fn copy_state_from(&mut self, other: &Self) {
        self.horology.copy_state_from(&other.horology);
        self.last_clean_seq = other.last_clean_seq;
        self.last_shock_seq = other.last_shock_seq;
        self.last_wind_seq = other.last_wind_seq;
        self.last_step_events.clear();
        self.last_step_impact_force_n = 0.0;
    }

    fn copy_full_from(&mut self, other: &Self) {
        self.horology.copy_state_from(&other.horology);
        self.last_clean_seq = other.last_clean_seq;
        self.last_shock_seq = other.last_shock_seq;
        self.last_wind_seq = other.last_wind_seq;
        self.last_step_events.clear();
        self.last_step_events.extend_from_slice(&other.last_step_events);
        self.last_step_impact_force_n = other.last_step_impact_force_n;
    }
}

#[derive(Debug, Clone)]
struct EscMemo {
    old_state: EscapementBalanceState,
    dt_bits: u64,
    inputs_bits: Vec<u64>,
    state: EscapementBalanceState,
    outputs: [f64; 4],
    receipt: Receipt,
}

#[derive(Debug, Clone)]
struct EscScratch {
    memo: Option<EscMemo>,
    trial: EscapementBalanceState,
    pert_in: Vec<f64>,
}

fn esc_old_eq(a: &EscapementBalanceState, b: &EscapementBalanceState) -> bool {
    a.horology.physical_eq(&b.horology)
        && a.last_clean_seq == b.last_clean_seq
        && a.last_shock_seq == b.last_shock_seq
        && a.last_wind_seq == b.last_wind_seq
}

fn esc_memo_matches(
    memo: &EscMemo,
    old: &EscapementBalanceState,
    dt_bits: u64,
    inputs: &[f64],
) -> bool {
    memo.dt_bits == dt_bits
        && memo.inputs_bits.len() == inputs.len()
        && memo
            .inputs_bits
            .iter()
            .zip(inputs)
            .all(|(&b, &x)| b == x.to_bits())
        && esc_old_eq(&memo.old_state, old)
}

impl PartialEq for EscapementBalanceState {
    fn eq(&self, other: &Self) -> bool {
        self.horology.physical_eq(&other.horology)
            && self.last_clean_seq == other.last_clean_seq
            && self.last_shock_seq == other.last_shock_seq
            && self.last_wind_seq == other.last_wind_seq
            && self.last_step_impact_force_n == other.last_step_impact_force_n
    }
}

fn pack_part(dst: &mut [f64], p: &PartField) {
    dst[0] = p.temperature_k;
    dst[1] = p.liquid_gold_m;
    dst[2] = p.solid_gold_m;
    dst[3] = p.gold_liquid_fraction;
    dst[4] = p.gold_temperature_k;
    dst[5] = p.oil_m;
    dst[6] = p.frost_m;
}

fn unpack_part(src: &[f64]) -> PartField {
    PartField {
        temperature_k: src[0],
        liquid_gold_m: src[1],
        solid_gold_m: src[2],
        gold_liquid_fraction: src[3],
        gold_temperature_k: src[4],
        oil_m: src[5],
        frost_m: src[6],
    }
}

const ESC_ENV_SIGNAL_WIDTH: usize = 45;

/// Swiss lever escapement + Glucydur balance oscillator + timegrapher component.
///
/// Ports:
/// - `0: drive` (`Power(RotationalTorqueAngularVelocity)`, `EffortIn`, 1): receives `τ_esc`, returns step-mean `ω_esc = Δψ/dt`
/// - `1: external_work` (`Power(MechanicalForceVelocity)`, `FlowIn`, 1): bench/field mechanical work boundary (0 at steady 20 °C)
/// - `2: esc_heat` (`Heat`, `EffortIn`, 1): receives `T_route`, returns `-D_esc / dt`
/// - `3: bal_heat` (`Heat`, `EffortIn`, 1): receives `T_route`, returns `-D_bal / dt`
/// - `4: mag_field` (`SignalIn`, 7): from `magnetics.field`
/// - `5: barrel_state` (`SignalIn`, 3): accepted barrel state telemetry
/// - `6: arc_out` (`SignalIn`, 10): from `arc.arc_out` (`[7] = weld_torque_nm`)
/// - `7: env` (`SignalIn`, 45): 4 `PartField`s (28) + air/gravity/bench commands (13) + multi-material damage (4)
#[derive(Debug, Clone)]
pub struct EscapementBalanceComponent {
    ports: [PortSpec; 8],
    scratch: RefCell<EscScratch>,
}

impl EscapementBalanceComponent {
    #[must_use]
    pub fn new() -> Self {
        let ports = [
            PortSpec::power(
                sid("drive"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::EffortIn,
                nz(1),
            )
            .expect("escapement drive port"),
            PortSpec::power(
                sid("external_work"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("escapement external_work port"),
            PortSpec::heat(sid("esc_heat"), PortRole::EffortIn).expect("escapement esc_heat port"),
            PortSpec::heat(sid("bal_heat"), PortRole::EffortIn).expect("escapement bal_heat port"),
            PortSpec::signal_in(sid("mag_field"), nz(7)),
            PortSpec::signal_in(sid("barrel_state"), nz(3)),
            PortSpec::signal_in(sid("arc_out"), nz(ARC_OUT_SIGNAL_WIDTH)),
            PortSpec::signal_in(sid("env"), nz(ESC_ENV_SIGNAL_WIDTH)),
        ];
        Self {
            ports,
            scratch: RefCell::new(EscScratch {
                memo: None,
                trial: EscapementBalanceState::new(true),
                pert_in: vec![0.0; 14 + ARC_OUT_SIGNAL_WIDTH + ESC_ENV_SIGNAL_WIDTH],
            }),
        }
    }

    fn compute_step(
        &self,
        old: &EscapementBalanceState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut EscapementBalanceState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Receipt, WatchComponentError> {
        let tau_esc = inputs[0];
        let v_ext = inputs[1];
        let t_esc_route = inputs[2];
        let t_bal_route = inputs[3];
        if !(t_esc_route > 0.0) {
            return Err(WatchComponentError::InvalidTemperature(t_esc_route));
        }
        if !(t_bal_route > 0.0) {
            return Err(WatchComponentError::InvalidTemperature(t_bal_route));
        }

        let mag = &inputs[4..11];
        let barrel = &inputs[11..14];
        let arc_sig = &inputs[14..14 + ARC_OUT_SIGNAL_WIDTH];
        let env_base = 14 + ARC_OUT_SIGNAL_WIDTH;
        let env_sig = &inputs[env_base..env_base + ESC_ENV_SIGNAL_WIDTH];

        let env = MovementEnvironment {
            balance: unpack_part(&env_sig[0..7]),
            escapement: unpack_part(&env_sig[7..14]),
            train: unpack_part(&env_sig[14..21]),
            barrel: unpack_part(&env_sig[21..28]),
            air_pressure_pa: env_sig[28],
            air_temperature_k: env_sig[29],
            air_jet_speed_m_s: env_sig[30],
            gravity_m_s2: [env_sig[31], env_sig[32], env_sig[33]],
            b_balance_t: mag[0],
            grad_b_balance_t_m: mag[1],
            hairspring_magnetisation: mag[2],
            lever_magnetic_torque_nm: mag[3],
            brass_slump: env_sig[41],
            balance_warp: env_sig[42],
            hairspring_warp: env_sig[43],
            oil_coke: env_sig[44],
            arc_weld_nm: arc_sig[7].max(0.0),
        };
        let compensated = env_sig[34] > 0.5;
        let clean_seq = env_sig[35].max(0.0).round() as u64;
        let shock_seq = env_sig[36].max(0.0).round() as u64;
        let shock_g = env_sig[37];
        let wind_seq = env_sig[38].max(0.0).round() as u64;
        let wind_delta = env_sig[39];
        let wind_slipped = env_sig[40];

        let e_old = old.horology.mechanical_energy_j();
        new.copy_state_from(old);

        if new.horology.compensated != compensated {
            new.horology.set_compensated(compensated);
        }
        if clean_seq > old.last_clean_seq {
            new.horology.relubricate();
            new.last_clean_seq = clean_seq;
        }
        if wind_seq > old.last_wind_seq && wind_delta > 0.0 && env.barrel.solid_gold_m <= 0.4e-3 {
            const RATCHET_TEETH: f64 = 30.0;
            let teeth_before = (new.horology.barrel_arbor_angle_rad / TAU * RATCHET_TEETH).floor();
            new.horology.barrel_arbor_angle_rad += wind_delta * TAU;
            new.horology.crown_wheel_angle_rad -= wind_delta * TAU * (78.0 / 42.0);
            let teeth_after = (new.horology.barrel_arbor_angle_rad / TAU * RATCHET_TEETH).floor();
            let clicks = (teeth_after - teeth_before).max(0.0) as usize;
            let e_click = 0.5 * 2.0e-3 * 0.12 * 0.12;
            for i in 0..clicks.min(64) {
                new.last_step_events.push(AcousticEvent::RatchetClick {
                    lab_time_s: new.horology.lab_time_s + i as f64 * 0.004,
                    energy_j: e_click,
                });
            }
            if wind_slipped > 1.0e-6 {
                new.last_step_events.push(AcousticEvent::BridleSlip {
                    lab_time_s: new.horology.lab_time_s,
                    energy_j: new.horology.mainspring.slip_torque_nm * wind_slipped * TAU * 0.02,
                });
            }
            new.horology.click_lever_angle_rad =
                0.12 * (new.horology.barrel_arbor_angle_rad / TAU * RATCHET_TEETH).fract();
            new.last_wind_seq = wind_seq;
        } else if wind_seq > old.last_wind_seq {
            new.last_wind_seq = wind_seq;
        }

        let mut w_shock = 0.0;
        if shock_seq > old.last_shock_seq {
            let e_pre_shock = new.horology.mechanical_energy_j();
            new.horology
                .apply_mechanical_shock(shock_g, &mut new.last_step_events);
            w_shock = new.horology.mechanical_energy_j() - e_pre_shock;
            new.last_shock_seq = shock_seq;
        }

        let old_loads = new.horology.loads;
        let q_pre = new.horology.esc.q;
        let v_pre = new.horology.esc.v;

        let d_psi = new
            .horology
            .step_driven_cancellable(
                dt_s,
                tau_esc,
                barrel[0],
                barrel[1],
                barrel[2],
                &env,
                &mut new.last_step_events,
                || cx.is_cancel_requested(),
            )
            .map_err(|()| WatchComponentError::Cancelled)?;

        let new_loads = new.horology.loads;
        let dx_old = q_pre[0] - old_loads.theta_eq;
        let dx_new = q_pre[0] - new_loads.theta_eq;
        let w_param_shift = 0.5 * (new_loads.i_balance - old_loads.i_balance) * v_pre[0] * v_pre[0]
            + 0.5
                * (new_loads.k_hairspring * dx_new * dx_new
                    - old_loads.k_hairspring * dx_old * dx_old);
        let w_const_torques = new_loads.lever_torque * (new.horology.esc.q[1] - q_pre[1]);
        let w_poise = -new_loads.balance_poise_amp
            * ((new.horology.esc.q[0] + new_loads.balance_poise_phase).cos()
                - (q_pre[0] + new_loads.balance_poise_phase).cos());
        let w_ext = w_shock + w_param_shift + w_const_torques + w_poise;
        let f_ext = if v_ext.abs() > 1.0e-15 {
            w_ext / (dt_s * v_ext)
        } else {
            0.0
        };

        let omega_esc = d_psi / dt_s;
        let d_esc = new.horology.last_step_dissipated_esc_j.max(0.0);
        let d_bal = new.horology.last_step_dissipated_balance_j.max(0.0);

        let mut impulse_sum_n_s = 0.0_f64;
        for ev in &new.last_step_events {
            match *ev {
                AcousticEvent::Contact { impulse_n_s, .. } => impulse_sum_n_s += impulse_n_s,
                AcousticEvent::RatchetClick { energy_j, .. }
                | AcousticEvent::BridleSlip { energy_j, .. } => {
                    impulse_sum_n_s += (2.0 * 0.01 * energy_j.max(0.0)).sqrt();
                }
                AcousticEvent::Shock { g_peak, .. } => {
                    impulse_sum_n_s += g_peak * G0_M_S2 * 0.08 * 3.0e-4;
                }
                AcousticEvent::ArcDischarge { energy_j, .. } => {
                    impulse_sum_n_s += (2.0 * 0.02 * energy_j.max(0.0)).sqrt() * 0.1;
                }
                AcousticEvent::SapphireCrack { intensity, .. } => {
                    impulse_sum_n_s += 5.0e-4 * intensity.clamp(0.0, 2.0);
                }
            }
        }
        new.last_step_impact_force_n = (impulse_sum_n_s / dt_s).clamp(0.0, 25.0);

        outputs[0] = omega_esc;
        outputs[1] = f_ext;
        outputs[2] = -d_esc / dt_s;
        outputs[3] = -d_bal / dt_s;

        let e_new = new.horology.mechanical_energy_j();
        let stored_change_j = e_new - e_old;
        let w_drive = tau_esc * d_psi;
        let w_ext_port = dt_s * v_ext * f_ext;
        let port_energy_in = w_drive + w_ext_port - d_esc - d_bal;
        let numerical_loss_j = port_energy_in - stored_change_j;
        let scale = e_old.abs()
            + e_new.abs()
            + w_drive.abs()
            + w_ext_port.abs()
            + d_esc
            + d_bal
            + 1.0e-12;

        Ok(Receipt {
            stored_change_j,
            dissipated_j: d_esc + d_bal,
            numerical_loss_j,
            entropy_generated_j_per_k: d_esc / t_esc_route + d_bal / t_bal_route,
            energy_tolerance_j: 128.0 * f64::EPSILON * scale,
            residual: 0.0,
            tolerance: 0.0,
        })
    }
}

impl Default for EscapementBalanceComponent {
    fn default() -> Self {
        Self::new()
    }
}

impl Component for EscapementBalanceComponent {
    type State = EscapementBalanceState;
    type Error = WatchComponentError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(state.horology.mechanical_energy_j())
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
        let dt_bits = dt_s.to_bits();
        if let Ok(mut sc) = self.scratch.try_borrow_mut() {
            if let Some(memo) = sc.memo.as_ref() {
                if esc_memo_matches(memo, old, dt_bits, inputs) {
                    new.copy_full_from(&memo.state);
                    outputs.copy_from_slice(&memo.outputs);
                    return Ok(Proposal::Step(memo.receipt));
                }
            }
            let receipt = self.compute_step(old, dt_s, inputs, new, outputs, cx)?;
            let mut out_arr = [0.0; 4];
            out_arr.copy_from_slice(outputs);
            match sc.memo.as_mut() {
                Some(memo) => {
                    memo.old_state.copy_state_from(old);
                    memo.dt_bits = dt_bits;
                    memo.inputs_bits.clear();
                    memo.inputs_bits.extend(inputs.iter().map(|v| v.to_bits()));
                    memo.state.copy_full_from(new);
                    memo.outputs = out_arr;
                    memo.receipt = receipt;
                }
                None => {
                    sc.memo = Some(EscMemo {
                        old_state: old.clone(),
                        dt_bits,
                        inputs_bits: inputs.iter().map(|v| v.to_bits()).collect(),
                        state: new.clone(),
                        outputs: out_arr,
                        receipt,
                    });
                }
            }
            return Ok(Proposal::Step(receipt));
        }
        let receipt = self.compute_step(old, dt_s, inputs, new, outputs, cx)?;
        Ok(Proposal::Step(receipt))
    }
}

impl EscapementBalanceComponent {
    /// Column `col` of the port-map Jacobian `∂outputs/∂inputs[col]`, shared
    /// identically by `jvp` and `vjp` so `<bar, J d> == <J^T bar, d>` holds to
    /// machine precision for every input direction.
    fn jacobian_column(
        &self,
        old: &EscapementBalanceState,
        dt_s: f64,
        inputs: &[f64],
        base_out: [f64; 4],
        col: usize,
        trial: &mut EscapementBalanceState,
        pert_in: &mut Vec<f64>,
        cx: &Cx<'_>,
    ) -> Result<[f64; 4], WatchComponentError> {
        // Exact analytical column for `v_ext` (`outputs[1] = w_ext / (dt_s * v_ext)`).
        if col == 1 {
            let df = if inputs[1].abs() > 1.0e-15 {
                -base_out[1] / inputs[1]
            } else {
                0.0
            };
            return Ok([0.0, df, 0.0, 0.0]);
        }
        // Provably zero columns: heat-route temperatures (2..4), telemetry-only
        // magnetics outputs (8..11), barrel display telemetry (11..14), non-weld
        // arc telemetry (14..21, 22..24), and piecewise-constant discrete command
        // flags (58, 59, 60, 62; plus 61/63/64 unless triggered).
        if matches!(col, 2 | 3 | 8..=13 | 14..=20 | 22 | 23 | 58 | 59 | 60 | 62) {
            return Ok([0.0; 4]);
        }
        if col == 61 {
            let shock_seq = inputs[60].max(0.0).round() as u64;
            if shock_seq <= old.last_shock_seq {
                return Ok([0.0; 4]);
            }
        }
        if matches!(col, 63 | 64) {
            let wind_seq = inputs[62].max(0.0).round() as u64;
            if wind_seq <= old.last_wind_seq {
                return Ok([0.0; 4]);
            }
        }
        if col == 0 && base_out[0].abs() < 1.0e-2 && old.horology.esc.v[2].abs() < 0.05 {
            // While the escape wheel is locked on a pallet stone, pinned by a magnet,
            // or seized, small drive torque changes do not unlock the 12° draw face.
            return Ok([0.0; 4]);
        }
        let h = if col == 0 {
            (1.0e-5 * inputs[0].abs()).max(1.0e-9)
        } else {
            (1.0e-5 * inputs[col].abs()).max(1.0e-6)
        };
        pert_in.resize(inputs.len(), 0.0);
        pert_in.copy_from_slice(inputs);
        pert_in[col] = inputs[col] + h;
        let mut out_plus = [0.0; 4];
        let _ = self.compute_step(old, dt_s, pert_in, trial, &mut out_plus, cx)?;
        pert_in[col] = inputs[col] - h;
        let mut out_minus = [0.0; 4];
        let _ = self.compute_step(old, dt_s, pert_in, trial, &mut out_minus, cx)?;
        let inv_2h = 0.5 / h;
        Ok([
            (out_plus[0] - out_minus[0]) * inv_2h,
            (out_plus[1] - out_minus[1]) * inv_2h,
            (out_plus[2] - out_minus[2]) * inv_2h,
            (out_plus[3] - out_minus[3]) * inv_2h,
        ])
    }
}

impl PortTangent for EscapementBalanceComponent {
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
        d_outputs.fill(0.0);
        if d_inputs.iter().all(|&x| x == 0.0) {
            return Ok(());
        }
        let dt_bits = dt_s.to_bits();
        let mut sc = self.scratch.borrow_mut();

        let base_out = if let Some(memo) = sc
            .memo
            .as_ref()
            .filter(|m| esc_memo_matches(m, old, dt_bits, inputs))
        {
            memo.outputs
        } else {
            let mut out = [0.0; 4];
            let _ = self.compute_step(old, dt_s, inputs, &mut sc.trial, &mut out, cx)?;
            out
        };

        let EscScratch { trial, pert_in, .. } = &mut *sc;
        for (col, &dx) in d_inputs.iter().enumerate() {
            if dx == 0.0 {
                continue;
            }
            let c = self.jacobian_column(old, dt_s, inputs, base_out, col, trial, pert_in, cx)?;
            for i in 0..4 {
                d_outputs[i] += c[i] * dx;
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
        bar_inputs.fill(0.0);
        if bar_outputs.iter().all(|&x| x == 0.0) {
            return Ok(());
        }
        let dt_bits = dt_s.to_bits();
        let mut sc = self.scratch.borrow_mut();

        let base_out = if let Some(memo) = sc
            .memo
            .as_ref()
            .filter(|m| esc_memo_matches(m, old, dt_bits, inputs))
        {
            memo.outputs
        } else {
            let mut out = [0.0; 4];
            let _ = self.compute_step(old, dt_s, inputs, &mut sc.trial, &mut out, cx)?;
            out
        };

        let EscScratch { trial, pert_in, .. } = &mut *sc;
        for (col, dst) in bar_inputs.iter_mut().enumerate() {
            let c = self.jacobian_column(old, dt_s, inputs, base_out, col, trial, pert_in, cx)?;
            *dst = c[0] * bar_outputs[0]
                + c[1] * bar_outputs[1]
                + c[2] * bar_outputs[2]
                + c[3] * bar_outputs[3];
        }
        Ok(())
    }
}

// ============================================================================
// 5. ThermalContinuumComponent
// ============================================================================

/// Accepted state of [`ThermalContinuumComponent`].
#[derive(Clone)]
pub struct ThermalContinuumState {
    pub mp: MultiphysicsState,
    pub last_clean_seq: u64,
    pub last_shock_seq: u64,
    pub last_wake_seq: u64,
}

impl fmt::Debug for ThermalContinuumState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThermalContinuumState")
            .field("total_enthalpy_j", &self.mp.total_enthalpy_j())
            .field("balance_temp_k", &self.mp.balance_temperature_k())
            .field("last_clean_seq", &self.last_clean_seq)
            .field("last_shock_seq", &self.last_shock_seq)
            .field("last_wake_seq", &self.last_wake_seq)
            .finish()
    }
}

impl ThermalContinuumState {
    #[must_use]
    pub fn new(compensated: bool) -> Self {
        let mut mp = MultiphysicsState::new();
        mp.inputs.compensated_hairspring = compensated;
        Self {
            mp,
            last_clean_seq: 0,
            last_shock_seq: 0,
            last_wake_seq: 0,
        }
    }

    fn copy_state_from(&mut self, other: &Self) {
        self.mp.copy_state_from(&other.mp);
        self.last_clean_seq = other.last_clean_seq;
        self.last_shock_seq = other.last_shock_seq;
        self.last_wake_seq = other.last_wake_seq;
    }
}

impl PartialEq for ThermalContinuumState {
    fn eq(&self, other: &Self) -> bool {
        self.mp.physical_eq(&other.mp)
            && self.last_clean_seq == other.last_clean_seq
            && self.last_shock_seq == other.last_shock_seq
            && self.last_wake_seq == other.last_wake_seq
    }
}

const THERMAL_BENCH_SIGNAL_WIDTH: usize = 29;

/// 64×64 thermal, gold/brass phase-change, shallow-layer liquid flow, LN₂
/// boiling, frost, oxide-film, oil-coking, sapphire-shock, and case-shell
/// continuum component.
///
/// Ports:
/// - `0..6`: `barrel_heat`, `train_heat`, `esc_heat`, `bal_heat`, `case_heat`, `arc_heat` (`Heat`, `FlowIn`)
/// - `6..9`: `torch_heat`, `cryo_heat`, `ambient_heat` (`Heat`, `EffortIn`)
/// - `9`: `bench` (`SignalIn`, 29): bench tool parameters (incl. HV probe) & sequence guards
/// - `10`: `mag_field` (`SignalIn`, 7): telemetry mirror from `magnetics.field`
/// - `11`: `arc_out` (`SignalIn`, 10): telemetry mirror & strike location from `arc.arc_out`
/// - `12`: `parts` (`SignalOut`, 5): `[T_barrel, T_train, T_esc, T_bal, T_case]`
#[derive(Debug, Clone)]
pub struct ThermalContinuumComponent {
    ports: [PortSpec; 13],
}

impl ThermalContinuumComponent {
    #[must_use]
    pub fn new() -> Self {
        let ports = [
            PortSpec::heat(sid("barrel_heat"), PortRole::FlowIn).expect("barrel_heat"),
            PortSpec::heat(sid("train_heat"), PortRole::FlowIn).expect("train_heat"),
            PortSpec::heat(sid("esc_heat"), PortRole::FlowIn).expect("esc_heat"),
            PortSpec::heat(sid("bal_heat"), PortRole::FlowIn).expect("bal_heat"),
            PortSpec::heat(sid("case_heat"), PortRole::FlowIn).expect("case_heat"),
            PortSpec::heat(sid("arc_heat"), PortRole::FlowIn).expect("arc_heat"),
            PortSpec::heat(sid("torch_heat"), PortRole::EffortIn).expect("torch_heat"),
            PortSpec::heat(sid("cryo_heat"), PortRole::EffortIn).expect("cryo_heat"),
            PortSpec::heat(sid("ambient_heat"), PortRole::EffortIn).expect("ambient_heat"),
            PortSpec::signal_in(sid("bench"), nz(THERMAL_BENCH_SIGNAL_WIDTH)),
            PortSpec::signal_in(sid("mag_field"), nz(7)),
            PortSpec::signal_in(sid("arc_out"), nz(ARC_OUT_SIGNAL_WIDTH)),
            PortSpec::signal_out(sid("parts"), nz(5)),
        ];
        Self { ports }
    }
}

impl Default for ThermalContinuumComponent {
    fn default() -> Self {
        Self::new()
    }
}

impl Component for ThermalContinuumComponent {
    type State = ThermalContinuumState;
    type Error = WatchComponentError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(state.mp.total_enthalpy_j())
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
        let mech_heat_w = [inputs[0], inputs[1], inputs[2], inputs[3], inputs[4]];
        let arc_heat_w = inputs[5];
        for &t in &inputs[6..9] {
            if !(t > 0.0) {
                return Err(WatchComponentError::InvalidTemperature(t));
            }
        }
        let bench_base = 9;
        let bench = &inputs[bench_base..bench_base + THERMAL_BENCH_SIGNAL_WIDTH];
        let mag_base = bench_base + THERMAL_BENCH_SIGNAL_WIDTH;
        let mag = &inputs[mag_base..mag_base + 7];
        let arc_base = mag_base + 7;
        let arc = &inputs[arc_base..arc_base + ARC_OUT_SIGNAL_WIDTH];

        let h_old = old.mp.total_enthalpy_j();
        new.copy_state_from(old);

        let mp_in = &mut new.mp.inputs;
        mp_in.blowtorch_power = bench[0];
        mp_in.blowtorch_pos_mm = [bench[1], bench[2], bench[3]];
        mp_in.ln2_pour_rate = bench[4];
        mp_in.ln2_pos_mm = [bench[5], bench[6], bench[7]];
        mp_in.oil_pour_rate = bench[8];
        mp_in.oil_pos_mm = [bench[9], bench[10], bench[11]];
        mp_in.air_jet_power = bench[12];
        mp_in.air_jet_pos_mm = [bench[13], bench[14], bench[15]];
        mp_in.ambient_pressure_atm = bench[16];
        mp_in.gravity_g_vec = [bench[17], bench[18], bench[19]];
        mp_in.compensated_hairspring = bench[20] > 0.5;
        mp_in.hv_arc_kv = bench[25];
        mp_in.hv_arc_pos_mm = [bench[26], bench[27], bench[28]];

        let clean_seq = bench[21].max(0.0).round() as u64;
        let shock_seq = bench[22].max(0.0).round() as u64;
        let shock_g = bench[23];
        let wake_seq = bench[24].max(0.0).round() as u64;

        if wake_seq > old.last_wake_seq {
            new.mp.wake();
            new.last_wake_seq = wake_seq;
        }
        if clean_seq > old.last_clean_seq {
            new.mp.ultrasonic_clean_and_relubricate();
            new.mp.wake();
            new.last_clean_seq = clean_seq;
        }
        if shock_seq > old.last_shock_seq {
            new.mp.apply_mechanical_shock(shock_g);
            new.last_shock_seq = shock_seq;
        }

        let budget = new
            .mp
            .step_thermal_only(
                dt_s,
                mech_heat_w,
                (arc_heat_w, [arc[3], arc[4]]),
                || cx.is_cancel_requested(),
            )
            .map_err(|()| WatchComponentError::Cancelled)?;

        // Mirror authoritative MagneticsComponent & ElectrothermalArcComponent
        // telemetry for acoustics, rendering, and snapshots.
        new.mp.environment.b_balance_t = mag[0];
        new.mp.environment.grad_b_balance_t_m = mag[1];
        new.mp.environment.hairspring_magnetisation = mag[2];
        new.mp.environment.lever_magnetic_torque_nm = mag[3];
        new.mp.b_field_escapement_mt = mag[4];
        new.mp.remanent_magnetization_mt = mag[5];
        new.mp.hairspring_magnetisation = mag[2];
        new.mp.degauss_t = mag[6];

        new.mp.arc_active = arc[0] > 0.5;
        new.mp.arc_current_a = arc[1];
        new.mp.arc_power_w = arc[2];
        new.mp.arc_strike_mm = [arc[3], arc[4], arc[5]];
        new.mp.paschen_v_bd_kv = arc[6];
        new.mp.arc_weld_nm = arc[7];
        new.mp.environment.arc_weld_nm = arc[7];

        let temps = new.mp.heat_port_temperatures_k();
        outputs[0..5].copy_from_slice(&temps);
        outputs[5] = new.mp.sample_temperature_at_mm(arc[3], arc[4]).max(1.0);
        outputs[6] = budget.torch_j / dt_s;
        outputs[7] = -budget.ln2_boil_j / dt_s;
        outputs[8] = budget.ambient_j / dt_s;
        outputs[9..14].copy_from_slice(&temps);

        let h_new = new.mp.total_enthalpy_j();
        // Report the TRUE Neumaier grid enthalpy change `h_new - h_old` so
        // `fs_system::Ledger` genuinely verifies ΔH_grid == Q_mech + Q_arc + Q_torch - Q_ln2 + Q_ambient
        // on every single step (never masking a thermal leak).
        let routed_in_j: f64 = (mech_heat_w.iter().copied().sum::<f64>() + arc_heat_w) * dt_s;
        let stored_change_j = h_new - h_old;
        let scale = h_old.abs().max(h_new.abs()).max(1.0)
            + budget.torch_j.abs()
            + budget.ln2_boil_j.abs()
            + budget.ambient_j.abs()
            + routed_in_j.abs();

        let receipt = Receipt {
            stored_change_j,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: budget.entropy_generated_j_per_k.max(0.0),
            energy_tolerance_j: 512.0 * f64::EPSILON * scale,
            residual: 0.0,
            tolerance: 0.0,
        };
        Ok(Proposal::Step(receipt))
    }
}

// ============================================================================
// 6. ModalStructure factory (from fs-nlmodal + fs-plate::shell::modes_shell)
// ============================================================================

/// Construct the watch's 12-mode structural [`ModalStructure`] component from
/// [`watch_mode_specs`] (lowest 3 case modes solved via `fs_plate::shell::modes_shell`).
#[must_use]
pub fn build_watch_modal_structure() -> ModalStructure {
    let specs = watch_mode_specs();
    let max_hz = 0.5
        * AUDIO_SAMPLE_RATE_HZ
        * ModalAcousticTimeBudget::audible_reference().nyquist_guard_fraction
        - 50.0;
    let modes: Vec<(f64, f64)> = specs
        .iter()
        .map(|s| {
            let hz = s.freq_hz.clamp(120.0, max_hz);
            let omega = TAU * hz;
            let zeta = (s.base_decay_s_inv / omega).clamp(1.0e-4, 0.45);
            (omega, zeta)
        })
        .collect();
    // Modal participation weights [1/sqrt(kg)] for an ~80 g gold watch case
    // and movement assembly struck by escapement/ratchet/drop impacts.
    let weights = vec![
        1.8, 2.2, 1.9, // 0..3: 18k gold Bassine case shell (FEM shell modes)
        2.6, 2.9, 1.5, // 3..6: brass mainplate / Geneva bridges / barrel
        3.1, 3.4, 2.4, // 6..9: titanium tourbillon carriage & steel escape wheel
        3.2, 2.7, 2.0, // 9..12: ruby pallet stones & sapphire crystal
    ];
    debug_assert_eq!(weights.len(), MODAL_COUNT);
    let strike = ModalAttachment {
        id: sid("strike"),
        kind: PortKind::MechanicalForceVelocity,
        width: nz(1),
        weights,
    };
    ModalStructure::from_modes(
        AUDIO_SAMPLE_RATE_HZ as u32,
        &modes,
        ModalAcousticTimeBudget::audible_reference(),
        vec![strike],
    )
    .expect("valid FS-1903 watch ModalStructure")
}

// ============================================================================
// BenchControls + WatchSystem (sealed fs_system::System harness)
// ============================================================================

/// Shared bench tool settings and accepted inter-slice coupling cache read by
/// `SystemBuilder::boundary` closures. Never mutated during a `System::step` trial.
#[derive(Debug, Clone)]
pub struct BenchControls {
    pub inputs: PerturbationInputs,
    pub clean_seq: u64,
    pub degauss_seq: u64,
    pub shock_seq: u64,
    pub shock_g_peak: f64,
    pub wake_seq: u64,
    pub wind_seq: u64,
    pub step_wind_turns: f64,
    pub step_wind_slipped: f64,
    pub zap_seq: u64,
    pub zap_kv: f64,
    pub zap_pos_mm: [f64; 3],
    /// Snapshot of accepted thermal environment & mechanical pose updated strictly
    /// between accepted steps.
    pub accepted_env: MovementEnvironment,
    pub accepted_barrel_turns: f64,
    pub accepted_barrel_set: f64,
    pub accepted_barrel_tau_static: f64,
    pub accepted_cage_angle_rad: f64,
    pub accepted_lever_angle_rad: f64,
    pub accepted_impact_force_n: f64,
    pub accepted_target_resistivity_ohm_m: f64,
}

impl Default for BenchControls {
    fn default() -> Self {
        let b = MainspringBarrelState::delivery_wind();
        let sp = Mainspring {
            turns: b.turns,
            set_fraction: b.set_fraction,
            ..Mainspring::pocket_tourbillon()
        };
        Self {
            inputs: PerturbationInputs::default(),
            clean_seq: 0,
            degauss_seq: 0,
            shock_seq: 0,
            shock_g_peak: 0.0,
            wake_seq: 0,
            wind_seq: 0,
            step_wind_turns: 0.0,
            step_wind_slipped: 0.0,
            zap_seq: 0,
            zap_kv: 0.0,
            zap_pos_mm: [0.0, -11.0, 4.0],
            accepted_env: MovementEnvironment::default(),
            accepted_barrel_turns: b.turns,
            accepted_barrel_set: b.set_fraction,
            accepted_barrel_tau_static: sp.torque_at(b.turns, T_REF_K),
            accepted_cage_angle_rad: 0.0,
            accepted_lever_angle_rad: 0.0,
            accepted_impact_force_n: 0.0,
            accepted_target_resistivity_ohm_m: 1.5e-7,
        }
    }
}

/// Complete FS-1903 pocket watch composed and stepped by [`fs_system::System`].
pub struct WatchSystem {
    system: System,
    controls: Rc<RefCell<BenchControls>>,
    gate: CancelGate,
    arena_pool: ArenaPool,
    barrel_proto: MainspringBarrelComponent,
    train_proto: GoingTrainComponent,
    n_arc: NodeId,
    n_magnetics: NodeId,
    n_barrel: NodeId,
    n_escapement: NodeId,
    n_resonator: NodeId,
    n_thermal: NodeId,
    p_train_in: PortRef,
    p_esc_drive: PortRef,
    /// Combined mechanical + arc + sapphire-crack acoustic events from the last accepted step.
    step_events: Vec<AcousticEvent>,
    /// Pending timegrapher lock-drop triples drained by `PocketWatchSim::timegrapher_drain`.
    timegrapher_queue: Vec<f64>,
    /// Iteration counter for deterministic `StreamKey`.
    step_counter: u64,
}

impl WatchSystem {
    /// Build and seal a pristine regulated FS-1903 watch system at 20 °C.
    #[must_use]
    pub fn new(compensated: bool) -> Self {
        let mut init_thermal = ThermalContinuumState::new(compensated);
        init_thermal.mp.refresh_environment();
        let init_esc = EscapementBalanceState::new(compensated);
        let init_barrel = MainspringBarrelState::delivery_wind();
        let init_mag = MagneticsState::default();
        let init_arc = ElectrothermalArcState::default();

        let mut controls_val = BenchControls::default();
        controls_val.inputs.compensated_hairspring = compensated;
        controls_val.accepted_env = init_thermal.mp.environment;
        controls_val.accepted_cage_angle_rad = init_esc.horology.tourbillon_cage_angle_rad;
        controls_val.accepted_lever_angle_rad = init_esc.horology.esc.q[1];
        controls_val.accepted_target_resistivity_ohm_m = init_thermal
            .mp
            .target_resistivity_ohm_m(0.0, -11.0);
        let controls = Rc::new(RefCell::new(controls_val));

        let barrel_comp = MainspringBarrelComponent::new();
        let train_comp = GoingTrainComponent::new();
        let modal_comp = build_watch_modal_structure();
        let modal_init = modal_comp.at_rest();

        let mut b = SystemBuilder::new();
        let n_arc = b
            .add("arc", ElectrothermalArcComponent::new(), init_arc)
            .expect("add arc");
        let n_magnetics = b
            .add("magnetics", MagneticsComponent::new(), init_mag)
            .expect("add magnetics");
        let n_barrel = b
            .add_with_tangent("barrel", barrel_comp.clone(), init_barrel)
            .expect("add barrel");
        let n_train = b
            .add_with_tangent("train", train_comp.clone(), ())
            .expect("add train");
        let n_escapement = b
            .add_with_tangent("escapement", EscapementBalanceComponent::new(), init_esc)
            .expect("add escapement");
        let n_resonator = b
            .add_with_tangent("resonator", modal_comp, modal_init)
            .expect("add resonator");
        let n_thermal = b
            .add("thermal", ThermalContinuumComponent::new(), init_thermal)
            .expect("add thermal");

        // Port handles
        let p_arc_supply = b.port(n_arc, "supply").expect("arc.supply");
        let p_arc_heat = b.port(n_arc, "heat").expect("arc.heat");
        let p_arc_air = b.port(n_arc, "air_heat").expect("arc.air_heat");
        let p_arc_bench = b.port(n_arc, "bench").expect("arc.bench");
        let p_arc_out = b.port(n_arc, "arc_out").expect("arc.arc_out");

        let p_mag_bench = b.port(n_magnetics, "bench").expect("mag.bench");
        let p_mag_arc = b.port(n_magnetics, "arc_out").expect("mag.arc_out");
        let p_mag_field = b.port(n_magnetics, "field").expect("mag.field");

        let p_bar_shaft = b.port(n_barrel, "shaft").expect("barrel.shaft");
        let p_bar_crown = b.port(n_barrel, "crown").expect("barrel.crown");
        let p_bar_heat = b.port(n_barrel, "heat").expect("barrel.heat");
        let p_bar_te = b.port(n_barrel, "thermo_work").expect("barrel.thermo_work");
        let p_bar_env = b.port(n_barrel, "env").expect("barrel.env");

        let p_train_in = b.port(n_train, "in").expect("train.in");
        let p_train_out = b.port(n_train, "out").expect("train.out");
        let p_train_heat = b.port(n_train, "heat").expect("train.heat");

        let p_esc_drive = b.port(n_escapement, "drive").expect("esc.drive");
        let p_esc_ext = b.port(n_escapement, "external_work").expect("esc.external_work");
        let p_esc_heat = b.port(n_escapement, "esc_heat").expect("esc.esc_heat");
        let p_bal_heat = b.port(n_escapement, "bal_heat").expect("esc.bal_heat");
        let p_esc_mag = b.port(n_escapement, "mag_field").expect("esc.mag_field");
        let p_esc_bar = b.port(n_escapement, "barrel_state").expect("esc.barrel_state");
        let p_esc_arc = b.port(n_escapement, "arc_out").expect("esc.arc_out");
        let p_esc_env = b.port(n_escapement, "env").expect("esc.env");

        let p_res_strike = b.port(n_resonator, "strike").expect("res.strike");
        let p_res_heat = b.port(n_resonator, "heat").expect("res.heat");

        let p_th_barrel = b.port(n_thermal, "barrel_heat").expect("th.barrel_heat");
        let p_th_train = b.port(n_thermal, "train_heat").expect("th.train_heat");
        let p_th_esc = b.port(n_thermal, "esc_heat").expect("th.esc_heat");
        let p_th_bal = b.port(n_thermal, "bal_heat").expect("th.bal_heat");
        let p_th_case = b.port(n_thermal, "case_heat").expect("th.case_heat");
        let p_th_arc = b.port(n_thermal, "arc_heat").expect("th.arc_heat");
        let p_th_torch = b.port(n_thermal, "torch_heat").expect("th.torch_heat");
        let p_th_cryo = b.port(n_thermal, "cryo_heat").expect("th.cryo_heat");
        let p_th_amb = b.port(n_thermal, "ambient_heat").expect("th.ambient_heat");
        let p_th_bench = b.port(n_thermal, "bench").expect("th.bench");
        let p_th_mag = b.port(n_thermal, "mag_field").expect("th.mag_field");
        let p_th_arc_sig = b.port(n_thermal, "arc_out").expect("th.arc_out");

        // Power bonds: barrel <-> train <-> escapement
        b.bond(p_bar_shaft, p_train_in).expect("bond barrel-train");
        b.bond(p_train_out, p_esc_drive).expect("bond train-esc");

        // Signals: arc -> magnetics, escapement & thermal; magnetics -> escapement & thermal
        b.signal(p_arc_out, p_mag_arc).expect("signal arc->mag");
        b.signal(p_arc_out, p_esc_arc).expect("signal arc->esc");
        b.signal(p_arc_out, p_th_arc_sig).expect("signal arc->thermal");
        b.signal(p_mag_field, p_esc_mag).expect("signal mag->esc");
        b.signal(p_mag_field, p_th_mag).expect("signal mag->thermal");
        {
            let ctrl = Rc::clone(&controls);
            b.boundary(
                p_esc_bar,
                Box::new(move |_t0, _dt, out| {
                    let c = ctrl.borrow();
                    out[0] = c.accepted_barrel_turns;
                    out[1] = c.accepted_barrel_set;
                    out[2] = c.accepted_barrel_tau_static;
                }),
            )
            .expect("boundary esc.barrel_state");
        }

        // Heat routes: ALL 6 mechanical, acoustic & electrical-arc dissipation sources -> thermal continuum
        b.heat_route(p_bar_heat, &[(p_th_barrel, 1.0)], None, RouteTemperature::Fixed(T_REF_K))
            .expect("route barrel->thermal");
        b.heat_route(p_train_heat, &[(p_th_train, 1.0)], None, RouteTemperature::Fixed(T_REF_K))
            .expect("route train->thermal");
        b.heat_route(p_esc_heat, &[(p_th_esc, 1.0)], None, RouteTemperature::Fixed(T_REF_K))
            .expect("route esc->thermal");
        b.heat_route(p_bal_heat, &[(p_th_bal, 1.0)], None, RouteTemperature::Fixed(T_REF_K))
            .expect("route bal->thermal");
        b.heat_route(p_res_heat, &[(p_th_case, 1.0)], None, RouteTemperature::Fixed(T_REF_K))
            .expect("route resonator->thermal");
        b.heat_route(p_arc_heat, &[(p_th_arc, 1.0)], None, RouteTemperature::Fixed(T_REF_K))
            .expect("route arc->thermal");

        // External bench thermal reservoirs (named HeatSinks in Ledger.sinks)
        b.heat_route(
            p_arc_air,
            &[],
            Some(heat_sink("arc_plasma_air", ARC_PLASMA_TEMPERATURE_K).expect("arc plasma sink")),
            RouteTemperature::Fixed(ARC_PLASMA_TEMPERATURE_K),
        )
        .expect("route arc air sink");
        b.heat_route(
            p_th_torch,
            &[],
            Some(heat_sink("propane_flame", FLAME_TEMPERATURE_K).expect("propane sink")),
            RouteTemperature::Fixed(FLAME_TEMPERATURE_K),
        )
        .expect("route torch sink");
        b.heat_route(
            p_th_cryo,
            &[],
            Some(heat_sink("ln2_bath", LN2_BATH_TEMPERATURE_K).expect("ln2 sink")),
            RouteTemperature::Fixed(LN2_BATH_TEMPERATURE_K),
        )
        .expect("route cryo sink");
        b.heat_route(
            p_th_amb,
            &[],
            Some(heat_sink("bench_ambient", T_REF_K).expect("ambient sink")),
            RouteTemperature::Fixed(T_REF_K),
        )
        .expect("route ambient sink");

        // Boundaries driven from shared immutable-during-trial BenchControls
        b.boundary(p_arc_supply, Box::new(|_t0, _dt, out| out[0] = 1.0))
            .expect("boundary arc.supply");
        {
            let ctrl = Rc::clone(&controls);
            b.boundary(
                p_arc_bench,
                Box::new(move |_t0, _dt, out| {
                    let c = ctrl.borrow();
                    out[0] = c.inputs.hv_arc_kv;
                    out[1] = c.inputs.hv_arc_pos_mm[0];
                    out[2] = c.inputs.hv_arc_pos_mm[1];
                    out[3] = c.inputs.hv_arc_pos_mm[2];
                    out[4] = c.inputs.ambient_pressure_atm;
                    out[5] = c.accepted_target_resistivity_ohm_m;
                    out[6] = c.zap_seq as f64;
                    out[7] = c.zap_kv;
                    out[8] = c.zap_pos_mm[0];
                    out[9] = c.zap_pos_mm[1];
                    out[10] = c.zap_pos_mm[2];
                    out[11] = c.shock_seq as f64;
                    out[12] = c.shock_g_peak;
                }),
            )
            .expect("boundary arc.bench");
        }
        {
            let ctrl = Rc::clone(&controls);
            b.boundary(
                p_mag_bench,
                Box::new(move |_t0, _dt, out| {
                    let c = ctrl.borrow();
                    out[0] = if c.inputs.magnet_enabled { 1.0 } else { 0.0 };
                    out[1] = c.inputs.magnet_strength;
                    out[2] = c.inputs.magnet_pos_mm[0];
                    out[3] = c.inputs.magnet_pos_mm[1];
                    out[4] = c.inputs.magnet_pos_mm[2];
                    out[5] = if c.inputs.compensated_hairspring { 1.0 } else { 0.0 };
                    out[6] = c.degauss_seq as f64;
                    out[7] = c.accepted_cage_angle_rad;
                    out[8] = c.accepted_lever_angle_rad;
                }),
            )
            .expect("boundary mag.bench");
        }
        {
            let ctrl = Rc::clone(&controls);
            b.boundary(
                p_bar_crown,
                Box::new(move |_t0, dt, out| {
                    let c = ctrl.borrow();
                    out[0] = if c.step_wind_turns > 0.0 {
                        c.step_wind_turns * TAU / dt
                    } else {
                        0.0
                    };
                }),
            )
            .expect("boundary barrel.crown");
        }
        b.boundary(p_bar_te, Box::new(|_t0, _dt, out| out[0] = 1.0))
            .expect("boundary barrel.thermo_work");
        {
            let ctrl = Rc::clone(&controls);
            b.boundary(
                p_bar_env,
                Box::new(move |_t0, _dt, out| {
                    let c = ctrl.borrow();
                    out[0] = c.accepted_env.barrel.temperature_k;
                    out[1] = c.accepted_env.barrel.solid_gold_m;
                }),
            )
            .expect("boundary barrel.env");
        }
        b.boundary(p_esc_ext, Box::new(|_t0, _dt, out| out[0] = 1.0))
            .expect("boundary esc.external_work");
        {
            let ctrl = Rc::clone(&controls);
            b.boundary(
                p_esc_env,
                Box::new(move |_t0, _dt, out| {
                    let c = ctrl.borrow();
                    let env = &c.accepted_env;
                    pack_part(&mut out[0..7], &env.balance);
                    pack_part(&mut out[7..14], &env.escapement);
                    pack_part(&mut out[14..21], &env.train);
                    pack_part(&mut out[21..28], &env.barrel);
                    out[28] = env.air_pressure_pa;
                    out[29] = env.air_temperature_k;
                    out[30] = env.air_jet_speed_m_s;
                    out[31] = env.gravity_m_s2[0];
                    out[32] = env.gravity_m_s2[1];
                    out[33] = env.gravity_m_s2[2];
                    out[34] = if c.inputs.compensated_hairspring { 1.0 } else { 0.0 };
                    out[35] = c.clean_seq as f64;
                    out[36] = c.shock_seq as f64;
                    out[37] = c.shock_g_peak;
                    out[38] = c.wind_seq as f64;
                    out[39] = c.step_wind_turns;
                    out[40] = c.step_wind_slipped;
                    out[41] = env.brass_slump;
                    out[42] = env.balance_warp;
                    out[43] = env.hairspring_warp;
                    out[44] = env.oil_coke;
                }),
            )
            .expect("boundary esc.env");
        }
        {
            let ctrl = Rc::clone(&controls);
            b.boundary(
                p_res_strike,
                Box::new(move |_t0, _dt, out| {
                    out[0] = ctrl.borrow().accepted_impact_force_n;
                }),
            )
            .expect("boundary res.strike");
        }
        {
            let ctrl = Rc::clone(&controls);
            b.boundary(
                p_th_bench,
                Box::new(move |_t0, _dt, out| {
                    let c = ctrl.borrow();
                    let i = &c.inputs;
                    out[0] = i.blowtorch_power;
                    out[1] = i.blowtorch_pos_mm[0];
                    out[2] = i.blowtorch_pos_mm[1];
                    out[3] = i.blowtorch_pos_mm[2];
                    out[4] = i.ln2_pour_rate;
                    out[5] = i.ln2_pos_mm[0];
                    out[6] = i.ln2_pos_mm[1];
                    out[7] = i.ln2_pos_mm[2];
                    out[8] = i.oil_pour_rate;
                    out[9] = i.oil_pos_mm[0];
                    out[10] = i.oil_pos_mm[1];
                    out[11] = i.oil_pos_mm[2];
                    out[12] = i.air_jet_power;
                    out[13] = i.air_jet_pos_mm[0];
                    out[14] = i.air_jet_pos_mm[1];
                    out[15] = i.air_jet_pos_mm[2];
                    out[16] = i.ambient_pressure_atm;
                    out[17] = i.gravity_g_vec[0];
                    out[18] = i.gravity_g_vec[1];
                    out[19] = i.gravity_g_vec[2];
                    out[20] = if i.compensated_hairspring { 1.0 } else { 0.0 };
                    out[21] = c.clean_seq as f64;
                    out[22] = c.shock_seq as f64;
                    out[23] = c.shock_g_peak;
                    out[24] = c.wake_seq as f64;
                    out[25] = i.hv_arc_kv;
                    out[26] = i.hv_arc_pos_mm[0];
                    out[27] = i.hv_arc_pos_mm[1];
                    out[28] = i.hv_arc_pos_mm[2];
                }),
            )
            .expect("boundary th.bench");
        }

        let mut system = b.seal().expect("seal FS-1903 WatchSystem");
        system.set_config(SolveConfig {
            relative_tolerance: 1.0e-11,
            absolute_tolerance: 1.0e-15,
            max_iterations: 16,
            max_shortenings: 32,
            interface_energy_tolerance: 1.0e-9,
        });

        let mut ws = Self {
            system,
            controls,
            gate: CancelGate::new_clock_free(),
            arena_pool: ArenaPool::new(ArenaConfig::default()),
            barrel_proto: barrel_comp,
            train_proto: train_comp,
            n_arc,
            n_magnetics,
            n_barrel,
            n_escapement,
            n_resonator,
            n_thermal,
            p_train_in,
            p_esc_drive,
            step_events: Vec::with_capacity(48),
            timegrapher_queue: Vec::with_capacity(256),
            step_counter: 0,
        };
        ws.seed_mechanical_guesses(0.01);
        ws
    }

    fn seed_mechanical_guesses(&mut self, dt_s: f64) {
        let barrel = self.barrel();
        let t_barrel = self.controls.borrow().accepted_env.barrel.temperature_k;
        let tau_b = self.barrel_proto.predict_shaft_torque(barrel, dt_s, t_barrel);
        let tau_e = self.train_proto.predict_escape_torque(tau_b);
        self.system.guess(self.p_train_in, &[tau_b]);
        self.system.guess(self.p_esc_drive, &[tau_e]);
    }

    /// Mutable borrow of the bench controls (never call during a step).
    pub fn with_controls_mut<R>(&mut self, f: impl FnOnce(&mut BenchControls) -> R) -> R {
        let mut guard = self.controls.borrow_mut();
        f(&mut guard)
    }

    /// Immutable borrow of the bench controls.
    pub fn with_controls<R>(&self, f: impl FnOnce(&BenchControls) -> R) -> R {
        let guard = self.controls.borrow();
        f(&guard)
    }

    /// Advance the entire 7-component coupled watch system by one atomic step `dt_s`.
    ///
    /// # Errors
    /// Propagates any [`SystemError`] from `fs_system::System::step`.
    pub fn step_slice(&mut self, dt_s: f64) -> Result<StepReport, SystemError> {
        self.seed_mechanical_guesses(dt_s);
        self.step_counter += 1;
        let iter = self.step_counter;
        let gate = &self.gate;
        let system = &mut self.system;
        let report = self.arena_pool.scope(|arena| {
            let key = StreamKey {
                seed: 0x1903_F500,
                kernel_id: 1,
                tile: 0,
                iteration: iter,
            };
            let cx = Cx::new(gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            system.step(dt_s, &cx)
        })?;

        // Sync accepted inter-slice coupling cache strictly AFTER atomic publish.
        let (env, bar_turns, bar_set, bar_tau, cage, lever, impact_f, target_rho, arc_snap_j, crack_jump, lab_t) = {
            let th = self.multiphysics();
            let bar = self.barrel();
            let sp = self.barrel_proto.spring_at(bar.turns, bar.set_fraction);
            let esc = self.escapement_state_ref();
            let arc = self.arc();
            let p_probe = self.controls.borrow().inputs.hv_arc_pos_mm;
            (
                th.environment,
                bar.turns,
                bar.set_fraction,
                sp.torque_at(bar.turns, bar.temperature_k),
                esc.horology.tourbillon_cage_angle_rad,
                esc.horology.esc.q[1],
                esc.last_step_impact_force_n,
                th.target_resistivity_ohm_m(p_probe[0], p_probe[1]),
                arc.last_step_arc_energy_j,
                th.last_crystal_crack_jump,
                esc.horology.lab_time_s,
            )
        };
        self.step_events.clear();
        if let Some(esc_events) = self
            .system
            .state::<EscapementBalanceState>(self.n_escapement)
            .map(|s| s.last_step_events.as_slice())
        {
            self.step_events.extend_from_slice(esc_events);
        }
        if arc_snap_j > 0.05 {
            self.step_events.push(AcousticEvent::ArcDischarge {
                lab_time_s: lab_t,
                energy_j: arc_snap_j,
            });
        }
        if crack_jump > 0.015 {
            self.step_events.push(AcousticEvent::SapphireCrack {
                lab_time_s: lab_t,
                intensity: (crack_jump * 12.0).clamp(0.3, 2.5),
            });
        }
        {
            let mut c = self.controls.borrow_mut();
            c.accepted_env = env;
            c.accepted_barrel_turns = bar_turns;
            c.accepted_barrel_set = bar_set;
            c.accepted_barrel_tau_static = bar_tau;
            c.accepted_cage_angle_rad = cage;
            c.accepted_lever_angle_rad = lever;
            c.accepted_impact_force_n = impact_f
                + if arc_snap_j > 0.05 { (arc_snap_j * 0.4).min(12.0) } else { 0.0 }
                + if crack_jump > 0.015 { (crack_jump * 18.0).min(8.0) } else { 0.0 };
            c.accepted_target_resistivity_ohm_m = target_rho;
            c.step_wind_turns = 0.0;
            c.step_wind_slipped = 0.0;
        }

        // Append lock-drop triples emitted during this accepted step.
        if self.timegrapher_queue.len() < 3 * 1024 {
            let step_drops = self
                .system
                .state::<EscapementBalanceState>(self.n_escapement)
                .expect("escapement state")
                .horology
                .timegrapher_records();
            if !step_drops.is_empty() {
                self.timegrapher_queue.extend_from_slice(step_drops);
            }
        }
        Ok(report)
    }

    /// Wind the crown by `delta_turns` through a real `System::step`, booking
    /// crown work into `Ledger.boundaries` and winding friction into `thermal`.
    pub fn wind_crown_step(&mut self, delta_turns: f64) -> Result<StepReport, SystemError> {
        if !(delta_turns.is_finite() && delta_turns > 0.0) {
            return self.step_slice(1.0e-4);
        }
        let t_barrel = self.controls.borrow().accepted_env.barrel.temperature_k;
        let max_turns = self
            .barrel_proto
            .spring_at(self.barrel().turns, self.barrel().set_fraction)
            .slip_turns(t_barrel)
            .max(self.barrel().turns);
        let slipped = (self.barrel().turns + delta_turns - max_turns).max(0.0);
        {
            let mut c = self.controls.borrow_mut();
            c.wind_seq += 1;
            c.step_wind_turns = delta_turns;
            c.step_wind_slipped = slipped;
        }
        let res = self.step_slice(1.0e-4);
        {
            let mut c = self.controls.borrow_mut();
            c.step_wind_turns = 0.0;
            c.step_wind_slipped = 0.0;
        }
        res
    }

    /// Drain queued timegrapher triples `[lab_time_s, side, energy_nJ]`.
    pub fn drain_timegrapher(&mut self) -> Vec<f64> {
        core::mem::take(&mut self.timegrapher_queue)
    }

    /// Acoustic contact/click/shock/arc/crack events emitted during the most recent accepted step.
    #[must_use]
    pub fn last_step_events(&self) -> &[AcousticEvent] {
        &self.step_events
    }

    /// Accepted state of `ElectrothermalArcComponent`.
    #[must_use]
    pub fn arc(&self) -> &ElectrothermalArcState {
        self.system
            .state::<ElectrothermalArcState>(self.n_arc)
            .expect("arc state")
    }

    /// Accepted state of `MagneticsComponent`.
    #[must_use]
    pub fn magnetics(&self) -> &MagneticsState {
        self.system
            .state::<MagneticsState>(self.n_magnetics)
            .expect("magnetics state")
    }

    /// Accepted state of `MainspringBarrelComponent`.
    #[must_use]
    pub fn barrel(&self) -> &MainspringBarrelState {
        self.system
            .state::<MainspringBarrelState>(self.n_barrel)
            .expect("barrel state")
    }

    /// Authoritative [`Mainspring`] view constructed directly from `MainspringBarrelComponent`'s
    /// accepted state (never lags by one step after `wind_crown_step`).
    #[must_use]
    pub fn barrel_mainspring(&self) -> Mainspring {
        let b = self.barrel();
        self.barrel_proto.spring_at(b.turns, b.set_fraction)
    }

    /// Authoritative static mainspring torque [N·m] at the accepted barrel state.
    #[must_use]
    pub fn barrel_static_torque_nm(&self) -> f64 {
        let b = self.barrel();
        self.barrel_mainspring().torque_at(b.turns, b.temperature_k)
    }

    /// Accepted wrapper state of `EscapementBalanceComponent`.
    #[must_use]
    pub fn escapement_state_ref(&self) -> &EscapementBalanceState {
        self.system
            .state::<EscapementBalanceState>(self.n_escapement)
            .expect("escapement state")
    }

    /// Accepted `Horology` state inside `EscapementBalanceComponent`.
    #[must_use]
    pub fn horology(&self) -> &Horology {
        &self.escapement_state_ref().horology
    }

    /// Accepted modal states inside `fs_nlmodal::component::ModalStructure`.
    #[must_use]
    pub fn resonator_states(&self) -> &[ModalAcousticState] {
        self.system
            .state::<Vec<ModalAcousticState>>(self.n_resonator)
            .expect("resonator state")
    }

    /// Accepted `MultiphysicsState` inside `ThermalContinuumComponent`.
    #[must_use]
    pub fn multiphysics(&self) -> &MultiphysicsState {
        &self
            .system
            .state::<ThermalContinuumState>(self.n_thermal)
            .expect("thermal state")
            .mp
    }

    /// Convergence kernel window ledger (double-double First- and Second-Law accounts).
    #[must_use]
    pub fn ledger(&self) -> &Ledger {
        self.system.ledger()
    }

    /// Number of components sealed in the convergence graph.
    #[must_use]
    pub fn component_count(&self) -> usize {
        self.system.ledger().nodes.len()
    }

    /// Tarjan SCC block plan shape `(total_blocks, looped_blocks)`.
    #[must_use]
    pub fn plan_shape(&self) -> (usize, usize) {
        self.system.plan_shape()
    }

    /// Per-loop solve dimensions `(unknowns, condensed_kept)`.
    #[must_use]
    pub fn plan_loops(&self) -> Vec<(usize, usize)> {
        self.system.plan_loops()
    }

    /// Capture an accepted-state checkpoint of the sealed system.
    ///
    /// # Errors
    /// Propagates [`CheckpointError`].
    pub fn checkpoint(&self) -> Result<Checkpoint, CheckpointError> {
        self.system.checkpoint()
    }

    /// Restore a previously captured checkpoint into this system.
    ///
    /// # Errors
    /// Propagates [`CheckpointError`].
    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<(), CheckpointError> {
        self.system.restore(checkpoint)?;
        let (
            env,
            bar_turns,
            bar_set,
            bar_tau,
            cage,
            lever,
            impact_f,
            clean_s,
            shock_s,
            wind_s,
            deg_s,
            wake_s,
            zap_s,
            target_rho,
        ) = {
            let th_state = self
                .system
                .state::<ThermalContinuumState>(self.n_thermal)
                .expect("thermal state");
            let arc_state = self.arc();
            let mag = self.magnetics();
            let bar = self.barrel();
            let sp = self.barrel_proto.spring_at(bar.turns, bar.set_fraction);
            let esc = self.escapement_state_ref();
            let p_probe = self.controls.borrow().inputs.hv_arc_pos_mm;
            (
                th_state.mp.environment,
                bar.turns,
                bar.set_fraction,
                sp.torque_at(bar.turns, bar.temperature_k),
                esc.horology.tourbillon_cage_angle_rad,
                esc.horology.esc.q[1],
                esc.last_step_impact_force_n,
                esc.last_clean_seq.max(th_state.last_clean_seq),
                esc.last_shock_seq
                    .max(th_state.last_shock_seq)
                    .max(arc_state.last_shock_seq),
                esc.last_wind_seq,
                mag.last_degauss_seq,
                th_state.last_wake_seq,
                arc_state.last_zap_seq,
                th_state.mp.target_resistivity_ohm_m(p_probe[0], p_probe[1]),
            )
        };
        let mut c = self.controls.borrow_mut();
        c.accepted_env = env;
        c.accepted_barrel_turns = bar_turns;
        c.accepted_barrel_set = bar_set;
        c.accepted_barrel_tau_static = bar_tau;
        c.accepted_cage_angle_rad = cage;
        c.accepted_lever_angle_rad = lever;
        c.accepted_impact_force_n = impact_f;
        c.accepted_target_resistivity_ohm_m = target_rho;
        c.clean_seq = clean_s;
        c.shock_seq = shock_s;
        c.wind_seq = wind_s;
        c.degauss_seq = deg_s;
        c.wake_seq = wake_s;
        c.zap_seq = zap_s;
        c.step_wind_turns = 0.0;
        c.step_wind_slipped = 0.0;
        self.step_events.clear();
        self.timegrapher_queue.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_ports::component::conformance::{Case, check_component, check_port_tangent};

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let gate = CancelGate::new_clock_free();
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let key = StreamKey {
                seed: 42,
                kernel_id: 7,
                tile: 0,
                iteration: 0,
            };
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            f(&cx)
        })
    }

    #[test]
    fn all_seven_components_pass_fs_ports_conformance() {
        with_cx(|cx| {
            // 0. ElectrothermalArcComponent
            let arc = ElectrothermalArcComponent::new();
            let arc_s0 = ElectrothermalArcState::default();
            let arc_stale = ElectrothermalArcState {
                cap_energy_j: 12.0,
                weld_torque_nm: 3.0e-6,
                last_zap_seq: 4,
                last_shock_seq: 2,
                arc_active: true,
                arc_current_a: 2.5,
                arc_power_w: 180.0,
                strike_mm: [5.0, -5.0, 2.0],
                paschen_v_bd_kv: 5.0,
                last_step_arc_energy_j: 4.0,
            };
            let mut arc_in = vec![0.0; 3 + ARC_BENCH_SIGNAL_WIDTH];
            arc_in[0] = 1.0; // v_sup
            arc_in[1] = T_REF_K;
            arc_in[2] = ARC_PLASMA_TEMPERATURE_K;
            arc_in[3] = 15.0; // hv_kv (above Paschen threshold)
            arc_in[4] = 0.0; // px
            arc_in[5] = -11.0; // py
            arc_in[6] = 2.8; // pz (~2 mm gap)
            arc_in[7] = 1.0; // p_atm
            arc_in[8] = 1.5e-7; // target_rho
            arc_in[9] = 1.0; // zap_seq (fires capacitor zap + continuous arc)
            arc_in[10] = 15.0; // zap_kv
            arc_in[11] = 0.0; // zx
            arc_in[12] = -11.0; // zy
            arc_in[13] = 2.8; // zz
            check_component(
                &arc,
                &Case {
                    state: &arc_s0,
                    stale: &arc_stale,
                    dt_s: 0.01,
                    inputs: &arc_in,
                },
                cx,
            )
            .expect("ElectrothermalArcComponent conformance");

            // 1. MagneticsComponent
            let mag = MagneticsComponent::new();
            let mag_s0 = MagneticsState::default();
            let mag_stale = MagneticsState {
                hairspring_magnetisation: 0.42,
                degauss_t: 0.5,
                last_degauss_seq: 9,
                b_field_escapement_mt: 12.0,
                remanent_magnetization_mt: 34.0,
            };
            let mut mag_in = vec![0.0; 9 + ARC_OUT_SIGNAL_WIDTH];
            mag_in[..9].copy_from_slice(&[1.0, 1.0, 13.0, -11.0, 2.5, 0.0, 0.0, 0.25, -0.08]);
            mag_in[9 + 8] = 0.005; // b_pulse_t
            mag_in[9 + 9] = 1.5; // grad_b_t_m
            check_component(
                &mag,
                &Case {
                    state: &mag_s0,
                    stale: &mag_stale,
                    dt_s: 0.01,
                    inputs: &mag_in,
                },
                cx,
            )
            .expect("MagneticsComponent conformance");

            // 2. MainspringBarrelComponent (Component + PortTangent)
            // Keep f_shaft and f_crown away from the 0 stick/slip boundary so
            // check_port_tangent's central difference (~1.8e-3) stays inside one smooth regime.
            let bar = MainspringBarrelComponent::new();
            let bar_s0 = MainspringBarrelState::delivery_wind();
            let bar_stale = MainspringBarrelState {
                turns: 1.2,
                set_fraction: 0.3,
                temperature_k: 450.0,
            };
            let bar_in = [-0.02, 0.05, T_REF_K, 1.0, T_REF_K + 5.0, 0.0];
            let bar_case = Case {
                state: &bar_s0,
                stale: &bar_stale,
                dt_s: 0.01,
                inputs: &bar_in,
            };
            check_component(&bar, &bar_case, cx).expect("MainspringBarrelComponent conformance");
            check_port_tangent(&bar, &bar_case, 1.0e-5, 1.0e-9, cx)
                .expect("MainspringBarrelComponent unwinding+winding PortTangent");

            // Also verify PortTangent in pure recoil + crown winding regime.
            let bar_recoil_in = [0.02, 4.0, T_REF_K, 1.0, T_REF_K, 0.0];
            check_port_tangent(
                &bar,
                &Case {
                    state: &bar_s0,
                    stale: &bar_stale,
                    dt_s: 0.01,
                    inputs: &bar_recoil_in,
                },
                1.0e-5,
                1.0e-9,
                cx,
            )
            .expect("MainspringBarrelComponent recoil+winding PortTangent");

            // Verify First-Law conformance when the crown turns backwards (Breguet clutch freewheels).
            let bar_rev_crown_in = [-0.02, -0.5, T_REF_K, 1.0, T_REF_K, 0.0];
            check_component(
                &bar,
                &Case {
                    state: &bar_s0,
                    stale: &bar_stale,
                    dt_s: 0.01,
                    inputs: &bar_rev_crown_in,
                },
                cx,
            )
            .expect("MainspringBarrelComponent reverse crown freewheel conformance");

            // Verify PortTangent in normal bridle slip, over-slip (n0 > slip_turns), and frozen-gold lock.
            let slip_turns = bar.spring_at(bar_s0.turns, 0.0).slip_turns(T_REF_K);
            let bar_near_slip = MainspringBarrelState {
                turns: slip_turns - 0.01,
                set_fraction: 0.0,
                temperature_k: T_REF_K,
            };
            let bar_slip_in = [-0.02, 20.0, T_REF_K, 1.0, T_REF_K, 0.0];
            check_port_tangent(
                &bar,
                &Case {
                    state: &bar_near_slip,
                    stale: &bar_stale,
                    dt_s: 0.01,
                    inputs: &bar_slip_in,
                },
                1.0e-5,
                1.0e-9,
                cx,
            )
            .expect("MainspringBarrelComponent bridle-slip PortTangent");

            let bar_over_slip = MainspringBarrelState {
                turns: slip_turns + 0.05,
                set_fraction: 0.0,
                temperature_k: T_REF_K,
            };
            check_port_tangent(
                &bar,
                &Case {
                    state: &bar_over_slip,
                    stale: &bar_stale,
                    dt_s: 0.01,
                    inputs: &bar_slip_in,
                },
                1.0e-5,
                1.0e-9,
                cx,
            )
            .expect("MainspringBarrelComponent over-slip PortTangent");

            let bar_locked_in = [-0.02, 4.0, T_REF_K, 1.0, T_REF_K, 1.0e-3];
            check_port_tangent(
                &bar,
                &Case {
                    state: &bar_s0,
                    stale: &bar_stale,
                    dt_s: 0.01,
                    inputs: &bar_locked_in,
                },
                1.0e-5,
                1.0e-9,
                cx,
            )
            .expect("MainspringBarrelComponent frozen-gold locked crown PortTangent");

            // 3. GoingTrainComponent (Component + PortTangent)
            let tr = GoingTrainComponent::new();
            let tr_in = [0.014, -1.2, T_REF_K];
            let tr_case = Case {
                state: &(),
                stale: &(),
                dt_s: 0.01,
                inputs: &tr_in,
            };
            check_component(&tr, &tr_case, cx).expect("GoingTrainComponent conformance");
            check_port_tangent(&tr, &tr_case, 1.0e-6, 1.0e-11, cx)
                .expect("GoingTrainComponent forward PortTangent");
            let tr_recoil_in = [0.014, 0.3, T_REF_K];
            check_port_tangent(
                &tr,
                &Case {
                    state: &(),
                    stale: &(),
                    dt_s: 0.01,
                    inputs: &tr_recoil_in,
                },
                1.0e-6,
                1.0e-11,
                cx,
            )
            .expect("GoingTrainComponent recoil PortTangent");

            // 4. EscapementBalanceComponent
            let esc = EscapementBalanceComponent::new();
            let esc_s0 = EscapementBalanceState::new(true);
            let mut esc_stale = EscapementBalanceState::new(false);
            esc_stale.last_clean_seq = 3;
            esc_stale.last_shock_seq = 2;
            let env_base = 14 + ARC_OUT_SIGNAL_WIDTH;
            let mut esc_in = vec![0.0; env_base + ESC_ENV_SIGNAL_WIDTH];
            esc_in[0] = 2.1e-6; // tau_esc
            esc_in[1] = 1.0; // v_ext
            esc_in[2] = T_REF_K;
            esc_in[3] = T_REF_K;
            esc_in[11] = bar_s0.turns;
            esc_in[12] = 0.0;
            esc_in[13] = 0.014;
            let def_env = MovementEnvironment::default();
            pack_part(&mut esc_in[env_base..env_base + 7], &def_env.balance);
            pack_part(&mut esc_in[env_base + 7..env_base + 14], &def_env.escapement);
            pack_part(&mut esc_in[env_base + 14..env_base + 21], &def_env.train);
            pack_part(&mut esc_in[env_base + 21..env_base + 28], &def_env.barrel);
            esc_in[env_base + 28] = def_env.air_pressure_pa;
            esc_in[env_base + 29] = def_env.air_temperature_k;
            esc_in[env_base + 30] = 0.0;
            esc_in[env_base + 31] = def_env.gravity_m_s2[0];
            esc_in[env_base + 32] = def_env.gravity_m_s2[1];
            esc_in[env_base + 33] = def_env.gravity_m_s2[2];
            esc_in[env_base + 34] = 1.0; // compensated
            check_component(
                &esc,
                &Case {
                    state: &esc_s0,
                    stale: &esc_stale,
                    dt_s: 0.01,
                    inputs: &esc_in,
                },
                cx,
            )
            .expect("EscapementBalanceComponent conformance");

            // Verify EscapementBalanceComponent PortTangent adjoint identity <bar, J d> == <J^T bar, d>
            // across all continuous ports (not only column 0).
            let mut d_in = vec![0.0; esc_in.len()];
            d_in[0] = 1.0e-6;
            d_in[1] = 0.25;
            d_in[7] = 1.0e-7; // lever_torque_nm
            d_in[21] = 1.0e-7; // arc_weld_nm
            d_in[env_base] = 1.5; // balance temperature_k
            d_in[env_base + 28] = 500.0; // air_pressure_pa
            d_in[env_base + 42] = 0.05; // balance_warp
            let mut jvp_out = [0.0; 4];
            esc.jvp(&esc_s0, 0.01, &esc_in, &d_in, &mut jvp_out, cx)
                .expect("esc jvp");
            let bar_out = [0.7, -0.4, 1.2, -0.9];
            let mut vjp_in = vec![0.0; esc_in.len()];
            esc.vjp(&esc_s0, 0.01, &esc_in, &bar_out, &mut vjp_in, cx)
                .expect("esc vjp");
            let lhs: f64 = bar_out.iter().zip(&jvp_out).map(|(a, b)| a * b).sum();
            let rhs: f64 = vjp_in.iter().zip(&d_in).map(|(a, b)| a * b).sum();
            let mag = lhs.abs().max(rhs.abs()).max(1.0e-15);
            assert!(
                (lhs - rhs).abs() <= 1.0e-12 * mag,
                "EscapementBalanceComponent VJP/JVP transpose mismatch: lhs={lhs}, rhs={rhs}"
            );

            // Verify EscMemo never collides when two old states differ only in hairspring length.
            let mut esc_alt = esc_s0.clone();
            let l_nom = crate::horology::FACTORY_HAIRSPRING_ACTIVE_LENGTH_M;
            esc_alt.horology = Horology::with_hairspring_lengths([l_nom[0] * 0.98, l_nom[1] * 0.98], true);
            let mut out_a = [0.0; 4];
            let mut out_b = [0.0; 4];
            let mut new_a = EscapementBalanceState::new(true);
            let mut new_b = EscapementBalanceState::new(true);
            esc.propose(&esc_s0, 0.01, &esc_in, &mut new_a, &mut out_a, cx)
                .expect("esc propose nom");
            esc.propose(&esc_alt, 0.01, &esc_in, &mut new_b, &mut out_b, cx)
                .expect("esc propose shortened");
            assert_ne!(
                new_a.horology.esc.q[0].to_bits(),
                new_b.horology.esc.q[0].to_bits(),
                "EscMemo must not collide on states differing in hairspring length"
            );

            // 5. ModalStructure (from fs-nlmodal + fs-plate::shell::modes_shell)
            let res = build_watch_modal_structure();
            let res_s0 = res.at_rest();
            let mut res_stale = res.at_rest();
            res_stale[0].velocity_m_sqrt_kg_per_s = 1.0e-4;
            let res_in = [0.02, T_REF_K];
            let res_case = Case {
                state: &res_s0,
                stale: &res_stale,
                dt_s: 0.01,
                inputs: &res_in,
            };
            check_component(&res, &res_case, cx).expect("ModalStructure conformance");
            check_port_tangent(&res, &res_case, 1.0e-5, 1.0e-9, cx)
                .expect("ModalStructure PortTangent");

            // 6. ThermalContinuumComponent
            let th = ThermalContinuumComponent::new();
            let th_s0 = ThermalContinuumState::new(true);
            let mut th_stale = ThermalContinuumState::new(false);
            th_stale.mp.inputs.blowtorch_power = 0.5;
            th_stale.last_wake_seq = 4;
            let mut th_in = vec![0.0; 9 + THERMAL_BENCH_SIGNAL_WIDTH + 7 + ARC_OUT_SIGNAL_WIDTH];
            th_in[0] = 1.0e-5; // barrel_heat
            th_in[1] = 2.0e-5; // train_heat
            th_in[2] = 5.0e-5; // esc_heat
            th_in[3] = 3.0e-5; // bal_heat
            th_in[4] = 1.0e-6; // case_heat
            th_in[5] = 45.0; // arc_heat
            th_in[6] = FLAME_TEMPERATURE_K;
            th_in[7] = LN2_BATH_TEMPERATURE_K;
            th_in[8] = T_REF_K;
            th_in[9 + 16] = 1.0; // ambient_pressure_atm
            th_in[9 + 18] = -1.0; // gravity_y
            th_in[9 + 20] = 1.0; // compensated
            let arc_off = 9 + THERMAL_BENCH_SIGNAL_WIDTH + 7;
            th_in[arc_off] = 1.0; // arc_active
            th_in[arc_off + 1] = 2.0; // current_a
            th_in[arc_off + 2] = 100.0; // power_w
            th_in[arc_off + 4] = -11.0; // strike_y_mm
            th_in[arc_off + 5] = 0.8; // strike_z_mm
            check_component(
                &th,
                &Case {
                    state: &th_s0,
                    stale: &th_stale,
                    dt_s: 0.01,
                    inputs: &th_in,
                },
                cx,
            )
            .expect("ThermalContinuumComponent conformance");
        });
    }

    #[test]
    fn convergence_ledger_closes_first_and_second_laws_and_routes_mechanical_heat() {
        let mut ws = WatchSystem::new(true);
        assert_eq!(ws.component_count(), 7);
        assert_eq!(ws.plan_shape(), (5, 1), "5 Tarjan blocks with exactly 1 mechanical power loop");

        let h0 = ws.multiphysics().total_enthalpy_j();
        // Run 2.0 s of a normal ticking watch (200 slices of 10 ms)
        for _ in 0..200 {
            ws.step_slice(0.01).expect("watch step");
        }
        let ledger = ws.ledger();
        assert_eq!(ledger.steps, 200);
        assert!(
            ledger.energy_residual_j().abs() < 1.0e-9,
            "First-Law residual {} J",
            ledger.energy_residual_j()
        );
        assert!(
            ledger.entropy_generated_j_per_k() > 0.0,
            "Second-Law entropy {} J/K",
            ledger.entropy_generated_j_per_k()
        );
        let total_mech_diss: f64 = ledger.nodes[1..6]
            .iter()
            .map(|n| n.dissipated_j.value())
            .sum();
        assert!(
            total_mech_diss > 1.0e-6,
            "mechanical + acoustic dissipation should be positive: {total_mech_diss} J"
        );
        // Mechanical dissipation routed through HeatRoute warms the watch enthalpy grid.
        let h1 = ws.multiphysics().total_enthalpy_j();
        assert!(
            h1 > h0,
            "routed mechanical friction heat must warm the thermal continuum: {h0} -> {h1} J"
        );
        assert!(
            ws.horology().total_beats >= 9,
            "emergent 18,000 vph beat count: {}",
            ws.horology().total_beats
        );
    }

    #[test]
    fn convergence_ledger_closes_under_torch_shock_magnet_and_ln2() {
        let mut ws = WatchSystem::new(false);
        ws.with_controls_mut(|c| {
            c.inputs.blowtorch_power = 0.6;
            c.inputs.blowtorch_pos_mm = [0.0, -22.0, 2.0];
            c.inputs.magnet_enabled = true;
            c.inputs.magnet_strength = 0.8;
            c.inputs.magnet_pos_mm = [15.0, -11.0, 3.0];
            c.shock_seq += 1;
            c.shock_g_peak = 300.0;
        });
        for _ in 0..40 {
            ws.step_slice(0.01).expect("torch+magnet+shock step");
        }
        ws.wind_crown_step(0.5).expect("crown wind step");
        ws.with_controls_mut(|c| {
            c.inputs.blowtorch_power = 0.0;
            c.inputs.magnet_enabled = false;
            c.degauss_seq += 1;
            c.inputs.ln2_pour_rate = 0.8;
            c.inputs.ln2_pos_mm = [0.0, -11.0, 3.0];
        });
        for _ in 0..40 {
            ws.step_slice(0.01).expect("ln2+degauss step");
        }
        let ledger = ws.ledger();
        assert!(
            ledger.energy_residual_j().abs() < 1.0e-7,
            "First-Law residual under combined extremes: {} J",
            ledger.energy_residual_j()
        );
        assert!(
            ledger.entropy_generated_j_per_k() > 1.0e-3,
            "Second-Law entropy under torch+LN2: {} J/K",
            ledger.entropy_generated_j_per_k()
        );
        // Named external bench sinks must all record real energy flow.
        let flame_sink = ledger
            .sinks
            .iter()
            .find(|s| s.name == "propane_flame")
            .expect("propane_flame sink");
        let ln2_sink = ledger
            .sinks
            .iter()
            .find(|s| s.name == "ln2_bath")
            .expect("ln2_bath sink");
        assert!(flame_sink.heat_j.value() < -1.0, "flame delivered heat: {}", flame_sink.heat_j.value());
        assert!(ln2_sink.heat_j.value() > 0.5, "LN2 absorbed heat: {}", ln2_sink.heat_j.value());
    }

    #[test]
    fn system_checkpoint_and_restore_replay_bit_identically() {
        let mut ws = WatchSystem::new(true);
        for _ in 0..25 {
            ws.step_slice(0.01).expect("warmup");
        }
        let cp = ws.checkpoint().expect("capture checkpoint");
        for _ in 0..30 {
            ws.step_slice(0.01).expect("run 1");
        }
        let t1 = ws.horology().lab_time_s;
        let q1 = ws.horology().esc.q;
        let h1 = ws.multiphysics().total_enthalpy_j();
        let res1 = ws.ledger().energy_residual_j();

        // Inject a post-checkpoint shock before restoring to prove restore()
        // resets sequence guards and never spuriously replays post-checkpoint events.
        ws.with_controls_mut(|c| {
            c.shock_seq += 1;
            c.shock_g_peak = 500.0;
        });
        ws.step_slice(0.01).expect("post-checkpoint shock step");

        ws.restore(&cp).expect("restore checkpoint");
        for _ in 0..30 {
            ws.step_slice(0.01).expect("run 2");
        }
        assert_eq!(ws.horology().lab_time_s.to_bits(), t1.to_bits());
        assert_eq!(ws.horology().esc.q, q1);
        assert_eq!(ws.multiphysics().total_enthalpy_j().to_bits(), h1.to_bits());
        assert_eq!(ws.ledger().energy_residual_j().to_bits(), res1.to_bits());
    }

    #[test]
    fn beat_rate_emerges_from_hairspring_geometry_and_material_cards() {
        // 1. Shortening the physical hairspring strip by 2% must speed the
        //    emergent escapement beat rate by Δr ≈ ((1/0.98)^0.5 - 1) * 86400 ≈ +877 s/day.
        let l_nom = crate::horology::FACTORY_HAIRSPRING_ACTIVE_LENGTH_M;
        let l_short = [l_nom[0] * 0.98, l_nom[1] * 0.98];
        let env = MovementEnvironment::default();
        let mut h_nom = Horology::with_hairspring_lengths(l_nom, true);
        let mut h_short = Horology::with_hairspring_lengths(l_short, true);
        let mut ev = Vec::new();
        for _ in 0..160 {
            h_nom.step(0.05, &env, &mut ev);
            h_short.step(0.05, &env, &mut ev);
            ev.clear();
        }
        let expected_shift = ((1.0_f64 / 0.98).sqrt() - 1.0) * 86_400.0;
        let actual_shift = h_short.measured_rate_s_per_day - h_nom.measured_rate_s_per_day;
        assert!(
            (actual_shift - expected_shift).abs() < 40.0,
            "emergent ω ∝ L^(-1/2) shift {actual_shift:.1} s/d vs closed form {expected_shift:.1} s/d"
        );

        // 2. Removing Nivarox compensation (carbon-steel hairspring card) under
        //    identical gentle torch warming causes ~−11 s/day/K thermal loss in WatchSystem.
        let mut ws_comp = WatchSystem::new(true);
        let mut ws_steel = WatchSystem::new(false);
        for ws in [&mut ws_comp, &mut ws_steel] {
            ws.with_controls_mut(|c| {
                c.inputs.blowtorch_power = 0.25;
                c.inputs.blowtorch_pos_mm = [0.0, -22.0, 6.0];
            });
            for _ in 0..250 {
                ws.step_slice(0.01).expect("thermal emergence step");
            }
        }
        let dt_k = ws_steel.multiphysics().balance_temperature_k() - T_REF_K;
        assert!(dt_k > 15.0, "balance warmed by {dt_k:.1} K");
        let steel_rate = ws_steel.horology().theoretical_rate_s_per_day;
        let comp_rate = ws_comp.horology().theoretical_rate_s_per_day;
        assert!(
            steel_rate < comp_rate - 8.0 * dt_k,
            "steel card ({steel_rate:.1} s/d) must lose far faster than Nivarox ({comp_rate:.1} s/d) at ΔT={dt_k:.1} K"
        );
    }

    #[test]
    fn hv_arc_paschen_breakdown_zap_magnetization_weld_and_ledger_closure() {
        // 1. Paschen breakdown voltage scales physically with chamber pressure.
        let v_1atm = paschen_breakdown_voltage_v(P_ATM_PA, 2.0e-3);
        let v_low = paschen_breakdown_voltage_v(0.1 * P_ATM_PA, 2.0e-3);
        let v_5atm = paschen_breakdown_voltage_v(5.0 * P_ATM_PA, 2.0e-3);
        assert!(
            v_low < v_1atm * 0.4 && v_5atm > v_1atm * 2.5,
            "Paschen V_bd(2 mm): 0.1 atm={v_low:.0} V, 1 atm={v_1atm:.0} V, 5 atm={v_5atm:.0} V"
        );

        // 2. Carbon-steel watch hit by a 15 kV capacitor zap right over the tourbillon:
        //    heats strike spot, emits ArcDischarge acoustic event, magnetizes hairspring,
        //    micro-spot-welds the escapement, and closes First/Second Laws in Ledger.
        let mut ws = WatchSystem::new(false);
        let h0 = ws.multiphysics().total_enthalpy_j();
        ws.with_controls_mut(|c| {
            c.zap_seq += 1;
            c.zap_kv = 15.0;
            c.zap_pos_mm = [0.0, -11.0, 2.8];
            c.inputs.hv_arc_pos_mm = [0.0, -11.0, 2.8];
        });
        let mut saw_arc_audio = false;
        let mut peak_strike_temp_k = T_REF_K;
        for _ in 0..35 {
            ws.step_slice(0.01).expect("zap step");
            peak_strike_temp_k = peak_strike_temp_k
                .max(ws.multiphysics().sample_temperature_at_mm(0.0, -11.0));
            if ws
                .last_step_events()
                .iter()
                .any(|e| matches!(e, AcousticEvent::ArcDischarge { .. }))
            {
                saw_arc_audio = true;
            }
        }
        assert!(saw_arc_audio, "15 kV zap must emit AcousticEvent::ArcDischarge");
        assert!(
            ws.multiphysics().total_enthalpy_j() > h0 + 10.0,
            "arc Joule heating must raise watch enthalpy: {} -> {} J",
            h0,
            ws.multiphysics().total_enthalpy_j()
        );
        assert!(
            peak_strike_temp_k > T_REF_K + 120.0,
            "arc strike crater must spike hot during discharge: {:.1} K",
            peak_strike_temp_k
        );
        assert!(
            ws.multiphysics().balance_temperature_k() > T_REF_K + 25.0,
            "tourbillon strike must heat balance: {:.1} K",
            ws.multiphysics().balance_temperature_k()
        );
        assert!(
            ws.magnetics().remanent_magnetization_mt > 50.0,
            "Ampere pulse must magnetize carbon-steel hairspring: {:.1} mT",
            ws.magnetics().remanent_magnetization_mt
        );
        assert!(
            ws.arc().weld_torque_nm > 3.0e-6,
            "direct tourbillon zap must micro-spot-weld escapement: {:.2e} N·m",
            ws.arc().weld_torque_nm
        );
        let ledger = ws.ledger();
        assert!(
            ledger.energy_residual_j().abs() < 1.0e-7,
            "First-Law residual after 15 kV HV zap: {} J",
            ledger.energy_residual_j()
        );
        assert!(
            ledger.entropy_generated_j_per_k() > 1.0e-2,
            "Second-Law entropy after HV zap: {} J/K",
            ledger.entropy_generated_j_per_k()
        );
        let air_sink = ledger
            .sinks
            .iter()
            .find(|s| s.name == "arc_plasma_air")
            .expect("arc_plasma_air sink");
        assert!(
            air_sink.heat_j.value() > 10.0,
            "plasma air sink absorbed radiative/shock energy: {} J",
            air_sink.heat_j.value()
        );
    }

    #[test]
    fn multi_material_brass_melt_oil_coking_and_sapphire_thermal_shock() {
        let mut ws = WatchSystem::new(true);
        // Flood interior with Pennzane oil, then blast the brass mainplate/tourbillon
        // with the blowtorch so oil flashes/cokes (>573 K), brass melts (>1158 K) and
        // slumps, and an LN2 quench shatters the sapphire crystal via Hasselman shock.
        ws.with_controls_mut(|c| {
            c.inputs.gravity_g_vec = [0.0, 0.0, -1.0];
            c.inputs.oil_pour_rate = 1.0;
            c.inputs.oil_pos_mm = [0.0, -4.0, 2.0];
        });
        for _ in 0..40 {
            ws.step_slice(0.01).expect("oil pour");
        }
        ws.with_controls_mut(|c| {
            c.inputs.oil_pour_rate = 0.0;
            c.inputs.blowtorch_power = 1.0;
            c.inputs.blowtorch_pos_mm = [0.0, -11.0, 1.5];
        });
        for _ in 0..1700 {
            ws.step_slice(0.05).expect("brass torch melt");
        }
        assert!(
            ws.multiphysics().oil_coke_level > 0.05,
            "hot Pennzane oil must flash and coke above 573 K: {}",
            ws.multiphysics().oil_coke_level
        );
        assert!(
            ws.multiphysics().max_brass_melt > 0.25,
            "torch on movement must melt C36000 brass: max_brass_melt={}",
            ws.multiphysics().max_brass_melt
        );
        assert!(
            ws.multiphysics().environment.brass_slump > 0.05,
            "molten brass must creep and slump: {}",
            ws.multiphysics().environment.brass_slump
        );
        // Rapid LN2 quench on hot movement induces Hasselman sapphire fracture.
        ws.with_controls_mut(|c| {
            c.inputs.blowtorch_power = 0.0;
            c.inputs.ln2_pour_rate = 1.0;
            c.inputs.ln2_pos_mm = [0.0, -11.0, 2.0];
        });
        for _ in 0..60 {
            ws.step_slice(0.05).expect("ln2 quench");
        }
        assert!(
            ws.multiphysics().crystal_crack_damage > 0.25,
            "thermal shock must crack sapphire crystal: {}",
            ws.multiphysics().crystal_crack_damage
        );
        assert!(
            ws.ledger().energy_residual_j().abs() < 1.0e-6,
            "First-Law residual under brass melt + oil flash + LN2 quench: {} J",
            ws.ledger().energy_residual_j()
        );
    }
}
