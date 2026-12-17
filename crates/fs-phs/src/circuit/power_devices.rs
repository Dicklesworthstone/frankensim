//! Power-electronic semiconductor device cards, stray inductance & dead-time
//! distortion, PO-2 anti-double-counting loss-ownership reconciliation, and
//! three-lane converter execution (`AveragedStateSpace`, `CycleAveragedLoss`,
//! `SwitchedPwm`) over buck, boost, and 3-phase two-level SVPWM inverter
//! topologies (`frankensim-ext-power-devices-e0cr`, `e4.power_devices`).
//!
//! **Key physical & accounting discipline (PO-2):**
//! - Temperature-dependent device cards (`SiMosfet`, `SiCMosfet`, `GaNHemt`,
//!   `Igbt`, `FastRecoveryDiode`) carry explicit safe-operating-area (SOA) and
//!   junction-temperature validity envelopes (`t_j_min_k..=t_j_max_k`,
//!   `v_ds_max_v`, `i_d_max_a`, `di_dt_max_a_s`). Out-of-domain operating points
//!   and stray-inductance turn-off overshoots (`v_dc + l_bus * di/dt > v_ds_max`)
//!   are refused with typed errors — never silently clamped.
//! - Switching/reverse-recovery loss maps are **excluded by construction**
//!   whenever switching transients are explicitly resolved in the circuit
//!   ([`PowerLossOwnershipPolicy::CircuitResolvedSwitchingEvents`]); requesting
//!   both emits [`PowerDeviceError::Po2LossDoubleCount`].
//! - All three converter lanes share one terminal contract
//!   ([`ConverterOperatingReceipt`]) and quantify inter-lane discrepancies via
//!   [`InterLaneDiscrepancyReceipt`].

#![forbid(unsafe_code)]

use core::f64::consts::{FRAC_PI_3, TAU};
use core::fmt;

use fs_math::det;

use crate::circuit::descriptor_mna::{
    DescriptorMnaError, MnaBranch, MnaBranchKind, MnaCircuitSpec, MnaState,
    step_mna_implicit_midpoint,
};

/// Maximum carrier-period or fundamental-cycle samples allowed in bounded converter simulations.
pub const MAX_CONVERTER_SAMPLES: usize = 65_536;

/// Maximum PWM switching cycles allowed in bounded switched-converter simulations.
pub const MAX_SWITCHED_CYCLES: usize = 10_000;

/// Maximum substeps per half-cycle allowed in bounded switched-converter simulations.
pub const MAX_SUBSTEPS_PER_HALF: usize = 256;

/// Reference datasheet temperature `25 C = 298.15 K`.
pub const T_REF_25C_K: f64 = 298.15;

/// Power semiconductor technology family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerDeviceKind {
    /// Silicon power MOSFET.
    SiMosfet,
    /// Silicon-carbide power MOSFET.
    SiCMosfet,
    /// Gallium-nitride high-electron-mobility transistor (zero reverse recovery `Q_rr = 0`).
    GaNHemt,
    /// Insulated-gate bipolar transistor (knee voltage `V_ce0(T_j)` + tail-current `E_off`).
    Igbt,
    /// Fast-recovery / SiC Schottky antiparallel freewheeling diode.
    FastRecoveryDiode,
}

/// Temperature-dependent power semiconductor card with explicit SOA & validity envelope.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerDeviceCard {
    /// Stable datasheet/part identifier.
    pub device_id: String,
    /// Semiconductor technology family.
    pub kind: PowerDeviceKind,
    /// Reference on-state resistance `R_on(25 C)` [Ohm] (`> 0`).
    pub r_on_25c_ohm: f64,
    /// Linear temperature coefficient `alpha_R` [1/K] of `R_on(T_j)`.
    pub r_on_alpha_per_k: f64,
    /// Quadratic temperature coefficient `beta_R` [1/K^2] of `R_on(T_j)` (`>= 0`).
    pub r_on_beta_per_k2: f64,
    /// Threshold / knee voltage `V_f0(25 C)` [V] (`>= 0`; 0 for pure MOSFET/GaN).
    pub v_f0_25c_v: f64,
    /// Linear temperature slope `dV_f0/dT` [V/K] (typically negative for diodes/IGBTs).
    pub v_f0_temp_coeff_v_per_k: f64,
    /// Reference turn-on switching energy `E_on(V_ref, I_ref, 25 C, R_g_ref)` [J] (`>= 0`).
    pub e_on_ref_j: f64,
    /// Reference turn-off switching energy `E_off(V_ref, I_ref, 25 C, R_g_ref)` [J] (`>= 0`).
    pub e_off_ref_j: f64,
    /// Reference reverse-recovery charge `Q_rr(I_ref, 25 C)` [C] (`>= 0`; 0 for GaN/SiC Schottky).
    pub q_rr_ref_c: f64,
    /// Effective output capacitance `C_oss` [F] (`>= 0`) storing `0.5 * C_oss * V_dc^2`.
    pub c_oss_f: f64,
    /// Switching-energy reference voltage `V_ref` [V] (`> 0`).
    pub v_ref_v: f64,
    /// Switching-energy reference current `I_ref` [A] (`> 0`).
    pub i_ref_a: f64,
    /// Switching-energy temperature sensitivity `k_sw_t` [1/K].
    pub sw_temp_coeff_per_k: f64,
    /// Reverse-recovery temperature sensitivity `k_rr_t` [1/K].
    pub rr_temp_coeff_per_k: f64,
    /// Reference external gate resistance `R_g_ref` [Ohm] (`> 0`).
    pub r_g_ref_ohm: f64,
    /// Installed external gate resistance `R_g` [Ohm] (`> 0`).
    pub r_g_ohm: f64,
    /// Minimum admissible junction temperature [K].
    pub t_j_min_k: f64,
    /// Maximum admissible junction temperature [K].
    pub t_j_max_k: f64,
    /// Maximum drain-source / collector-emitter blocking voltage `V_max` [V] (`> 0`).
    pub v_max_v: f64,
    /// Maximum continuous/peak admissible drain/collector current `I_max` [A] (`> 0`).
    pub i_max_a: f64,
    /// Maximum admissible switching `di/dt` [A/s] (`> 0`).
    pub di_dt_max_a_s: f64,
}

/// Stray bus inductance and half-bridge dead-time distortion parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrayAndDeadTimeParams {
    /// DC-bus + commutation-loop stray inductance `L_bus` [H] (`>= 0`).
    pub l_bus_h: f64,
    /// Turn-off current slew rate `|di/dt|` [A/s] (`>= 0`) used to audit `L_bus * di/dt` overshoot.
    pub turn_off_di_dt_a_s: f64,
    /// Complementary half-bridge dead time `t_dead` [s] (`>= 0`).
    pub dead_time_s: f64,
    /// Freewheeling body-diode forward drop `V_f_dead` during dead time [V] (`>= 0`).
    pub dead_time_diode_drop_v: f64,
}

impl Default for StrayAndDeadTimeParams {
    fn default() -> Self {
        Self {
            l_bus_h: 25.0e-9,
            turn_off_di_dt_a_s: 2.0e9,
            dead_time_s: 0.0,
            dead_time_diode_drop_v: 1.5,
        }
    }
}

/// PO-2 loss-ownership contract governing whether switching-loss maps are admitted
/// or excluded because switching transients are explicitly resolved in the circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerLossOwnershipPolicy {
    /// Ideal-switch / averaged lane where sub-microsecond switching transitions are NOT
    /// resolved by the circuit: switching + reverse-recovery loss maps ARE billed once.
    CycleAveragedLossMap,
    /// Circuit-resolved switching lane where switching energy is explicitly dissipated in
    /// circuit parasitics (`R_on(t)`, `C_oss`, snubbers, or PO-12 impulse receipts):
    /// switching loss maps are EXCLUDED by construction (`switching_map_w == 0`).
    CircuitResolvedSwitchingEvents,
}

/// Three converter execution lanes sharing one terminal & receipt contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConverterLane {
    /// Lane A: continuous duty/dq averaged state-space dynamics (conduction on averaged current only).
    AveragedStateSpace,
    /// Lane B: averaged dynamics augmented with analytical PWM ripple RMS uplift, switching +
    /// reverse-recovery + `C_oss` loss maps, and dead-time voltage/loss correction.
    CycleAveragedLoss,
    /// Lane C: fully switched PWM / SVPWM transient integration over explicit turn-on / turn-off
    /// intervals using [`step_mna_implicit_midpoint`] with bit-exact replay.
    SwitchedPwm,
}

/// Typed refusal surface for power semiconductor evaluation, SOA checks, PO-2 anti-double-counting,
/// and converter execution.
#[derive(Debug, Clone, PartialEq)]
pub enum PowerDeviceError {
    /// Invalid, empty, or non-finite parameter.
    InvalidInput(&'static str),
    /// Junction temperature lies outside the device card's declared validity envelope.
    TemperatureOutOfValidityDomain {
        /// Device card ID.
        device_id: String,
        /// Evaluated junction temperature [K].
        t_j_k: f64,
        /// Admissible minimum [K].
        t_j_min_k: f64,
        /// Admissible maximum [K].
        t_j_max_k: f64,
    },
    /// Electrical operating point breaches the device's Safe Operating Area (including `L_bus * di/dt` overshoot).
    SafeOperatingAreaBreach {
        /// Device card ID.
        device_id: String,
        /// Specific SOA constraint violated (`"v_ds_overshoot"`, `"i_d_max"`, `"di_dt_max"`).
        constraint: &'static str,
        /// Observed stress magnitude.
        observed: f64,
        /// Declared maximum limit.
        limit: f64,
    },
    /// PO-2 anti-double-counting violation: caller attempted to bill BOTH circuit-resolved
    /// switching dissipation AND cycle-averaged switching loss maps simultaneously.
    Po2LossDoubleCount {
        /// Circuit-resolved switching power already booked [W].
        circuit_resolved_w: f64,
        /// Conflicting switching loss-map power [W].
        loss_map_w: f64,
    },
    /// Underlying descriptor MNA circuit failure.
    Circuit(DescriptorMnaError),
    /// Cooperative cancellation observed before completion.
    Cancelled,
}

impl fmt::Display for PowerDeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "power device error: {self:?}")
    }
}

impl std::error::Error for PowerDeviceError {}

impl From<DescriptorMnaError> for PowerDeviceError {
    fn from(value: DescriptorMnaError) -> Self {
        Self::Circuit(value)
    }
}

/// Evaluated temperature- and operating-point-dependent loss breakdown for one semiconductor device.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceLossEvaluation {
    /// Temperature-dependent on-state resistance `R_on(T_j)` [Ohm].
    pub r_on_ohm: f64,
    /// Temperature-dependent threshold knee voltage `V_f0(T_j)` [V] (`>= 0`).
    pub v_f0_v: f64,
    /// Peak drain-source voltage including stray bus overshoot `V_dc + L_bus * di/dt` [V].
    pub v_peak_with_overshoot_v: f64,
    /// Turn-on switching energy per event `E_on` [J].
    pub e_on_j: f64,
    /// Turn-off switching energy per event `E_off` [J].
    pub e_off_j: f64,
    /// Reverse-recovery energy per event `E_rr = Q_rr * V_dc` [J].
    pub e_rr_j: f64,
    /// Capacitive `C_oss` discharge energy per event `0.5 * C_oss * V_dc^2` [J].
    pub e_oss_j: f64,
}

impl PowerDeviceCard {
    /// Canonical 1200 V / 100 A SiC MOSFET datasheet-class card (C3M0016120-class, authored Estimate).
    #[must_use]
    pub fn sic_mosfet_1200v_100a() -> Self {
        Self {
            device_id: "sic-mosfet-1200v-100a".to_string(),
            kind: PowerDeviceKind::SiCMosfet,
            r_on_25c_ohm: 0.016,
            r_on_alpha_per_k: 0.0022,
            r_on_beta_per_k2: 1.8e-5,
            v_f0_25c_v: 0.0,
            v_f0_temp_coeff_v_per_k: 0.0,
            e_on_ref_j: 1.1e-3,
            e_off_ref_j: 0.45e-3,
            q_rr_ref_c: 0.35e-6,
            c_oss_f: 280.0e-12,
            v_ref_v: 800.0,
            i_ref_a: 60.0,
            sw_temp_coeff_per_k: 0.0012,
            rr_temp_coeff_per_k: 0.0030,
            r_g_ref_ohm: 2.5,
            r_g_ohm: 2.5,
            t_j_min_k: 218.15,
            t_j_max_k: 448.15, // 175 C
            v_max_v: 1200.0,
            i_max_a: 115.0,
            di_dt_max_a_s: 6.0e9,
        }
    }

    /// Canonical 650 V / 200 A Silicon IGBT card (IKW-class, authored Estimate).
    #[must_use]
    pub fn igbt_650v_200a() -> Self {
        Self {
            device_id: "igbt-650v-200a".to_string(),
            kind: PowerDeviceKind::Igbt,
            r_on_25c_ohm: 0.0055,
            r_on_alpha_per_k: 0.0032,
            r_on_beta_per_k2: 0.0,
            v_f0_25c_v: 0.95,
            v_f0_temp_coeff_v_per_k: -0.0018,
            e_on_ref_j: 4.2e-3,
            e_off_ref_j: 5.8e-3,
            q_rr_ref_c: 4.5e-6,
            c_oss_f: 650.0e-12,
            v_ref_v: 400.0,
            i_ref_a: 100.0,
            sw_temp_coeff_per_k: 0.0028,
            rr_temp_coeff_per_k: 0.0050,
            r_g_ref_ohm: 5.0,
            r_g_ohm: 5.0,
            t_j_min_k: 233.15,
            t_j_max_k: 448.15,
            v_max_v: 650.0,
            i_max_a: 220.0,
            di_dt_max_a_s: 3.0e9,
        }
    }

    /// Canonical 650 V / 60 A GaN HEMT card (zero reverse recovery `Q_rr = 0`, authored Estimate).
    #[must_use]
    pub fn gan_hemt_650v_60a() -> Self {
        Self {
            device_id: "gan-hemt-650v-60a".to_string(),
            kind: PowerDeviceKind::GaNHemt,
            r_on_25c_ohm: 0.025,
            r_on_alpha_per_k: 0.0068,
            r_on_beta_per_k2: 1.0e-5,
            v_f0_25c_v: 0.0,
            v_f0_temp_coeff_v_per_k: 0.0,
            e_on_ref_j: 0.14e-3,
            e_off_ref_j: 0.05e-3,
            q_rr_ref_c: 0.0,
            c_oss_f: 130.0e-12,
            v_ref_v: 400.0,
            i_ref_a: 30.0,
            sw_temp_coeff_per_k: 0.0004,
            rr_temp_coeff_per_k: 0.0,
            r_g_ref_ohm: 5.0,
            r_g_ohm: 5.0,
            t_j_min_k: 218.15,
            t_j_max_k: 423.15, // 150 C
            v_max_v: 650.0,
            i_max_a: 65.0,
            di_dt_max_a_s: 1.0e10,
        }
    }

    /// Validate all card parameters and bounds.
    pub fn validate(&self) -> Result<(), PowerDeviceError> {
        if self.device_id.trim().is_empty() {
            return Err(PowerDeviceError::InvalidInput(
                "device_id must be non-empty",
            ));
        }
        let pos_vals = [
            self.r_on_25c_ohm,
            self.v_ref_v,
            self.i_ref_a,
            self.r_g_ref_ohm,
            self.r_g_ohm,
            self.v_max_v,
            self.i_max_a,
            self.di_dt_max_a_s,
        ];
        if pos_vals.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(PowerDeviceError::InvalidInput(
                "device card positive reference/limit parameters must be finite positive",
            ));
        }
        let nn_vals = [
            self.r_on_beta_per_k2,
            self.v_f0_25c_v,
            self.e_on_ref_j,
            self.e_off_ref_j,
            self.q_rr_ref_c,
            self.c_oss_f,
        ];
        if nn_vals.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(PowerDeviceError::InvalidInput(
                "device card non-negative parameters must be finite >= 0",
            ));
        }
        if !self.r_on_alpha_per_k.is_finite()
            || !self.v_f0_temp_coeff_v_per_k.is_finite()
            || !self.sw_temp_coeff_per_k.is_finite()
            || !self.rr_temp_coeff_per_k.is_finite()
            || !self.t_j_min_k.is_finite()
            || !self.t_j_max_k.is_finite()
            || self.t_j_min_k >= self.t_j_max_k
        {
            return Err(PowerDeviceError::InvalidInput(
                "invalid temperature coefficients or junction temperature envelope",
            ));
        }
        Ok(())
    }

    /// Evaluate temperature-dependent conduction & switching energies while strictly
    /// auditing the junction-temperature validity domain and SOA envelope (including
    /// `L_bus * di/dt` turn-off voltage overshoot!).
    pub fn evaluate_operating_point(
        &self,
        v_dc_v: f64,
        i_abs_a: f64,
        t_j_k: f64,
        stray: StrayAndDeadTimeParams,
    ) -> Result<DeviceLossEvaluation, PowerDeviceError> {
        self.validate()?;
        if !v_dc_v.is_finite()
            || v_dc_v < 0.0
            || !i_abs_a.is_finite()
            || i_abs_a < 0.0
            || !t_j_k.is_finite()
            || !stray.l_bus_h.is_finite()
            || stray.l_bus_h < 0.0
            || !stray.turn_off_di_dt_a_s.is_finite()
            || stray.turn_off_di_dt_a_s < 0.0
            || !stray.dead_time_s.is_finite()
            || stray.dead_time_s < 0.0
            || !stray.dead_time_diode_drop_v.is_finite()
            || stray.dead_time_diode_drop_v < 0.0
        {
            return Err(PowerDeviceError::InvalidInput(
                "operating point and stray parameters must be finite non-negative",
            ));
        }
        if t_j_k < self.t_j_min_k || t_j_k > self.t_j_max_k {
            return Err(PowerDeviceError::TemperatureOutOfValidityDomain {
                device_id: self.device_id.clone(),
                t_j_k,
                t_j_min_k: self.t_j_min_k,
                t_j_max_k: self.t_j_max_k,
            });
        }
        if stray.turn_off_di_dt_a_s > self.di_dt_max_a_s {
            return Err(PowerDeviceError::SafeOperatingAreaBreach {
                device_id: self.device_id.clone(),
                constraint: "di_dt_max",
                observed: stray.turn_off_di_dt_a_s,
                limit: self.di_dt_max_a_s,
            });
        }
        let v_peak = v_dc_v + stray.l_bus_h * stray.turn_off_di_dt_a_s;
        if v_peak > self.v_max_v {
            return Err(PowerDeviceError::SafeOperatingAreaBreach {
                device_id: self.device_id.clone(),
                constraint: "v_ds_overshoot",
                observed: v_peak,
                limit: self.v_max_v,
            });
        }
        if i_abs_a > self.i_max_a {
            return Err(PowerDeviceError::SafeOperatingAreaBreach {
                device_id: self.device_id.clone(),
                constraint: "i_d_max",
                observed: i_abs_a,
                limit: self.i_max_a,
            });
        }

        let dt_k = t_j_k - T_REF_25C_K;
        let r_scale = (1.0 + self.r_on_alpha_per_k * dt_k + self.r_on_beta_per_k2 * dt_k * dt_k)
            .max(0.05);
        let r_on_ohm = self.r_on_25c_ohm * r_scale;
        let v_f0_v = (self.v_f0_25c_v + self.v_f0_temp_coeff_v_per_k * dt_k).max(0.0);

        let v_ratio = v_dc_v / self.v_ref_v;
        let i_ratio = i_abs_a / self.i_ref_a;
        let rg_factor = 0.5 + 0.5 * (self.r_g_ohm / self.r_g_ref_ohm);
        let t_sw_factor = (1.0 + self.sw_temp_coeff_per_k * dt_k).max(0.1);
        let t_rr_factor = (1.0 + self.rr_temp_coeff_per_k * dt_k).max(0.1);

        let e_on_j = self.e_on_ref_j * v_ratio * i_ratio * rg_factor * t_sw_factor;
        let e_off_j = self.e_off_ref_j * v_ratio * i_ratio * rg_factor * t_sw_factor;
        let q_rr_c = self.q_rr_ref_c * det::sqrt(i_ratio) * t_rr_factor;
        let e_rr_j = q_rr_c * v_dc_v;
        let e_oss_j = 0.5 * self.c_oss_f * v_dc_v * v_dc_v;

        Ok(DeviceLossEvaluation {
            r_on_ohm,
            v_f0_v,
            v_peak_with_overshoot_v: v_peak,
            e_on_j,
            e_off_j,
            e_rr_j,
            e_oss_j,
        })
    }
}

/// Exact half-bridge dead-time average output voltage error [V]:
/// `Delta_V_dead = -sign(i_out) * f_sw * t_dead * V_dc` (smoothly linear inside `|i_out| < i_zero_band_a`).
#[must_use]
pub fn dead_time_voltage_error_v(
    i_phase_a: f64,
    v_dc_v: f64,
    f_sw_hz: f64,
    dead_time_s: f64,
    i_zero_band_a: f64,
) -> f64 {
    let sign = if i_zero_band_a > 0.0 && i_phase_a.abs() < i_zero_band_a {
        i_phase_a / i_zero_band_a
    } else if i_phase_a > 0.0 {
        1.0
    } else if i_phase_a < 0.0 {
        -1.0
    } else {
        0.0
    };
    -sign * f_sw_hz * dead_time_s * v_dc_v
}

// ---------------------------------------------------------------------------
// PO-2 Loss-Ownership Receipt
// ---------------------------------------------------------------------------

/// PO-2 reconciled converter loss receipt with explicit thermal heat export.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerLossReceipt {
    /// Declared PO-2 ownership policy.
    pub policy: PowerLossOwnershipPolicy,
    /// Conduction dissipation in semiconductors & magnetics [W] (`>= 0`).
    pub conduction_loss_w: f64,
    /// Cycle-averaged switching + reverse-recovery + `C_oss` loss map [W]
    /// (EXACTLY `0.0` when `policy == CircuitResolvedSwitchingEvents`).
    pub switching_map_loss_w: f64,
    /// Circuit-resolved switching dissipation [W] (from resolved circuit parasitics/impulses).
    pub circuit_resolved_switching_loss_w: f64,
    /// Dead-time body-diode conduction loss [W] (`>= 0`).
    pub dead_time_loss_w: f64,
    /// True when PO-2 excluded switching loss maps to prevent double counting.
    pub switching_map_excluded_by_po2: bool,
    /// Total reconciled heat exported to the thermal heat sink port [W].
    pub thermal_heat_export_w: f64,
}

/// Reconcile converter losses under PO-2, refusing any attempt to double-count both
/// circuit-resolved switching dissipation and switching loss maps simultaneously.
pub fn reconcile_converter_losses_po2(
    policy: PowerLossOwnershipPolicy,
    conduction_loss_w: f64,
    switching_map_loss_w: f64,
    circuit_resolved_switching_loss_w: f64,
    dead_time_loss_w: f64,
) -> Result<PowerLossReceipt, PowerDeviceError> {
    if !conduction_loss_w.is_finite()
        || conduction_loss_w < 0.0
        || !switching_map_loss_w.is_finite()
        || switching_map_loss_w < 0.0
        || !circuit_resolved_switching_loss_w.is_finite()
        || circuit_resolved_switching_loss_w < 0.0
        || !dead_time_loss_w.is_finite()
        || dead_time_loss_w < 0.0
    {
        return Err(PowerDeviceError::InvalidInput(
            "converter loss components must be finite non-negative",
        ));
    }
    match policy {
        PowerLossOwnershipPolicy::CircuitResolvedSwitchingEvents => {
            if switching_map_loss_w > 0.0 && circuit_resolved_switching_loss_w > 0.0 {
                return Err(PowerDeviceError::Po2LossDoubleCount {
                    circuit_resolved_w: circuit_resolved_switching_loss_w,
                    loss_map_w: switching_map_loss_w,
                });
            }
            if switching_map_loss_w > 0.0 {
                return Err(PowerDeviceError::Po2LossDoubleCount {
                    circuit_resolved_w: 0.0,
                    loss_map_w: switching_map_loss_w,
                });
            }
            let total = conduction_loss_w + circuit_resolved_switching_loss_w + dead_time_loss_w;
            Ok(PowerLossReceipt {
                policy,
                conduction_loss_w,
                switching_map_loss_w: 0.0,
                circuit_resolved_switching_loss_w,
                dead_time_loss_w,
                switching_map_excluded_by_po2: true,
                thermal_heat_export_w: total,
            })
        }
        PowerLossOwnershipPolicy::CycleAveragedLossMap => {
            if circuit_resolved_switching_loss_w > 0.0 {
                return Err(PowerDeviceError::Po2LossDoubleCount {
                    circuit_resolved_w: circuit_resolved_switching_loss_w,
                    loss_map_w: switching_map_loss_w,
                });
            }
            let total = conduction_loss_w + switching_map_loss_w + dead_time_loss_w;
            Ok(PowerLossReceipt {
                policy,
                conduction_loss_w,
                switching_map_loss_w,
                circuit_resolved_switching_loss_w: 0.0,
                dead_time_loss_w,
                switching_map_excluded_by_po2: false,
                thermal_heat_export_w: total,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Unified Converter Terminal Contract & Inter-Lane Discrepancy Receipt
// ---------------------------------------------------------------------------

/// Unified terminal & energy receipt shared by ALL three converter lanes (`AveragedStateSpace`,
/// `CycleAveragedLoss`, and `SwitchedPwm`).
#[derive(Debug, Clone, PartialEq)]
pub struct ConverterOperatingReceipt {
    /// Converter topology tag (`"buck"`, `"boost"`, `"svpwm_inverter_3ph"`).
    pub topology: &'static str,
    /// Execution lane that produced this receipt.
    pub lane: ConverterLane,
    /// Steady-state average output voltage (or fundamental phase RMS voltage for inverter) [V].
    pub output_voltage_v: f64,
    /// Steady-state average inductor/output current (or phase RMS current for inverter) [A].
    pub output_current_a: f64,
    /// Peak-to-peak inductor/phase current ripple `Delta_I_pp` [A] (`0.0` on `AveragedStateSpace`).
    pub current_ripple_pp_a: f64,
    /// RMS inductor/phase current [A].
    pub current_rms_a: f64,
    /// Steady-state electrical output power delivered to load [W].
    pub output_power_w: f64,
    /// Total electrical input power drawn from DC bus [W].
    pub input_power_w: f64,
    /// Conversion efficiency `P_out / P_in` in `[0, 1]`.
    pub efficiency: f64,
    /// Dead-time average voltage drop magnitude [V].
    pub dead_time_voltage_drop_v: f64,
    /// PO-2 reconciled thermal loss breakdown.
    pub loss_receipt: PowerLossReceipt,
    /// First-Law power closure residual `|P_in - P_out - P_loss_total|` [W].
    pub power_closure_residual_w: f64,
}

/// Quantified discrepancy between an averaged/cycle-loss lane and the fully switched PWM lane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InterLaneDiscrepancyReceipt {
    /// Relative output voltage discrepancy `|V_lane - V_switched| / |V_switched|`.
    pub output_voltage_rel_err: f64,
    /// Relative RMS current discrepancy `|I_rms_lane - I_rms_switched| / |I_rms_switched|`.
    pub rms_current_rel_err: f64,
    /// Absolute total loss discrepancy `|P_loss_lane - P_loss_switched|` [W].
    pub total_loss_abs_err_w: f64,
    /// Efficiency discrepancy `|eta_lane - eta_switched|`.
    pub efficiency_abs_err: f64,
}

/// Compute quantified inter-lane discrepancy against a reference (typically `SwitchedPwm`) receipt.
pub fn quantify_inter_lane_discrepancy(
    candidate: &ConverterOperatingReceipt,
    reference: &ConverterOperatingReceipt,
) -> Result<InterLaneDiscrepancyReceipt, PowerDeviceError> {
    if candidate.topology != reference.topology {
        return Err(PowerDeviceError::InvalidInput(
            "cannot compare inter-lane discrepancy across different topologies",
        ));
    }
    let v_rel = (candidate.output_voltage_v - reference.output_voltage_v).abs()
        / reference.output_voltage_v.abs().max(1.0e-12);
    let i_rel = (candidate.current_rms_a - reference.current_rms_a).abs()
        / reference.current_rms_a.abs().max(1.0e-12);
    let p_abs = (candidate.loss_receipt.thermal_heat_export_w
        - reference.loss_receipt.thermal_heat_export_w)
        .abs();
    let eta_abs = (candidate.efficiency - reference.efficiency).abs();
    Ok(InterLaneDiscrepancyReceipt {
        output_voltage_rel_err: v_rel,
        rms_current_rel_err: i_rel,
        total_loss_abs_err_w: p_abs,
        efficiency_abs_err: eta_abs,
    })
}

// ---------------------------------------------------------------------------
// 1. Synchronous Buck Converter Across All Three Lanes
// ---------------------------------------------------------------------------

/// Parameters for a synchronous half-bridge buck converter.
#[derive(Debug, Clone, PartialEq)]
pub struct BuckConverterSpec {
    /// Input DC bus voltage `V_in` [V] (`> 0`).
    pub v_in_v: f64,
    /// High-side duty ratio `D` in `(0, 1)`.
    pub duty: f64,
    /// Switching frequency `f_sw` [Hz] (`> 0`).
    pub f_sw_hz: f64,
    /// Filter inductance `L` [H] (`> 0`).
    pub inductance_h: f64,
    /// Inductor winding resistance `R_L` [Ohm] (`>= 0`).
    pub r_inductor_ohm: f64,
    /// Output filter capacitance `C` [F] (`> 0`).
    pub capacitance_f: f64,
    /// Output resistive load `R_load` [Ohm] (`> 0`).
    pub r_load_ohm: f64,
    /// High-side & low-side semiconductor device card.
    pub device: PowerDeviceCard,
    /// Junction temperature `T_j` [K].
    pub junction_temp_k: f64,
    /// Stray inductance and dead-time parameters.
    pub stray: StrayAndDeadTimeParams,
}

impl BuckConverterSpec {
    fn validate(&self) -> Result<(), PowerDeviceError> {
        self.device.validate()?;
        if !self.v_in_v.is_finite()
            || self.v_in_v <= 0.0
            || !self.duty.is_finite()
            || !(0.02..=0.98).contains(&self.duty)
            || !self.f_sw_hz.is_finite()
            || self.f_sw_hz <= 0.0
            || !self.inductance_h.is_finite()
            || self.inductance_h <= 0.0
            || !self.r_inductor_ohm.is_finite()
            || self.r_inductor_ohm < 0.0
            || !self.capacitance_f.is_finite()
            || self.capacitance_f <= 0.0
            || !self.r_load_ohm.is_finite()
            || self.r_load_ohm <= 0.0
            || !self.stray.dead_time_s.is_finite()
            || self.stray.dead_time_s < 0.0
        {
            return Err(PowerDeviceError::InvalidInput(
                "invalid BuckConverterSpec parameters",
            ));
        }
        let min_pulse_s = self.duty.min(1.0 - self.duty) / self.f_sw_hz;
        if 2.0 * self.stray.dead_time_s >= min_pulse_s {
            return Err(PowerDeviceError::InvalidInput(
                "dead_time_s exceeds available half-bridge switching interval",
            ));
        }
        Ok(())
    }
}

/// Simulate a synchronous buck converter on any of the three converter lanes.
pub fn simulate_buck_converter(
    spec: &BuckConverterSpec,
    lane: ConverterLane,
    switched_cycles: usize,
    substeps_per_half: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ConverterOperatingReceipt, PowerDeviceError> {
    if cancelled() {
        return Err(PowerDeviceError::Cancelled);
    }
    spec.validate()?;

    // Initial current estimate for SOA/temperature evaluation:
    let i_est = (spec.duty * spec.v_in_v) / (spec.r_load_ohm + spec.r_inductor_ohm + spec.device.r_on_25c_ohm);
    let dev0 = spec
        .device
        .evaluate_operating_point(spec.v_in_v, i_est.abs(), spec.junction_temp_k, spec.stray)?;
    let r_series = spec.r_inductor_ohm + dev0.r_on_ohm;
    let dv_dead = dead_time_voltage_error_v(
        i_est,
        spec.v_in_v,
        spec.f_sw_hz,
        spec.stray.dead_time_s,
        0.05,
    ) - 2.0 * spec.f_sw_hz * spec.stray.dead_time_s * spec.stray.dead_time_diode_drop_v;
    let v_eff_avg = (spec.duty * spec.v_in_v - dev0.v_f0_v).max(0.0);
    let v_eff_with_dead = (spec.duty * spec.v_in_v + dv_dead - dev0.v_f0_v).max(0.0);

    match lane {
        ConverterLane::AveragedStateSpace => {
            let i_avg = v_eff_avg / (spec.r_load_ohm + r_series);
            let v_out = i_avg * spec.r_load_ohm;
            let dev = spec.device.evaluate_operating_point(
                spec.v_in_v,
                i_avg.abs(),
                spec.junction_temp_k,
                spec.stray,
            )?;
            let p_out = v_out * i_avg;
            let p_cond = i_avg * i_avg * (spec.r_inductor_ohm + dev.r_on_ohm) + dev.v_f0_v * i_avg.abs();
            let loss_rcpt = reconcile_converter_losses_po2(
                PowerLossOwnershipPolicy::CycleAveragedLossMap,
                p_cond,
                0.0,
                0.0,
                0.0,
            )?;
            // Independent DC-bus electrical power P_in = V_in * (D * I_avg) (never tautologically
            // defined as p_out + p_loss!):
            let p_in = if v_eff_avg > 0.0 {
                spec.v_in_v * (spec.duty * i_avg)
            } else {
                0.0
            };
            let eta = if p_in > 0.0 { p_out / p_in } else { 0.0 };
            Ok(ConverterOperatingReceipt {
                topology: "buck",
                lane,
                output_voltage_v: v_out,
                output_current_a: i_avg,
                current_ripple_pp_a: 0.0,
                current_rms_a: i_avg.abs(),
                output_power_w: p_out,
                input_power_w: p_in,
                efficiency: eta,
                dead_time_voltage_drop_v: 0.0,
                loss_receipt: loss_rcpt,
                power_closure_residual_w: (p_in - p_out - loss_rcpt.thermal_heat_export_w).abs(),
            })
        }
        ConverterLane::CycleAveragedLoss => {
            let i_avg = v_eff_with_dead / (spec.r_load_ohm + r_series);
            let v_out = i_avg * spec.r_load_ohm;
            let di_pp = if v_eff_with_dead > 0.0 {
                ((spec.v_in_v - v_out).max(0.0) * spec.duty) / (spec.inductance_h * spec.f_sw_hz)
            } else {
                0.0
            };
            let i_peak = i_avg.abs() + 0.5 * di_pp;
            let i_rms = det::sqrt(i_avg * i_avg + (di_pp * di_pp) / 12.0);
            let dev = spec.device.evaluate_operating_point(
                spec.v_in_v,
                i_peak,
                spec.junction_temp_k,
                spec.stray,
            )?;
            let p_out = v_out * i_avg;
            let p_cond = i_rms * i_rms * (spec.r_inductor_ohm + dev.r_on_ohm) + dev.v_f0_v * i_avg.abs();
            let p_sw = (dev.e_on_j + dev.e_off_j + dev.e_rr_j + dev.e_oss_j) * spec.f_sw_hz;
            let p_dead = 2.0 * spec.stray.dead_time_s * spec.f_sw_hz
                * spec.stray.dead_time_diode_drop_v * i_avg.abs();
            let loss_rcpt = reconcile_converter_losses_po2(
                PowerLossOwnershipPolicy::CycleAveragedLossMap,
                p_cond,
                p_sw,
                0.0,
                p_dead,
            )?;
            // Independent DC-bus electrical power: effective high-side conduction duty
            // (D - f_sw * t_dead) * V_in * I_avg plus AC-ripple resistive draw from V_in + P_sw.
            let d_eff_bus = (spec.duty
                + dead_time_voltage_error_v(
                    i_est,
                    1.0,
                    spec.f_sw_hz,
                    spec.stray.dead_time_s,
                    0.05,
                ))
            .max(0.0);
            let p_in = if v_eff_with_dead > 0.0 {
                d_eff_bus * spec.v_in_v * i_avg
                    + ((di_pp * di_pp) / 12.0) * (spec.r_inductor_ohm + dev.r_on_ohm)
                    + p_sw
            } else {
                p_sw
            };
            let eta = if p_in > 0.0 { p_out / p_in } else { 0.0 };
            Ok(ConverterOperatingReceipt {
                topology: "buck",
                lane,
                output_voltage_v: v_out,
                output_current_a: i_avg,
                current_ripple_pp_a: di_pp,
                current_rms_a: i_rms,
                output_power_w: p_out,
                input_power_w: p_in,
                efficiency: eta,
                dead_time_voltage_drop_v: dv_dead.abs(),
                loss_receipt: loss_rcpt,
                power_closure_residual_w: (p_in - p_out - loss_rcpt.thermal_heat_export_w).abs(),
            })
        }
        ConverterLane::SwitchedPwm => {
            if switched_cycles == 0
                || switched_cycles > MAX_SWITCHED_CYCLES
                || substeps_per_half == 0
                || substeps_per_half > MAX_SUBSTEPS_PER_HALF
            {
                return Err(PowerDeviceError::InvalidInput(
                    "switched_cycles must lie in 1..=MAX_SWITCHED_CYCLES and substeps_per_half in 1..=MAX_SUBSTEPS_PER_HALF",
                ));
            }
            // Explicit PWM transient stepping via descriptor MNA (`step_mna_implicit_midpoint`):
            // Node 0 = GND, Node 1 = switch node (driven to V_in during ON, 0 during OFF,
            // -V_f_dead during dead-time), Node 2 = after R_series, Node 3 = output cap/load!
            let t_sw = 1.0 / spec.f_sw_hz;
            let t_dead = spec.stray.dead_time_s;
            let t_on = spec.duty * t_sw - t_dead;
            let t_off = (1.0 - spec.duty) * t_sw - t_dead;

            let make_stage = |v_sw_node: f64| MnaCircuitSpec {
                num_nodes: 4,
                branches: vec![
                    MnaBranch { id: 0, pos_node: 1, neg_node: 0, kind: MnaBranchKind::VoltageSource { voltage_v: v_sw_node } },
                    MnaBranch { id: 1, pos_node: 1, neg_node: 2, kind: MnaBranchKind::Resistor { ohms: r_series.max(1.0e-9) } },
                    MnaBranch { id: 2, pos_node: 2, neg_node: 3, kind: MnaBranchKind::Inductor { henries: spec.inductance_h } },
                    MnaBranch { id: 3, pos_node: 3, neg_node: 0, kind: MnaBranchKind::Capacitor { farads: spec.capacitance_f } },
                    MnaBranch { id: 4, pos_node: 3, neg_node: 0, kind: MnaBranchKind::Resistor { ohms: spec.r_load_ohm } },
                ],
                switch_count: 0,
            };

            let unilateral = dev0.v_f0_v > 0.0;
            let v_knee_on = dev0.v_f0_v.min(spec.v_in_v);
            let v_on_node = spec.v_in_v - v_knee_on;
            let v_knee_off = dev0.v_f0_v;
            let v_dead_drop = spec.stray.dead_time_diode_drop_v;
            let v_off_node = -v_knee_off;
            let v_dead_node = -v_dead_drop;
            let spec_on = make_stage(v_on_node);
            let spec_off = make_stage(v_off_node);
            let spec_dead = make_stage(v_dead_node);
            let spec_dead_rev = make_stage(spec.v_in_v + v_dead_drop);

            // Warm-start at the periodic steady-state valley current (i_avg - 0.5 * Delta_I_pp)
            // because the PWM period begins at the start of the ON interval:
            let i_init = v_eff_with_dead / (spec.r_load_ohm + r_series);
            let v_init = i_init * spec.r_load_ohm;
            let di_init = if v_eff_with_dead > 0.0 {
                ((v_on_node - v_init).max(0.0) * spec.duty) / (spec.inductance_h * spec.f_sw_hz)
            } else {
                0.0
            };
            let mut st = MnaState {
                v_c: vec![v_init],
                i_l: vec![if unilateral {
                    (i_init - 0.5 * di_init).max(0.0)
                } else {
                    i_init - 0.5 * di_init
                }],
                switch_closed: vec![],
            };

            let mut last_v_sum = 0.0_f64;
            let mut last_i_sum = 0.0_f64;
            let mut last_i_sq_sum = 0.0_f64;
            let mut last_i_min = f64::INFINITY;
            let mut last_i_max = f64::NEG_INFINITY;
            let mut last_p_out_j = 0.0_f64;
            let mut last_p_cond_j = 0.0_f64;
            let mut last_p_dead_j = 0.0_f64;
            let mut last_bus_energy_j = 0.0_f64;
            let mut last_cycle_i_start = 0.0_f64;
            let mut last_cycle_v_start = 0.0_f64;
            let mut last_t_sum = 0.0_f64;

            // Open-circuit RC relaxation step for discontinuous conduction mode (i_L == 0):
            // exact implicit-midpoint update preserves dE_C = -P_load * dt to machine precision.
            let step_dcm_rc = |state: &mut MnaState,
                               dt_rem: f64,
                               rec_flag: bool,
                               v_sum: &mut f64,
                               i_min: &mut f64,
                               i_max: &mut f64,
                               p_out_j: &mut f64,
                               t_sum: &mut f64| {
                let v0 = state.v_c[0];
                let v_mid = v0 / (1.0 + dt_rem / (2.0 * spec.r_load_ohm * spec.capacitance_f));
                let v_next = 2.0 * v_mid - v0;
                state.v_c[0] = v_next;
                state.i_l[0] = 0.0;
                if rec_flag {
                    let i_load_mid = v_mid / spec.r_load_ohm;
                    *v_sum += v_mid * dt_rem;
                    *i_min = i_min.min(0.0);
                    *i_max = i_max.max(0.0);
                    *p_out_j += v_mid * i_load_mid * dt_rem;
                    *t_sum += dt_rem;
                }
            };

            for cyc in 0..switched_cycles {
                let record = cyc + 1 == switched_cycles;
                if record {
                    last_cycle_i_start = st.i_l[0];
                    last_cycle_v_start = st.v_c[0];
                }
                let segments: [(&MnaCircuitSpec, f64, bool, bool); 4] = [
                    (&spec_on, t_on, false, true),
                    (&spec_dead, t_dead, true, false),
                    (&spec_off, t_off, false, false),
                    (&spec_dead, t_dead, true, false),
                ];
                for &(seg_spec, seg_t, is_dead, is_on) in &segments {
                    if seg_t <= 1.0e-15 {
                        continue;
                    }
                    let n_sub = if is_dead { 1 } else { substeps_per_half };
                    let dt = seg_t / (n_sub as f64);
                    for _ in 0..n_sub {
                        if cancelled() {
                            return Err(PowerDeviceError::Cancelled);
                        }
                        if unilateral {
                            // Unilateral diode/IGBT knee drops only oppose forward conduction
                            // (i_L > 0); when i_L <= 0 and the switch cannot forward-conduct,
                            // the inductor current remains 0 in DCM rather than reversing under
                            // an unphysical negative knee voltage source.
                            if st.i_l[0] <= 0.0 && (!is_on || v_on_node <= st.v_c[0]) {
                                step_dcm_rc(
                                    &mut st,
                                    dt,
                                    record,
                                    &mut last_v_sum,
                                    &mut last_i_min,
                                    &mut last_i_max,
                                    &mut last_p_out_j,
                                    &mut last_t_sum,
                                );
                                continue;
                            }
                            let rec = step_mna_implicit_midpoint(seg_spec, &st, dt, cancelled)?;
                            if rec.next_state.i_l[0] < 0.0 {
                                if st.i_l[0] <= 0.0 {
                                    step_dcm_rc(
                                        &mut st,
                                        dt,
                                        record,
                                        &mut last_v_sum,
                                        &mut last_i_min,
                                        &mut last_i_max,
                                        &mut last_p_out_j,
                                        &mut last_t_sum,
                                    );
                                    continue;
                                }
                                // Bisect exact zero-crossing instant dt_zero in (0, dt) so forward
                                // conduction ends at i_L = 0+ and remaining time coasts in DCM.
                                let mut lo = 0.0_f64;
                                let mut hi = dt;
                                for _ in 0..52 {
                                    let mid = 0.5 * (lo + hi);
                                    let probe = step_mna_implicit_midpoint(
                                        seg_spec, &st, mid, cancelled,
                                    )?;
                                    if probe.next_state.i_l[0] > 0.0 {
                                        lo = mid;
                                    } else {
                                        hi = mid;
                                    }
                                }
                                let dt_zero = lo;
                                if dt_zero > 0.0 {
                                    let rec_z = step_mna_implicit_midpoint(
                                        seg_spec, &st, dt_zero, cancelled,
                                    )?;
                                    let v_out_mid = rec_z.branch_voltages_mid_v[4];
                                    let i_l_mid = rec_z.branch_currents_mid_a[2];
                                    let v_r_ser = rec_z.branch_voltages_mid_v[1];
                                    let i_r_ser = rec_z.branch_currents_mid_a[1];
                                    let i_load_mid = rec_z.branch_currents_mid_a[4];
                                    st = rec_z.next_state;
                                    st.i_l[0] = 0.0;
                                    if record {
                                        last_v_sum += v_out_mid * dt_zero;
                                        last_i_sum += i_l_mid * dt_zero;
                                        last_i_sq_sum += i_l_mid * i_l_mid * dt_zero;
                                        last_i_min = last_i_min.min(0.0);
                                        last_i_max = last_i_max.max(i_l_mid);
                                        last_p_out_j += v_out_mid * i_load_mid * dt_zero;
                                        if is_on {
                                            last_bus_energy_j +=
                                                (v_on_node + v_knee_on) * i_l_mid * dt_zero;
                                        }
                                        if is_dead {
                                            last_p_cond_j += (v_r_ser * i_r_ser) * dt_zero;
                                            last_p_dead_j += v_dead_drop * i_l_mid.abs() * dt_zero;
                                        } else {
                                            let v_knee_seg = if is_on { v_knee_on } else { v_knee_off };
                                            last_p_cond_j +=
                                                (v_r_ser * i_r_ser + v_knee_seg * i_l_mid.abs())
                                                    * dt_zero;
                                        }
                                        last_t_sum += dt_zero;
                                    }
                                } else {
                                    st.i_l[0] = 0.0;
                                }
                                let dt_rem = dt - dt_zero;
                                if dt_rem > 0.0 {
                                    step_dcm_rc(
                                        &mut st,
                                        dt_rem,
                                        record,
                                        &mut last_v_sum,
                                        &mut last_i_min,
                                        &mut last_i_max,
                                        &mut last_p_out_j,
                                        &mut last_t_sum,
                                    );
                                }
                                continue;
                            }
                            let v_out_mid = rec.branch_voltages_mid_v[4];
                            let i_l_mid = rec.branch_currents_mid_a[2];
                            let v_r_ser = rec.branch_voltages_mid_v[1];
                            let i_r_ser = rec.branch_currents_mid_a[1];
                            let i_load_mid = rec.branch_currents_mid_a[4];
                            st = rec.next_state;
                            if record {
                                last_v_sum += v_out_mid * dt;
                                last_i_sum += i_l_mid * dt;
                                last_i_sq_sum += i_l_mid * i_l_mid * dt;
                                last_i_min = last_i_min.min(st.i_l[0]);
                                last_i_max = last_i_max.max(st.i_l[0]);
                                last_p_out_j += v_out_mid * i_load_mid * dt;
                                if is_on {
                                    last_bus_energy_j +=
                                        (v_on_node + v_knee_on) * i_l_mid * dt;
                                }
                                if is_dead {
                                    last_p_cond_j += (v_r_ser * i_r_ser) * dt;
                                    last_p_dead_j += v_dead_drop * i_l_mid.abs() * dt;
                                } else {
                                    let v_knee_seg = if is_on { v_knee_on } else { v_knee_off };
                                    last_p_cond_j +=
                                        (v_r_ser * i_r_ser + v_knee_seg * i_l_mid.abs()) * dt;
                                }
                                last_t_sum += dt;
                            }
                            continue;
                        }

                        // Synchronous bidirectional MOSFET/GaN stage (v_f0 == 0):
                        let active_spec = if is_dead && st.i_l[0] < 0.0 {
                            &spec_dead_rev
                        } else {
                            seg_spec
                        };
                        let rev_dead = is_dead && st.i_l[0] < 0.0;
                        let rec = step_mna_implicit_midpoint(active_spec, &st, dt, cancelled)?;
                        let v_out_mid = rec.branch_voltages_mid_v[4];
                        let i_l_mid = rec.branch_currents_mid_a[2];
                        let v_r_ser = rec.branch_voltages_mid_v[1];
                        let i_r_ser = rec.branch_currents_mid_a[1];
                        let i_load_mid = rec.branch_currents_mid_a[4];
                        st = rec.next_state;
                        if record {
                            last_v_sum += v_out_mid * dt;
                            last_i_sum += i_l_mid * dt;
                            last_i_sq_sum += i_l_mid * i_l_mid * dt;
                            last_i_min = last_i_min.min(st.i_l[0]);
                            last_i_max = last_i_max.max(st.i_l[0]);
                            last_p_out_j += v_out_mid * i_load_mid * dt;
                            if is_on {
                                // Exact DC-bus electrical energy drawn during ON segment
                                // (MNA supplied_j + knee drop = V_in * i_L identically):
                                last_bus_energy_j +=
                                    (v_on_node + v_knee_on) * i_l_mid * dt;
                            } else if rev_dead {
                                // High-side body diode regenerates negative current to DC bus:
                                last_bus_energy_j += spec.v_in_v * i_l_mid * dt;
                            }
                            if is_dead {
                                last_p_cond_j += (v_r_ser * i_r_ser) * dt;
                                last_p_dead_j += v_dead_drop * i_l_mid.abs() * dt;
                            } else {
                                let v_knee_seg = if is_on { v_knee_on } else { v_knee_off };
                                last_p_cond_j +=
                                    (v_r_ser * i_r_ser + v_knee_seg * i_l_mid.abs()) * dt;
                            }
                            last_t_sum += dt;
                        }
                    }
                }
            }
            // Cancellation-free factored stored energy change over the final switching period:
            let delta_e_cycle_j = 0.5
                * spec.inductance_h
                * (st.i_l[0] - last_cycle_i_start)
                * (st.i_l[0] + last_cycle_i_start)
                + 0.5
                    * spec.capacitance_f
                    * (st.v_c[0] - last_cycle_v_start)
                    * (st.v_c[0] + last_cycle_v_start);
            let p_stored_rate_w = delta_e_cycle_j / last_t_sum;

            let v_out_avg = last_v_sum / last_t_sum;
            let i_avg = last_i_sum / last_t_sum;
            let i_rms = det::sqrt((last_i_sq_sum / last_t_sum).max(0.0));
            let di_pp = (last_i_max - last_i_min).max(0.0);
            let dev = spec.device.evaluate_operating_point(
                spec.v_in_v,
                last_i_max.abs().max(last_i_min.abs()),
                spec.junction_temp_k,
                spec.stray,
            )?;
            let p_out = last_p_out_j / last_t_sum;
            let p_cond = last_p_cond_j / last_t_sum;
            let p_dead = last_p_dead_j / last_t_sum;
            // In ideal-stepped PWM (instantaneous voltage transition between stages without sub-ns gate ramp),
            // switching energy is billed once via CycleAveragedLossMap (PO-2)!
            let p_sw = (dev.e_on_j + dev.e_off_j + dev.e_rr_j + dev.e_oss_j) * spec.f_sw_hz;
            let loss_rcpt = reconcile_converter_losses_po2(
                PowerLossOwnershipPolicy::CycleAveragedLossMap,
                p_cond,
                p_sw,
                0.0,
                p_dead,
            )?;
            // Independent First-Law power closure from MNA DC-bus port current & cycle stored energy:
            let p_in = last_bus_energy_j / last_t_sum + p_sw;
            let eta = if p_in > 0.0 { p_out / p_in } else { 0.0 };
            let closure_res =
                (p_in - p_out - loss_rcpt.thermal_heat_export_w - p_stored_rate_w).abs();
            Ok(ConverterOperatingReceipt {
                topology: "buck",
                lane,
                output_voltage_v: v_out_avg,
                output_current_a: i_avg,
                current_ripple_pp_a: di_pp,
                current_rms_a: i_rms,
                output_power_w: p_out,
                input_power_w: p_in,
                efficiency: eta,
                dead_time_voltage_drop_v: if spec.stray.dead_time_s > 0.0 {
                    (spec.duty * spec.v_in_v - v_out_avg - i_avg * r_series - dev0.v_f0_v).abs()
                } else {
                    0.0
                },
                loss_receipt: loss_rcpt,
                power_closure_residual_w: closure_res,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Synchronous Boost Converter
// ---------------------------------------------------------------------------

/// Simulate a synchronous boost converter (`V_out ~ V_in / (1 - D)`) on `AveragedStateSpace`
/// or `CycleAveragedLoss`.
pub fn simulate_boost_converter(
    spec: &BuckConverterSpec,
    lane: ConverterLane,
) -> Result<ConverterOperatingReceipt, PowerDeviceError> {
    spec.validate()?;
    if lane == ConverterLane::SwitchedPwm {
        return Err(PowerDeviceError::InvalidInput(
            "use simulate_buck_converter or simulate_three_phase_svpwm_inverter for SwitchedPwm transient lane",
        ));
    }
    let d_prime = 1.0 - spec.duty;
    let dev_tmp = spec.device.evaluate_operating_point(
        spec.v_in_v / d_prime,
        (spec.v_in_v / (d_prime * d_prime * spec.r_load_ohm)).abs(),
        spec.junction_temp_k,
        spec.stray,
    )?;
    let r_series = spec.r_inductor_ohm + dev_tmp.r_on_ohm;
    let dead_frac = if lane == ConverterLane::CycleAveragedLoss {
        spec.f_sw_hz * spec.stray.dead_time_s
    } else {
        0.0
    };
    // Exact steady-state synchronous boost volt-second balance including knee drop V_f0 and
    // symmetric dead-time high-side body-diode freewheeling (d'_eff = d' + f_sw * t_dead):
    let d_prime_eff = (d_prime + dead_frac).min(1.0);
    let v_in_eff = (spec.v_in_v
        - (1.0 - 2.0 * dead_frac) * dev_tmp.v_f0_v
        - 2.0 * dead_frac * spec.stray.dead_time_diode_drop_v)
        .max(0.0);
    let v_out = (v_in_eff * d_prime_eff) / (d_prime_eff * d_prime_eff + r_series / spec.r_load_ohm);
    let i_out = v_out / spec.r_load_ohm;
    let i_l_avg = i_out / d_prime_eff;
    let di_pp = if lane == ConverterLane::AveragedStateSpace || v_in_eff <= 0.0 {
        0.0
    } else {
        (spec.v_in_v * spec.duty) / (spec.inductance_h * spec.f_sw_hz)
    };
    let i_rms = det::sqrt(i_l_avg * i_l_avg + (di_pp * di_pp) / 12.0);
    let dev = spec.device.evaluate_operating_point(
        v_out,
        i_l_avg.abs() + 0.5 * di_pp,
        spec.junction_temp_k,
        spec.stray,
    )?;
    let p_out = v_out * i_out;
    let p_cond = i_rms * i_rms * (spec.r_inductor_ohm + dev.r_on_ohm)
        + (1.0 - 2.0 * dead_frac) * dev.v_f0_v * i_l_avg.abs();
    let p_sw = if lane == ConverterLane::CycleAveragedLoss {
        (dev.e_on_j + dev.e_off_j + dev.e_rr_j + dev.e_oss_j) * spec.f_sw_hz
    } else {
        0.0
    };
    let p_dead = if lane == ConverterLane::CycleAveragedLoss {
        2.0 * dead_frac * spec.stray.dead_time_diode_drop_v * i_l_avg.abs()
    } else {
        0.0
    };
    let loss_rcpt = reconcile_converter_losses_po2(
        PowerLossOwnershipPolicy::CycleAveragedLossMap,
        p_cond,
        p_sw,
        0.0,
        p_dead,
    )?;
    // Independent DC-input electrical power P_in = V_in * I_L_avg + AC-ripple resistive draw + P_sw:
    let p_in = if v_in_eff > 0.0 {
        spec.v_in_v * i_l_avg + ((di_pp * di_pp) / 12.0) * (spec.r_inductor_ohm + dev.r_on_ohm) + p_sw
    } else {
        p_sw
    };
    Ok(ConverterOperatingReceipt {
        topology: "boost",
        lane,
        output_voltage_v: v_out,
        output_current_a: i_out,
        current_ripple_pp_a: di_pp,
        current_rms_a: i_rms,
        output_power_w: p_out,
        input_power_w: p_in,
        efficiency: if p_in > 0.0 { p_out / p_in } else { 0.0 },
        dead_time_voltage_drop_v: if lane == ConverterLane::CycleAveragedLoss {
            (dead_frac * v_out + 2.0 * dead_frac * spec.stray.dead_time_diode_drop_v).abs()
        } else {
            0.0
        },
        loss_receipt: loss_rcpt,
        power_closure_residual_w: (p_in - p_out - loss_rcpt.thermal_heat_export_w).abs(),
    })
}

// ---------------------------------------------------------------------------
// 3. Three-Phase Two-Level SVPWM Inverter with Dead-Time Distortion
// ---------------------------------------------------------------------------

/// Space-Vector PWM (SVPWM) per-carrier-period duty ratios `(d_a, d_b, d_c)` in `[0, 1]^3`
/// for a reference alpha-beta voltage vector `(v_alpha, v_beta)` on DC bus `v_dc`.
///
/// Exact 6-sector centered zero-vector SVPWM achieves full linear modulation up to
/// `||v_ref|| <= V_dc / sqrt(3)` (15.47% higher bus utilization than sinusoidal PWM).
pub fn svpwm_phase_duties(
    v_alpha_v: f64,
    v_beta_v: f64,
    v_dc_v: f64,
) -> Result<([f64; 3], u8, bool), PowerDeviceError> {
    if !v_alpha_v.is_finite() || !v_beta_v.is_finite() || !v_dc_v.is_finite() || v_dc_v <= 0.0 {
        return Err(PowerDeviceError::InvalidInput(
            "SVPWM requires finite v_alpha, v_beta and v_dc > 0",
        ));
    }
    let sqrt3 = det::sqrt(3.0);
    let v_mag_max = v_dc_v / sqrt3;
    let v_mag = det::sqrt(v_alpha_v * v_alpha_v + v_beta_v * v_beta_v);
    let overmodulated = v_mag > v_mag_max + 1.0e-12;
    let (va, vb) = if overmodulated {
        let s = v_mag_max / v_mag;
        (v_alpha_v * s, v_beta_v * s)
    } else {
        (v_alpha_v, v_beta_v)
    };
    let mut theta = det::atan2(vb, va);
    if theta < 0.0 {
        theta += TAU;
    }
    let sector = ((theta / FRAC_PI_3).floor() as usize).min(5);
    let local_ang = theta - (sector as f64) * FRAC_PI_3;
    let m = sqrt3 * det::sqrt(va * va + vb * vb) / v_dc_v;
    let t1 = m * det::sin(FRAC_PI_3 - local_ang);
    let t2 = m * det::sin(local_ang);
    let t0 = (1.0 - t1 - t2).max(0.0);
    let h0 = 0.5 * t0;

    let duties = match sector {
        0 => [h0 + t1 + t2, h0 + t2, h0],
        1 => [h0 + t1, h0 + t1 + t2, h0],
        2 => [h0, h0 + t1 + t2, h0 + t2],
        3 => [h0, h0 + t1, h0 + t1 + t2],
        4 => [h0 + t2, h0, h0 + t1 + t2],
        _ => [h0 + t1 + t2, h0, h0 + t1],
    };
    Ok((
        [
            duties[0].clamp(0.0, 1.0),
            duties[1].clamp(0.0, 1.0),
            duties[2].clamp(0.0, 1.0),
        ],
        (sector + 1) as u8,
        overmodulated,
    ))
}

/// Parameters for a 3-phase two-level voltage-source inverter feeding a balanced RL load.
#[derive(Debug, Clone, PartialEq)]
pub struct ThreePhaseInverterSpec {
    /// DC-link bus voltage `V_dc` [V] (`> 0`).
    pub v_dc_v: f64,
    /// Modulation index `m_a = V_phase_peak / (V_dc / sqrt(3))` in `(0, 1]` for linear SVPWM.
    pub modulation_index: f64,
    /// Fundamental electrical output frequency `f_1` [Hz] (`> 0`).
    pub f_fundamental_hz: f64,
    /// Carrier PWM switching frequency `f_sw` [Hz] (`> 4 * f_1`).
    pub f_sw_hz: f64,
    /// Balanced per-phase load resistance `R_phase` [Ohm] (`> 0`).
    pub r_phase_ohm: f64,
    /// Balanced per-phase load inductance `L_phase` [H] (`> 0`).
    pub l_phase_h: f64,
    /// Six-pack switch card (one of 6 identical switches).
    pub device: PowerDeviceCard,
    /// Junction temperature `T_j` [K].
    pub junction_temp_k: f64,
    /// Stray bus inductance and half-bridge dead-time distortion parameters.
    pub stray: StrayAndDeadTimeParams,
}

/// Extended SVPWM inverter result including fundamental + 5th/7th dead-time harmonic amplitudes.
#[derive(Debug, Clone, PartialEq)]
pub struct ThreePhaseInverterReceipt {
    /// Unified terminal & loss receipt.
    pub operating: ConverterOperatingReceipt,
    /// Fundamental line-to-neutral phase voltage peak `V_1_peak` [V].
    pub fundamental_phase_v_peak: f64,
    /// 5th-harmonic phase voltage amplitude [V] (nonzero when dead time distorts current zero crossings!).
    pub harmonic_5_v_peak: f64,
    /// 7th-harmonic phase voltage amplitude [V].
    pub harmonic_7_v_peak: f64,
    /// Low-order harmonic voltage distortion ratio `sqrt(V5^2 + V7^2) / V1`.
    pub dead_time_thd_5_7: f64,
}

/// Simulate a 3-phase two-level SVPWM inverter on `AveragedStateSpace`, `CycleAveragedLoss`,
/// or `SwitchedPwm` (including exact SVPWM pole switching & dead-time zero-crossing distortion).
pub fn simulate_three_phase_svpwm_inverter(
    spec: &ThreePhaseInverterSpec,
    lane: ConverterLane,
    samples_per_fundamental_cycle: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ThreePhaseInverterReceipt, PowerDeviceError> {
    if cancelled() {
        return Err(PowerDeviceError::Cancelled);
    }
    spec.device.validate()?;
    if !spec.v_dc_v.is_finite()
        || spec.v_dc_v <= 0.0
        || !spec.modulation_index.is_finite()
        || !(0.01..=1.0).contains(&spec.modulation_index)
        || !spec.f_fundamental_hz.is_finite()
        || spec.f_fundamental_hz <= 0.0
        || !spec.f_sw_hz.is_finite()
        || spec.f_sw_hz <= 4.0 * spec.f_fundamental_hz
        || !spec.r_phase_ohm.is_finite()
        || spec.r_phase_ohm <= 0.0
        || !spec.l_phase_h.is_finite()
        || spec.l_phase_h <= 0.0
        || !spec.stray.dead_time_s.is_finite()
        || spec.stray.dead_time_s < 0.0
        || 2.0 * spec.stray.dead_time_s >= 1.0 / spec.f_sw_hz
        || !(24..=MAX_CONVERTER_SAMPLES).contains(&samples_per_fundamental_cycle)
        || (lane == ConverterLane::SwitchedPwm
            && (spec.f_sw_hz / spec.f_fundamental_hz).round() > MAX_CONVERTER_SAMPLES as f64)
    {
        return Err(PowerDeviceError::InvalidInput(
            "invalid ThreePhaseInverterSpec parameters",
        ));
    }

    let sqrt3 = det::sqrt(3.0);
    let omega1 = TAU * spec.f_fundamental_hz;
    let v1_ref_peak = spec.modulation_index * (spec.v_dc_v / sqrt3);
    let xl = omega1 * spec.l_phase_h;
    let z_mag = det::sqrt(spec.r_phase_ohm * spec.r_phase_ohm + xl * xl);
    let phi_load = det::atan2(omega1 * spec.l_phase_h, spec.r_phase_ohm);
    let i_peak_est = v1_ref_peak / z_mag;
    let dev = spec.device.evaluate_operating_point(
        spec.v_dc_v,
        i_peak_est,
        spec.junction_temp_k,
        spec.stray,
    )?;
    let r_eff = spec.r_phase_ohm + dev.r_on_ohm;
    let z_eff = det::sqrt(r_eff * r_eff + xl * xl);
    let i_peak_ideal = v1_ref_peak / z_eff;

    // Exact steady-state sinusoidal RL phase currents at theta = 0 (v_a = V1*cos(th)):
    let mut i_ph = [
        i_peak_ideal * det::cos(-phi_load),
        i_peak_ideal * det::cos(-phi_load - TAU / 3.0),
        i_peak_ideal * det::cos(-phi_load + TAU / 3.0),
    ];

    let apply_dead_time = lane != ConverterLane::AveragedStateSpace && spec.stray.dead_time_s > 0.0;
    let dead_duty = spec.f_sw_hz * spec.stray.dead_time_s;
    let n = samples_per_fundamental_cycle;
    let t_fund = 1.0 / spec.f_fundamental_hz;
    let dt_sample = t_fund / (n as f64);

    let mut v_an = Vec::with_capacity(n);
    let mut i_a_sq_time_sum = 0.0_f64;
    let mut i_all_sq_time_sum = 0.0_f64;
    let mut i_all_abs_time_sum = 0.0_f64;
    let mut p_load_energy_j = 0.0_f64;
    let mut p_dc_elec_energy_j = 0.0_f64;
    let mut i_peak_max = 0.0_f64;
    let mut measured_ripple_pp = 0.0_f64;
    let mut i_ph_start = [0.0_f64; 3];
    let mut i_ph_end = [0.0_f64; 3];

    let step_rl_3ph = |i_cur: &mut [f64; 3], v_pole: [f64; 3], dt: f64| -> ([f64; 3], [f64; 3]) {
        let v_cm = (v_pole[0] + v_pole[1] + v_pole[2]) / 3.0;
        let v_ph = [v_pole[0] - v_cm, v_pole[1] - v_cm, v_pole[2] - v_cm];
        let b_imp = 2.0 * spec.l_phase_h / dt;
        let a_imp = r_eff + b_imp;
        let mut i_mid = [0.0_f64; 3];
        for p in 0..3 {
            i_mid[p] = (v_ph[p] + b_imp * i_cur[p]) / a_imp;
            i_cur[p] = 2.0 * i_mid[p] - i_cur[p];
        }
        (v_ph, i_mid)
    };

    if lane == ConverterLane::SwitchedPwm {
        // Genuine 7-segment centered 2-level SVPWM pole switching over each carrier period
        // (discrete pole potentials strictly in {0, V_dc}, measuring real carrier current
        // ripple and direct DC-link switched electrical power integral(V_dc * sum s_p i_p dt)!).
        let n_carriers = ((spec.f_sw_hz / spec.f_fundamental_hz).round() as usize)
            .clamp(24, MAX_CONVERTER_SAMPLES);
        let t_sw = t_fund / (n_carriers as f64);
        let passes = 4usize;
        v_an = Vec::with_capacity(n_carriers);

        for pass in 0..passes {
            let record = pass + 1 == passes;
            if record {
                v_an.clear();
                i_a_sq_time_sum = 0.0;
                i_all_sq_time_sum = 0.0;
                i_all_abs_time_sum = 0.0;
                p_load_energy_j = 0.0;
                p_dc_elec_energy_j = 0.0;
                i_peak_max = 0.0;
                measured_ripple_pp = 0.0;
                i_ph_start = i_ph;
            }
            for k in 0..n_carriers {
                if cancelled() {
                    return Err(PowerDeviceError::Cancelled);
                }
                let th = TAU * ((k as f64) + 0.5) / (n_carriers as f64);
                let va_ref = v1_ref_peak * det::cos(th);
                let vb_ref = v1_ref_peak * det::sin(th);
                let (duties, _sec, _ovm) = svpwm_phase_duties(va_ref, vb_ref, spec.v_dc_v)?;
                let mut d_eff = duties;
                if apply_dead_time {
                    for p in 0..3 {
                        let sgn = if i_ph[p] > 0.0 {
                            1.0
                        } else if i_ph[p] < 0.0 {
                            -1.0
                        } else {
                            0.0
                        };
                        d_eff[p] = (duties[p] - sgn * dead_duty).clamp(0.0, 1.0);
                    }
                }
                // Build sorted centered-PWM transition timestamps in [0, 1] (at most 7 segments):
                let mut edges = [0.0_f64; 8];
                edges[0] = 0.0;
                edges[1] = 0.5 * (1.0 - d_eff[0]);
                edges[2] = 0.5 * (1.0 + d_eff[0]);
                edges[3] = 0.5 * (1.0 - d_eff[1]);
                edges[4] = 0.5 * (1.0 + d_eff[1]);
                edges[5] = 0.5 * (1.0 - d_eff[2]);
                edges[6] = 0.5 * (1.0 + d_eff[2]);
                edges[7] = 1.0;
                edges.sort_by(|a, b| a.total_cmp(b));

                let mut v_an_bar = 0.0_f64;
                let ia_carrier_start = i_ph[0];
                let mut ia_seg_times = [0.0_f64; 8];
                let mut ia_seg_vals = [0.0_f64; 8];
                let mut seg_pts = 0usize;
                ia_seg_times[0] = 0.0;
                ia_seg_vals[0] = ia_carrier_start;
                seg_pts += 1;

                for seg in 0..7 {
                    let frac_dt = edges[seg + 1] - edges[seg];
                    if frac_dt <= 1.0e-15 {
                        continue;
                    }
                    let mid_frac = 0.5 * (edges[seg] + edges[seg + 1]);
                    let mut v_pole = [0.0_f64; 3];
                    for p in 0..3 {
                        let lo = 0.5 * (1.0 - d_eff[p]);
                        let hi = 0.5 * (1.0 + d_eff[p]);
                        if mid_frac >= lo && mid_frac <= hi {
                            v_pole[p] = spec.v_dc_v;
                        }
                    }
                    let dt_seg = frac_dt * t_sw;
                    let (v_ph, i_mid) = step_rl_3ph(&mut i_ph, v_pole, dt_seg);
                    if record {
                        v_an_bar += v_ph[0] * frac_dt;
                        i_a_sq_time_sum += i_mid[0] * i_mid[0] * dt_seg;
                        let sum_sq = i_mid[0] * i_mid[0] + i_mid[1] * i_mid[1] + i_mid[2] * i_mid[2];
                        let sum_abs = i_mid[0].abs() + i_mid[1].abs() + i_mid[2].abs();
                        i_all_sq_time_sum += sum_sq * dt_seg;
                        i_all_abs_time_sum += sum_abs * dt_seg;
                        p_load_energy_j += spec.r_phase_ohm * sum_sq * dt_seg;
                        // Direct DC-link switched electrical energy V_dc * (s_a i_a + s_b i_b + s_c i_c) * dt:
                        p_dc_elec_energy_j +=
                            (v_pole[0] * i_mid[0] + v_pole[1] * i_mid[1] + v_pole[2] * i_mid[2])
                                * dt_seg;
                        i_peak_max = i_peak_max.max(i_ph[0].abs());
                        if seg_pts < 8 {
                            ia_seg_times[seg_pts] = edges[seg + 1];
                            ia_seg_vals[seg_pts] = i_ph[0];
                            seg_pts += 1;
                        }
                    }
                }
                if record {
                    v_an.push(v_an_bar);
                    // Detrend carrier-period fundamental slope to isolate pure switching ripple:
                    let ia_carrier_end = i_ph[0];
                    let mut r_min = 0.0_f64;
                    let mut r_max = 0.0_f64;
                    for j in 0..seg_pts {
                        let lin =
                            ia_carrier_start + ia_seg_times[j] * (ia_carrier_end - ia_carrier_start);
                        let dev_i = ia_seg_vals[j] - lin;
                        r_min = r_min.min(dev_i);
                        r_max = r_max.max(dev_i);
                    }
                    measured_ripple_pp = measured_ripple_pp.max(r_max - r_min);
                }
            }
            if record {
                i_ph_end = i_ph;
            }
        }
    } else {
        // AveragedStateSpace / CycleAveragedLoss: exact cycle-averaged SVPWM pole voltage + dead-time:
        let passes = 3usize;
        for pass in 0..passes {
            let record = pass + 1 == passes;
            if record {
                v_an.clear();
                i_a_sq_time_sum = 0.0;
                i_all_sq_time_sum = 0.0;
                i_all_abs_time_sum = 0.0;
                p_load_energy_j = 0.0;
                p_dc_elec_energy_j = 0.0;
                i_peak_max = 0.0;
                i_ph_start = i_ph;
            }
            for k in 0..n {
                if cancelled() {
                    return Err(PowerDeviceError::Cancelled);
                }
                let th = TAU * ((k as f64) + 0.5) / (n as f64);
                let va_ref = v1_ref_peak * det::cos(th);
                let vb_ref = v1_ref_peak * det::sin(th);
                let (duties, _sec, _ovm) = svpwm_phase_duties(va_ref, vb_ref, spec.v_dc_v)?;
                let mut v_pole = [
                    duties[0] * spec.v_dc_v,
                    duties[1] * spec.v_dc_v,
                    duties[2] * spec.v_dc_v,
                ];
                if apply_dead_time {
                    for p in 0..3 {
                        v_pole[p] += dead_time_voltage_error_v(
                            i_ph[p],
                            spec.v_dc_v,
                            spec.f_sw_hz,
                            spec.stray.dead_time_s,
                            0.0,
                        );
                    }
                }
                let (v_ph, i_mid) = step_rl_3ph(&mut i_ph, v_pole, dt_sample);
                if record {
                    v_an.push(v_ph[0]);
                    i_a_sq_time_sum += i_mid[0] * i_mid[0] * dt_sample;
                    let sum_sq = i_mid[0] * i_mid[0] + i_mid[1] * i_mid[1] + i_mid[2] * i_mid[2];
                    let sum_abs = i_mid[0].abs() + i_mid[1].abs() + i_mid[2].abs();
                    i_all_sq_time_sum += sum_sq * dt_sample;
                    i_all_abs_time_sum += sum_abs * dt_sample;
                    p_load_energy_j += spec.r_phase_ohm * sum_sq * dt_sample;
                    p_dc_elec_energy_j +=
                        (v_pole[0] * i_mid[0] + v_pole[1] * i_mid[1] + v_pole[2] * i_mid[2])
                            * dt_sample;
                    i_peak_max = i_peak_max.max(i_mid[0].abs());
                }
            }
            if record {
                i_ph_end = i_ph;
            }
        }
    }

    // Extract exact DFT harmonic magnitudes (1st, 5th, 7th) of phase-A voltage v_an:
    let n_dft = v_an.len();
    let harmonic_amp = |h: usize| -> f64 {
        let mut c = 0.0_f64;
        let mut s = 0.0_f64;
        for (k, &v) in v_an.iter().enumerate() {
            let ang = TAU * (h as f64) * ((k as f64) + 0.5) / (n_dft as f64);
            c += v * det::cos(ang);
            s += v * det::sin(ang);
        }
        2.0 * det::sqrt(c * c + s * s) / (n_dft as f64)
    };
    let v1_peak = harmonic_amp(1);
    let v5_peak = harmonic_amp(5);
    let v7_peak = harmonic_amp(7);
    let thd_5_7 = det::sqrt(v5_peak * v5_peak + v7_peak * v7_peak) / v1_peak.max(1.0e-12);

    let i_rms_measured = det::sqrt((i_a_sq_time_sum / t_fund).max(0.0));
    let i_abs_avg_per_phase = i_all_abs_time_sum / (3.0 * t_fund);
    let (di_pp, i_rms_total, i_peak_soa) = match lane {
        ConverterLane::AveragedStateSpace => (0.0, i_rms_measured, i_peak_max),
        ConverterLane::CycleAveragedLoss => {
            let di = (spec.v_dc_v * spec.modulation_index) / (4.0 * spec.l_phase_h * spec.f_sw_hz);
            let irms = det::sqrt(i_rms_measured * i_rms_measured + (di * di) / 12.0);
            (di, irms, i_peak_max + 0.5 * di)
        }
        ConverterLane::SwitchedPwm => (measured_ripple_pp, i_rms_measured, i_peak_max),
    };
    let dev_actual = spec.device.evaluate_operating_point(
        spec.v_dc_v,
        i_peak_soa,
        spec.junction_temp_k,
        spec.stray,
    )?;

    // 3 phases: at every instant 1 device per phase conducts I_phase:
    let p_out = p_load_energy_j / t_fund;
    let p_cond_res_3ph = match lane {
        ConverterLane::CycleAveragedLoss => {
            (i_all_sq_time_sum / t_fund + 3.0 * (di_pp * di_pp) / 12.0) * dev_actual.r_on_ohm
        }
        _ => (i_all_sq_time_sum / t_fund) * dev_actual.r_on_ohm,
    };
    let p_cond_vf0_3ph = 3.0 * dev_actual.v_f0_v * i_abs_avg_per_phase;
    let p_cond = p_cond_res_3ph + p_cond_vf0_3ph;
    let p_sw = if lane == ConverterLane::AveragedStateSpace {
        0.0
    } else {
        let dev_sw = spec.device.evaluate_operating_point(
            spec.v_dc_v,
            i_abs_avg_per_phase,
            spec.junction_temp_k,
            spec.stray,
        )?;
        3.0 * (dev_sw.e_on_j + dev_sw.e_off_j + dev_sw.e_rr_j + dev_sw.e_oss_j) * spec.f_sw_hz
    };
    let p_dead = if apply_dead_time {
        3.0 * 2.0 * dead_duty * spec.stray.dead_time_diode_drop_v * i_abs_avg_per_phase
    } else {
        0.0
    };
    let loss_rcpt = reconcile_converter_losses_po2(
        PowerLossOwnershipPolicy::CycleAveragedLossMap,
        p_cond,
        p_sw,
        0.0,
        p_dead,
    )?;
    // Independent DC-bus electrical power directly from switched/pole voltage-current integral
    // plus unmodeled knee/dead-time/switching losses; First-Law residual checks closure against
    // p_out + loss + dE_L/dt (using cancellation-free factored energy difference)!
    let delta_e_ind_j = 0.5
        * spec.l_phase_h
        * ((i_ph_end[0] - i_ph_start[0]) * (i_ph_end[0] + i_ph_start[0])
            + (i_ph_end[1] - i_ph_start[1]) * (i_ph_end[1] + i_ph_start[1])
            + (i_ph_end[2] - i_ph_start[2]) * (i_ph_end[2] + i_ph_start[2]));
    let p_stored_rate_w = delta_e_ind_j / t_fund;
    let p_ripple_cond_extra = if lane == ConverterLane::CycleAveragedLoss {
        3.0 * ((di_pp * di_pp) / 12.0) * dev_actual.r_on_ohm
    } else {
        0.0
    };
    let p_in = p_dc_elec_energy_j / t_fund + p_ripple_cond_extra + p_cond_vf0_3ph + p_sw + p_dead;
    let closure_res =
        (p_in - p_out - loss_rcpt.thermal_heat_export_w - p_stored_rate_w).abs();
    let dead_drop = if apply_dead_time {
        (dead_duty * spec.v_dc_v).abs()
    } else {
        0.0
    };

    Ok(ThreePhaseInverterReceipt {
        operating: ConverterOperatingReceipt {
            topology: "svpwm_inverter_3ph",
            lane,
            output_voltage_v: v1_peak / det::sqrt(2.0),
            output_current_a: i_rms_measured,
            current_ripple_pp_a: di_pp,
            current_rms_a: i_rms_total,
            output_power_w: p_out,
            input_power_w: p_in,
            efficiency: if p_in > 0.0 { p_out / p_in } else { 0.0 },
            dead_time_voltage_drop_v: dead_drop,
            loss_receipt: loss_rcpt,
            power_closure_residual_w: closure_res,
        },
        fundamental_phase_v_peak: v1_peak,
        harmonic_5_v_peak: v5_peak,
        harmonic_7_v_peak: v7_peak,
        dead_time_thd_5_7: thd_5_7,
    })
}
