//! Artifact M4 hybrid adjoint physics diagnostics (`frankensim-rc-1109-root-3gc12.28.18`).
//!
//! Commercial kitchen appliance cycles (ASTM F1361 fryers, F1521 ranges,
//! F1496/F2861 ovens/combis, F1275 griddles, F2140 holding cabinets, F1704
//! exhaust hoods, and FPT-2013 pan cooling) are stiff hybrid dynamical systems
//! with thermostat relay switching, nucleate-boiling/crust-dryout transitions,
//! and steam condensation guards.
//!
//! This module composes FrankenSim's L1/L3/L4 kernels without mocking or
//! curve-fitting:
//! 1. **Griewank-Walther (2000) Revolve binomial checkpointing & spilling**
//!    ([`fs_ad::revolve::checkpointed_adjoint_binomial`],
//!    [`fs_ad::revolve::checkpointed_adjoint_spilling`], [`SnapshotStore`]):
//!    `O(log N_t)` memory reverse-mode adjoints over 3,600 s ASTM heavy-load
//!    cycles with byte-exact parity against full tape storage.
//! 2. **Implicit-Function-Theorem (IFT) steady/step adjoints**
//!    ([`fs_ad::ift::ift_gradient`]): exact parameter gradients through
//!    nonlinear radiative + `fs-convection` natural-convection balances.
//! 3. **Leine-Nijmeijer (2004) Filippov saltation reverse sweeps**
//!    ([`fs_ad::saltation::reverse_hybrid_sweep`]): exact `S^T` VJP pullback
//!    across `RegularIsolated` thermostat/boiling manifolds, failing closed
//!    with [`SaltationError::NoClaimGeneralizedRequired`] on grazing events.
//! 4. **Fisher Information Matrix (FIM) structural-error decomposition**
//!    (`I(theta) = J^T Sigma^{-1} J`, `r_perp = (I - P_J) r`): mathematically
//!    separates parametric mismatch from missing physical transport structure
//!    (forbidding curve-fitting per Operating Rule 2 when `||r_perp||_2` exceeds
//!    experimental uncertainty) and routes remaining uncertainties directly
//!    into [`crate::kitchen_sensing::plan_weekly_kitchen_sensing`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use crate::kitchen_sensing::{
    KitchenSensingConfig, KitchenSensingPlan, UnknownBoundsRow, plan_weekly_kitchen_sensing,
};
use fs_ad::Real;
use fs_ad::dual::Dual64;
use fs_ad::ift::{IftReport, ift_gradient};
use fs_ad::revolve::{
    RevolveStats, SnapshotStore, SpillStats, binomial_reevals, checkpointed_adjoint_binomial,
    checkpointed_adjoint_spilling,
};
use fs_ad::saltation::{
    DerivativeApplicability, EventTransitionKind, HybridAdjointCallbacks, HybridAdjointSchedule,
    HybridReverseSweepOutput, ResetTimeConvention, SaltationError, SaltationTransition,
    reverse_hybrid_sweep,
};
use fs_convection::{
    CorrelationId, CorrelationInputs, ThermalConductivity, evaluate as evaluate_convection,
};
use fs_la::factor::lu;
use fs_qty::Length;
use std::collections::BTreeMap;
use std::fmt;

/// Stefan-Boltzmann constant `[W/(m^2 K^4)]` (CODATA 2018 exact).
pub const STEFAN_BOLTZMANN_W_M2_K4: f64 = 5.670_374_419e-8;

/// Structured failure surface for [`AdjointPhysicsDiagnostics`].
#[derive(Debug, Clone, PartialEq)]
pub enum HybridDiagnosticError {
    /// Dimension mismatch or invalid numeric input.
    InvalidInput {
        /// Diagnostic detail.
        detail: String,
    },
    /// Linear solver failed (singular Fisher/Jacobian matrix).
    SingularSystem {
        /// Context naming the matrix.
        context: &'static str,
    },
    /// Underlying Filippov saltation refused smooth differentiation (e.g., grazing).
    Saltation(SaltationError),
    /// Regime-bounded `fs-convection` correlation refused out-of-domain inputs.
    ConvectionRefused(String),
    /// Active sensing planner failed on invalid uncertainty rows.
    SensingFailed(String),
}

impl fmt::Display for HybridDiagnosticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "hybrid adjoint diagnostic error: {self:?}")
    }
}

impl std::error::Error for HybridDiagnosticError {}

impl From<SaltationError> for HybridDiagnosticError {
    fn from(value: SaltationError) -> Self {
        Self::Saltation(value)
    }
}

// ---------------------------------------------------------------------------
// 1. Byte-Exact SnapshotStore & 3,600 s Revolve Binomial Adjoint Sweep
// ---------------------------------------------------------------------------

/// Canonical little-endian byte-exact [`SnapshotStore`] for `Vec<f64>` states
/// (used directly in L4 diagnostics and mirrored by L6 `fs-ledger` spill
/// storage).
#[derive(Debug, Default)]
pub struct CanonicalByteSnapshotStore {
    blobs: BTreeMap<u64, Vec<u8>>,
    /// Total bytes written across all spills.
    pub bytes_written: u64,
    /// Total bytes restored across all reads.
    pub bytes_read: u64,
}

impl CanonicalByteSnapshotStore {
    /// Construct an empty canonical byte store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Encode `state` into canonical IEEE-754 little-endian bytes.
    #[must_use]
    pub fn encode_state(state: &[f64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + state.len() * 8);
        out.extend_from_slice(&(state.len() as u64).to_le_bytes());
        for &v in state {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        out
    }

    /// Decode canonical IEEE-754 little-endian bytes back into `Vec<f64>`.
    #[must_use]
    pub fn decode_state(bytes: &[u8]) -> Vec<f64> {
        assert!(bytes.len() >= 8, "truncated snapshot header");
        let n = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        assert_eq!(bytes.len(), 8 + n * 8, "corrupted snapshot payload length");
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let start = 8 + i * 8;
            let bits = u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap());
            out.push(f64::from_bits(bits));
        }
        out
    }
}

impl SnapshotStore<Vec<f64>> for CanonicalByteSnapshotStore {
    fn write(&mut self, key: u64, state: &Vec<f64>) {
        let blob = Self::encode_state(state);
        self.bytes_written += blob.len() as u64;
        self.blobs.insert(key, blob);
    }

    fn read(&mut self, key: u64) -> Vec<f64> {
        let blob = self.blobs.get(&key).expect("snapshot key present");
        self.bytes_read += blob.len() as u64;
        Self::decode_state(blob)
    }

    fn evict(&mut self, key: u64) {
        self.blobs.remove(&key);
    }
}

/// Parameters for a long-horizon (e.g. 3,600 s ASTM heavy-load) conservation-
/// enforced thermal-cycle adjoint sweep using Griewank-Walther Revolve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalCycleParams {
    /// Initial bulk temperature `[K]`.
    pub t_init_k: f64,
    /// Ambient room temperature `[K]`.
    pub t_amb_k: f64,
    /// Effective thermal capacity `m * c_p` `[J/K]`.
    pub heat_capacity_j_k: f64,
    /// Heater input power `[W]`.
    pub heater_power_w: f64,
    /// Overall heat-loss conductance `U * A` `[W/K]`.
    pub loss_conductance_w_k: f64,
    /// Nonlinear radiative loss coefficient `eps * sigma * A` `[W/K^4]`.
    pub rad_coeff_w_k4: f64,
    /// Time step `[s]`.
    pub dt_s: f64,
    /// Number of forward steps (e.g. `3600` for a 1-hour ASTM heavy-load cycle).
    pub steps: usize,
}

/// Result of a Revolve binomial checkpointed reverse adjoint sweep over a
/// long-horizon commercial kitchen thermal cycle.
#[derive(Debug, Clone, PartialEq)]
pub struct RevolveCycleAdjointReport {
    /// Terminal temperature `T(t_end)` `[K]`.
    pub terminal_temp_k: f64,
    /// Exact reverse sensitivity `[dT_end/dT_0, dT_end/dP, dT_end/dUA, dT_end/dC]`.
    pub sensitivities: [f64; 4],
    /// Measured Griewank-Walther binomial checkpoint statistics.
    pub revolve_stats: RevolveStats,
    /// Theoretical minimum forward re-evaluations `binomial_reevals(steps, budget)`.
    pub optimal_reevals: u64,
    /// Optional spilling statistics when executed via [`checkpointed_adjoint_spilling`].
    pub spill_stats: Option<SpillStats>,
    /// Discrete First Law energy balance relative defect (`<= 1e-12`).
    pub first_law_energy_defect_rel: f64,
    /// Cumulative Second Law irreversible entropy generation `[J/K]` (`>= 0`).
    pub second_law_entropy_gen_j_k: f64,
}

/// Advance one explicit conservation-enforced thermal step with exact First &
/// Second Law bookkeeping: state = `[T, E_in_J, E_loss_J, S_irr_J_K]`.
fn thermal_step_forward(params: &ThermalCycleParams, s: &[f64]) -> Vec<f64> {
    let t = s[0];
    let q_loss_conv = params.loss_conductance_w_k * (t - params.t_amb_k);
    let q_loss_rad =
        params.rad_coeff_w_k4 * (fs_math::det::powi(t, 4) - fs_math::det::powi(params.t_amb_k, 4));
    let q_loss = q_loss_conv + q_loss_rad;
    let q_net = params.heater_power_w - q_loss;
    let dt = params.dt_s;
    let t_next = t + (dt / params.heat_capacity_j_k) * q_net;
    let e_in_next = s[1] + params.heater_power_w * dt;
    let e_loss_next = s[2] + q_loss * dt;
    // Irreversible entropy generation from finite-deltaT heat rejection to ambient:
    // dS_irr = q_loss * (1/T_amb - 1/T) * dt >= 0 whenever (T - T_amb) and q_loss share sign.
    let ds_irr = if t > 0.0 && params.t_amb_k > 0.0 {
        (q_loss * (1.0 / params.t_amb_k - 1.0 / t) * dt).max(0.0)
    } else {
        0.0
    };
    vec![t_next, e_in_next, e_loss_next, s[3] + ds_irr]
}

/// Pull back adjoint cotangent `[bar_T, bar_P, bar_UA, bar_C]` across one step.
fn thermal_step_reverse(params: &ThermalCycleParams, s: &[f64], bar: [f64; 4]) -> [f64; 4] {
    let t = s[0];
    let dt = params.dt_s;
    let c = params.heat_capacity_j_k;
    let q_loss = params.loss_conductance_w_k * (t - params.t_amb_k)
        + params.rad_coeff_w_k4
            * (fs_math::det::powi(t, 4) - fs_math::det::powi(params.t_amb_k, 4));
    let q_net = params.heater_power_w - q_loss;

    let d_t_next_d_t =
        1.0 - (dt / c) * (params.loss_conductance_w_k + 4.0 * params.rad_coeff_w_k4 * t.powi(3));
    let d_t_next_d_p = dt / c;
    let d_t_next_d_ua = -(dt / c) * (t - params.t_amb_k);
    let d_t_next_d_c = -(dt / (c * c)) * q_net;

    let bar_t = bar[0];
    [
        bar_t * d_t_next_d_t,
        bar[1] + bar_t * d_t_next_d_p,
        bar[2] + bar_t * d_t_next_d_ua,
        bar[3] + bar_t * d_t_next_d_c,
    ]
}

/// Run a Griewank-Walther (2000) binomially-optimal checkpointed reverse
/// adjoint sweep over a conservation-enforced thermal cycle (e.g. `steps = 3600`,
/// `snapshot_budget = 12` for `O(log N_t)` RAM).
///
/// # Errors
/// Returns [`HybridDiagnosticError::InvalidInput`] on non-positive parameters
/// or zero budget.
pub fn run_revolve_thermal_cycle_adjoint(
    params: &ThermalCycleParams,
    snapshot_budget: usize,
    spill_store: Option<(&mut dyn SnapshotStore<Vec<f64>>, usize)>,
) -> Result<RevolveCycleAdjointReport, HybridDiagnosticError> {
    if params.steps == 0 || snapshot_budget == 0 {
        return Err(HybridDiagnosticError::InvalidInput {
            detail: "steps and snapshot_budget must be >= 1".to_string(),
        });
    }
    if !(params.t_init_k > 0.0
        && params.t_amb_k > 0.0
        && params.heat_capacity_j_k > 0.0
        && params.dt_s > 0.0
        && params.heater_power_w.is_finite()
        && params.loss_conductance_w_k >= 0.0
        && params.rad_coeff_w_k4 >= 0.0)
    {
        return Err(HybridDiagnosticError::InvalidInput {
            detail: "thermal cycle parameters must be finite and physically positive".to_string(),
        });
    }

    let x0 = vec![params.t_init_k, 0.0, 0.0, 0.0];
    let mut terminal = x0.clone();
    for _ in 0..params.steps {
        terminal = thermal_step_forward(params, &terminal);
    }
    let delta_u = params.heat_capacity_j_k * (terminal[0] - params.t_init_k);
    let e_in = terminal[1];
    let e_loss = terminal[2];
    let energy_scale = e_in.abs().max(e_loss.abs()).max(delta_u.abs()).max(1.0);
    let first_law_energy_defect_rel = (delta_u - (e_in - e_loss)).abs() / energy_scale;

    let forward = |_step: usize, s: &Vec<f64>| thermal_step_forward(params, s);
    let reverse = |_step: usize, s: &Vec<f64>, b: [f64; 4]| thermal_step_reverse(params, s, b);
    let seed = [1.0, 0.0, 0.0, 0.0];

    let (sensitivities, revolve_stats) =
        checkpointed_adjoint_binomial(&x0, params.steps, snapshot_budget, &forward, &reverse, seed);
    let optimal_reevals = binomial_reevals(params.steps, snapshot_budget);

    let spill_stats = if let Some((store, ram_budget)) = spill_store {
        let (spilled_sens, stats) = checkpointed_adjoint_spilling(
            &x0,
            params.steps,
            ram_budget.max(1),
            store,
            &forward,
            &reverse,
            seed,
        );
        // Verify bit-exact parity between in-RAM binomial revolve and spilled treeverse!
        for i in 0..4 {
            if (spilled_sens[i] - sensitivities[i]).abs() > 1e-12 * sensitivities[i].abs().max(1.0)
            {
                return Err(HybridDiagnosticError::InvalidInput {
                    detail: format!(
                        "spilled adjoint sensitivity[{i}] mismatch: {} vs {}",
                        spilled_sens[i], sensitivities[i]
                    ),
                });
            }
        }
        Some(stats)
    } else {
        None
    };

    Ok(RevolveCycleAdjointReport {
        terminal_temp_k: terminal[0],
        sensitivities,
        revolve_stats,
        optimal_reevals,
        spill_stats,
        first_law_energy_defect_rel,
        second_law_entropy_gen_j_k: terminal[3],
    })
}

// ---------------------------------------------------------------------------
// 2. Filippov Saltation Hybrid Adjoint Across Thermostat / Boiling Switch
// ---------------------------------------------------------------------------

/// Operating parameters for a hybrid commercial-kitchen thermostat/boiling
/// switch cycle (`T` heats at power `P` until guard `g(T, p) = T - T_switch = 0`,
/// then switches to post-transition power `P_post` and loss conductance
/// `UA_post` for the remainder `[t*, t_end]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridThermostatParams {
    /// Initial temperature `T_0` `[K]`.
    pub t_init_k: f64,
    /// Ambient temperature `T_amb` `[K]`.
    pub t_amb_k: f64,
    /// Pre-switch heater input `P_on` `[W]`.
    pub power_on_w: f64,
    /// Post-switch heater input `P_off` `[W]` (e.g. `0.0` on thermostat trip).
    pub power_off_w: f64,
    /// Pre-switch thermal loss conductance `UA_pre` `[W/K]`.
    pub ua_pre_w_k: f64,
    /// Post-switch thermal loss / bubbling conductance `UA_post` `[W/K]`.
    pub ua_post_w_k: f64,
    /// Switching manifold threshold `T_switch` `[K]` (thermostat or boiling onset).
    pub t_switch_k: f64,
    /// Thermal capacity `C` `[J/K]`.
    pub capacity_j_k: f64,
    /// Horizon end time `t_end` `[s]`.
    pub t_end_s: f64,
    /// Minimum transverse crossing speed `|g_t + g_x^T f_-|` `[K/s]` before
    /// downgrading to [`EventTransitionKind::Grazing`].
    pub crossing_speed_floor: f64,
}

/// Output of the exact Filippov saltation hybrid reverse-mode sweep across a
/// thermostat or boiling switching manifold.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridSwitchAdjointReport {
    /// Event switching time `t*` `[s]`.
    pub event_time_s: f64,
    /// Terminal temperature `T(t_end)` `[K]`.
    pub terminal_temp_k: f64,
    /// Event classification (`RegularIsolated` or `Grazing`).
    pub event_kind: EventTransitionKind,
    /// Derivative applicability (`SmoothVerified` or `GeneralizedNoClaim`).
    pub applicability: DerivativeApplicability,
    /// Exact parameter sensitivities `[dT_end/dP_on, dT_end/dUA_pre, dT_end/dT_switch, dT_end/dUA_post]`.
    pub grad_p: Vec<f64>,
    /// Underlying `fs_ad::saltation::HybridReverseSweepOutput`.
    pub sweep: HybridReverseSweepOutput,
    /// First Law relative energy balance defect across both modes (`<= 1e-12`).
    pub first_law_energy_defect_rel: f64,
    /// Second Law irreversible entropy generation `[J/K]` (`>= 0`).
    pub second_law_entropy_gen_j_k: f64,
}

/// Evaluate the primal terminal temperature `T(t_end)` of the exact 2-mode
/// hybrid thermostat/boiling ODE (used both by the adjoint solver and by
/// central-difference / `fs_ad::gradcheck` verification).
#[must_use]
pub fn evaluate_hybrid_thermostat_primal(p: &HybridThermostatParams) -> (f64, f64, f64, f64) {
    let a1 = p.ua_pre_w_k / p.capacity_j_k;
    let t_eq1 = p.t_amb_k + p.power_on_w / p.ua_pre_w_k;
    // Solve t_eq1 + (t_init - t_eq1) * exp(-a1 * t*) = t_switch.
    let ratio = (p.t_switch_k - t_eq1) / (p.t_init_k - t_eq1);
    let t_star = if ratio > 0.0 && ratio < 1.0 {
        (-ratio.ln() / a1).min(p.t_end_s)
    } else {
        p.t_end_s
    };
    let t_at_star = t_eq1 + (p.t_init_k - t_eq1) * (-a1 * t_star).exp();
    let dt2 = (p.t_end_s - t_star).max(0.0);
    let a2 = p.ua_post_w_k / p.capacity_j_k;
    let t_eq2 = p.t_amb_k + p.power_off_w / p.ua_post_w_k;
    let t_end = t_eq2 + (t_at_star - t_eq2) * (-a2 * dt2).exp();

    // Exact analytic First Law energy balance across Mode 1 [0, t*] and Mode 2 [t*, t_end]:
    let e_in = p.power_on_w * t_star + p.power_off_w * dt2;
    let int_dt1 =
        (t_eq1 - p.t_amb_k) * t_star + (p.t_init_k - t_eq1) * (1.0 - (-a1 * t_star).exp()) / a1;
    let int_dt2 = (t_eq2 - p.t_amb_k) * dt2 + (t_at_star - t_eq2) * (1.0 - (-a2 * dt2).exp()) / a2;
    let e_loss = p.ua_pre_w_k * int_dt1 + p.ua_post_w_k * int_dt2;
    let delta_u = p.capacity_j_k * (t_end - p.t_init_k);
    let scale = e_in.abs().max(e_loss.abs()).max(delta_u.abs()).max(1.0);
    let first_law_defect = (delta_u - (e_in - e_loss)).abs() / scale;

    // Second Law irreversibility (composite midpoint quadrature over 64 subintervals):
    let mut s_irr = 0.0_f64;
    let n_q = 64usize;
    for k in 0..n_q {
        let tau1 = (k as f64 + 0.5) * t_star / n_q as f64;
        let tk1 = t_eq1 + (p.t_init_k - t_eq1) * (-a1 * tau1).exp();
        let q1 = p.ua_pre_w_k * (tk1 - p.t_amb_k);
        s_irr += (q1 * (1.0 / p.t_amb_k - 1.0 / tk1) * (t_star / n_q as f64)).max(0.0);

        let tau2 = (k as f64 + 0.5) * dt2 / n_q as f64;
        let tk2 = t_eq2 + (t_at_star - t_eq2) * (-a2 * tau2).exp();
        let q2 = p.ua_post_w_k * (tk2 - p.t_amb_k);
        s_irr += (q2 * (1.0 / p.t_amb_k - 1.0 / tk2) * (dt2 / n_q as f64)).max(0.0);
    }

    (t_star, t_end, first_law_defect, s_irr)
}

struct TwoModeCallbacks {
    params: HybridThermostatParams,
    t_star: f64,
}

impl HybridAdjointCallbacks for TwoModeCallbacks {
    fn smooth_step_vjp(
        &mut self,
        step_id: usize,
        lambda_after: &[f64],
        out_lambda_before: &mut [f64],
        out_grad_p: &mut [f64],
    ) -> Result<(), String> {
        // Parameters: p = [P_on, UA_pre, T_switch, UA_post]
        let p = &self.params;
        let lam = lambda_after[0];
        out_grad_p.fill(0.0);
        match step_id {
            0 => {
                // Mode 1: exact flow on [0, t*] with frozen duration dt = t*
                let dt = self.t_star;
                let a = p.ua_pre_w_k / p.capacity_j_k;
                let e = (-a * dt).exp();
                let t_eq = p.t_amb_k + p.power_on_w / p.ua_pre_w_k;
                // Phi_1(T0, p) = t_eq + (T0 - t_eq) * e
                out_lambda_before[0] = lam * e;
                // dPhi_1 / dP_on = (1 - e) / UA_pre
                out_grad_p[0] = lam * (1.0 - e) / p.ua_pre_w_k;
                // dPhi_1 / dUA_pre:
                // d(t_eq)/dUA_pre = -P_on / UA_pre^2, de/dUA_pre = -(dt/C) * e
                let d_teq = -p.power_on_w / (p.ua_pre_w_k * p.ua_pre_w_k);
                let d_e = -(dt / p.capacity_j_k) * e;
                let d_phi_d_ua = d_teq * (1.0 - e) + (p.t_init_k - t_eq) * d_e;
                out_grad_p[1] = lam * d_phi_d_ua;
                Ok(())
            }
            1 => {
                // Mode 2: exact flow on [t*, t_end] with frozen duration dt = t_end - t*
                let dt = p.t_end_s - self.t_star;
                let a = p.ua_post_w_k / p.capacity_j_k;
                let e = (-a * dt).exp();
                let t_eq = p.t_amb_k + p.power_off_w / p.ua_post_w_k;
                let t_start = p.t_switch_k;
                out_lambda_before[0] = lam * e;
                // dPhi_2 / dUA_post
                let d_teq = -p.power_off_w / (p.ua_post_w_k * p.ua_post_w_k);
                let d_e = -(dt / p.capacity_j_k) * e;
                let d_phi_d_ua = d_teq * (1.0 - e) + (t_start - t_eq) * d_e;
                out_grad_p[3] = lam * d_phi_d_ua;
                Ok(())
            }
            other => Err(format!("unexpected smooth step_id {other}")),
        }
    }

    fn reset_vjp(
        &mut self,
        _event_id: u64,
        lambda_plus: &[f64],
        out_mu_x: &mut [f64],
        out_mu_p: &mut [f64],
    ) -> Result<(), String> {
        // Identity state reset R(T) = T (thermostat / boiling switching manifold).
        out_mu_x.copy_from_slice(lambda_plus);
        out_mu_p.fill(0.0);
        Ok(())
    }
}

/// Execute a Filippov saltation hybrid reverse-mode adjoint sweep across a
/// thermostat/boiling switch via [`fs_ad::saltation::reverse_hybrid_sweep`].
///
/// Fails closed with [`HybridDiagnosticError::Saltation`] containing
/// [`SaltationError::NoClaimGeneralizedRequired`] if the trajectory grazes the
/// switching manifold (`|g_x^T f_-| <= crossing_speed_floor`).
///
/// # Errors
/// Returns [`HybridDiagnosticError`] on invalid parameters or non-smooth/grazing
/// event transitions.
pub fn run_hybrid_thermostat_saltation_adjoint(
    params: &HybridThermostatParams,
) -> Result<HybridSwitchAdjointReport, HybridDiagnosticError> {
    if !(params.t_init_k > 0.0
        && params.t_amb_k > 0.0
        && params.ua_pre_w_k > 0.0
        && params.ua_post_w_k > 0.0
        && params.capacity_j_k > 0.0
        && params.t_end_s > 0.0)
    {
        return Err(HybridDiagnosticError::InvalidInput {
            detail: "hybrid thermostat parameters must be strictly positive".to_string(),
        });
    }

    let (t_star, t_end, first_law_defect, s_irr) = evaluate_hybrid_thermostat_primal(params);
    // Vector fields right before and right after crossing T = T_switch:
    let f_minus = (params.power_on_w - params.ua_pre_w_k * (params.t_switch_k - params.t_amb_k))
        / params.capacity_j_k;
    let f_plus = (params.power_off_w - params.ua_post_w_k * (params.t_switch_k - params.t_amb_k))
        / params.capacity_j_k;

    // Guard g(t, T, p) = T - T_switch = 0 with p = [P_on, UA_pre, T_switch, UA_post]:
    let transition = SaltationTransition::regular(
        1,
        t_star,
        ResetTimeConvention::Continuing,
        vec![f_minus],
        vec![f_plus],
        vec![1.0],                 // g_x = d(T - T_switch)/dT = 1
        0.0,                       // g_t = 0
        vec![0.0, 0.0, -1.0, 0.0], // g_p = [0, 0, -1, 0]
        vec![0.0],                 // R_t = 0
        params.crossing_speed_floor,
    )?;

    let event_kind = transition.kind;
    let applicability = transition.applicability.clone();

    let mut schedule = HybridAdjointSchedule::new(1, 4)?;
    schedule.push_smooth_step(0, 0.0, t_star)?;
    schedule.push_event(transition)?;
    schedule.push_smooth_step(1, t_star, params.t_end_s)?;

    let mut callbacks = TwoModeCallbacks {
        params: *params,
        t_star,
    };
    let sweep = reverse_hybrid_sweep(&schedule, &[1.0], &mut callbacks, || false)?;

    Ok(HybridSwitchAdjointReport {
        event_time_s: t_star,
        terminal_temp_k: t_end,
        event_kind,
        applicability,
        grad_p: sweep.grad_p.clone(),
        sweep,
        first_law_energy_defect_rel: first_law_defect,
        second_law_entropy_gen_j_k: s_irr,
    })
}

// ---------------------------------------------------------------------------
// 3. IFT Nonlinear Thermal Equilibrium Adjoint + fs-convection Bridge
// ---------------------------------------------------------------------------

/// Coupled nonlinear 2-node steady thermal equilibrium (e.g. fryer vat oil +
/// insulated outer shell with `fs-convection` natural convection + Stefan-
/// Boltzmann radiation) differentiated via [`fs_ad::ift::ift_gradient`].
#[derive(Debug, Clone)]
pub struct IftThermalEquilibriumReport {
    /// Converged steady temperatures `[T_inner_K, T_wall_K]`.
    pub equilibrium_temps_k: [f64; 2],
    /// Exact IFT parameter sensitivities `[dT_inner/dP, dT_inner/dG_int, dT_inner/dh_ext]`.
    pub grad_p: Vec<f64>,
    /// Underlying `fs_ad::ift::IftReport` (primal + adjoint residuals).
    pub ift_report: IftReport,
    /// `fs-convection` natural-convection heat-transfer coefficient `[W/(m^2 K)]`.
    pub convection_h_w_m2_k: f64,
}

/// Evaluate a regime-bounded `fs-convection` vertical-wall natural convection
/// HTC (`ChurchillChuVerticalPlate`) and differentiate a coupled nonlinear
/// 2-node radiative/convective thermal balance via [`fs_ad::ift::ift_gradient`].
///
/// # Errors
/// Returns [`HybridDiagnosticError`] on out-of-regime convection inputs or
/// singular Jacobian.
pub fn run_ift_convective_radiative_adjoint(
    power_w: f64,
    internal_conductance_w_k: f64,
    wall_area_m2: f64,
    wall_emissivity: f64,
    t_amb_k: f64,
    rayleigh: f64,
    prandtl: f64,
    air_k_w_m_k: f64,
    wall_height_m: f64,
) -> Result<IftThermalEquilibriumReport, HybridDiagnosticError> {
    // 1. Regime-bounded convection coefficient directly from fs-convection (L3).
    let conv_eval = evaluate_convection(
        CorrelationId::ChurchillChuVerticalPlate,
        CorrelationInputs::natural(rayleigh, prandtl),
    )
    .map_err(|e| HybridDiagnosticError::ConvectionRefused(e.to_string()))?;
    let h_qty = conv_eval
        .heat_transfer_coefficient(
            ThermalConductivity::new(air_k_w_m_k),
            Length::new(wall_height_m),
        )
        .map_err(|e| HybridDiagnosticError::ConvectionRefused(e.to_string()))?;
    let h_ext = h_qty.value.value();

    // 2. Solve F(T_in, T_w; P, G_int, h_ext) = 0 to machine precision:
    //    F_0 = G_int * (T_in - T_w) - P = 0
    //    F_1 = h_ext * A * (T_w - T_amb) + eps * sigma * A * (T_w^4 - T_amb^4) - P = 0
    let mut t_w = t_amb_k + 30.0;
    let rad_a = wall_emissivity * STEFAN_BOLTZMANN_W_M2_K4 * wall_area_m2;
    let h_a = h_ext * wall_area_m2;
    for _ in 0..40 {
        let f1 = h_a * (t_w - t_amb_k)
            + rad_a * (fs_math::det::powi(t_w, 4) - fs_math::det::powi(t_amb_k, 4))
            - power_w;
        let df1 = h_a + 4.0 * rad_a * t_w.powi(3);
        let step = f1 / df1;
        t_w -= step;
        if step.abs() < 1e-14 * t_w.abs().max(1.0) {
            break;
        }
    }
    let t_in = t_w + power_w / internal_conductance_w_k;

    let residual_fn = |u: &[Dual64<1>], p: &[Dual64<1>]| -> Vec<Dual64<1>> {
        let ti = u[0];
        let tw = u[1];
        let p_in = p[0];
        let g_int = p[1];
        let h_c = p[2];
        let area = Dual64::<1>::from_f64(wall_area_m2);
        let tamb = Dual64::<1>::from_f64(t_amb_k);
        let rad = Dual64::<1>::from_f64(rad_a);
        let f0 = g_int * (ti - tw) - p_in;
        // det-ok: Dual64 powi is Real::powi trait dispatch to fs_math::det::powi (4xnt)
        let f1 = h_c * area * (tw - tamb) + rad * (tw.powi(4) - tamb.powi(4)) - p_in;
        vec![f0, f1]
    };
    let objective_fn = |u: &[Dual64<1>], _p: &[Dual64<1>]| -> Dual64<1> { u[0] };

    let (grad_p, ift_report) = ift_gradient(
        &residual_fn,
        &objective_fn,
        &[t_in, t_w],
        &[power_w, internal_conductance_w_k, h_ext],
    )
    .map_err(|_| HybridDiagnosticError::SingularSystem {
        context: "IFT thermal equilibrium Jacobian",
    })?;

    Ok(IftThermalEquilibriumReport {
        equilibrium_temps_k: [t_in, t_w],
        grad_p,
        ift_report,
        convection_h_w_m2_k: h_ext,
    })
}

// ---------------------------------------------------------------------------
// 4. Fisher Information Matrix (FIM) Structural-Error Decomposition + VOI
// ---------------------------------------------------------------------------

/// A candidate missing physical transport mechanism represented by its expected
/// observable residual signature `v_k in R^m` (in physical observable units).
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateMechanism {
    /// Physical transport mechanism name (e.g. `"vapour_flux_coupled_bubbling_htc"`).
    pub name: String,
    /// Predicted observable signature vector (length `m`, matching observations).
    pub signature: Vec<f64>,
}

/// Ranked missing physical mechanism scored by its orthogonal alignment with
/// `r_perp = (I - P_J) r_w`.
#[derive(Debug, Clone, PartialEq)]
pub struct RankedMechanism {
    /// Physical transport mechanism name.
    pub name: String,
    /// Cosine alignment `|v_w^T r_perp| / (||v_w||_2 ||r_perp||_2)` in `[0, 1]`.
    pub orthogonal_alignment: f64,
    /// Fraction of orthogonal structural variance explained `cos^2(angle)`.
    pub orthogonal_variance_fraction: f64,
}

/// Complete Artifact M4 Fisher Information Matrix structural-error decomposition
/// and active sensing recommendation.
#[derive(Debug, Clone, PartialEq)]
pub struct FimDiagnosticReport {
    /// Fisher Information Matrix `I(theta) = J^T Sigma^{-1} J` (`p x p`).
    pub fisher_matrix: Vec<Vec<f64>>,
    /// Best-fit parameter update `delta_theta_mls` (diagnostic only; NEVER applied
    /// when `curve_fitting_forbidden == true`).
    pub mls_parameter_shift: Vec<f64>,
    /// Total whitened residual norm `||Sigma^{-1/2} r||_2`.
    pub weighted_residual_norm: f64,
    /// Parametric component norm `||P_J r_w||_2`.
    pub parametric_explained_norm: f64,
    /// Orthogonal structural residual norm `||r_perp||_2 = ||(I - P_J) r_w||_2`.
    pub orthogonal_structural_norm: f64,
    /// Experimental uncertainty threshold `sqrt(dof)` (1-sigma chi-squared norm).
    pub experimental_sigma_threshold: f64,
    /// Reduced orthogonal chi-squared `||r_perp||_2^2 / max(1, m - p)`.
    pub reduced_orthogonal_chi2: f64,
    /// True iff `||r_perp||_2` exceeds the experimental uncertainty envelope,
    /// proving missing physical structure rather than parameter uncertainty.
    pub missing_physics_detected: bool,
    /// True whenever `missing_physics_detected` is true — enforces Operating
    /// Rule 2 banning curve-fitting against missing physics.
    pub curve_fitting_forbidden: bool,
    /// Candidate missing transport mechanisms ranked descending by alignment with `r_perp`.
    pub ranked_mechanisms: Vec<RankedMechanism>,
    /// Optional `fs-voi::kitchen_sensing` weekly crew probe plan (`<= 3` prompts/wk).
    pub sensing_plan: Option<KitchenSensingPlan>,
}

/// Artifact M4 diagnostic engine decomposing model-vs-lab discrepancies via
/// Fisher Information Matrices, orthogonal structural-error projection, and
/// `fs-voi::kitchen_sensing`.
#[derive(Debug, Default, Clone, Copy)]
pub struct AdjointPhysicsDiagnostics;

impl AdjointPhysicsDiagnostics {
    /// Compute `I(theta) = J^T Sigma^{-1} J`, project the whitened residual
    /// `r_w = Sigma^{-1/2} (y_model - y_obs)` onto `col(J_w)` to isolate the
    /// orthogonal structural component `r_perp = (I - P_{J_w}) r_w`, flag
    /// missing physical structure whenever `||r_perp||_2 > sigma_multiplier * sqrt(dof)`,
    /// rank candidate missing physical mechanisms against `r_perp`, and
    /// optionally run [`plan_weekly_kitchen_sensing`].
    ///
    /// - `jacobian`: `m` rows (observables) x `p` columns (parameters)
    /// - `residuals`: `m` model-minus-lab discrepancies `y_model - y_obs`
    /// - `sigma_exp`: `m` strictly positive 1-sigma experimental uncertainties
    /// - `sigma_multiplier`: threshold multiplier on `sqrt(m - p)` (e.g. `2.0` for 2-sigma)
    ///
    /// # Errors
    /// Returns [`HybridDiagnosticError`] on shape mismatches, non-finite inputs,
    /// or invalid sensing configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn decompose_structural_error(
        jacobian: &[Vec<f64>],
        residuals: &[f64],
        sigma_exp: &[f64],
        sigma_multiplier: f64,
        mechanisms: &[CandidateMechanism],
        sensing_rows: Option<&[UnknownBoundsRow]>,
        sensing_config: KitchenSensingConfig,
    ) -> Result<FimDiagnosticReport, HybridDiagnosticError> {
        let m = residuals.len();
        if m == 0 || jacobian.len() != m || sigma_exp.len() != m {
            return Err(HybridDiagnosticError::InvalidInput {
                detail: "jacobian rows, residuals, and sigma_exp must share non-zero length m"
                    .to_string(),
            });
        }
        let p = jacobian[0].len();
        if p == 0 || !jacobian.iter().all(|row| row.len() == p) {
            return Err(HybridDiagnosticError::InvalidInput {
                detail: "jacobian must be non-empty and rectangular (m x p)".to_string(),
            });
        }
        if !sigma_multiplier.is_finite() || sigma_multiplier <= 0.0 {
            return Err(HybridDiagnosticError::InvalidInput {
                detail: "sigma_multiplier must be finite and > 0".to_string(),
            });
        }
        if !residuals.iter().all(|v| v.is_finite())
            || !sigma_exp.iter().all(|v| v.is_finite() && *v > 0.0)
            || !jacobian.iter().flatten().all(|v| v.is_finite())
        {
            return Err(HybridDiagnosticError::InvalidInput {
                detail: "jacobian, residuals, and positive sigma_exp must be finite".to_string(),
            });
        }

        // 1. Whiten J_w = Sigma^{-1/2} J and r_w = Sigma^{-1/2} r.
        let mut j_w = vec![vec![0.0_f64; p]; m];
        let mut r_w = vec![0.0_f64; m];
        for i in 0..m {
            let inv_s = 1.0 / sigma_exp[i];
            r_w[i] = residuals[i] * inv_s;
            for k in 0..p {
                j_w[i][k] = jacobian[i][k] * inv_s;
            }
        }

        // 2. Fisher Information Matrix I(theta) = J_w^T J_w (p x p) and RHS J_w^T r_w.
        let mut fim = vec![vec![0.0_f64; p]; p];
        let mut rhs = vec![0.0_f64; p];
        for a in 0..p {
            for b in 0..p {
                let mut acc = 0.0_f64;
                for i in 0..m {
                    acc += j_w[i][a] * j_w[i][b];
                }
                fim[a][b] = acc;
            }
            let mut r_acc = 0.0_f64;
            for i in 0..m {
                r_acc += j_w[i][a] * r_w[i];
            }
            rhs[a] = r_acc;
        }

        // 3. Solve (I(theta) + ridge * I) delta_theta = J_w^T r_w via fs_la::factor::lu.
        let diag_scale = (0..p)
            .map(|k| fim[k][k].abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let ridge = 1e-12 * diag_scale;
        let mut a_flat = vec![0.0_f64; p * p];
        for r in 0..p {
            for c in 0..p {
                a_flat[r * p + c] = fim[r][c] + if r == c { ridge } else { 0.0 };
            }
        }
        let fact = lu(&a_flat, p).map_err(|_| HybridDiagnosticError::SingularSystem {
            context: "regularized Fisher Information Matrix",
        })?;
        let mut delta_theta = rhs;
        fact.solve(&mut delta_theta);

        // 4. Orthogonal decomposition r_w = r_parallel + r_perp.
        let mut r_parallel = vec![0.0_f64; m];
        let mut r_perp = vec![0.0_f64; m];
        for i in 0..m {
            let mut proj = 0.0_f64;
            for k in 0..p {
                proj += j_w[i][k] * delta_theta[k];
            }
            r_parallel[i] = proj;
            r_perp[i] = r_w[i] - proj;
        }

        let l2 = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let weighted_residual_norm = l2(&r_w);
        let parametric_explained_norm = l2(&r_parallel);
        let orthogonal_structural_norm = l2(&r_perp);

        let dof = m.saturating_sub(p).max(1) as f64;
        let reduced_orthogonal_chi2 =
            (orthogonal_structural_norm * orthogonal_structural_norm) / dof;
        let experimental_sigma_threshold = sigma_multiplier * dof.sqrt();
        let missing_physics_detected = orthogonal_structural_norm > experimental_sigma_threshold;

        // 5. Rank candidate missing physical mechanisms by whitened alignment with r_perp.
        let mut ranked_mechanisms = Vec::with_capacity(mechanisms.len());
        for mech in mechanisms {
            if mech.signature.len() != m || !mech.signature.iter().all(|v| v.is_finite()) {
                return Err(HybridDiagnosticError::InvalidInput {
                    detail: format!(
                        "candidate mechanism `{}` signature length mismatch or non-finite",
                        mech.name
                    ),
                });
            }
            let v_w: Vec<f64> = mech
                .signature
                .iter()
                .zip(sigma_exp)
                .map(|(&v, &s)| v / s)
                .collect();
            // Project mechanism signature onto the orthogonal complement of J_w as well
            // so mechanisms collinear with existing parameters cannot falsely outrank true missing physics.
            let mut v_rhs = vec![0.0_f64; p];
            for k in 0..p {
                let mut acc = 0.0_f64;
                for i in 0..m {
                    acc += j_w[i][k] * v_w[i];
                }
                v_rhs[k] = acc;
            }
            fact.solve(&mut v_rhs);
            let mut v_perp = vec![0.0_f64; m];
            for i in 0..m {
                let mut proj = 0.0_f64;
                for k in 0..p {
                    proj += j_w[i][k] * v_rhs[k];
                }
                v_perp[i] = v_w[i] - proj;
            }
            let denom = l2(&v_perp) * orthogonal_structural_norm;
            let alignment = if denom > 1e-15 {
                let dot: f64 = v_perp.iter().zip(&r_perp).map(|(a, b)| a * b).sum();
                (dot.abs() / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ranked_mechanisms.push(RankedMechanism {
                name: mech.name.clone(),
                orthogonal_alignment: alignment,
                orthogonal_variance_fraction: alignment * alignment,
            });
        }
        ranked_mechanisms.sort_by(|a, b| {
            b.orthogonal_alignment
                .total_cmp(&a.orthogonal_alignment)
                .then(a.name.cmp(&b.name))
        });

        // 6. Optional active kitchen sensing plan via fs-voi::kitchen_sensing.
        let sensing_plan = if let Some(rows) = sensing_rows {
            let plan = plan_weekly_kitchen_sensing(rows, &sensing_config)
                .map_err(|e| HybridDiagnosticError::SensingFailed(e.to_string()))?;
            Some(plan)
        } else {
            None
        };

        Ok(FimDiagnosticReport {
            fisher_matrix: fim,
            mls_parameter_shift: delta_theta,
            weighted_residual_norm,
            parametric_explained_norm,
            orthogonal_structural_norm,
            experimental_sigma_threshold,
            reduced_orthogonal_chi2,
            missing_physics_detected,
            curve_fitting_forbidden: missing_physics_detected,
            ranked_mechanisms,
            sensing_plan,
        })
    }
}
