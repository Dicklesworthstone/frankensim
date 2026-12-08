//! Contiguous Structure-of-Arrays (SoA) harmonic modal bank [`Component`].
//!
//! [`ModalBank`] integrates `M` uncoupled modal oscillators `(m_k, k_k, c_k)`
//! coupled to `P` effort-input power ports `p0, p1, ...` through a constant
//! row-major participation matrix `phi` (`P x M`, stored contiguously per port
//! so each mode sweep streams flat `f64` slices for auto-vectorization and zero
//! warm heap allocations).
//!
//! # Discrete equations (exact implicit midpoint)
//!
//! Under held port efforts `e_0, ..., e_{P-1}` over step `dt_s > 0`, mode `k`
//! receives generalized force `f_k = sum_p phi[p, k] * e_p` and advances by the
//! implicit midpoint rule:
//!
//! ```text
//! a_k      = 2 * m_k / dt_s + c_k + 0.5 * dt_s * k_k
//! v_mid_k  = (f_k + (2 * m_k / dt_s) * v0_k - k_k * q0_k) / a_k
//! v1_k     = 2 * v_mid_k - v0_k
//! q1_k     = q0_k + dt_s * v_mid_k
//! ```
//!
//! Each power port `p` returns its mean flow `u_p = sum_k phi[p, k] * v_mid_k`.
//! Because the step is the exact implicit midpoint rule, port flows satisfy
//! `EndOfStep::Midpoint` natively, and the discrete energy identity
//!
//! ```text
//! sum_k [0.5 * m_k * (v1_k^2 - v0_k^2) + 0.5 * k_k * (q1_k^2 - q0_k^2)]
//!   = dt_s * sum_p e_p * u_p - dt_s * sum_k c_k * v_mid_k^2
//! ```
//!
//! closes algebraically to machine rounding.
//!
//! When all `c_k == 0`, there is no `heat` port and the class is
//! [`Class::ExactLinear`], so the driver caches the block's full condensed LU
//! factors across constant-`dt_s` steps. When any `c_k > 0`, a final `heat`
//! port receives temperature `T > 0` [K] and emits `-D / dt_s` [W] with exact
//! entropy generation `D / T`; [`Component::output_input_mask`] and
//! [`Component::output_nonlinear_mask`] expose that power port flows are exact
//! linear functions of power port efforts and independent of `T`, enabling
//! `linear_core_cached` LU factor caching in [`crate::System`].
//!
//! No claim: mode parameters `(m_k, k_k, c_k)` and participation weights `phi`
//! are constant across steps (no geometric nonlinearity, mode-shape drift, or
//! temperature-dependent damping).

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::PortKind;
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt, StageResidual,
};

use super::{ElementError, heat, inputs_finite, positive, port};

/// Contiguous Structure-of-Arrays modal state `(q, v)` for [`ModalBank`].
#[derive(Debug, Clone, PartialEq)]
pub struct ModalBankState {
    /// Modal generalized displacements `q_k` (length = mode count `M`).
    pub displacement: Vec<f64>,
    /// Modal generalized velocities `v_k` (length = mode count `M`).
    pub velocity: Vec<f64>,
}

impl ModalBankState {
    /// Zero-initialized modal state for `mode_count` modes.
    #[must_use]
    pub fn zeros(mode_count: usize) -> Self {
        Self {
            displacement: vec![0.0; mode_count],
            velocity: vec![0.0; mode_count],
        }
    }

    /// Build a modal state from explicit displacement and velocity vectors.
    ///
    /// # Errors
    /// [`ElementError::Parameter`] if lengths differ or any entry is non-finite.
    pub fn new(displacement: Vec<f64>, velocity: Vec<f64>) -> Result<Self, ElementError> {
        if displacement.len() != velocity.len() {
            return Err(ElementError::Parameter {
                name: "modal_bank_state_len",
                value: velocity.len() as f64,
            });
        }
        for &q in &displacement {
            if !q.is_finite() {
                return Err(ElementError::Parameter {
                    name: "displacement",
                    value: q,
                });
            }
        }
        for &v in &velocity {
            if !v.is_finite() {
                return Err(ElementError::Parameter {
                    name: "velocity",
                    value: v,
                });
            }
        }
        Ok(Self {
            displacement,
            velocity,
        })
    }

    /// Number of modes held in this state.
    #[must_use]
    pub fn mode_count(&self) -> usize {
        self.displacement.len()
    }
}

/// Contiguous SoA harmonic modal bank Component (`M` modes, `P` effort-input
/// power ports `p0..p{P-1}`, plus optional `heat` port when any `damping > 0`).
#[derive(Debug, Clone)]
pub struct ModalBank {
    mode_count: usize,
    port_count: usize,
    has_heat: bool,
    all_free: bool,
    mass: Vec<f64>,
    /// Precomputed `0.5 * mass[k]` for auto-vectorized kinetic-energy sweeps.
    half_mass: Vec<f64>,
    /// Precomputed `participation[k] / mass[k]` for fast single-port free-mode steps.
    phi0_inv_mass: Vec<f64>,
    /// Precomputed `sum_k participation[k]^2 / mass[k]` for O(M) single-pass
    /// read-only residual evaluation on single-port free-mode banks.
    free_compliance_0: f64,
    stiffness: Vec<f64>,
    damping: Vec<f64>,
    /// Row-major `P x M` participation matrix: row `p` is `&participation[p * M..(p + 1) * M]`.
    participation: Vec<f64>,
    ports: Vec<PortSpec>,
}

impl ModalBank {
    /// Construct a modal bank with `M >= 1` modes and `P >= 1` attachment ports
    /// of domain `kind`.
    ///
    /// - `mass`: positive finite modal masses `m_k` (length `M`).
    /// - `stiffness`: non-negative finite modal stiffnesses `k_k` (length `M`).
    /// - `damping`: non-negative finite modal dampings `c_k` (length `M`).
    /// - `participation`: row-major `P x M` weights (`participation.len() == P * M`),
    ///   all finite. Row `p` maps effort `e_p` to generalized modal force
    ///   `phi[p, k] * e_p` and modal velocity `v_k` to port flow `phi[p, k] * v_k`.
    ///
    /// # Errors
    /// [`ElementError::Parameter`] when `mass` is empty, lengths do not match,
    /// `participation` is empty or not a multiple of `M`, any mass is `<= 0` or
    /// non-finite, any stiffness or damping is `< 0` or non-finite, or any
    /// participation weight is non-finite.
    pub fn new(
        kind: PortKind,
        mass: Vec<f64>,
        stiffness: Vec<f64>,
        damping: Vec<f64>,
        participation: Vec<f64>,
    ) -> Result<Self, ElementError> {
        let mode_count = mass.len();
        if mode_count == 0 {
            return Err(ElementError::Parameter {
                name: "mode_count",
                value: 0.0,
            });
        }
        if stiffness.len() != mode_count {
            return Err(ElementError::Parameter {
                name: "stiffness_len",
                value: stiffness.len() as f64,
            });
        }
        if damping.len() != mode_count {
            return Err(ElementError::Parameter {
                name: "damping_len",
                value: damping.len() as f64,
            });
        }
        if participation.is_empty() || !participation.len().is_multiple_of(mode_count) {
            return Err(ElementError::Parameter {
                name: "participation_len",
                value: participation.len() as f64,
            });
        }
        let port_count = participation.len() / mode_count;
        for &m in &mass {
            positive("modal_mass", m)?;
        }
        for &k in &stiffness {
            if !(k.is_finite() && k >= 0.0) {
                return Err(ElementError::Parameter {
                    name: "modal_stiffness",
                    value: k,
                });
            }
        }
        let mut has_heat = false;
        for &c in &damping {
            if !(c.is_finite() && c >= 0.0) {
                return Err(ElementError::Parameter {
                    name: "modal_damping",
                    value: c,
                });
            }
            if c > 0.0 {
                has_heat = true;
            }
        }
        for &w in &participation {
            if !w.is_finite() {
                return Err(ElementError::Parameter {
                    name: "participation",
                    value: w,
                });
            }
        }
        let mut all_free = !has_heat;
        for &k in &stiffness {
            if k != 0.0 {
                all_free = false;
                break;
            }
        }
        let half_mass: Vec<f64> = mass.iter().map(|&m| 0.5 * m).collect();
        let phi0_inv_mass: Vec<f64> = if port_count == 1 {
            participation
                .iter()
                .zip(&mass)
                .map(|(&p, &m)| p / m)
                .collect()
        } else {
            Vec::new()
        };
        let free_compliance_0 = if port_count == 1 && all_free {
            participation
                .iter()
                .zip(&phi0_inv_mass)
                .map(|(&p, &pim)| p * pim)
                .sum()
        } else {
            0.0
        };
        let mut ports = Vec::with_capacity(port_count + usize::from(has_heat));
        for idx in 0..port_count {
            ports.push(port(&format!("p{idx}"), Some(kind), PortRole::EffortIn));
        }
        if has_heat {
            ports.push(heat("heat", PortRole::EffortIn));
        }
        Ok(Self {
            mode_count,
            port_count,
            has_heat,
            all_free,
            mass,
            half_mass,
            phi0_inv_mass,
            free_compliance_0,
            stiffness,
            damping,
            participation,
            ports,
        })
    }

    /// Number of harmonic modes in this bank.
    #[must_use]
    pub const fn mode_count(&self) -> usize {
        self.mode_count
    }

    /// Number of mechanical/power attachment ports (`p0..p{P-1}`).
    #[must_use]
    pub const fn attachment_count(&self) -> usize {
        self.port_count
    }

    /// Whether this bank carries viscous damping and exposes a `heat` port.
    #[must_use]
    pub const fn has_heat(&self) -> bool {
        self.has_heat
    }

    /// Modal masses `m_k`.
    #[must_use]
    pub fn masses(&self) -> &[f64] {
        &self.mass
    }

    /// Modal stiffnesses `k_k`.
    #[must_use]
    pub fn stiffnesses(&self) -> &[f64] {
        &self.stiffness
    }

    /// Modal dampings `c_k`.
    #[must_use]
    pub fn dampings(&self) -> &[f64] {
        &self.damping
    }

    /// Row-major `P x M` participation matrix.
    #[must_use]
    pub fn participation(&self) -> &[f64] {
        &self.participation
    }

    /// Zero-initialized [`ModalBankState`] matching this bank's mode count.
    #[must_use]
    pub fn zero_state(&self) -> ModalBankState {
        ModalBankState::zeros(self.mode_count)
    }

    fn check_state(&self, state: &ModalBankState) -> Result<(), ElementError> {
        if state.displacement.len() != self.mode_count || state.velocity.len() != self.mode_count {
            return Err(ElementError::Parameter {
                name: "modal_bank_state_len",
                value: state.displacement.len() as f64,
            });
        }
        for (&q, &v) in state.displacement.iter().zip(&state.velocity) {
            if !q.is_finite() {
                return Err(ElementError::Parameter {
                    name: "modal_displacement",
                    value: q,
                });
            }
            if !v.is_finite() {
                return Err(ElementError::Parameter {
                    name: "modal_velocity",
                    value: v,
                });
            }
        }
        Ok(())
    }

    fn check_inputs(&self, dt_s: f64, inputs: &[f64]) -> Result<Option<f64>, ElementError> {
        positive("dt_s", dt_s)?;
        inputs_finite(inputs)?;
        if inputs.len() != self.ports.len() {
            return Err(ElementError::Parameter {
                name: "inputs_len",
                value: inputs.len() as f64,
            });
        }
        if self.has_heat {
            let kelvin = inputs[self.port_count];
            if !(kelvin.is_finite() && kelvin > 0.0) {
                return Err(ElementError::Temperature { kelvin });
            }
            Ok(Some(kelvin))
        } else {
            Ok(None)
        }
    }
}

impl Component for ModalBank {
    type State = ModalBankState;
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::ModalBank",
        state_family: "modal-bank-qv",
        schema_grammar: "mode_count followed by mode_count displacements and mode_count velocities",
        codec_grammar: "1 u64 count + 2*M u64 f64-bit words",
        codec_version: 1,
    });

    fn encode_state(&self, state: &ModalBankState, words: &mut Vec<u64>) -> bool {
        if self.check_state(state).is_err()
            || !self.stored_energy_j(state).is_ok_and(f64::is_finite)
        {
            return false;
        }
        words.push(self.mode_count as u64);
        for &q in &state.displacement {
            words.push(q.to_bits());
        }
        for &v in &state.velocity {
            words.push(v.to_bits());
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<ModalBankState> {
        let (&count, rest) = words.split_first()?;
        if count as usize != self.mode_count || rest.len() != 2 * self.mode_count {
            return None;
        }
        let (q_words, v_words) = rest.split_at(self.mode_count);
        let displacement: Vec<f64> = q_words.iter().map(|&w| f64::from_bits(w)).collect();
        let velocity: Vec<f64> = v_words.iter().map(|&w| f64::from_bits(w)).collect();
        let state = ModalBankState {
            displacement,
            velocity,
        };
        if self.check_state(&state).is_err()
            || !self.stored_energy_j(&state).is_ok_and(f64::is_finite)
        {
            return None;
        }
        Some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(u64::from_le_bytes(*b"mbank001"));
        words.push(self.mode_count as u64);
        words.push(self.port_count as u64);
        words.push(u64::from(self.has_heat));
        for &m in &self.mass {
            words.push(m.to_bits());
        }
        for &k in &self.stiffness {
            words.push(k.to_bits());
        }
        for &c in &self.damping {
            words.push(c.to_bits());
        }
        for &w in &self.participation {
            words.push(w.to_bits());
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        if self.has_heat {
            Class::Smooth
        } else {
            Class::ExactLinear
        }
    }

    fn output_input_mask(&self, _output_port: usize) -> u64 {
        if self.ports.len() <= 64 {
            // Power port mean flows and viscous heat depend only on the power
            // ports `0..port_count`; the optional `heat` temperature enters
            // entropy accounting only.
            (1_u64 << self.port_count) - 1
        } else {
            u64::MAX
        }
    }

    fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
        if !self.has_heat {
            return 0;
        }
        if self.ports.len() > 64 {
            return u64::MAX;
        }
        // Power port mean flows are exact linear functions of power efforts
        // (independent of state and operating point); only `heat` is quadratic.
        if output_port == self.port_count {
            (1_u64 << self.port_count) - 1
        } else {
            0
        }
    }

    fn stored_energy_j(&self, state: &ModalBankState) -> Result<f64, ElementError> {
        let m = self.mode_count;
        if state.displacement.len() != m || state.velocity.len() != m {
            return Err(ElementError::Parameter {
                name: "modal_bank_state_len",
                value: state.displacement.len() as f64,
            });
        }
        let half_mass = &self.half_mass[..m];
        let vel = &state.velocity[..m];
        let disp = &state.displacement[..m];
        let mut total: f64;
        if self.all_free {
            let (mut e0, mut e1, mut e2, mut e3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut q0, mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let main_len = m & !3;
            let mut i = 0_usize;
            while i < main_len {
                let (v0, v1, v2, v3) = (vel[i], vel[i + 1], vel[i + 2], vel[i + 3]);
                e0 += half_mass[i] * (v0 * v0);
                e1 += half_mass[i + 1] * (v1 * v1);
                e2 += half_mass[i + 2] * (v2 * v2);
                e3 += half_mass[i + 3] * (v3 * v3);
                q0 += disp[i];
                q1 += disp[i + 1];
                q2 += disp[i + 2];
                q3 += disp[i + 3];
                i += 4;
            }
            total = (e0 + e1) + (e2 + e3);
            let mut q_check = (q0 + q1) + (q2 + q3);
            while i < m {
                let v = vel[i];
                total += half_mass[i] * (v * v);
                q_check += disp[i];
                i += 1;
            }
            if !q_check.is_finite() {
                self.check_state(state)?;
            }
        } else {
            let stiff = &self.stiffness[..m];
            let (mut e0, mut e1, mut e2, mut e3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let chunks = m / 4;
            let main_len = chunks * 4;
            for c in 0..chunks {
                let i = c * 4;
                e0 += half_mass[i] * vel[i] * vel[i] + 0.5 * stiff[i] * disp[i] * disp[i];
                e1 += half_mass[i + 1] * vel[i + 1] * vel[i + 1]
                    + 0.5 * stiff[i + 1] * disp[i + 1] * disp[i + 1];
                e2 += half_mass[i + 2] * vel[i + 2] * vel[i + 2]
                    + 0.5 * stiff[i + 2] * disp[i + 2] * disp[i + 2];
                e3 += half_mass[i + 3] * vel[i + 3] * vel[i + 3]
                    + 0.5 * stiff[i + 3] * disp[i + 3] * disp[i + 3];
            }
            total = (e0 + e1) + (e2 + e3);
            for k in main_len..m {
                let v = vel[k];
                let q = disp[k];
                total += half_mass[k] * v * v + 0.5 * stiff[k] * q * q;
            }
        }
        if !total.is_finite() {
            self.check_state(state)?;
            return Err(ElementError::Parameter {
                name: "modal_stored_energy",
                value: total,
            });
        }
        Ok(total)
    }

    fn propose(
        &self,
        old: &ModalBankState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut ModalBankState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        let kelvin = self.check_inputs(dt_s, inputs)?;
        let m = self.mode_count;
        let p = self.port_count;
        if old.displacement.len() != m || old.velocity.len() != m {
            return Err(ElementError::Parameter {
                name: "modal_bank_state_len",
                value: old.displacement.len() as f64,
            });
        }
        if outputs.len() != self.ports.len() {
            return Err(ElementError::Parameter {
                name: "outputs_len",
                value: outputs.len() as f64,
            });
        }

        if new.displacement.len() != m {
            new.displacement.resize(m, 0.0);
        }
        if new.velocity.len() != m {
            new.velocity.resize(m, 0.0);
        }

        let old_q = &old.displacement[..m];
        let old_v = &old.velocity[..m];
        let new_q = &mut new.displacement[..m];
        let new_v = &mut new.velocity[..m];

        // Ultra-fast division-free 4-wide SIMD path for single-port undamped free modes
        // (e.g. rigid/inertia modes at one contact): zero divisions, single pass,
        // 4 independent accumulators to saturate NEON/AVX FMA pipelines.
        if p == 1 && self.all_free {
            let e0 = inputs[0];
            let dt_e0 = dt_s * e0;
            let half_dt_e0 = 0.5 * dt_e0;
            let phi0 = &self.participation[..m];
            let phi_im = &self.phi0_inv_mass[..m];
            let half_mass = &self.half_mass[..m];
            // Pass 1: pure elementwise state advance (5 slices, zero reductions)
            // so LLVM auto-vectorizes with contiguous NEON ldp/fmla.2d/stp and
            // zero stack spills.
            for k in 0..m {
                let v0 = old_v[k];
                let pim = phi_im[k];
                let vm = v0 + half_dt_e0 * pim;
                new_v[k] = v0 + dt_e0 * pim;
                new_q[k] = old_q[k] + dt_s * vm;
            }
            // Pass 2: 4-wide unrolled L1-resident reductions for u0, ke_old,
            // and q finiteness. Because KE_new = KE_old + stored_change,
            // 2 * KE_old + 2 * |stored_change| bounds KE_old + KE_new + |stored_change|
            // without reloading `new_v` or squaring `v1`.
            let (mut d0, mut d1, mut d2, mut d3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut ke0, mut ke1, mut ke2, mut ke3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut q0, mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let main_len = m & !3;
            let mut i = 0_usize;
            while i < main_len {
                let (v0a, v0b, v0c, v0d) = (old_v[i], old_v[i + 1], old_v[i + 2], old_v[i + 3]);
                d0 += phi0[i] * v0a;
                d1 += phi0[i + 1] * v0b;
                d2 += phi0[i + 2] * v0c;
                d3 += phi0[i + 3] * v0d;
                ke0 += half_mass[i] * (v0a * v0a);
                ke1 += half_mass[i + 1] * (v0b * v0b);
                ke2 += half_mass[i + 2] * (v0c * v0c);
                ke3 += half_mass[i + 3] * (v0d * v0d);
                q0 += old_q[i];
                q1 += old_q[i + 1];
                q2 += old_q[i + 2];
                q3 += old_q[i + 3];
                i += 4;
            }
            let mut dot = (d0 + d1) + (d2 + d3);
            let mut ke_old = (ke0 + ke1) + (ke2 + ke3);
            let mut q_check = (q0 + q1) + (q2 + q3);
            while i < m {
                let v0 = old_v[i];
                dot += phi0[i] * v0;
                ke_old += half_mass[i] * (v0 * v0);
                q_check += old_q[i];
                i += 1;
            }
            let u0 = dot + half_dt_e0 * self.free_compliance_0;
            if !(u0.is_finite() && ke_old.is_finite() && q_check.is_finite()) {
                self.check_state(old)?;
                return Err(ElementError::Parameter {
                    name: "modal_bank_step",
                    value: u0,
                });
            }
            outputs[0] = u0;
            let stored_change = dt_e0 * u0;
            let energy_scale = 2.0 * (ke_old + stored_change.abs());
            return Ok(Proposal::Step(Receipt {
                stored_change_j: stored_change,
                dissipated_j: 0.0,
                numerical_loss_j: 0.0,
                entropy_generated_j_per_k: 0.0,
                energy_tolerance_j: 64.0 * f64::EPSILON * energy_scale,
                residual: 0.0,
                tolerance: 0.0,
            }));
        }

        let two_over_dt = 2.0 / dt_s;
        let half_dt = 0.5 * dt_s;
        let mass = &self.mass[..m];
        let stiffness = &self.stiffness[..m];
        let damping = &self.damping[..m];

        let mut stored_change = 0.0_f64;
        let mut dissipated = 0.0_f64;
        let mut energy_scale = 0.0_f64;
        let mut finite_acc = 0.0_f64;

        if p == 1 {
            let e0 = inputs[0];
            let phi0 = &self.participation[..m];
            let mut u0 = 0.0_f64;
            for k in 0..m {
                let mk = mass[k];
                let kk = stiffness[k];
                let ck = damping[k];
                let q0 = old_q[k];
                let v0 = old_v[k];
                let pk = phi0[k];
                let fk = pk * e0;
                let a = two_over_dt * mk + ck + half_dt * kk;
                let v_mid = (fk + two_over_dt * mk * v0 - kk * q0) / a;
                let v1 = 2.0 * v_mid - v0;
                let q1 = q0 + dt_s * v_mid;
                new_q[k] = q1;
                new_v[k] = v1;
                u0 += pk * v_mid;
                let d_ke = mk * (v1 - v0) * v_mid;
                let d_pe = kk * (q1 - q0) * (0.5 * (q0 + q1));
                stored_change += d_ke + d_pe;
                let diss_k = ck * v_mid * v_mid * dt_s;
                dissipated += diss_k;
                energy_scale += 0.5 * mk * (v0 * v0 + v1 * v1)
                    + 0.5 * kk * (q0 * q0 + q1 * q1)
                    + (fk * v_mid * dt_s).abs()
                    + diss_k;
                finite_acc += q0 + v0;
            }
            outputs[0] = u0;
        } else {
            outputs[..p].fill(0.0);
            for k in 0..m {
                let mut fk = 0.0_f64;
                for port_idx in 0..p {
                    fk += self.participation[port_idx * m + k] * inputs[port_idx];
                }
                let mk = mass[k];
                let kk = stiffness[k];
                let ck = damping[k];
                let q0 = old_q[k];
                let v0 = old_v[k];
                let a = two_over_dt * mk + ck + half_dt * kk;
                let v_mid = (fk + two_over_dt * mk * v0 - kk * q0) / a;
                let v1 = 2.0 * v_mid - v0;
                let q1 = q0 + dt_s * v_mid;
                new_q[k] = q1;
                new_v[k] = v1;
                for port_idx in 0..p {
                    outputs[port_idx] += self.participation[port_idx * m + k] * v_mid;
                }
                let d_ke = mk * (v1 - v0) * v_mid;
                let d_pe = kk * (q1 - q0) * (0.5 * (q0 + q1));
                stored_change += d_ke + d_pe;
                let diss_k = ck * v_mid * v_mid * dt_s;
                dissipated += diss_k;
                energy_scale += 0.5 * mk * (v0 * v0 + v1 * v1)
                    + 0.5 * kk * (q0 * q0 + q1 * q1)
                    + (fk * v_mid * dt_s).abs()
                    + diss_k;
                finite_acc += q0 + v0;
            }
        }

        let entropy_generated_j_per_k = if let Some(t_k) = kelvin {
            outputs[p] = -dissipated / dt_s;
            dissipated / t_k
        } else {
            0.0
        };

        if !finite_acc.is_finite()
            || !stored_change.is_finite()
            || !dissipated.is_finite()
            || !entropy_generated_j_per_k.is_finite()
            || !outputs.iter().all(|v| v.is_finite())
        {
            self.check_state(old)?;
            return Err(ElementError::Parameter {
                name: "modal_bank_step",
                value: stored_change,
            });
        }

        Ok(Proposal::Step(Receipt {
            stored_change_j: stored_change,
            dissipated_j: dissipated,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j: 64.0 * f64::EPSILON * energy_scale,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for ModalBank {
    fn jvp(
        &self,
        old: &ModalBankState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        self.check_state(old)?;
        let _kelvin = self.check_inputs(dt_s, inputs)?;
        inputs_finite(d_inputs)?;
        if d_inputs.len() != self.ports.len() || d_outputs.len() != self.ports.len() {
            return Err(ElementError::Parameter {
                name: "tangent_len",
                value: d_inputs.len() as f64,
            });
        }

        let m = self.mode_count;
        let p = self.port_count;
        let two_over_dt = 2.0 / dt_s;
        let half_dt = 0.5 * dt_s;
        let mass = &self.mass;
        let stiffness = &self.stiffness;
        let damping = &self.damping;
        let old_q = &old.displacement;
        let old_v = &old.velocity;

        d_outputs.fill(0.0);
        let mut d_heat = 0.0_f64;

        if p == 1 {
            let e0 = inputs[0];
            let de0 = d_inputs[0];
            let phi0 = &self.participation[..m];
            let mut du0 = 0.0_f64;
            for k in 0..m {
                let mk = mass[k];
                let kk = stiffness[k];
                let ck = damping[k];
                let pk = phi0[k];
                let a = two_over_dt * mk + ck + half_dt * kk;
                let dv_mid = (pk * de0) / a;
                du0 += pk * dv_mid;
                if self.has_heat && ck > 0.0 {
                    let v_mid = (pk * e0 + two_over_dt * mk * old_v[k] - kk * old_q[k]) / a;
                    d_heat -= 2.0 * ck * v_mid * dv_mid;
                }
            }
            d_outputs[0] = du0;
        } else {
            for k in 0..m {
                let mut dfk = 0.0_f64;
                for port_idx in 0..p {
                    dfk += self.participation[port_idx * m + k] * d_inputs[port_idx];
                }
                let mk = mass[k];
                let kk = stiffness[k];
                let ck = damping[k];
                let a = two_over_dt * mk + ck + half_dt * kk;
                let dv_mid = dfk / a;
                for port_idx in 0..p {
                    d_outputs[port_idx] += self.participation[port_idx * m + k] * dv_mid;
                }
                if self.has_heat && ck > 0.0 {
                    let mut fk = 0.0_f64;
                    for port_idx in 0..p {
                        fk += self.participation[port_idx * m + k] * inputs[port_idx];
                    }
                    let v_mid = (fk + two_over_dt * mk * old_v[k] - kk * old_q[k]) / a;
                    d_heat -= 2.0 * ck * v_mid * dv_mid;
                }
            }
        }
        if self.has_heat {
            d_outputs[p] = d_heat;
        }
        Ok(())
    }

    fn vjp(
        &self,
        old: &ModalBankState,
        dt_s: f64,
        inputs: &[f64],
        d_outputs: &[f64],
        d_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        self.check_state(old)?;
        let _kelvin = self.check_inputs(dt_s, inputs)?;
        inputs_finite(d_outputs)?;
        if d_outputs.len() != self.ports.len() || d_inputs.len() != self.ports.len() {
            return Err(ElementError::Parameter {
                name: "tangent_len",
                value: d_outputs.len() as f64,
            });
        }

        let m = self.mode_count;
        let p = self.port_count;
        let two_over_dt = 2.0 / dt_s;
        let half_dt = 0.5 * dt_s;
        let mass = &self.mass;
        let stiffness = &self.stiffness;
        let damping = &self.damping;
        let old_q = &old.displacement;
        let old_v = &old.velocity;

        d_inputs.fill(0.0);
        let dy_heat = if self.has_heat { d_outputs[p] } else { 0.0 };

        if p == 1 {
            let e0 = inputs[0];
            let dy0 = d_outputs[0];
            let phi0 = &self.participation[..m];
            let mut adj_e0 = 0.0_f64;
            for k in 0..m {
                let mk = mass[k];
                let kk = stiffness[k];
                let ck = damping[k];
                let pk = phi0[k];
                let a = two_over_dt * mk + ck + half_dt * kk;
                let mut adj_v_mid = pk * dy0;
                if self.has_heat && ck > 0.0 {
                    let v_mid = (pk * e0 + two_over_dt * mk * old_v[k] - kk * old_q[k]) / a;
                    adj_v_mid -= 2.0 * ck * v_mid * dy_heat;
                }
                adj_e0 += pk * (adj_v_mid / a);
            }
            d_inputs[0] = adj_e0;
        } else {
            for k in 0..m {
                let mk = mass[k];
                let kk = stiffness[k];
                let ck = damping[k];
                let a = two_over_dt * mk + ck + half_dt * kk;
                let mut adj_v_mid = 0.0_f64;
                for port_idx in 0..p {
                    adj_v_mid += self.participation[port_idx * m + k] * d_outputs[port_idx];
                }
                if self.has_heat && ck > 0.0 {
                    let mut fk = 0.0_f64;
                    for port_idx in 0..p {
                        fk += self.participation[port_idx * m + k] * inputs[port_idx];
                    }
                    let v_mid = (fk + two_over_dt * mk * old_v[k] - kk * old_q[k]) / a;
                    adj_v_mid -= 2.0 * ck * v_mid * dy_heat;
                }
                let adj_f = adj_v_mid / a;
                for port_idx in 0..p {
                    d_inputs[port_idx] += self.participation[port_idx * m + k] * adj_f;
                }
            }
        }
        Ok(())
    }
}

impl StageResidual for ModalBank {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(
        &self,
        old: &ModalBankState,
        dt_s: f64,
        inputs: &[f64],
        _z: &mut [f64],
    ) -> Result<(), ElementError> {
        self.check_state(old)?;
        let _ = self.check_inputs(dt_s, inputs)?;
        Ok(())
    }

    fn residual(
        &self,
        old: &ModalBankState,
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        _r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        let _kelvin = self.check_inputs(dt_s, inputs)?;
        let m = self.mode_count;
        let p = self.port_count;
        if old.displacement.len() != m || old.velocity.len() != m {
            return Err(ElementError::Parameter {
                name: "modal_bank_state_len",
                value: old.displacement.len() as f64,
            });
        }
        if outputs.len() != self.ports.len() {
            return Err(ElementError::Parameter {
                name: "outputs_len",
                value: outputs.len() as f64,
            });
        }

        let old_q = &old.displacement[..m];
        let old_v = &old.velocity[..m];

        // Ultra-fast read-only 4-wide SIMD dot product for single-port free modes:
        // u0 = sum_k phi_k * v0_k + (0.5 * dt_s * e0) * sum_k(phi_k^2 / m_k).
        // Zero state writes, zero divisions, validates all q/v finiteness in one sweep.
        if p == 1 && self.all_free {
            let e0 = inputs[0];
            let phi0 = &self.participation[..m];
            let (mut d0, mut d1, mut d2, mut d3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut q0, mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let main_len = m & !3;
            let mut i = 0_usize;
            while i < main_len {
                d0 += phi0[i] * old_v[i];
                d1 += phi0[i + 1] * old_v[i + 1];
                d2 += phi0[i + 2] * old_v[i + 2];
                d3 += phi0[i + 3] * old_v[i + 3];
                q0 += old_q[i];
                q1 += old_q[i + 1];
                q2 += old_q[i + 2];
                q3 += old_q[i + 3];
                i += 4;
            }
            let mut dot = (d0 + d1) + (d2 + d3);
            let mut q_check = (q0 + q1) + (q2 + q3);
            while i < m {
                dot += phi0[i] * old_v[i];
                q_check += old_q[i];
                i += 1;
            }
            let u0 = dot + (0.5 * dt_s * e0) * self.free_compliance_0;
            if !(u0.is_finite() && q_check.is_finite()) {
                self.check_state(old)?;
                return Err(ElementError::Parameter {
                    name: "modal_bank_residual",
                    value: u0,
                });
            }
            outputs[0] = u0;
            return Ok(());
        }

        let two_over_dt = 2.0 / dt_s;
        let half_dt = 0.5 * dt_s;
        let mass = &self.mass[..m];
        let stiffness = &self.stiffness[..m];
        let damping = &self.damping[..m];
        let mut finite_acc = 0.0_f64;

        if p == 1 {
            let e0 = inputs[0];
            let phi0 = &self.participation[..m];
            let mut u0 = 0.0_f64;
            let mut dissipated = 0.0_f64;
            for k in 0..m {
                let mk = mass[k];
                let kk = stiffness[k];
                let ck = damping[k];
                let qk = old_q[k];
                let vk = old_v[k];
                let pk = phi0[k];
                let a = two_over_dt * mk + ck + half_dt * kk;
                let v_mid = (pk * e0 + two_over_dt * mk * vk - kk * qk) / a;
                u0 += pk * v_mid;
                if self.has_heat {
                    dissipated += ck * v_mid * v_mid * dt_s;
                }
                finite_acc += qk + vk;
            }
            if !finite_acc.is_finite() || !u0.is_finite() || !dissipated.is_finite() {
                self.check_state(old)?;
                return Err(ElementError::Parameter {
                    name: "modal_bank_residual",
                    value: u0,
                });
            }
            outputs[0] = u0;
            if self.has_heat {
                outputs[1] = -dissipated / dt_s;
            }
            return Ok(());
        }

        outputs[..p].fill(0.0);
        let mut dissipated = 0.0_f64;
        for k in 0..m {
            let mut fk = 0.0_f64;
            for port_idx in 0..p {
                fk += self.participation[port_idx * m + k] * inputs[port_idx];
            }
            let mk = mass[k];
            let kk = stiffness[k];
            let ck = damping[k];
            let qk = old_q[k];
            let vk = old_v[k];
            let a = two_over_dt * mk + ck + half_dt * kk;
            let v_mid = (fk + two_over_dt * mk * vk - kk * qk) / a;
            for port_idx in 0..p {
                outputs[port_idx] += self.participation[port_idx * m + k] * v_mid;
            }
            if self.has_heat {
                dissipated += ck * v_mid * v_mid * dt_s;
            }
            finite_acc += qk + vk;
        }
        if !finite_acc.is_finite()
            || !dissipated.is_finite()
            || !outputs[..p].iter().all(|v| v.is_finite())
        {
            self.check_state(old)?;
            return Err(ElementError::Parameter {
                name: "modal_bank_residual",
                value: dissipated,
            });
        }
        if self.has_heat {
            outputs[p] = -dissipated / dt_s;
        }
        Ok(())
    }

    fn jvp_z(
        &self,
        _old: &ModalBankState,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _dz: &[f64],
        _dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        d_outputs.fill(0.0);
        Ok(())
    }

    fn vjp_z(
        &self,
        _old: &ModalBankState,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _bar_r: &[f64],
        _bar_outputs: &[f64],
        _bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        Ok(())
    }

    fn accept(
        &self,
        old: &ModalBankState,
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        new: &mut ModalBankState,
        cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        cx.checkpoint()?;
        let kelvin = self.check_inputs(dt_s, inputs)?;
        let m = self.mode_count;
        let p = self.port_count;
        if old.displacement.len() != m || old.velocity.len() != m {
            return Err(ElementError::Parameter {
                name: "modal_bank_state_len",
                value: old.displacement.len() as f64,
            });
        }
        if new.displacement.len() != m {
            new.displacement.resize(m, 0.0);
        }
        if new.velocity.len() != m {
            new.velocity.resize(m, 0.0);
        }

        let old_q = &old.displacement[..m];
        let old_v = &old.velocity[..m];
        let new_q = &mut new.displacement[..m];
        let new_v = &mut new.velocity[..m];

        if p == 1 && self.all_free {
            let e0 = inputs[0];
            let dt_e0 = dt_s * e0;
            let half_dt_e0 = 0.5 * dt_e0;
            let phi0 = &self.participation[..m];
            let phi_im = &self.phi0_inv_mass[..m];
            let half_mass = &self.half_mass[..m];
            // Pass 1: pure elementwise state advance (5 slices, zero reductions)
            // so LLVM auto-vectorizes with contiguous NEON ldp/fmla.2d/stp and
            // zero stack spills.
            for k in 0..m {
                let v0 = old_v[k];
                let pim = phi_im[k];
                let vm = v0 + half_dt_e0 * pim;
                new_v[k] = v0 + dt_e0 * pim;
                new_q[k] = old_q[k] + dt_s * vm;
            }
            // Pass 2: 4-wide unrolled L1-resident reductions for u0, ke_old,
            // and q finiteness (matching `propose`).
            let (mut d0, mut d1, mut d2, mut d3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut ke0, mut ke1, mut ke2, mut ke3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut q0, mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let main_len = m & !3;
            let mut i = 0_usize;
            while i < main_len {
                let (v0a, v0b, v0c, v0d) = (old_v[i], old_v[i + 1], old_v[i + 2], old_v[i + 3]);
                d0 += phi0[i] * v0a;
                d1 += phi0[i + 1] * v0b;
                d2 += phi0[i + 2] * v0c;
                d3 += phi0[i + 3] * v0d;
                ke0 += half_mass[i] * (v0a * v0a);
                ke1 += half_mass[i + 1] * (v0b * v0b);
                ke2 += half_mass[i + 2] * (v0c * v0c);
                ke3 += half_mass[i + 3] * (v0d * v0d);
                q0 += old_q[i];
                q1 += old_q[i + 1];
                q2 += old_q[i + 2];
                q3 += old_q[i + 3];
                i += 4;
            }
            let mut dot = (d0 + d1) + (d2 + d3);
            let mut ke_old = (ke0 + ke1) + (ke2 + ke3);
            let mut q_check = (q0 + q1) + (q2 + q3);
            while i < m {
                let v0 = old_v[i];
                dot += phi0[i] * v0;
                ke_old += half_mass[i] * (v0 * v0);
                q_check += old_q[i];
                i += 1;
            }
            let u0 = dot + half_dt_e0 * self.free_compliance_0;
            if !(u0.is_finite() && ke_old.is_finite() && q_check.is_finite()) {
                self.check_state(old)?;
                return Err(ElementError::Parameter {
                    name: "modal_bank_step",
                    value: u0,
                });
            }
            let stored_change = dt_e0 * u0;
            let energy_scale = 2.0 * (ke_old + stored_change.abs());
            return Ok(Receipt {
                stored_change_j: stored_change,
                dissipated_j: 0.0,
                numerical_loss_j: 0.0,
                entropy_generated_j_per_k: 0.0,
                energy_tolerance_j: 64.0 * f64::EPSILON * energy_scale,
                residual: 0.0,
                tolerance: 0.0,
            });
        }

        let two_over_dt = 2.0 / dt_s;
        let half_dt = 0.5 * dt_s;
        let mass = &self.mass[..m];
        let stiffness = &self.stiffness[..m];
        let damping = &self.damping[..m];
        let mut stored_change = 0.0_f64;
        let mut dissipated = 0.0_f64;
        let mut energy_scale = 0.0_f64;
        let mut finite_acc = 0.0_f64;
        if p == 1 {
            let e0 = inputs[0];
            let phi0 = &self.participation[..m];
            for k in 0..m {
                let mk = mass[k];
                let kk = stiffness[k];
                let ck = damping[k];
                let q0 = old_q[k];
                let v0 = old_v[k];
                let fk = phi0[k] * e0;
                let a = two_over_dt * mk + ck + half_dt * kk;
                let v_mid = (fk + two_over_dt * mk * v0 - kk * q0) / a;
                let v1 = 2.0 * v_mid - v0;
                let q1 = q0 + dt_s * v_mid;
                new_q[k] = q1;
                new_v[k] = v1;
                stored_change += mk * (v1 - v0) * v_mid + kk * (q1 - q0) * (0.5 * (q0 + q1));
                let diss_k = ck * v_mid * v_mid * dt_s;
                dissipated += diss_k;
                energy_scale += 0.5 * mk * (v0 * v0 + v1 * v1)
                    + 0.5 * kk * (q0 * q0 + q1 * q1)
                    + (fk * v_mid * dt_s).abs()
                    + diss_k;
                finite_acc += q0 + v0;
            }
        } else {
            for k in 0..m {
                let mut fk = 0.0_f64;
                for port_idx in 0..p {
                    fk += self.participation[port_idx * m + k] * inputs[port_idx];
                }
                let mk = mass[k];
                let kk = stiffness[k];
                let ck = damping[k];
                let q0 = old_q[k];
                let v0 = old_v[k];
                let a = two_over_dt * mk + ck + half_dt * kk;
                let v_mid = (fk + two_over_dt * mk * v0 - kk * q0) / a;
                let v1 = 2.0 * v_mid - v0;
                let q1 = q0 + dt_s * v_mid;
                new_q[k] = q1;
                new_v[k] = v1;
                stored_change += mk * (v1 - v0) * v_mid + kk * (q1 - q0) * (0.5 * (q0 + q1));
                let diss_k = ck * v_mid * v_mid * dt_s;
                dissipated += diss_k;
                energy_scale += 0.5 * mk * (v0 * v0 + v1 * v1)
                    + 0.5 * kk * (q0 * q0 + q1 * q1)
                    + (fk * v_mid * dt_s).abs()
                    + diss_k;
                finite_acc += q0 + v0;
            }
        }
        let entropy_generated_j_per_k = kelvin.map_or(0.0, |t_k| dissipated / t_k);
        if !finite_acc.is_finite()
            || !stored_change.is_finite()
            || !dissipated.is_finite()
            || !entropy_generated_j_per_k.is_finite()
        {
            self.check_state(old)?;
            return Err(ElementError::Parameter {
                name: "modal_bank_step",
                value: stored_change,
            });
        }
        Ok(Receipt {
            stored_change_j: stored_change,
            dissipated_j: dissipated,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j: 64.0 * f64::EPSILON * energy_scale,
            residual: 0.0,
            tolerance: 0.0,
        })
    }
}
