//! Contiguous Structure-of-Arrays (SoA) lumped mechanical chain [`Component`].
//!
//! [`LumpedChainBank`] integrates `N >= 1` masses `(m_0..m_{N-1})` connected in
//! series by `N` spring-damper links `(k_i, c_i)` — link `i` joins mass `i` to
//! mass `i + 1`, and link `N - 1` joins mass `N - 1` either to fixed ground
//! ([`LumpedChainBank::grounded`]) or to a far-end velocity port `"b"`
//! ([`LumpedChainBank::two_port`]).
//!
//! # Discrete equations (exact implicit midpoint + O(N) Thomas solve)
//!
//! Under held effort `f_a` at port `"a"` (applied to mass `0`) and optional
//! far-end flow `v_b` at port `"b"` (`v_b = 0` when grounded) over `dt_s > 0`,
//! the exact implicit midpoint velocities `v_mid[0..N]` satisfy the symmetric
//! positive-definite tridiagonal linear system `A v_mid = rhs`, where:
//!
//! ```text
//! gamma_i   = c_i + 0.5 * dt_s * k_i
//! A_{i,i}   = 2 * m_i / dt_s + gamma_i + gamma_{i-1}    (gamma_{-1} = 0)
//! A_{i,i+1} = A_{i+1,i} = -gamma_i
//! rhs_i     = (2 * m_i / dt_s) * v0_i - k_i * e0_i + k_{i-1} * e0_{i-1}
//!             + (i == 0 ? f_a : 0) + (i == N-1 ? gamma_{N-1} * v_b : 0)
//! ```
//!
//! Followed by the exact midpoint state updates:
//!
//! ```text
//! v1_i = 2 * v_mid_i - v0_i
//! q1_i = q0_i + dt_s * v_mid_i
//! e1_i = e0_i + dt_s * (v_mid_i - v_mid_{i+1})    (v_mid_N = v_b)
//! ```
//!
//! This reproduces an `N`-mass chain of separate [`super::Mass`],
//! [`super::Spring`], and [`super::Damper`] components to machine rounding,
//! closes the discrete energy identity
//!
//! ```text
//! sum_i [0.5 * m_i * (v1_i^2 - v0_i^2) + 0.5 * k_i * (e1_i^2 - e0_i^2)]
//!   = dt_s * (f_a * v_mid_0 + e_b * v_b) - dt_s * sum_i c_i * (v_mid_i - v_mid_{i+1})^2
//! ```
//!
//! algebraically, solves in `O(N)` with zero warm heap allocations for
//! `N <= 256`, and supplies exact analytic [`PortTangent`] (`jvp` and `vjp`)
//! via the same SPD tridiagonal solve.
//!
//! No claim: parameters `(m_i, k_i, c_i)` are constant across steps (no
//! temperature-dependent damping or nonlinear springs).

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::PortKind;
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt, StageResidual,
};

use super::{ElementError, heat, inputs_finite, positive, port};

/// Stack scratch capacity for zero-allocation Thomas solves (`N <= 256`).
const STACK_CAP: usize = 256;

/// Contiguous Structure-of-Arrays state `(position, velocity, extension)` for
/// [`LumpedChainBank`].
#[derive(Debug, Clone, PartialEq)]
pub struct LumpedChainState {
    /// Mass displacements `q_i` (length `N`).
    pub position: Vec<f64>,
    /// Mass velocities `v_i` (length `N`).
    pub velocity: Vec<f64>,
    /// Spring extensions `e_i` (length `N`; `e_i` is between mass `i` and
    /// mass `i + 1`, and `e_{N-1}` is between mass `N - 1` and ground/port `b`).
    pub extension: Vec<f64>,
}

impl LumpedChainState {
    /// Zero-initialized chain state for `mass_count` masses and springs.
    #[must_use]
    pub fn zeros(mass_count: usize) -> Self {
        Self {
            position: vec![0.0; mass_count],
            velocity: vec![0.0; mass_count],
            extension: vec![0.0; mass_count],
        }
    }

    /// Build a chain state from explicit position, velocity, and extension
    /// vectors.
    ///
    /// # Errors
    /// [`ElementError::Parameter`] if lengths differ or any entry is non-finite.
    pub fn new(
        position: Vec<f64>,
        velocity: Vec<f64>,
        extension: Vec<f64>,
    ) -> Result<Self, ElementError> {
        let n = position.len();
        if velocity.len() != n {
            return Err(ElementError::Parameter {
                name: "chain_velocity_len",
                value: velocity.len() as f64,
            });
        }
        if extension.len() != n {
            return Err(ElementError::Parameter {
                name: "chain_extension_len",
                value: extension.len() as f64,
            });
        }
        for &q in &position {
            if !q.is_finite() {
                return Err(ElementError::Parameter {
                    name: "chain_position",
                    value: q,
                });
            }
        }
        for &v in &velocity {
            if !v.is_finite() {
                return Err(ElementError::Parameter {
                    name: "chain_velocity",
                    value: v,
                });
            }
        }
        for &e in &extension {
            if !e.is_finite() {
                return Err(ElementError::Parameter {
                    name: "chain_extension",
                    value: e,
                });
            }
        }
        Ok(Self {
            position,
            velocity,
            extension,
        })
    }

    /// Number of masses/links held in this state.
    #[must_use]
    pub fn mass_count(&self) -> usize {
        self.velocity.len()
    }
}

/// Contiguous SoA `N`-mass lumped chain [`Component`] solved in `O(N)` via the
/// exact implicit midpoint tridiagonal Thomas algorithm.
#[derive(Debug, Clone)]
pub struct LumpedChainBank {
    count: usize,
    grounded: bool,
    has_heat: bool,
    mass: Vec<f64>,
    half_mass: Vec<f64>,
    stiffness: Vec<f64>,
    half_stiffness: Vec<f64>,
    damping: Vec<f64>,
    ports: Vec<PortSpec>,
}

impl LumpedChainBank {
    /// Construct a grounded `N`-mass lumped chain (far end of link `N - 1`
    /// fixed at zero velocity).
    ///
    /// Ports: `"a"` (`EffortIn`, force on mass 0 -> mean velocity of mass 0),
    /// plus `"heat"` (`EffortIn`, temperature -> `-D / dt_s`) when any
    /// `damping[i] > 0`.
    ///
    /// # Errors
    /// [`ElementError::Parameter`] if `mass` is empty, lengths do not match,
    /// any mass is `<= 0` or non-finite, or any stiffness or damping is `< 0`
    /// or non-finite.
    pub fn grounded(
        kind: PortKind,
        mass: Vec<f64>,
        stiffness: Vec<f64>,
        damping: Vec<f64>,
    ) -> Result<Self, ElementError> {
        Self::build(kind, true, mass, stiffness, damping)
    }

    /// Construct a two-port `N`-mass lumped chain whose far end (link `N - 1`)
    /// is exposed on `"b"` (`FlowIn`, imposed velocity -> far-end effort).
    ///
    /// Ports: `"a"` (`EffortIn`), `"b"` (`FlowIn`), plus `"heat"` (`EffortIn`)
    /// when any `damping[i] > 0`.
    ///
    /// # Errors
    /// Same parameter validation as [`Self::grounded`].
    pub fn two_port(
        kind: PortKind,
        mass: Vec<f64>,
        stiffness: Vec<f64>,
        damping: Vec<f64>,
    ) -> Result<Self, ElementError> {
        Self::build(kind, false, mass, stiffness, damping)
    }

    fn build(
        kind: PortKind,
        grounded: bool,
        mass: Vec<f64>,
        stiffness: Vec<f64>,
        damping: Vec<f64>,
    ) -> Result<Self, ElementError> {
        let count = mass.len();
        if count == 0 {
            return Err(ElementError::Parameter {
                name: "chain_mass_count",
                value: 0.0,
            });
        }
        if stiffness.len() != count {
            return Err(ElementError::Parameter {
                name: "chain_stiffness_len",
                value: stiffness.len() as f64,
            });
        }
        if damping.len() != count {
            return Err(ElementError::Parameter {
                name: "chain_damping_len",
                value: damping.len() as f64,
            });
        }
        for &m in &mass {
            positive("chain_mass", m)?;
        }
        for &k in &stiffness {
            if !(k.is_finite() && k >= 0.0) {
                return Err(ElementError::Parameter {
                    name: "chain_stiffness",
                    value: k,
                });
            }
        }
        let mut has_heat = false;
        for &c in &damping {
            if !(c.is_finite() && c >= 0.0) {
                return Err(ElementError::Parameter {
                    name: "chain_damping",
                    value: c,
                });
            }
            if c > 0.0 {
                has_heat = true;
            }
        }
        let half_mass: Vec<f64> = mass.iter().map(|&m| 0.5 * m).collect();
        let half_stiffness: Vec<f64> = stiffness.iter().map(|&k| 0.5 * k).collect();
        let mut ports = Vec::with_capacity(usize::from(!grounded) + 1 + usize::from(has_heat));
        ports.push(port("a", Some(kind), PortRole::EffortIn));
        if !grounded {
            ports.push(port("b", Some(kind), PortRole::FlowIn));
        }
        if has_heat {
            ports.push(heat("heat", PortRole::EffortIn));
        }
        Ok(Self {
            count,
            grounded,
            has_heat,
            mass,
            half_mass,
            stiffness,
            half_stiffness,
            damping,
            ports,
        })
    }

    /// Number of masses/links in this chain.
    #[must_use]
    pub const fn mass_count(&self) -> usize {
        self.count
    }

    /// Whether the far end of link `N - 1` is fixed at ground.
    #[must_use]
    pub const fn is_grounded(&self) -> bool {
        self.grounded
    }

    /// Whether this chain carries viscous damping and exposes a `heat` port.
    #[must_use]
    pub const fn has_heat(&self) -> bool {
        self.has_heat
    }

    /// Zero-initialized [`LumpedChainState`] matching this chain's mass count.
    #[must_use]
    pub fn zero_state(&self) -> LumpedChainState {
        LumpedChainState::zeros(self.count)
    }

    #[inline]
    const fn mech_ports(&self) -> usize {
        if self.grounded { 1 } else { 2 }
    }

    fn check_state(&self, state: &LumpedChainState) -> Result<(), ElementError> {
        let n = self.count;
        if state.position.len() != n || state.velocity.len() != n || state.extension.len() != n {
            return Err(ElementError::Parameter {
                name: "chain_state_len",
                value: state.velocity.len() as f64,
            });
        }
        for i in 0..n {
            if !state.position[i].is_finite() {
                return Err(ElementError::Parameter {
                    name: "chain_position",
                    value: state.position[i],
                });
            }
            if !state.velocity[i].is_finite() {
                return Err(ElementError::Parameter {
                    name: "chain_velocity",
                    value: state.velocity[i],
                });
            }
            if !state.extension[i].is_finite() {
                return Err(ElementError::Parameter {
                    name: "chain_extension",
                    value: state.extension[i],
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
            let kelvin = inputs[self.mech_ports()];
            if !(kelvin.is_finite() && kelvin > 0.0) {
                return Err(ElementError::Temperature { kelvin });
            }
            Ok(Some(kelvin))
        } else {
            Ok(None)
        }
    }

    /// Solve the symmetric positive-definite tridiagonal system `A x = rhs`
    /// in place (`rhs` is overwritten with `x`) using the caller-provided
    /// `u_buf` of length `>= self.count`.
    #[inline]
    fn solve_tridiag_in_place(&self, dt_s: f64, rhs_and_out: &mut [f64], u_buf: &mut [f64]) {
        let n = self.count;
        let two_over_dt = 2.0 / dt_s;
        let half_dt = 0.5 * dt_s;
        let mass = &self.mass[..n];
        let stiff = &self.stiffness[..n];
        let damp = &self.damping[..n];

        let mut prev_gamma = 0.0_f64;
        let mut prev_u = 0.0_f64;
        let mut prev_y = 0.0_f64;
        for i in 0..n {
            let gamma = damp[i] + half_dt * stiff[i];
            let diag = two_over_dt * mass[i] + prev_gamma + gamma;
            // Eliminating the symmetric subdiagonal `-prev_gamma` from row `i`:
            // pivot = diag - (-prev_gamma) * prev_u = diag + prev_gamma * prev_u
            // (prev_u <= 0, so pivot >= two_over_dt * mass[i] > 0 strictly!).
            let inv_pivot = 1.0 / (diag + prev_gamma * prev_u);
            let y = (rhs_and_out[i] + prev_gamma * prev_y) * inv_pivot;
            rhs_and_out[i] = y;
            let u = if i + 1 < n { -gamma * inv_pivot } else { 0.0 };
            u_buf[i] = u;
            prev_gamma = gamma;
            prev_u = u;
            prev_y = y;
        }
        for i in (0..n.saturating_sub(1)).rev() {
            rhs_and_out[i] -= u_buf[i] * rhs_and_out[i + 1];
        }
    }

    /// Fill `rhs` for the primal step at `(old, dt_s, inputs)`.
    #[inline]
    fn fill_primal_rhs(&self, old: &LumpedChainState, dt_s: f64, inputs: &[f64], rhs: &mut [f64]) {
        let n = self.count;
        let two_over_dt = 2.0 / dt_s;
        let mass = &self.mass[..n];
        let stiff = &self.stiffness[..n];
        let old_v = &old.velocity[..n];
        let old_e = &old.extension[..n];
        let mut prev_ke = 0.0_f64;
        for i in 0..n {
            let ke = stiff[i] * old_e[i];
            rhs[i] = two_over_dt * mass[i] * old_v[i] - ke + prev_ke;
            prev_ke = ke;
        }
        rhs[0] += inputs[0];
        if !self.grounded {
            let gamma_last = self.damping[n - 1] + 0.5 * dt_s * self.stiffness[n - 1];
            rhs[n - 1] += gamma_last * inputs[1];
        }
    }
}

impl Component for LumpedChainBank {
    type State = LumpedChainState;
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::LumpedChainBank",
        state_family: "lumped-chain-qve",
        schema_grammar: "mass_count followed by N positions, N velocities, and N spring extensions",
        codec_grammar: "1 u64 count + 3*N u64 f64-bit words",
        codec_version: 1,
    });

    fn encode_state(&self, state: &LumpedChainState, words: &mut Vec<u64>) -> bool {
        if self.check_state(state).is_err()
            || !self.stored_energy_j(state).is_ok_and(f64::is_finite)
        {
            return false;
        }
        words.push(self.count as u64);
        for &q in &state.position {
            words.push(q.to_bits());
        }
        for &v in &state.velocity {
            words.push(v.to_bits());
        }
        for &e in &state.extension {
            words.push(e.to_bits());
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<LumpedChainState> {
        let (&count, rest) = words.split_first()?;
        if count as usize != self.count || rest.len() != 3 * self.count {
            return None;
        }
        let n = self.count;
        let position: Vec<f64> = rest[..n].iter().map(|&w| f64::from_bits(w)).collect();
        let velocity: Vec<f64> = rest[n..2 * n].iter().map(|&w| f64::from_bits(w)).collect();
        let extension: Vec<f64> = rest[2 * n..3 * n]
            .iter()
            .map(|&w| f64::from_bits(w))
            .collect();
        let state = LumpedChainState {
            position,
            velocity,
            extension,
        };
        if self.check_state(&state).is_err()
            || !self.stored_energy_j(&state).is_ok_and(f64::is_finite)
        {
            return None;
        }
        Some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(u64::from_le_bytes(*b"lchain01"));
        words.push(self.count as u64);
        words.push(u64::from(self.grounded));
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
        (1_u64 << self.mech_ports()) - 1
    }

    fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
        if self.has_heat && output_port == self.mech_ports() {
            (1_u64 << self.mech_ports()) - 1
        } else {
            0
        }
    }

    fn stored_energy_j(&self, state: &LumpedChainState) -> Result<f64, ElementError> {
        let n = self.count;
        if state.position.len() != n || state.velocity.len() != n || state.extension.len() != n {
            return Err(ElementError::Parameter {
                name: "chain_state_len",
                value: state.velocity.len() as f64,
            });
        }
        let hm = &self.half_mass[..n];
        let hk = &self.half_stiffness[..n];
        let vel = &state.velocity[..n];
        let ext = &state.extension[..n];
        let pos = &state.position[..n];
        let (mut e0, mut e1, mut e2, mut e3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let (mut q0, mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let chunks = n / 4;
        let main_len = chunks * 4;
        for c in 0..chunks {
            let i = c * 4;
            e0 += hm[i] * vel[i] * vel[i] + hk[i] * ext[i] * ext[i];
            e1 += hm[i + 1] * vel[i + 1] * vel[i + 1] + hk[i + 1] * ext[i + 1] * ext[i + 1];
            e2 += hm[i + 2] * vel[i + 2] * vel[i + 2] + hk[i + 2] * ext[i + 2] * ext[i + 2];
            e3 += hm[i + 3] * vel[i + 3] * vel[i + 3] + hk[i + 3] * ext[i + 3] * ext[i + 3];
            q0 += pos[i];
            q1 += pos[i + 1];
            q2 += pos[i + 2];
            q3 += pos[i + 3];
        }
        let mut total = (e0 + e1) + (e2 + e3);
        let mut q_check = (q0 + q1) + (q2 + q3);
        for i in main_len..n {
            total += hm[i] * vel[i] * vel[i] + hk[i] * ext[i] * ext[i];
            q_check += pos[i];
        }
        if !(total.is_finite() && q_check.is_finite()) {
            self.check_state(state)?;
            return Err(ElementError::Parameter {
                name: "chain_stored_energy",
                value: total,
            });
        }
        Ok(total)
    }

    fn propose(
        &self,
        old: &LumpedChainState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut LumpedChainState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        let kelvin = self.check_inputs(dt_s, inputs)?;
        let n = self.count;
        if old.position.len() != n || old.velocity.len() != n || old.extension.len() != n {
            return Err(ElementError::Parameter {
                name: "chain_state_len",
                value: old.velocity.len() as f64,
            });
        }
        if outputs.len() != self.ports.len() {
            return Err(ElementError::Parameter {
                name: "outputs_len",
                value: outputs.len() as f64,
            });
        }
        if new.position.len() != n {
            new.position.resize(n, 0.0);
        }
        if new.velocity.len() != n {
            new.velocity.resize(n, 0.0);
        }
        if new.extension.len() != n {
            new.extension.resize(n, 0.0);
        }

        // Solve `A * v_mid = rhs` directly into `new.velocity[..n]` using stack
        // scratch for `N <= STACK_CAP` (zero heap allocations).
        self.fill_primal_rhs(old, dt_s, inputs, &mut new.velocity[..n]);
        if n <= STACK_CAP {
            let mut u_stack = [0.0_f64; STACK_CAP];
            self.solve_tridiag_in_place(dt_s, &mut new.velocity[..n], &mut u_stack[..n]);
        } else {
            let mut u_heap = vec![0.0_f64; n];
            self.solve_tridiag_in_place(dt_s, &mut new.velocity[..n], &mut u_heap);
        }

        let v_b = if self.grounded { 0.0 } else { inputs[1] };
        let old_q = &old.position[..n];
        let old_v = &old.velocity[..n];
        let old_e = &old.extension[..n];
        let new_q = &mut new.position[..n];
        let new_v = &mut new.velocity[..n];
        let new_e = &mut new.extension[..n];
        let mass = &self.mass[..n];
        let hm = &self.half_mass[..n];
        let stiff = &self.stiffness[..n];
        let hk = &self.half_stiffness[..n];
        let damp = &self.damping[..n];

        let u_a = new_v[0];
        let v_mid_last = new_v[n - 1];
        let mut stored_change = 0.0_f64;
        let mut dissipated = 0.0_f64;
        let mut energy_scale = 0.0_f64;
        let mut finite_check = 0.0_f64;

        for i in 0..n {
            let vm = new_v[i];
            let vm_next = if i + 1 < n { new_v[i + 1] } else { v_b };
            let slip = vm - vm_next;
            let q0 = old_q[i];
            let v0 = old_v[i];
            let e0 = old_e[i];
            let v1 = 2.0 * vm - v0;
            let q1 = q0 + dt_s * vm;
            let e1 = e0 + dt_s * slip;
            new_q[i] = q1;
            new_v[i] = v1;
            new_e[i] = e1;

            let d_ke = mass[i] * (v1 - v0) * vm;
            let d_pe = stiff[i] * (e1 - e0) * (0.5 * (e0 + e1));
            stored_change += d_ke + d_pe;
            let diss_i = damp[i] * slip * slip * dt_s;
            dissipated += diss_i;
            energy_scale += hm[i] * (v0 * v0 + v1 * v1) + hk[i] * (e0 * e0 + e1 * e1) + diss_i;
            finite_check += q0 + v0 + e0;
        }

        outputs[0] = u_a;
        let mut boundary_power = (inputs[0] * u_a * dt_s).abs();
        if !self.grounded {
            let gamma_last = damp[n - 1] + 0.5 * dt_s * stiff[n - 1];
            let f_last = stiff[n - 1] * old_e[n - 1] + gamma_last * (v_mid_last - v_b);
            let e_b = -f_last;
            outputs[1] = e_b;
            boundary_power += (e_b * v_b * dt_s).abs();
        }
        energy_scale += boundary_power;

        let entropy_generated_j_per_k = if let Some(t_k) = kelvin {
            outputs[self.mech_ports()] = -dissipated / dt_s;
            dissipated / t_k
        } else {
            0.0
        };

        if !(finite_check.is_finite()
            && stored_change.is_finite()
            && dissipated.is_finite()
            && energy_scale.is_finite()
            && entropy_generated_j_per_k.is_finite()
            && outputs.iter().all(|v| v.is_finite()))
        {
            self.check_state(old)?;
            return Err(ElementError::Parameter {
                name: "chain_step",
                value: stored_change,
            });
        }

        Ok(Proposal::Step(Receipt {
            stored_change_j: stored_change,
            dissipated_j: dissipated,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j: 128.0 * f64::EPSILON * (energy_scale + stored_change.abs()),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for LumpedChainBank {
    fn jvp(
        &self,
        old: &LumpedChainState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        self.check_inputs(dt_s, inputs)?;
        inputs_finite(d_inputs)?;
        if d_inputs.len() != self.ports.len() || d_outputs.len() != self.ports.len() {
            return Err(ElementError::Parameter {
                name: "tangent_len",
                value: d_outputs.len() as f64,
            });
        }
        let n = self.count;
        if old.position.len() != n || old.velocity.len() != n || old.extension.len() != n {
            return Err(ElementError::Parameter {
                name: "chain_state_len",
                value: old.velocity.len() as f64,
            });
        }

        let gamma_last = self.damping[n - 1] + 0.5 * dt_s * self.stiffness[n - 1];
        let d_vb = if self.grounded { 0.0 } else { d_inputs[1] };

        let mut solve_with_bufs = |dv: &mut [f64], vm: &mut [f64], u_buf: &mut [f64]| {
            dv.fill(0.0);
            dv[0] = d_inputs[0];
            if !self.grounded {
                dv[n - 1] += gamma_last * d_vb;
            }
            self.solve_tridiag_in_place(dt_s, dv, u_buf);
            d_outputs[0] = dv[0];
            if !self.grounded {
                d_outputs[1] = -gamma_last * (dv[n - 1] - d_vb);
            }
            if self.has_heat {
                self.fill_primal_rhs(old, dt_s, inputs, vm);
                self.solve_tridiag_in_place(dt_s, vm, u_buf);
                let v_b = if self.grounded { 0.0 } else { inputs[1] };
                let mut d_heat = 0.0_f64;
                for i in 0..n {
                    let vm_next = if i + 1 < n { vm[i + 1] } else { v_b };
                    let dv_next = if i + 1 < n { dv[i + 1] } else { d_vb };
                    d_heat -= 2.0 * self.damping[i] * (vm[i] - vm_next) * (dv[i] - dv_next);
                }
                d_outputs[self.mech_ports()] = d_heat;
            }
        };

        if n <= STACK_CAP {
            let mut dv_s = [0.0_f64; STACK_CAP];
            let mut vm_s = [0.0_f64; STACK_CAP];
            let mut u_s = [0.0_f64; STACK_CAP];
            solve_with_bufs(&mut dv_s[..n], &mut vm_s[..n], &mut u_s[..n]);
        } else {
            let mut dv_h = vec![0.0_f64; n];
            let mut vm_h = vec![0.0_f64; n];
            let mut u_h = vec![0.0_f64; n];
            solve_with_bufs(&mut dv_h, &mut vm_h, &mut u_h);
        }
        Ok(())
    }

    fn vjp(
        &self,
        old: &LumpedChainState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        self.check_inputs(dt_s, inputs)?;
        inputs_finite(bar_outputs)?;
        if bar_outputs.len() != self.ports.len() || bar_inputs.len() != self.ports.len() {
            return Err(ElementError::Parameter {
                name: "tangent_len",
                value: bar_inputs.len() as f64,
            });
        }
        let n = self.count;
        if old.position.len() != n || old.velocity.len() != n || old.extension.len() != n {
            return Err(ElementError::Parameter {
                name: "chain_state_len",
                value: old.velocity.len() as f64,
            });
        }

        let gamma_last = self.damping[n - 1] + 0.5 * dt_s * self.stiffness[n - 1];
        let bar_u0 = bar_outputs[0];
        let bar_eb = if self.grounded { 0.0 } else { bar_outputs[1] };
        let bar_heat = if self.has_heat {
            bar_outputs[self.mech_ports()]
        } else {
            0.0
        };

        let mut solve_with_bufs = |bar_v: &mut [f64], vm: &mut [f64], u_buf: &mut [f64]| {
            bar_v.fill(0.0);
            bar_v[0] += bar_u0;
            let mut bar_vb_direct = 0.0_f64;
            if !self.grounded {
                bar_vb_direct += bar_eb * gamma_last;
                bar_v[n - 1] -= bar_eb * gamma_last;
            }
            if self.has_heat && bar_heat != 0.0 {
                self.fill_primal_rhs(old, dt_s, inputs, vm);
                self.solve_tridiag_in_place(dt_s, vm, u_buf);
                let v_b = if self.grounded { 0.0 } else { inputs[1] };
                for i in 0..n {
                    let vm_next = if i + 1 < n { vm[i + 1] } else { v_b };
                    let g = -2.0 * self.damping[i] * (vm[i] - vm_next) * bar_heat;
                    bar_v[i] += g;
                    if i + 1 < n {
                        bar_v[i + 1] -= g;
                    } else if !self.grounded {
                        bar_vb_direct -= g;
                    }
                }
            }
            self.solve_tridiag_in_place(dt_s, bar_v, u_buf);
            bar_inputs[0] = bar_v[0];
            if !self.grounded {
                bar_inputs[1] = bar_vb_direct + gamma_last * bar_v[n - 1];
            }
            if self.has_heat {
                bar_inputs[self.mech_ports()] = 0.0;
            }
        };

        if n <= STACK_CAP {
            let mut bv_s = [0.0_f64; STACK_CAP];
            let mut vm_s = [0.0_f64; STACK_CAP];
            let mut u_s = [0.0_f64; STACK_CAP];
            solve_with_bufs(&mut bv_s[..n], &mut vm_s[..n], &mut u_s[..n]);
        } else {
            let mut bv_h = vec![0.0_f64; n];
            let mut vm_h = vec![0.0_f64; n];
            let mut u_h = vec![0.0_f64; n];
            solve_with_bufs(&mut bv_h, &mut vm_h, &mut u_h);
        }
        Ok(())
    }
}

impl StageResidual for LumpedChainBank {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(
        &self,
        old: &LumpedChainState,
        dt_s: f64,
        inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), ElementError> {
        if !z.is_empty() {
            return Err(ElementError::Parameter {
                name: "stage_unknowns",
                value: z.len() as f64,
            });
        }
        self.check_state(old)?;
        let _ = self.check_inputs(dt_s, inputs)?;
        Ok(())
    }

    fn residual(
        &self,
        old: &LumpedChainState,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        if !z.is_empty() || !r.is_empty() {
            return Err(ElementError::Parameter {
                name: "stage_unknowns",
                value: z.len() as f64,
            });
        }
        let kelvin = self.check_inputs(dt_s, inputs)?;
        let n = self.count;
        if old.position.len() != n || old.velocity.len() != n || old.extension.len() != n {
            return Err(ElementError::Parameter {
                name: "chain_state_len",
                value: old.velocity.len() as f64,
            });
        }
        if outputs.len() != self.ports.len() {
            return Err(ElementError::Parameter {
                name: "outputs_len",
                value: outputs.len() as f64,
            });
        }
        let v_b = if self.grounded { 0.0 } else { inputs[1] };
        let mut eval_with_bufs = |vm: &mut [f64], u_buf: &mut [f64]| -> Result<(), ElementError> {
            self.fill_primal_rhs(old, dt_s, inputs, vm);
            self.solve_tridiag_in_place(dt_s, vm, u_buf);
            let u_a = vm[0];
            let v_mid_last = vm[n - 1];
            let mut dissipated = 0.0_f64;
            if self.has_heat {
                for i in 0..n {
                    let vm_next = if i + 1 < n { vm[i + 1] } else { v_b };
                    let slip = vm[i] - vm_next;
                    dissipated += self.damping[i] * slip * slip * dt_s;
                }
            }
            outputs[0] = u_a;
            if !self.grounded {
                let gamma_last = self.damping[n - 1] + 0.5 * dt_s * self.stiffness[n - 1];
                let f_last =
                    self.stiffness[n - 1] * old.extension[n - 1] + gamma_last * (v_mid_last - v_b);
                outputs[1] = -f_last;
            }
            if kelvin.is_some() {
                outputs[self.mech_ports()] = -dissipated / dt_s;
            }
            if !outputs.iter().all(|v| v.is_finite()) {
                return Err(ElementError::Parameter {
                    name: "chain_residual_outputs",
                    value: f64::NAN,
                });
            }
            Ok(())
        };
        if n <= STACK_CAP {
            let mut vm_s = [0.0_f64; STACK_CAP];
            let mut u_s = [0.0_f64; STACK_CAP];
            eval_with_bufs(&mut vm_s[..n], &mut u_s[..n])
        } else {
            let mut vm_h = vec![0.0_f64; n];
            let mut u_h = vec![0.0_f64; n];
            eval_with_bufs(&mut vm_h, &mut u_h)
        }
    }

    fn jvp_z(
        &self,
        _old: &LumpedChainState,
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
        _old: &LumpedChainState,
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
        old: &LumpedChainState,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        new: &mut LumpedChainState,
        cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        if !z.is_empty() {
            return Err(ElementError::Parameter {
                name: "stage_unknowns",
                value: z.len() as f64,
            });
        }
        let mut outputs = [0.0_f64; 3];
        let out_slice = &mut outputs[..self.ports.len()];
        match self.propose(old, dt_s, inputs, new, out_slice, cx)? {
            Proposal::Step(receipt) => Ok(receipt),
            Proposal::Shorten { dt_s } => Err(ElementError::Parameter {
                name: "stage_shorten",
                value: dt_s,
            }),
        }
    }
}
