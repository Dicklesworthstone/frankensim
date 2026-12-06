//! Two-domain reciprocal piezoelectric transducer behind `fs-ports::Component` v1
//! (bead `frankensim-rc-1109-root-3gc12.9.6`).
//!
//! Wraps [`LongitudinalPiezoelectric`] (axis-3 strain/charge law with free
//! transverse stress, IEEE Std 176) as a conservative, zero-allocation,
//! `Class::ExactLinear` electromechanical `Component` with analytical
//! `PortTangent` (`jvp`/`vjp`) and durable `StateIdentityCharterV2` snapshots.
//!
//! # Ports & sign convention
//!
//! Both ports are `FlowIn` (positive flow into the transducer increases its
//! stored displacement/charge):
//! - Port 0 (`"mechanical"`, `PortKind::Translation`): input velocity `v` [m/s]
//!   (extension rate `dx/dt = v`), output step-average axial tensile force `F` [N].
//! - Port 1 (`"electrical"`, `PortKind::Electrical`): input current `i` [A]
//!   (charging rate `dQ/dt = i`), output step-average terminal voltage `V` [V].
//!
//! # Exact energy & symplectic midpoint conservation
//!
//! For uniform cross-sectional area `A` [m^2] and length `L` [m]:
//! - Short-circuit stiffness `k_E = A / (s_E * L)` [N/m]
//! - Axially clamped capacitance `C_S = epsilon_axial * A / L` [F]
//! - Electromechanical coupling coefficient `alpha = e * A / L` [N/V = C/m]
//! - Open-circuit stiffness `k_D = k_E + alpha^2 / C_S = k_E / (1 - k_33^2)` [N/m]
//! - Orthogonal energy coordinates `(x, q_free)` with
//!   `q_free = Q - alpha * x = C_S * V` (free clamped-capacitance charge):
//!   `dx/dt = v`, `dq_free/dt = i - alpha * v`.
//! - Stored Helmholtz energy (diagonal positive-definite quadratic form):
//!   `U(x, q_free) = 0.5 * k_E * x^2 + 0.5 / C_S * q_free^2`
//! - Exact step-average efforts on the midpoint `(x_m, q_free_m)`:
//!   `F = k_E * x_m - (alpha / C_S) * q_free_m`,
//!   `V = (1 / C_S) * q_free_m`.
//!
//! Because `U(x, q_free)` is diagonal quadratic, the midpoint rule satisfies
//! `U(x_1, q_free_1) - U(x_0, q_free_0) == (F * v + V * i) * dt_s` identically
//! to machine precision (`numerical_loss_j = 0.0`, `dissipated_j = 0.0`) with
//! zero catastrophic cancellation across all passive electrical terminations
//! from short circuit (`R -> 0`, `q_free -> 0`) to open circuit (`R -> inf`).
//!
//! Refusals reuse [`PiezoelectricError`] directly (zero new error types in
//! `fs-material`). Warm steps allocate zero heap bytes.

#![deny(unsafe_code)]

use core::num::NonZeroUsize;

use fs_blake3::ContentHash;
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::component::{Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt};
use fs_ports::{PortKind, StableId};

use super::{LongitudinalPiezoelectric, PiezoelectricError};

/// Codec magic/version tag for [`PiezoState`].
const STATE_CODEC_TAG: u64 = 0x4653_505A_5452_0001;

/// Accepted Markov state of a [`PiezoTransducer`] (`Copy`, zero-alloc)
/// in orthogonal energy coordinates `(x, q_free)` where `q_free = Q - alpha * x = C_S * V`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiezoState {
    /// Axial extension `x = strain * L` [m].
    pub extension_m: f64,
    /// Free clamped-capacitance charge `q_free = Q - alpha * x = C_S * V` [C].
    pub free_charge_c: f64,
}

impl Default for PiezoState {
    fn default() -> Self {
        Self::relaxed()
    }
}

impl PiezoState {
    /// Zero-strain, zero-voltage equilibrium state.
    #[must_use]
    pub const fn relaxed() -> Self {
        Self {
            extension_m: 0.0,
            free_charge_c: 0.0,
        }
    }

    /// Construct an explicit `(extension_m, free_charge_c)` state.
    ///
    /// # Errors
    /// Returns [`PiezoelectricError::Invalid`] if either component is non-finite.
    pub fn new(extension_m: f64, free_charge_c: f64) -> Result<Self, PiezoelectricError> {
        if !(extension_m.is_finite() && free_charge_c.is_finite()) {
            return Err(PiezoelectricError::Invalid(
                "piezoelectric transducer state must be finite",
            ));
        }
        Ok(Self {
            extension_m,
            free_charge_c,
        })
    }
}

/// Conservative two-domain reciprocal longitudinal piezoelectric transducer
/// implementing `Component` v1 (`Class::ExactLinear`) and `PortTangent`.
#[derive(Debug, Clone, PartialEq)]
pub struct PiezoTransducer {
    area_m2: f64,
    length_m: f64,
    compliance_e_pa_inv: f64,
    d_m_v: f64,
    epsilon_t_f_m: f64,
    epsilon_axial_f_m: f64,
    /// Short-circuit stiffness `k_E = A / (s_E * L)` [N/m].
    k_e_n_per_m: f64,
    /// Open-circuit stiffness `k_D = k_E + alpha^2 / C_S` [N/m].
    k_d_n_per_m: f64,
    /// Axially clamped capacitance `C_S = epsilon_axial * A / L` [F].
    c_s_f: f64,
    /// Force/charge coupling factor `alpha = (d / s_E) * A / L` [N/V = C/m].
    alpha_c_per_m: f64,
    /// Coupling stiffness `h = alpha / C_S = d / (s_E * epsilon_axial) * (1)` [N/C = V/m].
    h_n_per_c: f64,
    /// Inverse clamped capacitance `1 / C_S` [1/F].
    inv_c_s_per_f: f64,
    /// Optional provenance digest from [`LongitudinalPiezoelectric::identity`].
    material_identity: Option<ContentHash>,
    ports: [PortSpec; 2],
}

impl PiezoTransducer {
    /// Port index for the 1-D axial mechanical port (`"mechanical"`).
    pub const MECHANICAL_PORT: usize = 0;
    /// Port index for the 1-D electrical terminal port (`"electrical"`).
    pub const ELECTRICAL_PORT: usize = 1;

    /// Construct a transducer directly from an admitted source-owned
    /// [`LongitudinalPiezoelectric`] material state and uniform prism geometry
    /// `(area_m2, length_m)`.
    ///
    /// # Errors
    /// Returns [`PiezoelectricError::Invalid`] if geometry or derived
    /// electromechanical stiffnesses are non-positive or non-finite.
    pub fn from_material(
        law: &LongitudinalPiezoelectric,
        area_m2: f64,
        length_m: f64,
    ) -> Result<Self, PiezoelectricError> {
        Self::build(
            law.compliance_at_fixed_field_pa_inv(),
            law.strain_charge_coefficient_m_v(),
            law.permittivity_at_fixed_stress_f_m(),
            area_m2,
            length_m,
            Some(law.identity()),
        )
    }

    /// Construct a transducer from explicit positive-definite IEEE Std 176
    /// longitudinal constants `(s33^E [1/Pa], d33 [m/V], epsilon33^T [F/m])`
    /// and prism dimensions `(area_m2 [m^2], length_m [m])`.
    ///
    /// Enforces `epsilon_axial = epsilon33^T - d33^2 / s33^E > 0` (`k_33^2 < 1`)
    /// so the stored Helmholtz energy is strictly positive definite.
    ///
    /// # Errors
    /// Returns [`PiezoelectricError::Invalid`] if any parameter violates
    /// thermodynamic stability or representability.
    pub fn from_constants(
        compliance_e_pa_inv: f64,
        d_m_v: f64,
        epsilon_t_f_m: f64,
        area_m2: f64,
        length_m: f64,
    ) -> Result<Self, PiezoelectricError> {
        Self::build(
            compliance_e_pa_inv,
            d_m_v,
            epsilon_t_f_m,
            area_m2,
            length_m,
            None,
        )
    }

    fn build(
        compliance_e_pa_inv: f64,
        d_m_v: f64,
        epsilon_t_f_m: f64,
        area_m2: f64,
        length_m: f64,
        material_identity: Option<ContentHash>,
    ) -> Result<Self, PiezoelectricError> {
        if !(compliance_e_pa_inv.is_finite()
            && compliance_e_pa_inv > 0.0
            && d_m_v.is_finite()
            && epsilon_t_f_m.is_finite()
            && epsilon_t_f_m > 0.0
            && area_m2.is_finite()
            && area_m2 > 0.0
            && length_m.is_finite()
            && length_m > 0.0)
        {
            return Err(PiezoelectricError::Invalid(
                "piezoelectric geometry and constitutive constants must be positive finite",
            ));
        }
        let e_c_per_m2 = d_m_v / compliance_e_pa_inv;
        let epsilon_axial_f_m = epsilon_t_f_m - d_m_v * e_c_per_m2;
        if !(e_c_per_m2.is_finite() && epsilon_axial_f_m.is_finite() && epsilon_axial_f_m > 0.0) {
            return Err(PiezoelectricError::Invalid(
                "piezoelectric coupling factor k_33^2 must be strictly below 1",
            ));
        }

        let ratio = area_m2 / length_m;
        let k_e_n_per_m = ratio / compliance_e_pa_inv;
        let c_s_f = epsilon_axial_f_m * ratio;
        let alpha_c_per_m = e_c_per_m2 * ratio;
        let inv_c_s_per_f = 1.0 / c_s_f;
        let h_n_per_c = alpha_c_per_m * inv_c_s_per_f;
        let k_d_n_per_m = k_e_n_per_m + alpha_c_per_m * h_n_per_c;

        if [
            ratio,
            k_e_n_per_m,
            c_s_f,
            inv_c_s_per_f,
            k_d_n_per_m,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
            || !alpha_c_per_m.is_finite()
            || !h_n_per_c.is_finite()
        {
            return Err(PiezoelectricError::Invalid(
                "derived piezoelectric transducer stiffnesses are not representable",
            ));
        }

        let mech_id = StableId::new("mechanical")
            .map_err(|_| PiezoelectricError::Invalid("invalid mechanical port id"))?;
        let elec_id = StableId::new("electrical")
            .map_err(|_| PiezoelectricError::Invalid("invalid electrical port id"))?;
        let ports = [
            PortSpec::power(
                mech_id,
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| PiezoelectricError::Invalid("invalid mechanical port spec"))?,
            PortSpec::power(
                elec_id,
                PortKind::ElectricalVoltageCurrent,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| PiezoelectricError::Invalid("invalid electrical port spec"))?,
        ];

        Ok(Self {
            area_m2,
            length_m,
            compliance_e_pa_inv,
            d_m_v,
            epsilon_t_f_m,
            epsilon_axial_f_m,
            k_e_n_per_m,
            k_d_n_per_m,
            c_s_f,
            alpha_c_per_m,
            h_n_per_c,
            inv_c_s_per_f,
            material_identity,
            ports,
        })
    }

    /// Short-circuit axial stiffness `k_E = A / (s_E * L)` [N/m].
    #[must_use]
    pub const fn short_circuit_stiffness_n_per_m(&self) -> f64 {
        self.k_e_n_per_m
    }

    /// Open-circuit axial stiffness `k_D = k_E / (1 - k_33^2)` [N/m].
    #[must_use]
    pub const fn open_circuit_stiffness_n_per_m(&self) -> f64 {
        self.k_d_n_per_m
    }

    /// Axially clamped capacitance `C_S = epsilon_axial * A / L` [F].
    #[must_use]
    pub const fn clamped_capacitance_f(&self) -> f64 {
        self.c_s_f
    }

    /// Stress-free capacitance `C_T = epsilon_T * A / L` [F].
    #[must_use]
    pub fn free_capacitance_f(&self) -> f64 {
        self.epsilon_t_f_m * (self.area_m2 / self.length_m)
    }

    /// Electromechanical force/charge coupling factor `alpha = e * A / L` [N/V = C/m].
    #[must_use]
    pub const fn coupling_alpha_c_per_m(&self) -> f64 {
        self.alpha_c_per_m
    }

    /// Squared longitudinal electromechanical coupling factor `k_33^2 = d^2 / (s_E * epsilon_T)`.
    #[must_use]
    pub fn coupling_factor_sq(&self) -> f64 {
        (self.d_m_v * self.d_m_v) / (self.compliance_e_pa_inv * self.epsilon_t_f_m)
    }

    /// Cross-sectional area [m^2].
    #[must_use]
    pub const fn area_m2(&self) -> f64 {
        self.area_m2
    }

    /// Unstrained axial length [m].
    #[must_use]
    pub const fn length_m(&self) -> f64 {
        self.length_m
    }

    /// Total electrode charge `Q = q_free + alpha * x` [C] at `state`.
    #[must_use]
    pub fn total_charge_c(&self, state: &PiezoState) -> f64 {
        state.free_charge_c + self.alpha_c_per_m * state.extension_m
    }

    /// Terminal voltage `V = q_free / C_S` [V] at `state`.
    #[must_use]
    pub fn voltage_v(&self, state: &PiezoState) -> f64 {
        self.inv_c_s_per_f * state.free_charge_c
    }

    /// Evaluate instantaneous `(force_n, voltage_v)` at `state`.
    #[must_use]
    pub fn efforts(&self, state: &PiezoState) -> (f64, f64) {
        let force_n = self.k_e_n_per_m * state.extension_m - self.h_n_per_c * state.free_charge_c;
        let voltage_v = self.inv_c_s_per_f * state.free_charge_c;
        (force_n, voltage_v)
    }

    #[inline]
    fn energy_j(&self, x: f64, q_free: f64) -> f64 {
        0.5 * self.k_e_n_per_m * x * x + 0.5 * self.inv_c_s_per_f * q_free * q_free
    }
}

impl Component for PiezoTransducer {
    type State = PiezoState;
    type Error = PiezoelectricError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-material::piezoelectric::component::PiezoTransducer",
        state_family: "piezoelectric-transducer-longitudinal-v1",
        schema_grammar: "extension_m f64 [m]; free_charge_c f64 [C]",
        codec_grammar: "three u64 words: codec tag, extension_m bits, free_charge_c bits",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn output_input_mask(&self, _output_port: usize) -> u64 {
        // Both mechanical force and electrical voltage depend on both (v, i).
        0b11
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        let e = self.energy_j(state.extension_m, state.free_charge_c);
        if !e.is_finite() {
            return Err(PiezoelectricError::Invalid(
                "piezoelectric stored energy is not finite",
            ));
        }
        Ok(e)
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
            return Err(PiezoelectricError::Invalid("cancelled"));
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(PiezoelectricError::Invalid("dt_s must be positive finite"));
        }
        if inputs.len() != 2 || outputs.len() != 2 {
            return Err(PiezoelectricError::Invalid(
                "piezoelectric transducer requires 2 inputs and 2 outputs",
            ));
        }
        let v_in = inputs[Self::MECHANICAL_PORT];
        let i_in = inputs[Self::ELECTRICAL_PORT];
        if !(old.extension_m.is_finite()
            && old.free_charge_c.is_finite()
            && v_in.is_finite()
            && i_in.is_finite())
        {
            return Err(PiezoelectricError::Invalid(
                "non-finite piezoelectric state or port flow",
            ));
        }

        let dx = v_in * dt_s;
        let dq_free = (i_in - self.alpha_c_per_m * v_in) * dt_s;
        let x_new = old.extension_m + dx;
        let q_free_new = old.free_charge_c + dq_free;
        if !(x_new.is_finite() && q_free_new.is_finite()) {
            return Err(PiezoelectricError::Invalid(
                "piezoelectric candidate state overflowed",
            ));
        }

        // Exact midpoint evaluation in orthogonal coordinates (x, q_free) gives
        // zero numerical loss and avoids cancellation near short circuit (q_free ≈ 0).
        let x_mid = old.extension_m + 0.5 * dx;
        let q_free_mid = old.free_charge_c + 0.5 * dq_free;
        let force_n = self.k_e_n_per_m * x_mid - self.h_n_per_c * q_free_mid;
        let voltage_v = self.inv_c_s_per_f * q_free_mid;
        let e_old = self.energy_j(old.extension_m, old.free_charge_c);
        let e_new = self.energy_j(x_new, q_free_new);
        let work_mech = force_n * dx;
        let work_elec = voltage_v * (i_in * dt_s);
        let stored_change_j = work_mech + work_elec;

        if !(force_n.is_finite()
            && voltage_v.is_finite()
            && e_old.is_finite()
            && e_new.is_finite()
            && stored_change_j.is_finite())
        {
            return Err(PiezoelectricError::Invalid(
                "piezoelectric output effort or stored energy overflowed",
            ));
        }

        // Overwrite candidate unconditionally without reading prior `new`.
        *new = PiezoState {
            extension_m: x_new,
            free_charge_c: q_free_new,
        };
        outputs[Self::MECHANICAL_PORT] = force_n;
        outputs[Self::ELECTRICAL_PORT] = voltage_v;

        let scale = e_old
            .abs()
            .max(e_new.abs())
            .max(work_mech.abs() + work_elec.abs())
            .max(1.0e-30);
        let tol = 64.0 * f64::EPSILON * scale;

        Ok(Proposal::Step(Receipt::lossless(stored_change_j, tol)))
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        words.push(STATE_CODEC_TAG);
        words.push(state.extension_m.to_bits());
        words.push(state.free_charge_c.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 3 || words[0] != STATE_CODEC_TAG {
            return None;
        }
        PiezoState::new(f64::from_bits(words[1]), f64::from_bits(words[2])).ok()
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(STATE_CODEC_TAG);
        words.push(self.area_m2.to_bits());
        words.push(self.length_m.to_bits());
        words.push(self.compliance_e_pa_inv.to_bits());
        words.push(self.d_m_v.to_bits());
        words.push(self.epsilon_t_f_m.to_bits());
        words.push(self.epsilon_axial_f_m.to_bits());
        if let Some(id) = self.material_identity {
            words.push(1);
            for chunk in id.as_bytes().chunks_exact(8) {
                let bytes: [u8; 8] = chunk.try_into().unwrap();
                words.push(u64::from_le_bytes(bytes));
            }
        } else {
            words.push(0);
        }
    }
}

impl PortTangent for PiezoTransducer {
    fn jvp(
        &self,
        _old: &Self::State,
        dt_s: f64,
        _inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(PiezoelectricError::Invalid("cancelled"));
        }
        if !(dt_s.is_finite() && dt_s > 0.0) || d_inputs.len() != 2 || d_outputs.len() != 2 {
            return Err(PiezoelectricError::Invalid("invalid PiezoTransducer jvp args"));
        }
        let half_dt = 0.5 * dt_s;
        let dv = d_inputs[Self::MECHANICAL_PORT];
        let di = d_inputs[Self::ELECTRICAL_PORT];
        d_outputs[Self::MECHANICAL_PORT] =
            half_dt * (self.k_d_n_per_m * dv - self.h_n_per_c * di);
        d_outputs[Self::ELECTRICAL_PORT] =
            half_dt * (-self.h_n_per_c * dv + self.inv_c_s_per_f * di);
        Ok(())
    }

    fn vjp(
        &self,
        _old: &Self::State,
        dt_s: f64,
        _inputs: &[f64],
        adj_outputs: &[f64],
        adj_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(PiezoelectricError::Invalid("cancelled"));
        }
        if !(dt_s.is_finite() && dt_s > 0.0) || adj_outputs.len() != 2 || adj_inputs.len() != 2 {
            return Err(PiezoelectricError::Invalid("invalid PiezoTransducer vjp args"));
        }
        // The stiffness/elastance Jacobian is symmetric, so J^T == J.
        let half_dt = 0.5 * dt_s;
        let af = adj_outputs[Self::MECHANICAL_PORT];
        let av = adj_outputs[Self::ELECTRICAL_PORT];
        adj_inputs[Self::MECHANICAL_PORT] =
            half_dt * (self.k_d_n_per_m * af - self.h_n_per_c * av);
        adj_inputs[Self::ELECTRICAL_PORT] =
            half_dt * (-self.h_n_per_c * af + self.inv_c_s_per_f * av);
        Ok(())
    }
}
