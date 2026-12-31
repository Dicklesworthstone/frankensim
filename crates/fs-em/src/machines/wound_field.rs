//! Executable `Component` v1 adapter for the six-state wound-field synchronous
//! machine ([`fs_phs::circuit::wound_field::WoundFieldSynchronousMotor`]).
//!
//! Exposes six ports with exact power-balance accounting:
//! 1. `stator_alpha` (`ElectricalVoltageCurrent`, `EffortIn`): `v_alpha -> i_alpha`
//! 2. `stator_beta` (`ElectricalVoltageCurrent`, `EffortIn`): `v_beta -> i_beta`
//! 3. `field` (`ElectricalVoltageCurrent`, `EffortIn`): `v_f -> i_f`
//! 4. `rotor` (`RotationalTorqueAngularVelocity`, `EffortIn`): `tau_rotor -> omega_rotor`
//! 5. `stator` (`RotationalTorqueAngularVelocity`, `EffortIn`): `tau_stator -> omega_stator`
//! 6. `heat` (`Heat`, `EffortIn`): `T_sink [K] -> Q_in [W]` (rejects stator copper +
//!    field copper + bearing heat out of the machine)

#![forbid(unsafe_code)]

use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_phs::SolveBudget;
use fs_phs::circuit::wound_field::{WoundFieldOperatingPoint, WoundFieldSynchronousMotor};
use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt};
use fs_ports::{PortKind, StableId};

use super::MachineError;

/// The machine's constants, which [`WoundFieldMachineComponent::new`] takes,
/// so that a caller of this crate needs no dependency on fs-phs to build one.
pub use fs_phs::circuit::wound_field::WoundFieldParameters;

/// Six-state wound-field synchronous machine state `[lambda_alpha, lambda_beta, lambda_f, theta, p_r, p_s]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WoundFieldComponentState {
    /// Native port-Hamiltonian state vector `[lam_a, lam_b, lam_f, theta, p_r, p_s]`.
    pub phs: [f64; 6],
}

impl WoundFieldComponentState {
    /// Wrap a raw six-element port-Hamiltonian state array.
    #[must_use]
    pub const fn new(phs: [f64; 6]) -> Self {
        Self { phs }
    }
}

/// Composable `Component` v1 wound-field synchronous machine with dedicated
/// rotor field-winding port (`v_f, i_f`).
pub struct WoundFieldMachineComponent {
    params: WoundFieldParameters,
    budget: SolveBudget,
    backtracking_halvings: u8,
    ports: Vec<PortSpec>,
}

impl WoundFieldMachineComponent {
    /// Construct and validate a wound-field synchronous machine Component.
    ///
    /// # Errors
    /// [`MachineError::Invalid`] if parameters fail port-Hamiltonian validation.
    pub fn new(
        params: WoundFieldParameters,
        budget: SolveBudget,
        backtracking_halvings: u8,
    ) -> Result<Self, MachineError> {
        let _ = WoundFieldSynchronousMotor::new(params)
            .map_err(|e| MachineError::Phs(format!("{e:?}")))?;
        let ports = vec![
            PortSpec::power(
                StableId::new("stator_alpha").map_err(|_| MachineError::Invalid("port id"))?,
                PortKind::ElectricalVoltageCurrent,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| MachineError::Invalid("stator_alpha port"))?,
            PortSpec::power(
                StableId::new("stator_beta").map_err(|_| MachineError::Invalid("port id"))?,
                PortKind::ElectricalVoltageCurrent,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| MachineError::Invalid("stator_beta port"))?,
            PortSpec::power(
                StableId::new("field").map_err(|_| MachineError::Invalid("port id"))?,
                PortKind::ElectricalVoltageCurrent,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| MachineError::Invalid("field port"))?,
            PortSpec::power(
                StableId::new("rotor").map_err(|_| MachineError::Invalid("port id"))?,
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| MachineError::Invalid("rotor port"))?,
            PortSpec::power(
                StableId::new("stator").map_err(|_| MachineError::Invalid("port id"))?,
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| MachineError::Invalid("stator port"))?,
            PortSpec::heat(
                StableId::new("heat").map_err(|_| MachineError::Invalid("port id"))?,
                PortRole::EffortIn,
            )
            .map_err(|_| MachineError::Invalid("heat port"))?,
        ];
        Ok(Self {
            params,
            budget,
            backtracking_halvings,
            ports,
        })
    }

    /// Frozen machine parameters.
    #[must_use]
    pub const fn parameters(&self) -> WoundFieldParameters {
        self.params
    }

    /// Build an initial [`WoundFieldComponentState`] from physical currents and speeds.
    ///
    /// # Errors
    /// Propagates [`WoundFieldSynchronousMotor::state`] errors.
    pub fn initial_state(
        &self,
        current_dq_a: [f64; 2],
        field_current_a: f64,
        relative_angle_rad: f64,
        shaft_speed_rad_s: [f64; 2],
    ) -> Result<WoundFieldComponentState, MachineError> {
        let motor = WoundFieldSynchronousMotor::new(self.params)
            .map_err(|e| MachineError::Phs(format!("{e:?}")))?;
        let phs = motor
            .state(
                current_dq_a,
                field_current_a,
                relative_angle_rad,
                shaft_speed_rad_s,
            )
            .map_err(|e| MachineError::Phs(format!("{e:?}")))?;
        Ok(WoundFieldComponentState { phs })
    }

    /// Inspect instantaneous currents, fluxes, torque, and speed voltages at `state`.
    ///
    /// # Errors
    /// Propagates [`WoundFieldSynchronousMotor::operating_point`] errors.
    pub fn operating_point(
        &self,
        state: &WoundFieldComponentState,
    ) -> Result<WoundFieldOperatingPoint, MachineError> {
        let motor = WoundFieldSynchronousMotor::new(self.params)
            .map_err(|e| MachineError::Phs(format!("{e:?}")))?;
        motor
            .operating_point(&state.phs)
            .map_err(|e| MachineError::Phs(format!("{e:?}")))
    }
}

impl Component for WoundFieldMachineComponent {
    type State = WoundFieldComponentState;
    type Error = MachineError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-em::machines::wound_field::WoundFieldMachineComponent",
        state_family: "wound-field-synchronous-machine",
        schema_grammar: "6-state port-Hamiltonian [lambda_alpha, lambda_beta, lambda_f, theta, p_r, p_s]",
        codec_grammar: "6 IEEE-754 f64 bit words (-0.0 normalized to +0.0)",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &WoundFieldComponentState) -> Result<f64, MachineError> {
        if !state.phs.iter().all(|v| v.is_finite()) {
            return Err(MachineError::Numerical("wound-field state is non-finite"));
        }
        let motor = WoundFieldSynchronousMotor::new(self.params)
            .map_err(|e| MachineError::Phs(format!("{e:?}")))?;
        let e = motor.system().hamiltonian(&state.phs);
        if !e.is_finite() {
            return Err(MachineError::Numerical(
                "wound-field stored energy is non-finite",
            ));
        }
        Ok(e)
    }

    fn propose(
        &self,
        old: &WoundFieldComponentState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut WoundFieldComponentState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, MachineError> {
        cx.checkpoint().map_err(|_| MachineError::Cancelled)?;
        if inputs.len() != 6 || outputs.len() != 6 {
            return Err(MachineError::Invalid(
                "WoundFieldMachineComponent requires 6 inputs and 6 outputs",
            ));
        }
        if !(dt_s.is_finite() && dt_s > 0.0)
            || !inputs.iter().all(|v| v.is_finite())
            || inputs[5] <= 0.0
        {
            return Err(MachineError::Invalid(
                "invalid dt_s, non-finite port input, or non-positive sink temperature",
            ));
        }
        let phs_inputs = [inputs[0], inputs[1], inputs[2], inputs[3], inputs[4]];
        let motor = WoundFieldSynchronousMotor::new(self.params)
            .map_err(|e| MachineError::Phs(format!("{e:?}")))?;
        let mut prepared = motor
            .prepare_controlled(self.budget, self.backtracking_halvings, || {
                cx.checkpoint().is_err()
            })
            .map_err(|e| MachineError::Phs(format!("{e:?}")))?;

        let mut next_phs = [0.0_f64; 6];
        let mut port_out = [0.0_f64; 5];
        let step = prepared
            .step_controlled(
                &old.phs,
                &phs_inputs,
                dt_s,
                &mut next_phs,
                &mut port_out,
                || cx.checkpoint().is_err(),
            )
            .map_err(|e| MachineError::Phs(format!("{e:?}")))?;

        let dissipated_j =
            (step.stator_copper_heat_j + step.field_copper_heat_j + step.bearing_heat_j).max(0.0);
        let heat_port_in_w = -dissipated_j / dt_s;
        let t_sink_k = inputs[5];

        let e_old = prepared.system().hamiltonian(&old.phs);
        let e_new = prepared.system().hamiltonian(&next_phs);
        let stored_change_j = e_new - e_old;

        let wire_energy_in_j = dt_s
            * (inputs[0] * port_out[0]
                + inputs[1] * port_out[1]
                + inputs[2] * port_out[2]
                + inputs[3] * port_out[3]
                + inputs[4] * port_out[4]
                + heat_port_in_w);
        let numerical_loss_j = wire_energy_in_j - stored_change_j;
        let entropy_generated_j_per_k = (dissipated_j / t_sink_k).max(0.0);
        let scale = (wire_energy_in_j.abs() + stored_change_j.abs() + dissipated_j.abs()).max(1.0);
        let energy_tolerance_j = 1e-8 * scale;

        if ![
            stored_change_j,
            dissipated_j,
            numerical_loss_j,
            entropy_generated_j_per_k,
            heat_port_in_w,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(MachineError::Numerical(
                "wound-field component receipt is non-finite",
            ));
        }

        new.phs = next_phs;
        outputs[..5].copy_from_slice(&port_out);
        outputs[5] = heat_port_in_w;

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j,
            entropy_generated_j_per_k,
            energy_tolerance_j,
            residual: step.native.solver_residual,
            tolerance: self.budget.relative,
        }))
    }

    fn encode_state(&self, state: &WoundFieldComponentState, words: &mut Vec<u64>) -> bool {
        if !state.phs.iter().all(|v| v.is_finite()) {
            return false;
        }
        for &v in &state.phs {
            let norm = if v == 0.0 { 0.0_f64 } else { v };
            words.push(norm.to_bits());
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<WoundFieldComponentState> {
        if words.len() != 6 {
            return None;
        }
        let mut phs = [0.0_f64; 6];
        for (dst, &w) in phs.iter_mut().zip(words) {
            let v = f64::from_bits(w);
            if !v.is_finite() {
                return None;
            }
            *dst = if v == 0.0 { 0.0 } else { v };
        }
        Some(WoundFieldComponentState { phs })
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(u64::from_le_bytes(*b"wfsm0001"));
        for v in [
            self.params.d_inductance_h,
            self.params.q_inductance_h,
            self.params.field_inductance_h,
            self.params.mutual_df_inductance_h,
            self.params.stator_resistance_ohm,
            self.params.field_resistance_ohm,
            self.params.rotor_inertia_kg_m2,
            self.params.stator_inertia_kg_m2,
            self.params.bearing_drag_nm_s_per_rad,
        ] {
            words.push(v.to_bits());
        }
        words.push(u64::from(self.params.pole_pairs));
    }
}
