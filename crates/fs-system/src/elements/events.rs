//! Hybrid event-triggered elements sharing the driver's guard-bisection and
//! atomic-reset contract:
//! - [`BouncingBody`]: 1-DOF mass with unilateral floor impact, card-backed
//!   Newton restitution, and heat-port dissipation booking.
//! - [`PhaseChangeCell`]: 1-DOF solid/mushy/liquid enthalpy cell with
//!   guard-located solidus and liquidus phase-front mode transitions.
//! - [`ThresholdSwitch`]: voltage-threshold electrical switch with optional
//!   release hysteresis and ohmic heat port.

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_matdb::{InterfaceSystemCard, PropertyValue};
use fs_ports::PortKind;
use fs_ports::component::{
    Class, Component, GuardDirection, HeatImpulseReceipt, PortRole, PortSpec, PortTangent,
    Proposal, Receipt, ResetReceipt,
};
use fs_qty::Dims;

use super::{
    ElementError, finite, heat, inputs_finite, nonnegative, port, positive, roundoff, temperature,
};

/// Default post-impact rebound speed [m/s] below which an inelastic bounce
/// settles on the floor instead of Zeno chattering.
const DEFAULT_SETTLE_VELOCITY_M_S: f64 = 1.0e-9;

/// Accepted state of a [`BouncingBody`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BouncingState {
    /// Position along the 1-DOF coordinate [m].
    pub position_m: f64,
    /// Velocity along the 1-DOF coordinate [m/s].
    pub velocity_m_s: f64,
    /// Count of unilateral floor impacts processed through `apply_reset`.
    pub bounces: u64,
    /// True once an inelastic impact leaves the body arrested on the floor.
    pub settled: bool,
}

impl BouncingState {
    /// Construct a free-flight state with zero recorded impacts.
    #[must_use]
    pub const fn new(position_m: f64, velocity_m_s: f64) -> Self {
        Self {
            position_m,
            velocity_m_s,
            bounces: 0,
            settled: false,
        }
    }
}

/// A 1-DOF mass above a unilateral floor at `floor_m`, governed by Newton
/// restitution `e` in `[0, 1]` and booking every impact's mechanical energy
/// loss `0.5 * m * (1 - e^2) * v^2` as an instantaneous heat impulse on its
/// `heat` port.
///
/// Ports:
/// - `p` (`MechanicalForceVelocity`, `EffortIn`): receives external force [N],
///   returns step-mean velocity [m/s].
/// - `heat` (`Heat`, `EffortIn`): receives route temperature [K], returns
///   smooth heat rate [W] (zero during flight; impact dissipation leaves this
///   port during `apply_reset`).
///
/// # No-claim boundaries
/// - Models instantaneous rigid-body restitution at a fixed 1-DOF plane; does
///   not model finite contact duration, oblique tangential impulse, or elastic
///   wave propagation inside the body or floor.
/// - Position is not clamped during impact resets; sub-tolerance penetration
///   within the driver's event bracket is preserved to keep any attached
///   springs kinematically consistent.
#[derive(Debug, Clone)]
pub struct BouncingBody {
    mass_kg: f64,
    floor_m: f64,
    restitution: f64,
    settle_velocity_m_s: f64,
    card_hash: Option<[u8; 32]>,
    ports: [PortSpec; 2],
}

impl BouncingBody {
    /// Construct a bouncing body with explicit mass, floor coordinate, and
    /// dimensionless Newton restitution `restitution` in `[0, 1]`.
    ///
    /// # Errors
    /// Refuses non-positive mass, non-finite floor, or restitution outside `[0, 1]`.
    pub fn new(mass_kg: f64, floor_m: f64, restitution: f64) -> Result<Self, ElementError> {
        let mass_kg = positive("mass_kg", mass_kg)?;
        let floor_m = finite("floor_m", floor_m)?;
        if !(restitution.is_finite() && (0.0..=1.0).contains(&restitution)) {
            return Err(ElementError::Parameter {
                name: "restitution",
                value: restitution,
            });
        }
        Ok(Self {
            mass_kg,
            floor_m,
            restitution,
            settle_velocity_m_s: DEFAULT_SETTLE_VELOCITY_M_S,
            card_hash: None,
            ports: [
                port(
                    "p",
                    Some(PortKind::MechanicalForceVelocity),
                    PortRole::EffortIn,
                ),
                heat("heat", PortRole::EffortIn),
            ],
        })
    }

    /// Construct a bouncing body whose Newton restitution `restitution` is read
    /// directly from a contact [`InterfaceSystemCard`] (`Dims::NONE` scalar
    /// claim in `[0, 1]`). The card's content hash joins the component's
    /// durable problem identity.
    ///
    /// # Errors
    /// Refuses invalid mass/floor, a missing or ambiguous `"restitution"`
    /// claim, non-scalar or wrong-dimension claims, or values outside `[0, 1]`.
    pub fn from_contact_card(
        mass_kg: f64,
        floor_m: f64,
        card: &InterfaceSystemCard,
    ) -> Result<Self, ElementError> {
        let claims = card.claims_for("restitution");
        let [(_, claim)] = claims.as_slice() else {
            return Err(ElementError::Law {
                reason: format!(
                    "contact card must declare exactly one `restitution` claim, found {}",
                    claims.len()
                ),
            });
        };
        let restitution = match claim.value {
            PropertyValue::Scalar { value, dims } if dims == Dims::NONE => value,
            PropertyValue::Scalar { dims, .. } => {
                return Err(ElementError::Law {
                    reason: format!(
                        "contact card `restitution` claim must be dimensionless, got {dims:?}"
                    ),
                });
            }
            _ => {
                return Err(ElementError::Law {
                    reason: "contact card `restitution` claim must be a scalar value".to_owned(),
                });
            }
        };
        let mut body = Self::new(mass_kg, floor_m, restitution)?;
        body.card_hash = Some(*card.content_hash().as_bytes());
        Ok(body)
    }

    /// Override the post-impact rebound speed [m/s] below which an inelastic
    /// bounce arrests on the floor.
    ///
    /// # Errors
    /// Refuses negative or non-finite thresholds.
    pub fn with_settle_velocity(mut self, velocity_m_s: f64) -> Result<Self, ElementError> {
        self.settle_velocity_m_s = nonnegative("settle_velocity_m_s", velocity_m_s)?;
        Ok(self)
    }

    /// Mass [kg].
    #[must_use]
    pub const fn mass_kg(&self) -> f64 {
        self.mass_kg
    }

    /// Unilateral floor coordinate [m].
    #[must_use]
    pub const fn floor_m(&self) -> f64 {
        self.floor_m
    }

    /// Coefficient of restitution in `[0, 1]`.
    #[must_use]
    pub const fn restitution(&self) -> f64 {
        self.restitution
    }
}

impl Component for BouncingBody {
    type State = BouncingState;
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::BouncingBody",
        state_family: "bouncing-motion",
        schema_grammar: "position_m f64; velocity_m_s f64; bounces u64; settled bool",
        codec_grammar: "four u64 words: position bits, velocity bits, bounces, settled flag",
        codec_version: 1,
    });

    fn encode_state(&self, state: &BouncingState, words: &mut Vec<u64>) -> bool {
        if !(state.position_m.is_finite()
            && state.velocity_m_s.is_finite()
            && self.stored_energy_j(state).is_ok_and(f64::is_finite))
        {
            return false;
        }
        words.extend([
            state.position_m.to_bits(),
            state.velocity_m_s.to_bits(),
            state.bounces,
            u64::from(state.settled),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<BouncingState> {
        let &[pos, vel, bounces, settled] = words else {
            return None;
        };
        let settled = match settled {
            0 => false,
            1 => true,
            _ => return None,
        };
        let state = BouncingState {
            position_m: f64::from_bits(pos),
            velocity_m_s: f64::from_bits(vel),
            bounces,
            settled,
        };
        (state.position_m.is_finite()
            && state.velocity_m_s.is_finite()
            && self.stored_energy_j(&state).is_ok_and(f64::is_finite))
        .then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.mass_kg.to_bits(),
            self.floor_m.to_bits(),
            self.restitution.to_bits(),
            self.settle_velocity_m_s.to_bits(),
            u64::from(self.card_hash.is_some()),
        ]);
        if let Some(hash) = self.card_hash {
            for &bytes in hash.as_chunks::<8>().0 {
                words.push(u64::from_le_bytes(bytes));
            }
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &BouncingState) -> Result<f64, ElementError> {
        finite(
            "bouncing body kinetic energy [J]",
            0.5 * self.mass_kg * state.velocity_m_s * state.velocity_m_s,
        )
    }

    fn propose(
        &self,
        old: &BouncingState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut BouncingState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        positive("dt_s", dt_s)?;
        inputs_finite(inputs)?;
        let force_n = inputs[0];
        let _kelvin = temperature(inputs[1])?;
        if old.settled && force_n <= 0.0 {
            *new = BouncingState {
                position_m: old.position_m,
                velocity_m_s: 0.0,
                bounces: old.bounces,
                settled: true,
            };
            outputs[0] = 0.0;
            outputs[1] = 0.0;
            return Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)));
        }
        let dv = finite("velocity increment [m/s]", dt_s * force_n / self.mass_kg)?;
        let v_new = finite("new velocity [m/s]", old.velocity_m_s + dv)?;
        let v_mean = 0.5 * (old.velocity_m_s + v_new);
        let y_new = finite("new position [m]", old.position_m + dt_s * v_mean)?;
        *new = BouncingState {
            position_m: y_new,
            velocity_m_s: v_new,
            bounces: old.bounces,
            settled: false,
        };
        outputs[0] = v_mean;
        outputs[1] = 0.0;
        let stored_change_j = finite("kinetic energy change [J]", self.mass_kg * v_mean * dv)?;
        let scale = 0.5 * self.mass_kg * (old.velocity_m_s * old.velocity_m_s + v_new * v_new)
            + (force_n * v_mean * dt_s).abs();
        Ok(Proposal::Step(Receipt::lossless(
            stored_change_j,
            roundoff(scale),
        )))
    }

    fn guard_count(&self) -> usize {
        1
    }

    fn guard_direction(&self, _index: usize) -> GuardDirection {
        GuardDirection::Falling
    }

    fn eval_guards(&self, state: &BouncingState, out: &mut [f64]) -> Result<(), ElementError> {
        let gap = state.position_m - self.floor_m;
        // Strictly positive while rising away from the floor (preventing
        // spurious AtStart triggers after an impact reset), continuous at
        // v = 0 above the floor, and identically `y - floor_m` during descent.
        out[0] = if state.settled {
            1.0
        } else if state.velocity_m_s > 0.0 {
            gap.max(0.0) + state.velocity_m_s
        } else {
            gap
        };
        Ok(())
    }

    fn apply_reset(
        &self,
        old: &BouncingState,
        inputs: &[f64],
        triggered: &[usize],
        new: &mut BouncingState,
        cx: &Cx<'_>,
    ) -> Result<ResetReceipt, ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        let kelvin = temperature(inputs[1])?;
        if !triggered.contains(&0) || old.settled || old.velocity_m_s >= 0.0 {
            *new = *old;
            return Ok(ResetReceipt::mode_switch(0.0));
        }
        let v_in = old.velocity_m_s;
        let e = self.restitution;
        let v_rebound = -e * v_in;
        let settled = e < 1.0 && v_rebound <= self.settle_velocity_m_s;
        let v_out = if settled { 0.0 } else { v_rebound };
        let e_old = 0.5 * self.mass_kg * v_in * v_in;
        let e_new = 0.5 * self.mass_kg * v_out * v_out;
        let dissipated_j = if settled {
            e_old
        } else {
            0.5 * self.mass_kg * ((1.0 - e) * (1.0 + e)) * v_in * v_in
        };
        *new = BouncingState {
            position_m: old.position_m,
            velocity_m_s: v_out,
            bounces: old.bounces.saturating_add(1),
            settled,
        };
        Ok(ResetReceipt::impact(
            dissipated_j,
            1,
            kelvin,
            roundoff(e_old + e_new),
        ))
    }
}

impl PortTangent for BouncingBody {
    fn jvp(
        &self,
        old: &BouncingState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        if old.settled && inputs[0] <= 0.0 {
            d_outputs[0] = 0.0;
        } else {
            d_outputs[0] = 0.5 * dt_s / self.mass_kg * d_inputs[0];
        }
        d_outputs[1] = 0.0;
        Ok(())
    }

    fn vjp(
        &self,
        old: &BouncingState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        if old.settled && inputs[0] <= 0.0 {
            bar_inputs[0] = 0.0;
        } else {
            bar_inputs[0] = 0.5 * dt_s / self.mass_kg * bar_outputs[0];
        }
        bar_inputs[1] = 0.0;
        Ok(())
    }
}

/// Active phase branch of a [`PhaseChangeCell`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhaseMode {
    /// Solid phase (`H <= H_solidus`, sensible capacity `m * c_solid`).
    Solid,
    /// Two-phase isothermal plateau (`H_solidus <= H <= H_liquidus`, `T = T_melt`).
    Mushy,
    /// Liquid phase (`H >= H_liquidus`, sensible capacity `m * c_liquid`).
    Liquid,
}

/// Accepted state of a [`PhaseChangeCell`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhaseChangeState {
    /// Total stored enthalpy [J] relative to `T = 0 K` solid datum.
    pub enthalpy_j: f64,
    /// Active discrete phase branch.
    pub mode: PhaseMode,
    /// Count of solidus/liquidus phase-front transitions processed by resets
    /// or crossed by instantaneous heat absorption.
    pub transitions: u64,
}

/// A 1-DOF thermal phase-change cell with distinct solid/liquid specific heats
/// and an isothermal latent-heat plateau, crossing solidus and liquidus fronts
/// through the driver's shared guard-bisection and atomic-reset path.
///
/// Port:
/// - `heat` (`Heat`, `FlowIn`): receives heat rate [W], returns midpoint
///   temperature [K] on the active phase branch.
/// - The same port accepts instantaneous nonnegative heat impulses. An
///   impulse can cross either or both phase fronts without advancing time;
///   it returns the entropy-conjugate temperature over the complete jump.
///
/// # No-claim boundaries
/// - Models a spatially lumped equilibrium phase-change cell with constant
///   solid and liquid heat capacities and a single isothermal melting
///   temperature; does not model spatial Stefan front conduction, undercooling,
///   or volume-change work.
#[derive(Debug, Clone)]
pub struct PhaseChangeCell {
    mass_kg: f64,
    c_solid_j_kg_k: f64,
    c_liquid_j_kg_k: f64,
    t_melt_k: f64,
    latent_heat_j_kg: f64,
    h_solidus_j: f64,
    h_liquidus_j: f64,
    ports: [PortSpec; 1],
}

impl PhaseChangeCell {
    /// Construct a lumped solid/mushy/liquid phase-change cell.
    ///
    /// # Errors
    /// Refuses any non-positive or non-finite physical parameter or enthalpy
    /// threshold overflow.
    pub fn new(
        mass_kg: f64,
        c_solid_j_kg_k: f64,
        c_liquid_j_kg_k: f64,
        t_melt_k: f64,
        latent_heat_j_kg: f64,
    ) -> Result<Self, ElementError> {
        let mass_kg = positive("mass_kg", mass_kg)?;
        let c_solid_j_kg_k = positive("c_solid_j_kg_k", c_solid_j_kg_k)?;
        let c_liquid_j_kg_k = positive("c_liquid_j_kg_k", c_liquid_j_kg_k)?;
        let t_melt_k = temperature(t_melt_k)?;
        let latent_heat_j_kg = positive("latent_heat_j_kg", latent_heat_j_kg)?;
        let h_solidus_j = positive("h_solidus_j", mass_kg * c_solid_j_kg_k * t_melt_k)?;
        let latent_j = positive("latent_energy_j", mass_kg * latent_heat_j_kg)?;
        let h_liquidus_j = positive("h_liquidus_j", h_solidus_j + latent_j)?;
        Ok(Self {
            mass_kg,
            c_solid_j_kg_k,
            c_liquid_j_kg_k,
            t_melt_k,
            latent_heat_j_kg,
            h_solidus_j,
            h_liquidus_j,
            ports: [heat("heat", PortRole::FlowIn)],
        })
    }

    /// Enthalpy at the solidus boundary [J].
    #[must_use]
    pub const fn h_solidus_j(&self) -> f64 {
        self.h_solidus_j
    }

    /// Enthalpy at the liquidus boundary [J].
    #[must_use]
    pub const fn h_liquidus_j(&self) -> f64 {
        self.h_liquidus_j
    }

    /// Construct a single-phase state at positive temperature `temperature_k`
    /// (strictly below `t_melt_k` for [`PhaseMode::Solid`] or strictly above
    /// `t_melt_k` for [`PhaseMode::Liquid`]).
    ///
    /// # Errors
    /// Refuses non-positive temperature or `temperature_k == t_melt_k` (use
    /// [`Self::state_mushy`] to specify the liquid fraction on the plateau).
    pub fn state_from_temperature(
        &self,
        temperature_k: f64,
    ) -> Result<PhaseChangeState, ElementError> {
        let kelvin = temperature(temperature_k)?;
        if kelvin < self.t_melt_k {
            Ok(PhaseChangeState {
                enthalpy_j: self.mass_kg * self.c_solid_j_kg_k * kelvin,
                mode: PhaseMode::Solid,
                transitions: 0,
            })
        } else if kelvin > self.t_melt_k {
            Ok(PhaseChangeState {
                enthalpy_j: self.h_liquidus_j
                    + self.mass_kg * self.c_liquid_j_kg_k * (kelvin - self.t_melt_k),
                mode: PhaseMode::Liquid,
                transitions: 0,
            })
        } else {
            Err(ElementError::Law {
                reason: "temperature equals t_melt_k; specify liquid fraction via state_mushy"
                    .to_owned(),
            })
        }
    }

    /// Construct a mushy-zone state with liquid mass fraction in `[0, 1]`.
    ///
    /// # Errors
    /// Refuses fractions outside `[0, 1]`.
    pub fn state_mushy(&self, liquid_fraction: f64) -> Result<PhaseChangeState, ElementError> {
        if !(liquid_fraction.is_finite() && (0.0..=1.0).contains(&liquid_fraction)) {
            return Err(ElementError::Parameter {
                name: "liquid_fraction",
                value: liquid_fraction,
            });
        }
        Ok(PhaseChangeState {
            enthalpy_j: self.h_solidus_j + liquid_fraction * (self.h_liquidus_j - self.h_solidus_j),
            mode: PhaseMode::Mushy,
            transitions: 0,
        })
    }

    /// Temperature [K] evaluated on the state's active phase branch.
    #[must_use]
    pub fn temperature_k(&self, state: &PhaseChangeState) -> f64 {
        self.branch_temperature_k(state.mode, state.enthalpy_j)
    }

    /// Liquid mass fraction in `[0, 1]` corresponding to `state`.
    #[must_use]
    pub fn liquid_fraction(&self, state: &PhaseChangeState) -> f64 {
        match state.mode {
            PhaseMode::Solid => 0.0,
            PhaseMode::Liquid => 1.0,
            PhaseMode::Mushy => ((state.enthalpy_j - self.h_solidus_j)
                / (self.h_liquidus_j - self.h_solidus_j))
                .clamp(0.0, 1.0),
        }
    }

    fn branch_temperature_k(&self, mode: PhaseMode, enthalpy_j: f64) -> f64 {
        match mode {
            PhaseMode::Solid => enthalpy_j / (self.mass_kg * self.c_solid_j_kg_k),
            PhaseMode::Mushy => self.t_melt_k,
            PhaseMode::Liquid => {
                self.t_melt_k
                    + (enthalpy_j - self.h_liquidus_j) / (self.mass_kg * self.c_liquid_j_kg_k)
            }
        }
    }

    fn branch_inv_capacity(&self, mode: PhaseMode) -> f64 {
        match mode {
            PhaseMode::Solid => 1.0 / (self.mass_kg * self.c_solid_j_kg_k),
            PhaseMode::Mushy => 0.0,
            PhaseMode::Liquid => 1.0 / (self.mass_kg * self.c_liquid_j_kg_k),
        }
    }
}

impl Component for PhaseChangeCell {
    type State = PhaseChangeState;
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::PhaseChangeCell",
        state_family: "enthalpy-phase",
        schema_grammar: "enthalpy_j f64; mode u64 (0=Solid,1=Mushy,2=Liquid); transitions u64",
        codec_grammar: "three u64 words: enthalpy bits, mode tag, transitions",
        codec_version: 1,
    });

    fn encode_state(&self, state: &PhaseChangeState, words: &mut Vec<u64>) -> bool {
        if !state.enthalpy_j.is_finite() {
            return false;
        }
        let tag = match state.mode {
            PhaseMode::Solid => 0_u64,
            PhaseMode::Mushy => 1_u64,
            PhaseMode::Liquid => 2_u64,
        };
        words.extend([state.enthalpy_j.to_bits(), tag, state.transitions]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<PhaseChangeState> {
        let &[h, tag, transitions] = words else {
            return None;
        };
        let mode = match tag {
            0 => PhaseMode::Solid,
            1 => PhaseMode::Mushy,
            2 => PhaseMode::Liquid,
            _ => return None,
        };
        let enthalpy_j = f64::from_bits(h);
        enthalpy_j.is_finite().then_some(PhaseChangeState {
            enthalpy_j,
            mode,
            transitions,
        })
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.mass_kg.to_bits(),
            self.c_solid_j_kg_k.to_bits(),
            self.c_liquid_j_kg_k.to_bits(),
            self.t_melt_k.to_bits(),
            self.latent_heat_j_kg.to_bits(),
        ]);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &PhaseChangeState) -> Result<f64, ElementError> {
        finite("phase-change cell enthalpy [J]", state.enthalpy_j)
    }

    fn propose(
        &self,
        old: &PhaseChangeState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut PhaseChangeState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        positive("dt_s", dt_s)?;
        inputs_finite(inputs)?;
        let t_old = temperature(self.branch_temperature_k(old.mode, old.enthalpy_j))?;
        let heat_j = finite("phase-change heat increment [J]", dt_s * inputs[0])?;
        let h_new = finite("phase-change enthalpy [J]", old.enthalpy_j + heat_j)?;
        let t_new = self.branch_temperature_k(old.mode, h_new);
        if !(t_new.is_finite() && t_new > 0.0) {
            return Ok(Proposal::Shorten { dt_s: 0.5 * dt_s });
        }
        *new = PhaseChangeState {
            enthalpy_j: h_new,
            mode: old.mode,
            transitions: old.transitions,
        };
        outputs[0] = 0.5 * (t_old + t_new);
        let scale = old.enthalpy_j.abs() + h_new.abs() + heat_j.abs();
        Ok(Proposal::Step(Receipt::lossless(heat_j, roundoff(scale))))
    }

    fn guard_count(&self) -> usize {
        4
    }

    fn guard_direction(&self, index: usize) -> GuardDirection {
        match index {
            0 | 1 => GuardDirection::Rising,
            _ => GuardDirection::Falling,
        }
    }

    fn eval_guards(&self, state: &PhaseChangeState, out: &mut [f64]) -> Result<(), ElementError> {
        // Guard 0 (Rising): Solid -> Mushy at H = H_solidus
        out[0] = if state.mode == PhaseMode::Solid {
            state.enthalpy_j - self.h_solidus_j
        } else {
            1.0
        };
        // Guard 1 (Rising): Mushy -> Liquid at H = H_liquidus
        out[1] = if state.mode == PhaseMode::Mushy {
            state.enthalpy_j - self.h_liquidus_j
        } else {
            1.0
        };
        // Guard 2 (Falling): Liquid -> Mushy at H = H_liquidus
        out[2] = if state.mode == PhaseMode::Liquid {
            state.enthalpy_j - self.h_liquidus_j
        } else {
            -1.0
        };
        // Guard 3 (Falling): Mushy -> Solid at H = H_solidus
        out[3] = if state.mode == PhaseMode::Mushy {
            state.enthalpy_j - self.h_solidus_j
        } else {
            -1.0
        };
        Ok(())
    }

    fn apply_reset(
        &self,
        old: &PhaseChangeState,
        _inputs: &[f64],
        triggered: &[usize],
        new: &mut PhaseChangeState,
        cx: &Cx<'_>,
    ) -> Result<ResetReceipt, ElementError> {
        cx.checkpoint()?;
        let next_mode = match old.mode {
            PhaseMode::Solid if triggered.contains(&0) => PhaseMode::Mushy,
            PhaseMode::Mushy if triggered.contains(&1) => PhaseMode::Liquid,
            PhaseMode::Liquid if triggered.contains(&2) => PhaseMode::Mushy,
            PhaseMode::Mushy if triggered.contains(&3) => PhaseMode::Solid,
            same => same,
        };
        *new = PhaseChangeState {
            enthalpy_j: old.enthalpy_j,
            mode: next_mode,
            transitions: if next_mode == old.mode {
                old.transitions
            } else {
                old.transitions.saturating_add(1)
            },
        };
        Ok(ResetReceipt::mode_switch(0.0))
    }

    fn receive_heat_impulse(
        &self,
        old: &PhaseChangeState,
        port: usize,
        heat_j: f64,
        new: &mut PhaseChangeState,
        cx: &Cx<'_>,
    ) -> Result<Option<HeatImpulseReceipt>, ElementError> {
        cx.checkpoint()?;
        if port != 0 {
            return Ok(None);
        }
        nonnegative("phase-change heat impulse [J]", heat_j)?;
        let before = positive("phase-change initial enthalpy [J]", old.enthalpy_j)?;
        let old_k = temperature(self.temperature_k(old))?;
        let after = finite("phase-change impulse enthalpy [J]", before + heat_j)?;
        let stored_change_j = after - before;
        let mut endpoint = *old;
        let representative_k = if stored_change_j == 0.0 {
            old_k
        } else {
            // Integrate dS = dH/T on the owner's original three branches.
            // Sensible intervals give C ln(T1/T0); the latent interval
            // gives delta_H / T_melt. No trial duration is introduced.
            let mut entropy_j_k = 0.0;
            let solid_end = after.min(self.h_solidus_j);
            if before < solid_end {
                entropy_j_k += self.mass_kg
                    * self.c_solid_j_kg_k
                    * ((solid_end - before) / before).ln_1p();
            }
            let latent_start = before.max(self.h_solidus_j);
            let latent_end = after.min(self.h_liquidus_j);
            if latent_start < latent_end {
                entropy_j_k += (latent_end - latent_start) / self.t_melt_k;
            }
            let liquid_start = before.max(self.h_liquidus_j);
            if liquid_start < after {
                let capacity = self.mass_kg * self.c_liquid_j_kg_k;
                let start_k =
                    self.t_melt_k + (liquid_start - self.h_liquidus_j) / capacity;
                entropy_j_k +=
                    capacity * (((after - liquid_start) / capacity) / start_k).ln_1p();
            }
            positive("phase-change impulse entropy [J/K]", entropy_j_k)?;
            endpoint.enthalpy_j = after;
            endpoint.mode = if after < self.h_solidus_j {
                PhaseMode::Solid
            } else if after < self.h_liquidus_j {
                PhaseMode::Mushy
            } else {
                PhaseMode::Liquid
            };
            let rank = |mode| match mode {
                PhaseMode::Solid => 0_u64,
                PhaseMode::Mushy => 1,
                PhaseMode::Liquid => 2,
            };
            endpoint.transitions = old
                .transitions
                .saturating_add(rank(endpoint.mode).saturating_sub(rank(old.mode)));
            temperature(self.temperature_k(&endpoint))?;
            temperature(stored_change_j / entropy_j_k)?
        };
        let mut receipt = Receipt::lossless(
            stored_change_j,
            roundoff(before.abs() + after.abs() + heat_j),
        );
        receipt.numerical_loss_j = heat_j - stored_change_j;
        finite(
            "phase-change impulse energy allowance [J]",
            receipt.energy_tolerance_j,
        )?;
        cx.checkpoint()?;
        *new = endpoint;
        Ok(Some(HeatImpulseReceipt {
            receipt,
            temperature_k: representative_k,
        }))
    }
}

impl PortTangent for PhaseChangeCell {
    fn jvp(
        &self,
        old: &PhaseChangeState,
        dt_s: f64,
        _inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        d_outputs[0] = 0.5 * dt_s * self.branch_inv_capacity(old.mode) * d_inputs[0];
        Ok(())
    }

    fn vjp(
        &self,
        old: &PhaseChangeState,
        dt_s: f64,
        _inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        bar_inputs[0] = 0.5 * dt_s * self.branch_inv_capacity(old.mode) * bar_outputs[0];
        Ok(())
    }
}

/// Active conduction state of a [`ThresholdSwitch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwitchMode {
    /// Open circuit (`i = 0`).
    Open,
    /// Conducting (`i = g_on * V`, ohmic heat `g_on * V^2` emitted on `heat`).
    Closed,
}

/// Accepted state of a [`ThresholdSwitch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThresholdSwitchState {
    /// Active discrete conduction state.
    pub mode: SwitchMode,
    /// End-of-step terminal voltage [V] tracked by the midpoint relation
    /// `v_end = 2 * v_mean - v_start`. Initialize to the circuit's starting
    /// terminal voltage at `t = 0`.
    pub terminal_voltage_v: f64,
    /// Count of switching events processed through `apply_reset`.
    pub switches: u64,
}

impl ThresholdSwitchState {
    /// Construct an initial open switch at `initial_voltage_v`.
    #[must_use]
    pub const fn open(initial_voltage_v: f64) -> Self {
        Self {
            mode: SwitchMode::Open,
            terminal_voltage_v: initial_voltage_v,
            switches: 0,
        }
    }

    /// Construct an initial closed switch at `initial_voltage_v`.
    #[must_use]
    pub const fn closed(initial_voltage_v: f64) -> Self {
        Self {
            mode: SwitchMode::Closed,
            terminal_voltage_v: initial_voltage_v,
            switches: 0,
        }
    }
}

/// A voltage-threshold electrical switch using the driver's shared
/// guard-bisection and atomic-reset path, with optional release hysteresis and
/// exact ohmic dissipation booked to its `heat` port when closed.
///
/// Ports:
/// - `p` (`ElectricalVoltageCurrent`, `EffortIn`): receives terminal voltage
///   [V] from a common-effort node (e.g. a capacitor), returns current [A]
///   positive into the switch.
/// - `heat` (`Heat`, `EffortIn`): receives route temperature [K], returns
///   ohmic heat rate `-g_on * V^2` [W] when closed (`0` when open).
///
/// # No-claim boundaries
/// - Uses the midpoint relation `v_end = 2 * v_mean - v_start` to track
///   terminal voltage, which is exact for continuous midpoint storage nodes
///   (such as `Storage` capacitors) and second-order for smooth voltage drives.
///   It does not model discontinuous voltage jumps across purely resistive
///   dividers without storage, contact arcing, or switching transient capacitance.
#[derive(Debug, Clone)]
pub struct ThresholdSwitch {
    conductance_on_s: f64,
    trip_voltage_v: f64,
    release_voltage_v: Option<f64>,
    ports: [PortSpec; 2],
}

impl ThresholdSwitch {
    /// Construct a latching threshold switch that closes when
    /// `|V| >= trip_voltage_v` with closed conductance `conductance_on_s` [S].
    ///
    /// # Errors
    /// Refuses non-positive or non-finite conductance or trip voltage.
    pub fn new(conductance_on_s: f64, trip_voltage_v: f64) -> Result<Self, ElementError> {
        Ok(Self {
            conductance_on_s: positive("conductance_on_s", conductance_on_s)?,
            trip_voltage_v: positive("trip_voltage_v", trip_voltage_v)?,
            release_voltage_v: None,
            ports: [
                port(
                    "p",
                    Some(PortKind::ElectricalVoltageCurrent),
                    PortRole::EffortIn,
                ),
                heat("heat", PortRole::EffortIn),
            ],
        })
    }

    /// Enable hysteretic release: once closed, the switch re-opens when
    /// `|V| <= release_voltage_v` (`0 < release_voltage_v < trip_voltage_v`).
    ///
    /// # Errors
    /// Refuses non-positive, non-finite, or `>= trip_voltage_v` release thresholds.
    pub fn with_hysteresis(mut self, release_voltage_v: f64) -> Result<Self, ElementError> {
        let v_rel = positive("release_voltage_v", release_voltage_v)?;
        if !(v_rel < self.trip_voltage_v) {
            return Err(ElementError::Parameter {
                name: "release_voltage_v",
                value: v_rel,
            });
        }
        self.release_voltage_v = Some(v_rel);
        Ok(self)
    }
}

impl Component for ThresholdSwitch {
    type State = ThresholdSwitchState;
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::ThresholdSwitch",
        state_family: "threshold-switch",
        schema_grammar: "mode u64 (0=Open,1=Closed); terminal_voltage_v f64; switches u64",
        codec_grammar: "three u64 words: mode tag, terminal_voltage_v bits, switches",
        codec_version: 1,
    });

    fn encode_state(&self, state: &ThresholdSwitchState, words: &mut Vec<u64>) -> bool {
        if !state.terminal_voltage_v.is_finite() {
            return false;
        }
        let tag = match state.mode {
            SwitchMode::Open => 0_u64,
            SwitchMode::Closed => 1_u64,
        };
        words.extend([tag, state.terminal_voltage_v.to_bits(), state.switches]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<ThresholdSwitchState> {
        let &[tag, v_bits, switches] = words else {
            return None;
        };
        let mode = match tag {
            0 => SwitchMode::Open,
            1 => SwitchMode::Closed,
            _ => return None,
        };
        let terminal_voltage_v = f64::from_bits(v_bits);
        terminal_voltage_v
            .is_finite()
            .then_some(ThresholdSwitchState {
                mode,
                terminal_voltage_v,
                switches,
            })
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.conductance_on_s.to_bits(),
            self.trip_voltage_v.to_bits(),
            u64::from(self.release_voltage_v.is_some()),
        ]);
        if let Some(v_rel) = self.release_voltage_v {
            words.push(v_rel.to_bits());
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, _state: &ThresholdSwitchState) -> Result<f64, ElementError> {
        Ok(0.0)
    }

    fn propose(
        &self,
        old: &ThresholdSwitchState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut ThresholdSwitchState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        positive("dt_s", dt_s)?;
        inputs_finite(inputs)?;
        let v_mean = inputs[0];
        let kelvin = temperature(inputs[1])?;
        let v_end = finite(
            "switch terminal voltage [V]",
            2.0 * v_mean - old.terminal_voltage_v,
        )?;
        *new = ThresholdSwitchState {
            mode: old.mode,
            terminal_voltage_v: v_end,
            switches: old.switches,
        };
        match old.mode {
            SwitchMode::Open => {
                outputs[0] = 0.0;
                outputs[1] = 0.0;
                Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
            }
            SwitchMode::Closed => {
                let current_a = finite("switch current [A]", self.conductance_on_s * v_mean)?;
                let loss_w = finite("switch ohmic power [W]", current_a * v_mean)?;
                let dissipated_j = finite("switch ohmic heat [J]", dt_s * loss_w)?;
                outputs[0] = current_a;
                outputs[1] = -loss_w;
                Ok(Proposal::Step(Receipt {
                    stored_change_j: 0.0,
                    dissipated_j,
                    numerical_loss_j: 0.0,
                    entropy_generated_j_per_k: dissipated_j / kelvin,
                    energy_tolerance_j: roundoff(2.0 * dissipated_j),
                    residual: 0.0,
                    tolerance: 0.0,
                }))
            }
        }
    }

    fn guard_count(&self) -> usize {
        if self.release_voltage_v.is_some() {
            2
        } else {
            1
        }
    }

    fn guard_direction(&self, index: usize) -> GuardDirection {
        if index == 0 {
            GuardDirection::Rising
        } else {
            GuardDirection::Falling
        }
    }

    fn eval_guards(
        &self,
        state: &ThresholdSwitchState,
        out: &mut [f64],
    ) -> Result<(), ElementError> {
        out[0] = if state.mode == SwitchMode::Open {
            state.terminal_voltage_v.abs() - self.trip_voltage_v
        } else {
            1.0
        };
        if let Some(v_rel) = self.release_voltage_v {
            out[1] = if state.mode == SwitchMode::Closed {
                state.terminal_voltage_v.abs() - v_rel
            } else {
                -1.0
            };
        }
        Ok(())
    }

    fn apply_reset(
        &self,
        old: &ThresholdSwitchState,
        _inputs: &[f64],
        triggered: &[usize],
        new: &mut ThresholdSwitchState,
        cx: &Cx<'_>,
    ) -> Result<ResetReceipt, ElementError> {
        cx.checkpoint()?;
        let next_mode = match old.mode {
            SwitchMode::Open if triggered.contains(&0) => SwitchMode::Closed,
            SwitchMode::Closed if self.release_voltage_v.is_some() && triggered.contains(&1) => {
                SwitchMode::Open
            }
            same => same,
        };
        *new = ThresholdSwitchState {
            mode: next_mode,
            terminal_voltage_v: old.terminal_voltage_v,
            switches: if next_mode == old.mode {
                old.switches
            } else {
                old.switches.saturating_add(1)
            },
        };
        Ok(ResetReceipt::mode_switch(0.0))
    }
}

impl PortTangent for ThresholdSwitch {
    fn jvp(
        &self,
        old: &ThresholdSwitchState,
        _dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        match old.mode {
            SwitchMode::Open => {
                d_outputs[0] = 0.0;
                d_outputs[1] = 0.0;
            }
            SwitchMode::Closed => {
                d_outputs[0] = self.conductance_on_s * d_inputs[0];
                d_outputs[1] = -2.0 * self.conductance_on_s * inputs[0] * d_inputs[0];
            }
        }
        Ok(())
    }

    fn vjp(
        &self,
        old: &ThresholdSwitchState,
        _dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        match old.mode {
            SwitchMode::Open => {
                bar_inputs[0] = 0.0;
                bar_inputs[1] = 0.0;
            }
            SwitchMode::Closed => {
                bar_inputs[0] = self.conductance_on_s * bar_outputs[0]
                    - 2.0 * self.conductance_on_s * inputs[0] * bar_outputs[1];
                bar_inputs[1] = 0.0;
            }
        }
        Ok(())
    }
}
