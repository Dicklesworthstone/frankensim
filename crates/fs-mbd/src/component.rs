//! The native rigid-body step as a composition-kernel Component.
//!
//! [`RigidBody`] wraps [`RigidBodyIntegrator::step`] behind
//! `fs_ports::component::Component` (contract v0), so a free rigid body can be
//! joined to springs, dampers, joints and heat routes by the kernel in
//! `fs-system` without code written for the combination.
//!
//! Ports, both receiving effort:
//!
//! - `force`: world-frame force on the centre of mass [N], three components.
//!   It returns the midpoint centre-of-mass velocity `(v0 + v1) / 2` [m/s]
//!   (translation-invariant: avoids `ulp(x) / dt` quantization at large world
//!   coordinates and matches `PortTangent`'s exact `dt / (2 m)` slope). Any
//!   coordinate-rounding work difference `F . (dt * v_mid - (x1 - x0))` is
//!   folded into `numerical_loss_j` alongside the integrator's residual.
//! - `torque`: body-frame torque [N m], three components. It returns the mean
//!   body angular velocity `(omega0 + omega1) / 2` [rad/s], which is the
//!   angular increment the midpoint step pairs with a held torque.
//!
//! With these returns the work the kernel books from the wire values equals
//! the integrator's own applied work to roundoff. Stored energy is kinetic
//! plus uniform-gravity potential (zero at the world origin). The receipt
//! books the integrator's work-energy residual as numerical loss: it is
//! splitting and rounding error, not friction or heat.
//!
//! No claim: no contact, constraint or collision is handled here; the split
//! (kick-drift, Verlet) variants of the integrator are not wrapped.
//! [`RigidBody`] also implements `PortTangent` with the exact analytic
//! derivative of the midpoint translational and rotational equations.
//!
//! [`network::ViscousNetwork`] is the second owner here: several bodies and
//! their viscous connectors as one Component, with a heat port per connector.
//! [`relaxation::RelaxationNetwork`] is the third: the same with Maxwell
//! branches, whose elastic memory is part of the state and of the stored
//! energy. Both take a body torque on an opt-in `torque<i>` port, with the
//! same meaning as the `torque` port here.

/// Articulated multi-body tree behind the Component v1 contract.
pub mod articulated;
/// Rotational gear-mesh, backlash, and dry-clutch mechanism Components.
pub mod mechanisms;
/// A damped rigid-body network behind the Component contract.
pub mod network;
/// A rigid-body network with Maxwell memory behind the Component contract.
pub mod relaxation;
pub(crate) mod snapshot;

pub use articulated::{
    ArticulatedTreeComponent, ArticulatedTreeConfig, ArticulatedTreeError,
    ArticulatedTreeIntegrator, ArticulatedTreeState,
};

use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::component::{
    Class, Component, ContractViolation, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};

use crate::{
    DynamicsError, Gravity, MassProperties, RigidBodyIntegrator, RigidBodyState, Vec3, Wrench,
};

/// Why a [`RigidBody`] refused a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RigidBodyRefusal {
    /// The native integrator refused; its error is unchanged.
    Dynamics(DynamicsError),
    /// Cancellation was requested before the step began.
    Cancelled,
}

impl core::fmt::Display for RigidBodyRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Dynamics(error) => write!(f, "rigid-body step refused: {error}"),
            Self::Cancelled => write!(f, "cancelled before the rigid-body step"),
        }
    }
}

impl std::error::Error for RigidBodyRefusal {}

impl From<DynamicsError> for RigidBodyRefusal {
    fn from(error: DynamicsError) -> Self {
        Self::Dynamics(error)
    }
}

/// The fixed port list could not be built. Not reachable for the identifiers
/// and roles this module uses; kept as a value so that nothing here panics.
#[derive(Debug, Clone, PartialEq)]
pub enum PortBuildError {
    /// A port identifier was refused.
    Identifier(fs_ports::CoupleError),
    /// A port specification was refused.
    Port(ContractViolation),
}

impl core::fmt::Display for PortBuildError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Identifier(error) => write!(f, "port identifier refused: {error:?}"),
            Self::Port(violation) => write!(f, "port refused: {violation}"),
        }
    }
}

impl std::error::Error for PortBuildError {}

/// One free rigid body, stepped by the energy-momentum midpoint rule.
#[derive(Debug, Clone)]
pub struct RigidBody {
    integrator: RigidBodyIntegrator,
    properties: MassProperties,
    ports: [PortSpec; 2],
}

impl RigidBody {
    /// A body with the given mass properties under the integrator's gravity.
    ///
    /// # Errors
    /// [`PortBuildError`], which the fixed identifiers and roles used here do
    /// not produce.
    pub fn new(
        integrator: RigidBodyIntegrator,
        properties: MassProperties,
    ) -> Result<Self, PortBuildError> {
        let three = NonZeroUsize::MIN.saturating_add(2);
        let port = |name: &str, kind: PortKind| -> Result<PortSpec, PortBuildError> {
            let id = StableId::new(name).map_err(PortBuildError::Identifier)?;
            PortSpec::power(id, kind, PortRole::EffortIn, three).map_err(PortBuildError::Port)
        };
        Ok(Self {
            integrator,
            properties,
            ports: [
                port("force", PortKind::MechanicalForceVelocity)?,
                port("torque", PortKind::RotationalTorqueAngularVelocity)?,
            ],
        })
    }

    /// Mass properties of the body.
    #[must_use]
    pub const fn properties(&self) -> MassProperties {
        self.properties
    }
}

fn components(vector: Vec3) -> [f64; 3] {
    [vector.x, vector.y, vector.z]
}

/// Coefficients a port list takes in the input vector and in the output
/// vector.
pub(crate) fn widths(ports: &[PortSpec]) -> (usize, usize) {
    ports.iter().fold((0, 0), |(input, output), port| {
        (input + port.input_width(), output + port.output_width())
    })
}

/// A body's torque port on a network: the body, and where its three
/// coefficients start in the input and output vectors.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TorquePort {
    pub(crate) body: usize,
    pub(crate) input: usize,
    pub(crate) output: usize,
}

impl TorquePort {
    /// The port `torque<body>`, appended to `ports`.
    pub(crate) fn declare(body: usize, ports: &mut Vec<PortSpec>) -> Result<Self, PortBuildError> {
        let (input, output) = widths(ports);
        let id = StableId::new(format!("torque{body}")).map_err(PortBuildError::Identifier)?;
        ports.push(
            PortSpec::power(
                id,
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::EffortIn,
                NonZeroUsize::MIN.saturating_add(2),
            )
            .map_err(PortBuildError::Port)?,
        );
        Ok(Self {
            body,
            input,
            output,
        })
    }

    /// The body-frame torque the port received [N m].
    pub(crate) fn held(&self, inputs: &[f64]) -> Vec3 {
        Vec3::new(
            inputs[self.input],
            inputs[self.input + 1],
            inputs[self.input + 2],
        )
    }
}

/// The wrench each of `bodies` bodies of a network holds during a step:
/// the world force its `force<i>` port received (three coefficients per
/// body, at the head of the inputs) and the body torque of its torque port,
/// if it has one.
pub(crate) fn held_wrenches(bodies: usize, torques: &[TorquePort], inputs: &[f64]) -> Vec<Wrench> {
    let mut wrenches = Vec::with_capacity(bodies);
    held_wrenches_into(bodies, torques, inputs, &mut wrenches);
    wrenches
}

/// Allocation-free variant of [`held_wrenches`] writing into caller-owned
/// scratch storage.
pub(crate) fn held_wrenches_into(
    bodies: usize,
    torques: &[TorquePort],
    inputs: &[f64],
    wrenches: &mut Vec<Wrench>,
) {
    wrenches.clear();
    for body in 0..bodies {
        wrenches.push(Wrench {
            force_world: Vec3::new(inputs[3 * body], inputs[3 * body + 1], inputs[3 * body + 2]),
            torque_body: Vec3::ZERO,
        });
    }
    for port in torques {
        wrenches[port.body].torque_body = port.held(inputs);
    }
}

/// The bodies of a network where their drift begins, and what the drift is
/// under.
pub(crate) struct Drift<'a> {
    pub(crate) gravity: Gravity,
    pub(crate) properties: &'a [MassProperties],
    /// Every body after the step's first connector source.
    pub(crate) starts: &'a [RigidBodyState],
    /// The wrench each body holds during the step.
    pub(crate) wrenches: &'a [Wrench],
    pub(crate) dt_s: f64,
}

/// Writes to `outputs` the rate conjugate to each held body torque of a
/// network step, and returns the size [J] of the torque ports' part of the
/// energy allowance.
///
/// A network owner applies a body's wrench during its drift, the native
/// rigid step between the two connector sources, and that step pairs a held
/// body torque with the mean of the body's angular velocities at the two
/// ends of the drift (the `torque` port of [`RigidBody`] returns the same).
/// The owner keeps the bodies where the drift begins and not where it ends,
/// so the drift is repeated here with the integrator call the owner makes:
/// the same inputs, hence the same state.
///
/// The two angular velocities can cancel in their mean while the rounding
/// of each stays, so the allowance is sized by each.
pub(crate) fn torque_rates(
    ports: &[TorquePort],
    drift: &Drift<'_>,
    inputs: &[f64],
    outputs: &mut [f64],
) -> Result<f64, DynamicsError> {
    let integrator = RigidBodyIntegrator::new(drift.gravity);
    let mut allowance_j = 0.0_f64;
    for port in ports {
        let (start, properties, wrench) = (
            drift.starts[port.body],
            drift.properties[port.body],
            drift.wrenches[port.body],
        );
        let receipt = if wrench.torque_body == Vec3::ZERO {
            integrator.step(start, properties, wrench, drift.dt_s)?
        } else {
            integrator.step_cayley(start, properties, wrench, drift.dt_s)?
        };
        let omega = [
            components(properties.angular_velocity_body(start.angular_momentum_body())),
            components(
                properties.angular_velocity_body(receipt.state_after.angular_momentum_body()),
            ),
        ];
        let (mut torque_sq, mut omega_sq) = (0.0_f64, [0.0_f64; 2]);
        for axis in 0..3 {
            outputs[port.output + axis] = 0.5 * (omega[0][axis] + omega[1][axis]);
            torque_sq += inputs[port.input + axis] * inputs[port.input + axis];
            omega_sq[0] += omega[0][axis] * omega[0][axis];
            omega_sq[1] += omega[1][axis] * omega[1][axis];
        }
        allowance_j +=
            0.5 * drift.dt_s * torque_sq.sqrt() * (omega_sq[0].sqrt() + omega_sq[1].sqrt());
    }
    Ok(allowance_j)
}

/// `m (|g_x x| + |g_y y| + |g_z z|)`: the sizes of the terms of the
/// uniform-gravity potential `-m g . x`, whose rounding their sum carries.
pub(crate) fn potential_terms_j(
    gravity: Gravity,
    properties: MassProperties,
    state: RigidBodyState,
) -> f64 {
    let (g, x) = (gravity.acceleration_world(), state.pose().position_world());
    properties.mass() * ((g.x * x.x).abs() + (g.y * x.y).abs() + (g.z * x.z).abs())
}

impl Component for RigidBody {
    type State = RigidBodyState;
    type Error = RigidBodyRefusal;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-mbd::component::RigidBody",
        state_family: "rigid-body",
        schema_grammar: "position xyz; canonical unit quaternion wxyz; world linear momentum xyz; body angular momentum xyz; all f64 with finite native energy",
        codec_grammar: "13 u64 words holding the exact f64 bits in schema order; no quaternion renormalization",
        codec_version: 1,
    });

    fn encode_state(&self, state: &RigidBodyState, words: &mut Vec<u64>) -> bool {
        self.stored_energy_j(state).is_ok_and(f64::is_finite)
            && snapshot::encode_bodies(core::slice::from_ref(state), words)
    }

    fn decode_state(&self, words: &[u64]) -> Option<RigidBodyState> {
        let state = snapshot::decode_bodies(words, 1)?.pop()?;
        self.stored_energy_j(&state)
            .ok()?
            .is_finite()
            .then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        snapshot::push_properties(core::slice::from_ref(&self.properties), words);
        snapshot::push_vec3(self.integrator.gravity().acceleration_world(), words);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &RigidBodyState) -> Result<f64, RigidBodyRefusal> {
        Ok(self
            .integrator
            .diagnostics(*state, self.properties)?
            .mechanical_energy)
    }

    fn propose(
        &self,
        old: &RigidBodyState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut RigidBodyState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, RigidBodyRefusal> {
        cx.checkpoint().map_err(|_| RigidBodyRefusal::Cancelled)?;
        let wrench = Wrench {
            force_world: Vec3::new(inputs[0], inputs[1], inputs[2]),
            torque_body: Vec3::new(inputs[3], inputs[4], inputs[5]),
        };
        let receipt = self.integrator.step(*old, self.properties, wrench, dt_s)?;
        let after = receipt.state_after;
        *new = after;

        let start = components(old.pose().position_world());
        let end = components(after.pose().position_world());
        let inv_mass = 1.0 / self.properties.mass();
        let vel_before = components(old.linear_momentum_world().scale(inv_mass));
        let vel_after = components(after.linear_momentum_world().scale(inv_mass));
        let omega_before = components(
            self.properties
                .angular_velocity_body(old.angular_momentum_body()),
        );
        let omega_after = components(
            self.properties
                .angular_velocity_body(after.angular_momentum_body()),
        );
        let (mut force_sq, mut velocity_sq, mut torque_sq, mut omega_sq) = (0.0_f64, 0.0, 0.0, 0.0);
        let mut pos_round_work_j = 0.0_f64;
        let mut force_pos_j = 0.0_f64;
        for axis in 0..3 {
            // Translation-invariant midpoint velocity avoids `ulp(x) / dt` quantization
            // at nonzero world positions (e.g. flight bodies at altitude) and matches
            // `PortTangent`'s exact `dt / (2 m)` slope.
            let velocity = 0.5 * (vel_before[axis] + vel_after[axis]);
            let omega = 0.5 * (omega_before[axis] + omega_after[axis]);
            outputs[axis] = velocity;
            outputs[3 + axis] = omega;
            pos_round_work_j += inputs[axis] * (velocity * dt_s - (end[axis] - start[axis]));
            force_pos_j += inputs[axis].abs() * (start[axis].abs() + end[axis].abs());
            force_sq += inputs[axis] * inputs[axis];
            velocity_sq += velocity * velocity;
            torque_sq += inputs[3 + axis] * inputs[3 + axis];
            omega_sq += omega * omega;
        }

        // What the owner's tolerance has to cover, term by term:
        // - the kernel's f64 port products. The angular velocity comes out of
        //   a frame rotation, so each component carries roundoff of the whole
        //   vector's size: products of norms, not of components.
        // - the roundoff of `stored_energy_j` at both ends. Kinetic energy
        //   and gravity potential cancel in free fall, so the measured total
        //   is only as exact as its terms, not as itself.
        let work = receipt.work;
        let (before, after_energy) = (receipt.diagnostics_before, receipt.diagnostics_after);
        let paired_j = dt_s * ((force_sq * velocity_sq).sqrt() + (torque_sq * omega_sq).sqrt());
        // The potential is `-m g . x`: three products that cancel when the
        // body sits on a level surface of an oblique field, so their sizes
        // count, not their sum.
        let gravity = self.integrator.gravity();
        let stored_terms_j = before.translational_kinetic_energy
            + before.rotational_kinetic_energy
            + potential_terms_j(gravity, self.properties, *old)
            + after_energy.translational_kinetic_energy
            + after_energy.rotational_kinetic_energy
            + potential_terms_j(gravity, self.properties, after);
        let scale_j = paired_j
            + force_pos_j
            + stored_terms_j
            + work.kinetic_energy_change_j.abs()
            + work.gravitational_potential_energy_change_j.abs()
            + work.work_energy_residual_j.abs();
        Ok(Proposal::Step(Receipt {
            stored_change_j: work.mechanical_energy_change_j,
            dissipated_j: 0.0,
            // `work_energy_residual_j = delta(K + V) - F.(x1 - x0) - tau_work`;
            // adding `F.(dt*v_mid - (x1 - x0))` balances the midpoint wire work exactly.
            numerical_loss_j: pos_round_work_j - work.work_energy_residual_j,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: 64.0 * f64::EPSILON * scale_j + f64::MIN_POSITIVE,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for RigidBody {
    fn jvp(
        &self,
        old: &RigidBodyState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), RigidBodyRefusal> {
        cx.checkpoint().map_err(|_| RigidBodyRefusal::Cancelled)?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(DynamicsError::InvalidStepDuration.into());
        }
        self.integrator.gravity().validate()?;
        old.validate()?;
        self.properties.validate()?;
        let wrench = Wrench {
            force_world: Vec3::new(inputs[0], inputs[1], inputs[2]),
            torque_body: Vec3::new(inputs[3], inputs[4], inputs[5]),
        };
        wrench.validate()?;
        let d_force = Vec3::new(d_inputs[0], d_inputs[1], d_inputs[2]);
        let d_torque = Vec3::new(d_inputs[3], d_inputs[4], d_inputs[5]);
        if !d_force.is_finite() || !d_torque.is_finite() {
            return Err(DynamicsError::NonFinite("rigid_body.jvp_input").into());
        }
        let inv_2m = 0.5 * dt_s / self.properties.mass();
        d_outputs[0] = inv_2m * d_force.x;
        d_outputs[1] = inv_2m * d_force.y;
        d_outputs[2] = inv_2m * d_force.z;
        let d_omega = crate::midpoint_rotation_tangent(
            old.angular_momentum_body(),
            old.pose().orientation(),
            self.properties,
            wrench.torque_body,
            dt_s,
            d_torque,
            false,
        )?;
        d_outputs[3] = d_omega.x;
        d_outputs[4] = d_omega.y;
        d_outputs[5] = d_omega.z;
        Ok(())
    }

    fn vjp(
        &self,
        old: &RigidBodyState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), RigidBodyRefusal> {
        cx.checkpoint().map_err(|_| RigidBodyRefusal::Cancelled)?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(DynamicsError::InvalidStepDuration.into());
        }
        self.integrator.gravity().validate()?;
        old.validate()?;
        self.properties.validate()?;
        let wrench = Wrench {
            force_world: Vec3::new(inputs[0], inputs[1], inputs[2]),
            torque_body: Vec3::new(inputs[3], inputs[4], inputs[5]),
        };
        wrench.validate()?;
        let bar_vel = Vec3::new(bar_outputs[0], bar_outputs[1], bar_outputs[2]);
        let bar_omega = Vec3::new(bar_outputs[3], bar_outputs[4], bar_outputs[5]);
        if !bar_vel.is_finite() || !bar_omega.is_finite() {
            return Err(DynamicsError::NonFinite("rigid_body.vjp_input").into());
        }
        let inv_2m = 0.5 * dt_s / self.properties.mass();
        bar_inputs[0] = inv_2m * bar_vel.x;
        bar_inputs[1] = inv_2m * bar_vel.y;
        bar_inputs[2] = inv_2m * bar_vel.z;
        let bar_torque = crate::midpoint_rotation_tangent(
            old.angular_momentum_body(),
            old.pose().orientation(),
            self.properties,
            wrench.torque_body,
            dt_s,
            bar_omega,
            true,
        )?;
        bar_inputs[3] = bar_torque.x;
        bar_inputs[4] = bar_torque.y;
        bar_inputs[5] = bar_torque.z;
        Ok(())
    }
}

#[cfg(test)]
mod tangent_tests {
    use super::*;
    use crate::{Pose, UnitQuaternion};
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};
    use fs_ports::component::conformance::{Case, check_port_tangent};

    #[test]
    fn rigid_body_port_tangent_matches_finite_differences_and_adjoint() {
        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new();
        let key = StreamKey {
            seed: 7,
            kernel_id: 1,
            tile: 0,
            iteration: 0,
        };
        let gravity = Gravity::new(Vec3::new(0.0, 0.0, 9.80665)).unwrap();

        let tilted = UnitQuaternion::from_axis_angle(Vec3::new(1.0, 2.0, -0.5), 0.7).unwrap();
        let cases = [
            // Principal-aligned asymmetric tumbling top
            (
                MassProperties::new(12.5, Vec3::ZERO, Vec3::new(3.0, 7.0, 9.0)).unwrap(),
                Vec3::new(4.0, -9.0, 6.0),
                [15.0, -8.0, 40.0, 2.5, -4.0, 1.8],
            ),
            // Rotated principal axes
            (
                MassProperties::from_principal_frame(
                    280.0,
                    Vec3::ZERO,
                    Vec3::new(180.0, 420.0, 560.0),
                    tilted,
                )
                .unwrap(),
                Vec3::new(120.0, -50.0, 80.0),
                [-200.0, 35.0, -3100.0, 45.0, -85.0, 30.0],
            ),
            // Single-axis spin perturbed off-axis (triggers coupled branch in FD)
            (
                MassProperties::new(8.0, Vec3::ZERO, Vec3::new(2.0, 5.0, 6.5)).unwrap(),
                Vec3::new(0.0, 12.0, 0.0),
                [0.0, 0.0, -78.0, 0.0, 3.0, 0.0],
            ),
            // Spherical inertia
            (
                MassProperties::new(4.0, Vec3::ZERO, Vec3::new(3.0, 3.0, 3.0)).unwrap(),
                Vec3::new(1.0, -2.0, 3.0),
                [5.0, -3.0, 2.0, -1.0, 4.0, -2.0],
            ),
        ];

        pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            for (props, l0, inputs) in cases {
                let body = RigidBody::new(RigidBodyIntegrator::new(gravity), props).unwrap();
                let q0 = UnitQuaternion::from_axis_angle(Vec3::new(0.2, 1.0, -0.3), 0.35).unwrap();
                let state = RigidBodyState::new(
                    Pose::new(Vec3::new(1.0, -2.0, -5.0), q0).unwrap(),
                    Vec3::new(100.0, -12.0, 8.0),
                    l0,
                )
                .unwrap();
                let stale = RigidBodyState::new(
                    Pose::new(Vec3::ZERO, UnitQuaternion::IDENTITY).unwrap(),
                    Vec3::ZERO,
                    Vec3::ZERO,
                )
                .unwrap();
                let case = Case {
                    state: &state,
                    stale: &stale,
                    dt_s: 1.0 / 30.0,
                    inputs: &inputs,
                };
                check_port_tangent(&body, &case, 1.0e-7, 1.0e-9, &cx)
                    .expect("RigidBody PortTangent conforms");
            }
        });
    }
}
