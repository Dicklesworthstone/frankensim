//! Reusable FK, RNEA, ABA and composite-inertia scratch.
//!
//! Construction allocates linearly in the model's links and scalar joints.
//! Evaluation borrows the workspace exclusively and performs no heap allocation.
//! A successful call returns a view valid until the next mutable borrow. On
//! error, callers receive no view and may reuse the workspace immediately.

use super::{
    ArticulatedBodyPass, ArticulatedError, ArticulatedModel, BaseState, ForwardDynamics,
    FreeFloatingBaseState, InverseDynamics, Kinematics, forward_dynamics_scratch,
    forward_kinematics_scratch, free_floating_forward_dynamics_scratch, inverse_dynamics_scratch,
    tree_sparse::TreeTopology,
};
use fs_ga::{Mat6, Se3, Twist, Vec3, Wrench};
use std::sync::Arc;

/// Transient scratch for a model and its clones. Construct once per concurrent evaluator.
pub struct ArticulatedWorkspace {
    topology: Arc<TreeTopology>,
    kinematics: Kinematics,
    inverse: InverseDynamics,
    forward: ForwardDynamics,
    pass: ArticulatedBodyPass,
}

impl ArticulatedWorkspace {
    /// Allocate and size scratch for both prescribed and free-floating evaluations.
    #[must_use]
    pub fn new(model: &ArticulatedModel) -> Self {
        let links = model.link_count();
        Self {
            topology: Arc::clone(&model.topology),
            kinematics: Kinematics {
                world_from_link: vec![Se3::identity(); links],
                body_twist: vec![Twist::zero(); links],
            },
            inverse: InverseDynamics {
                generalized_force: vec![0.0; model.dof_count()],
                body_acceleration: vec![Twist::zero(); links],
                body_wrench: vec![Wrench::default(); links],
            },
            forward: ForwardDynamics::new(model),
            pass: ArticulatedBodyPass::new(model, true),
        }
    }

    pub(super) fn check_model(&self, model: &ArticulatedModel) -> Result<(), ArticulatedError> {
        if Arc::ptr_eq(&self.topology, &model.topology) {
            Ok(())
        } else {
            Err(ArticulatedError::WorkspaceModelMismatch)
        }
    }

    pub(super) fn composite_scratch(&mut self) -> (&mut [Mat6], &mut [Mat6]) {
        (&mut self.pass.x_up, &mut self.pass.articulated_inertia)
    }
}

/// Borrowed forward-kinematics receipt with the same ordering as [`Kinematics`].
#[derive(Debug, PartialEq)]
pub struct KinematicsRef<'a> {
    /// World-from-link poses.
    pub world_from_link: &'a [Se3],
    /// Body-coordinate link twists.
    pub body_twist: &'a [Twist],
}

/// Borrowed inverse-dynamics receipt with the same semantics as [`InverseDynamics`].
#[derive(Debug, PartialEq)]
pub struct InverseDynamicsRef<'a> {
    /// Generalized forces in compact joint order.
    pub generalized_force: &'a [f64],
    /// Gravity-shifted spatial accelerations in link axes.
    pub body_acceleration: &'a [Twist],
    /// Net propagated body wrenches.
    pub body_wrench: &'a [Wrench],
}

/// Borrowed prescribed-base receipt with the same semantics as [`ForwardDynamics`].
#[derive(Debug, PartialEq)]
pub struct ForwardDynamicsRef<'a> {
    /// Generalized accelerations in compact joint order.
    pub generalized_acceleration: &'a [f64],
    /// Gravity-shifted spatial accelerations in link axes.
    pub body_acceleration: &'a [Twist],
}

/// Borrowed free-flight receipt with the same semantics as [`super::FreeFloatingForwardDynamics`].
#[derive(Debug, PartialEq)]
pub struct FreeFloatingForwardDynamicsRef<'a> {
    /// Physical spatial acceleration in base axes.
    pub base_spatial_acceleration_body: Twist,
    /// Generalized accelerations in compact joint order.
    pub generalized_acceleration: &'a [f64],
    /// Physical spatial accelerations in link axes.
    pub body_spatial_acceleration: &'a [Twist],
}

/// Evaluate [`super::forward_kinematics`] into prepared storage.
pub fn forward_kinematics_into<'a>(
    model: &ArticulatedModel,
    base: BaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    workspace: &'a mut ArticulatedWorkspace,
) -> Result<KinematicsRef<'a>, ArticulatedError> {
    workspace.check_model(model)?;
    forward_kinematics_scratch(
        model,
        base,
        joint_position,
        joint_velocity,
        &mut workspace.kinematics,
    )?;
    Ok(KinematicsRef {
        world_from_link: &workspace.kinematics.world_from_link,
        body_twist: &workspace.kinematics.body_twist,
    })
}

/// Evaluate [`super::inverse_dynamics`] into prepared storage.
#[allow(clippy::too_many_arguments)]
pub fn inverse_dynamics_into<'a>(
    model: &ArticulatedModel,
    base: BaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    joint_acceleration: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
    workspace: &'a mut ArticulatedWorkspace,
) -> Result<InverseDynamicsRef<'a>, ArticulatedError> {
    workspace.check_model(model)?;
    inverse_dynamics_scratch(
        model,
        base,
        joint_position,
        joint_velocity,
        joint_acceleration,
        gravity_world,
        external_body_wrench,
        &mut workspace.pass.x_up,
        &mut workspace.pass.velocity,
        &mut workspace.inverse,
    )?;
    Ok(InverseDynamicsRef {
        generalized_force: &workspace.inverse.generalized_force,
        body_acceleration: &workspace.inverse.body_acceleration,
        body_wrench: &workspace.inverse.body_wrench,
    })
}

/// Evaluate [`super::forward_dynamics`] into prepared storage.
#[allow(clippy::too_many_arguments)]
pub fn forward_dynamics_into<'a>(
    model: &ArticulatedModel,
    base: BaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    generalized_force: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
    workspace: &'a mut ArticulatedWorkspace,
) -> Result<ForwardDynamicsRef<'a>, ArticulatedError> {
    workspace.check_model(model)?;
    forward_dynamics_scratch(
        model,
        base,
        joint_position,
        joint_velocity,
        generalized_force,
        gravity_world,
        external_body_wrench,
        &mut workspace.pass,
        &mut workspace.forward,
    )?;
    Ok(ForwardDynamicsRef {
        generalized_acceleration: &workspace.forward.generalized_acceleration,
        body_acceleration: &workspace.forward.body_acceleration,
    })
}

/// Evaluate [`super::free_floating_forward_dynamics`] into prepared storage.
#[allow(clippy::too_many_arguments)]
pub fn free_floating_forward_dynamics_into<'a>(
    model: &ArticulatedModel,
    base: FreeFloatingBaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    generalized_force: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
    workspace: &'a mut ArticulatedWorkspace,
) -> Result<FreeFloatingForwardDynamicsRef<'a>, ArticulatedError> {
    workspace.check_model(model)?;
    let base_spatial_acceleration_body = free_floating_forward_dynamics_scratch(
        model,
        base,
        joint_position,
        joint_velocity,
        generalized_force,
        gravity_world,
        external_body_wrench,
        &mut workspace.pass,
        &mut workspace.forward,
    )?;
    Ok(FreeFloatingForwardDynamicsRef {
        base_spatial_acceleration_body,
        generalized_acceleration: &workspace.forward.generalized_acceleration,
        body_spatial_acceleration: &workspace.forward.body_acceleration,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::articulated::{JointModel, Link, SpatialInertia};
    use fs_ga::Mat3;

    #[test]
    fn poisoned_workspace_is_overwritten_bitwise() {
        let zero = Vec3::default();
        let inertia = SpatialInertia::new(
            2.0,
            Vec3::new(0.1, 0.2, 0.3),
            Mat3 {
                m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            },
        )
        .unwrap();
        let model = ArticulatedModel::new(vec![
            Link::new("root", None, Se3::identity(), JointModel::FIXED, inertia),
            Link::new(
                "child",
                Some(0),
                Se3::identity(),
                JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
                inertia,
            ),
        ])
        .unwrap();
        let mut work = ArticulatedWorkspace::new(&model);
        let base = BaseState::stationary(Se3::identity());
        let free = FreeFloatingBaseState::stationary(Se3::identity());
        let gravity = Vec3::new(0.0, 0.0, -9.81);
        let loads = [Wrench::default(); 2];
        let snapshot = |work: &mut ArticulatedWorkspace| {
            let q = [0.37];
            let qd = [-0.13];
            let effort = [2.1];
            let mut bits = Vec::new();
            let fk = forward_kinematics_into(&model, base, &q, &qd, work).unwrap();
            for (pose, twist) in fk.world_from_link.iter().zip(fk.body_twist) {
                bits.extend(pose.as_motor().0.0.iter().map(|x| x.to_bits()));
                bits.extend(twist.to_array().map(f64::to_bits));
            }
            let inverse =
                inverse_dynamics_into(&model, base, &q, &qd, &effort, gravity, &loads, work)
                    .unwrap();
            bits.extend(inverse.generalized_force.iter().map(|x| x.to_bits()));
            for (wrench, accel) in inverse.body_wrench.iter().zip(inverse.body_acceleration) {
                bits.extend(wrench.to_array().map(f64::to_bits));
                bits.extend(accel.to_array().map(f64::to_bits));
            }
            let prescribed =
                forward_dynamics_into(&model, base, &q, &qd, &effort, zero, &loads, work).unwrap();
            bits.extend(
                prescribed
                    .generalized_acceleration
                    .iter()
                    .map(|x| x.to_bits()),
            );
            for acceleration in prescribed.body_acceleration {
                bits.extend(acceleration.to_array().map(f64::to_bits));
            }
            let floating = free_floating_forward_dynamics_into(
                &model, free, &q, &qd, &effort, gravity, &loads, work,
            )
            .unwrap();
            bits.extend(
                floating
                    .base_spatial_acceleration_body
                    .to_array()
                    .map(f64::to_bits),
            );
            bits.extend(
                floating
                    .generalized_acceleration
                    .iter()
                    .map(|x| x.to_bits()),
            );
            for acceleration in floating.body_spatial_acceleration {
                bits.extend(acceleration.to_array().map(f64::to_bits));
            }
            bits
        };
        let expected = snapshot(&mut work);
        let nan = f64::NAN;
        let nan_vec = Vec3::new(nan, nan, nan);
        let nan_twist = Twist::new(nan_vec, nan_vec);
        let nan_wrench = Wrench::new(nan_vec, nan_vec);
        for _ in 0..3 {
            work.kinematics.world_from_link.fill(
                Se3::from_parts(Se3::identity().rotation(), Vec3::new(123.0, 456.0, 789.0))
                    .unwrap(),
            );
            work.kinematics.body_twist.fill(nan_twist);
            work.inverse.generalized_force.fill(nan);
            work.inverse.body_acceleration.fill(nan_twist);
            work.inverse.body_wrench.fill(nan_wrench);
            work.forward.generalized_acceleration.fill(nan);
            work.forward.body_acceleration.fill(nan_twist);
            work.pass.x_up.fill(Mat6 { m: [nan; 36] });
            work.pass.velocity.fill(nan_twist);
            work.pass.bias_acceleration.fill(nan_twist);
            work.pass.articulated_inertia.fill(Mat6 { m: [nan; 36] });
            work.pass.articulated_bias.fill(nan_wrench);
            work.pass.gravity_acceleration.fill(nan_twist);
            work.pass.u.fill([nan; 6]);
            work.pass.d.fill(nan);
            work.pass.scalar_u.fill(nan);
            work.pass.base_articulated_inertia = Mat6 { m: [nan; 36] };
            work.pass.base_articulated_bias = nan_wrench;
            assert_eq!(snapshot(&mut work), expected);
        }
    }
}
