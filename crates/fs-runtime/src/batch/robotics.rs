//! Bridge packed batch rows to the articulated solver without a second integrator.

use std::sync::Arc;

use fs_exec::Cx;
use fs_ga::{Mat3, Quat, Se3, So3, Vec3};
use fs_mbd::articulated::com_frame::{
    ComFrameWorkspace, com_apply_ft_local_into, com_kinetic_energy, com_pos_into, com_vel_into,
};
use fs_mbd::articulated::{ArticulatedModel, BaseState, JointModel, Link, SpatialInertia};
use fs_query::primitives::ColliderShape;

use super::dynamics::{
    actuator_effort, check_controls_finite, check_state_finite, potential_energy,
    reflected_armature,
};
use super::model::normalize_free_quat;
use super::{
    BatchError, BatchJointKind, BatchRunner, BatchStateMask, BatchStepReceipt, BatchWorldData,
    BatchWorldModel, WorldFailure, WorldOpOutcome, free_qvel_from_mbd, free_qvel_to_mbd,
};
use crate::robotics_world::{
    RoboticsWorld, RoboticsWorldConfig, WorldCommand, WorldGeom, WorldShape,
};

type SolverResult<T> = Result<T, Box<dyn std::error::Error>>;

fn xyz(slice: &[f64], i: usize) -> Vec3 {
    Vec3::new(slice[3 * i], slice[3 * i + 1], slice[3 * i + 2])
}

// The free twist map is orthogonal. Its inverse transpose (the wrench map)
// therefore uses the same permutation and rotation, preserving power.
fn convert_free(
    m: &BatchWorldModel,
    qpos: &[f64],
    values: &mut [f64],
    convert: fn([f64; 4], [f64; 6]) -> Result<[f64; 6], BatchError>,
) -> SolverResult<()> {
    for (j, &kind) in m.jnt_kind.iter().enumerate() {
        if kind == BatchJointKind::Free {
            let q = m.jnt_qadr[j] + 3;
            let v = m.jnt_dadr[j];
            let block = convert(qpos[q..q + 4].try_into()?, values[v..v + 6].try_into()?)?;
            values[v..v + 6].copy_from_slice(&block);
        }
    }
    Ok(())
}

fn lower(
    m: &BatchWorldModel,
    d: &BatchWorldData,
    config: RoboticsWorldConfig,
) -> SolverResult<RoboticsWorld> {
    if m.ground_hfield.is_some() || m.sleep.enabled {
        return Err("step_robotics requires flat ground and batch sleep disabled".into());
    }
    let mut links = Vec::with_capacity(m.nbody);
    for b in 0..m.nbody {
        let j = m.body_jnt_adr[b];
        let (joint, free) = match m.body_jnt_num[b] {
            0 => (JointModel::FIXED, false),
            1 => {
                let v = m.jnt_dadr[j];
                let arm = reflected_armature(m, v);
                let kind = m.jnt_kind[j];
                let joint = match kind {
                    BatchJointKind::Hinge => JointModel::revolute(xyz(&m.jnt_axis, j), None)?,
                    BatchJointKind::Slide => JointModel::prismatic(xyz(&m.jnt_axis, j), None)?,
                    BatchJointKind::Free => {
                        if (v..v + 6).any(|i| {
                            reflected_armature(m, i) != arm
                                || m.dof_damping[i] != m.dof_damping[v]
                                || m.dof_stiffness[i] != 0.0
                                || m.dof_frictionloss[i] != 0.0
                        }) {
                            return Err("free joint needs uniform armature and damping, no spring or dry friction".into());
                        }
                        JointModel::FREE
                    }
                };
                let joint = joint
                    .with_armature(arm)?
                    .with_damping(m.dof_damping[v])?
                    .with_stiffness(m.dof_stiffness[v])?
                    .with_spring_ref(m.dof_spring_ref[v])?
                    .with_frictionloss(m.dof_frictionloss[v])?;
                (joint, kind == BatchJointKind::Free)
            }
            _ => return Err("step_robotics supports at most one joint per body".into()),
        };
        // A free row already holds the absolute pose, including its initial offset.
        let zero = if free {
            Se3::identity()
        } else {
            let [w, x, y, z] = normalize_free_quat(m.body_quat[4 * b..4 * b + 4].try_into()?)?;
            Se3::from_parts(
                So3::try_from_quat(Quat { w, x, y, z })?,
                xyz(&m.body_pos, b),
            )?
        };
        let i = xyz(&m.body_inertia, b);
        let inertia = SpatialInertia::new(
            m.body_mass[b],
            xyz(&m.body_ipos, b),
            Mat3 {
                m: [i.x, 0.0, 0.0, 0.0, i.y, 0.0, 0.0, 0.0, i.z],
            },
        )?;
        links.push(
            Link::new(format!("body_{b}"), m.body_parent[b], zero, joint, inertia)
                .with_gravcomp(m.body_gravcomp[b])?,
        );
    }
    let model = Arc::new(ArticulatedModel::new(links)?);
    let mut velocity = d.qvel.clone();
    convert_free(m, &d.qpos, &mut velocity, free_qvel_to_mbd)?;
    let mut world = RoboticsWorld::new(
        model,
        d.qpos.clone(),
        velocity.clone(),
        RoboticsWorldConfig {
            gravity_world: m.gravity,
            ..config
        },
    )?;
    if d.time != 0.0 {
        world.reset_state(d.time, &d.qpos, &velocity)?;
    }
    world.add_geom(WorldGeom::new(
        None,
        Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, m.ground_z))?,
        WorldShape::Primitive(ColliderShape::Plane),
        0.0,
    ))?;
    for g in 0..m.ngeom {
        world.add_geom(WorldGeom::new(
            Some(m.geom_body[g]),
            Se3::from_parts(So3::identity(), xyz(&m.geom_pos, g))?,
            WorldShape::Primitive(ColliderShape::Sphere {
                radius: m.geom_radius[g],
            }),
            m.geom_friction[g],
        ))?;
    }
    Ok(world)
}

// The kick receipt uses the old mass matrix even for its after-kick velocity.
// Evaluate both energies at the actual pose and reuse its CoM frames for loads.
fn update_energy(
    m: &BatchWorldModel,
    d: &mut BatchWorldData,
    world: &RoboticsWorld,
    com: &mut ComFrameWorkspace,
) -> SolverResult<f64> {
    let base = BaseState::stationary(Se3::identity());
    com_pos_into(world.model(), base, world.qpos(), com)?;
    com_vel_into(world.model(), base, world.qvel(), com)?;
    for (pos, p) in d.xipos.iter_mut().zip(com.xipos()) {
        *pos = [p.x, p.y, p.z];
    }
    d.energy_pos = potential_energy(m, d);
    d.energy_vel = com_kinetic_energy(world.qvel(), com)?;
    Ok(d.energy_pos.abs() + d.energy_vel.abs())
}

fn prepare_command(
    m: &BatchWorldModel,
    d: &BatchWorldData,
    com: &ComFrameWorkspace,
    cmd: &mut WorldCommand,
) -> SolverResult<()> {
    cmd.qfrc_applied.copy_from_slice(&d.qfrc_applied);
    cmd.qfrc_act_other.fill(0.0);
    for a in 0..m.nu {
        cmd.qfrc_act_other[m.act_dof[a]] += actuator_effort(m, d, a);
    }
    convert_free(m, &d.qpos, &mut cmd.qfrc_applied, free_qvel_to_mbd)?;
    convert_free(m, &d.qpos, &mut cmd.qfrc_act_other, free_qvel_to_mbd)?;
    for (b, wrench) in d.xfrc_applied.chunks_exact(6).enumerate() {
        if wrench.iter().any(|&x| x != 0.0) {
            com_apply_ft_local_into(
                com,
                b,
                xyz(wrench, 1),
                xyz(wrench, 0),
                xyz(&m.body_ipos, b),
                &mut cmd.qfrc_applied,
            )?;
        }
    }
    Ok(())
}

impl BatchRunner {
    /// Advance selected packed rows through `fs-mbd` and `fs-contact`, including
    /// sphere–sphere collisions. The batch supplies gravity, timestep, geometry,
    /// friction, drives and loads. The world config supplies solver and contact
    /// impedance parameters in place of the ground-only penalty law.
    ///
    /// One solver per active worker is rebuilt from each selected row. Its caches
    /// live for this call only. Each accepted substep commits independently and
    /// invalidates any cached native forward stage. Polls `cx` between substeps.
    /// Use single-threaded inner solvers, flat ground, disabled sleep, per-world
    /// contact budgets and at most one joint per body. Unsupported rows fail in
    /// isolation via [`WorldFailure::Robotics`].
    pub fn step_robotics(
        &mut self,
        ids: Option<&[usize]>,
        n_steps: usize,
        config: RoboticsWorldConfig,
        cx: &Cx<'_>,
    ) -> Result<BatchStepReceipt, BatchError> {
        if n_steps == 0 {
            return Err(BatchError::ZeroSteps);
        }
        let n_sel = self.validate_ids(ids)?;
        if n_sel == 0 {
            return Ok(self.empty_receipt(0));
        }
        if self.global_pool.is_some()
            || config.enable_sleep
            || config.narrowphase_threads != 1
            || config.island_solver_threads != 1
        {
            return Err(BatchError::InvalidModel(
                "step_robotics requires per-world budgets, sleep off and one inner thread".into(),
            ));
        }
        self.run_world_op(ids, n_sel, cx, |w, m, d, row, current, _, wcx| {
            if wcx.checkpoint().is_err() {
                return WorldOpOutcome::Cancelled { completed: 0 };
            }
            *current = false;
            d.unpack_state(m, BatchStateMask::INTEGRATION, row);
            d.scrub_transient(m);
            let mut completed = 0;
            let refused = |err: Box<dyn std::error::Error>| WorldFailure::Robotics {
                world: w,
                message: err.to_string(),
            };
            let result = (|| {
                check_state_finite(w, d)?;
                check_controls_finite(w, d)?;
                let mut world = lower(m, d, config).map_err(refused)?;
                let mut com = ComFrameWorkspace::new(world.model());
                let mut cmd = WorldCommand::zero(m.nv);
                let mut energy = update_energy(m, d, &world, &mut com).map_err(refused)?;
                while completed < n_steps {
                    if wcx.checkpoint().is_err() {
                        return Ok(WorldOpOutcome::Cancelled { completed });
                    }
                    prepare_command(m, d, &com, &mut cmd).map_err(refused)?;
                    let report = world
                        .step(m.dt(), &cmd)
                        .map_err(|err| refused(err.into()))?;
                    d.ncon = report.contact_count;
                    if let Some(capacity) = m.contact_cap
                        && d.ncon > capacity
                    {
                        return Err(WorldFailure::ContactBudgetExceeded {
                            world: w,
                            needed: d.ncon,
                            capacity,
                            global_pool: false,
                        });
                    }
                    d.time = report.time_s;
                    d.qpos.copy_from_slice(world.qpos());
                    d.qacc.copy_from_slice(&d.qvel);
                    d.qvel.copy_from_slice(world.qvel());
                    convert_free(m, &d.qpos, &mut d.qvel, free_qvel_from_mbd).map_err(refused)?;
                    for (old, &new) in d.qacc.iter_mut().zip(&d.qvel) {
                        *old = (new - *old) / m.dt();
                    }
                    check_state_finite(w, d)?;
                    let limits = m.divergence;
                    let before = energy;
                    energy = update_energy(m, d, &world, &mut com).map_err(refused)?;
                    for (quantity, values, limit) in [
                        ("qpos", d.qpos.as_slice(), limits.max_abs_qpos),
                        ("qvel", &d.qvel, limits.max_abs_qvel),
                        ("qacc", &d.qacc, limits.max_abs_qacc),
                        ("energy", &[before, energy], limits.max_abs_energy),
                    ] {
                        if let Some(&value) =
                            values.iter().find(|v| !v.is_finite() || v.abs() > limit)
                        {
                            return Err(WorldFailure::Diverged {
                                world: w,
                                quantity,
                                value,
                                limit,
                            });
                        }
                    }
                    d.qacc_warmstart.copy_from_slice(&d.qacc);
                    d.steps_completed += 1;
                    completed += 1;
                    d.pack_state(BatchStateMask::INTEGRATION, row);
                }
                Ok(WorldOpOutcome::Healthy { completed })
            })();
            result.unwrap_or_else(|failure| {
                d.unpack_state(m, BatchStateMask::INTEGRATION, row);
                d.scrub_transient(m);
                WorldOpOutcome::Failed { completed, failure }
            })
        })
    }
}
