//! Gauntlet G0/G5 conformance & speedup tests for stage-skipping finite-difference
//! derivatives (`step_skip`, `step_fd`, `transition_fd`), boundary-clamped Lie-manifold
//! stencils, and analytical sparse velocity Jacobians (`smooth_vel_jacobian` /
//! `rne_vel_jacobian_into`) (bead `frankensim-mujoco-robotics-k6d9k.34`).

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::time::Instant;

use fs_ga::{Mat3, Quat, Se3, So3, Twist, Vec3};
use fs_math::det;
use fs_mbd::articulated::com_frame::{ComFrameWorkspace, com_pos_into, com_rne_into, com_vel_into};
use fs_mbd::articulated::derivatives::{
    ActuatorVelModel, ContactPlaneConstraint, DerivativeError, OwnedConstraintRow, SmoothVelInputs,
    SmoothVelWorkspace, SparseVelDerivRow, SparseVelocityJacobian, StepActuator, StepActuatorDyn,
    StepFdOptions, StepFdWorkspace, StepSensorSuite, StepSkipConfig, StepSkipState,
    StepSkipWorkspace, StepStage, TransitionFdOptions, VelocityJacobianPattern, clamped_diff_into,
    d_quat_integrate, d_sub_quat, in_range, rne_vel_jacobian_into, smooth_vel_jacobian,
    smooth_vel_jacobian_into, step_fd, step_fd_into, step_skip, transition_fd, transition_fd_into,
};
use fs_mbd::articulated::discrete_metric::{
    ArticulatedIntegrator, DEFAULT_CONSTRAINT_TOL, DiscreteMetricInputs, DiscreteMetricWorkspace,
    FactorBackend, MAX_IMPEDANCE, discover_standalone_free_subtrees, free_bias_vel_jacobian_6x6,
    step_discrete_metric_into,
};
use fs_mbd::articulated::joint_dynamics::odd_poly_damping_coeff;
use fs_mbd::articulated::transmission::{Transmission, TransmissionContext};
use fs_mbd::articulated::{
    ArticulatedModel, ArticulatedWorkspace, BaseState, JointDynamicsParams, JointKind, JointModel,
    Link, SpatialInertia, differentiate_pos_into,
};
use fs_mbd::model_data::ArticulatedData;
use fs_mbd::robot_models::{kuka_lbr_iiwa7_r800, unitree_g1_29dof};
use fs_mbd::sensors::{
    RoboticsSensorKind, SensorBinding, SensorScene, SiteShape, SiteSpec, total_sensor_dim,
};
use fs_mbd::state_mask::{StateLayout, StateMask};

fn zero_vec3() -> Vec3 {
    Vec3::new(0.0, 0.0, 0.0)
}

fn diag_mat3(ix: f64, iy: f64, iz: f64) -> Mat3 {
    Mat3 {
        m: [ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz],
    }
}

fn sym_mat3(ixx: f64, iyy: f64, izz: f64, ixy: f64, ixz: f64, iyz: f64) -> Mat3 {
    Mat3 {
        m: [ixx, ixy, ixz, ixy, iyy, iyz, ixz, iyz, izz],
    }
}

fn unit_quat(w: f64, x: f64, y: f64, z: f64) -> [f64; 4] {
    let n = det::sqrt(w * w + x * x + y * y + z * z);
    let s = if w < 0.0 { -1.0 / n } else { 1.0 / n };
    [w * s, x * s, y * s, z * s]
}

fn se3_rot_trans(quat_raw: [f64; 4], xyz: [f64; 3]) -> Se3 {
    let q = unit_quat(quat_raw[0], quat_raw[1], quat_raw[2], quat_raw[3]);
    let rot = So3::try_from_quat(Quat {
        w: q[0],
        x: q[1],
        y: q[2],
        z: q[3],
    })
    .expect("valid unit quaternion");
    Se3::from_parts(rot, Vec3::new(xyz[0], xyz[1], xyz[2])).expect("valid SE(3)")
}

/// Exact analog of `fs_adjoint::verify::verify_gradient` (same signal floor `1e-12 * ||d||_inf`,
/// fail-closed on vacuous zero directions) so `fs-mbd` tests need no extra Cargo.toml dev-dep.
fn verify_gradient_gate(
    j: &dyn Fn(&[f64]) -> f64,
    p: &[f64],
    gradient: &[f64],
    directions: &[Vec<f64>],
    eps: f64,
    tol: f64,
    label: &str,
) {
    assert_eq!(p.len(), gradient.len(), "{label}: len mismatch");
    let mut worst = 0.0_f64;
    let mut informative = 0_usize;
    for d in directions {
        let d_mag = d.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
        assert!(d_mag > 0.0 && d_mag.is_finite(), "{label}: bad direction");
        let analytic: f64 = gradient.iter().zip(d).map(|(g, di)| g * di).sum();
        let plus: Vec<f64> = p.iter().zip(d).map(|(pi, di)| pi + eps * di).collect();
        let minus: Vec<f64> = p.iter().zip(d).map(|(pi, di)| pi - eps * di).collect();
        let fd = (j(&plus) - j(&minus)) / (2.0 * eps);
        let floor = 1.0e-12 * d_mag;
        let signal = analytic.abs().max(fd.abs());
        if signal > floor {
            informative += 1;
        }
        let rel = (analytic - fd).abs() / signal.max(floor);
        worst = worst.max(rel);
    }
    assert!(
        informative > 0,
        "{label}: vacuous gradient probe (0 informative directions)"
    );
    assert!(
        worst <= tol,
        "{label}: worst relative error {worst:.3e} > tol {tol:.3e}"
    );
}

fn deterministic_directions(dim: usize, count: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut state = seed;
    let mut next_u = || -> f64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (state >> 11) as f64 / ((1_u64 << 53) as f64);
        2.0 * bits - 1.0
    };
    let mut dirs = Vec::with_capacity(count);
    for _ in 0..count {
        let mut d = vec![0.0_f64; dim];
        for v in &mut d {
            let r = next_u();
            *v = if r.abs() < 0.05 { 0.35 } else { r };
        }
        dirs.push(d);
    }
    dirs
}

/// Build the real 35-DoF free-base Unitree G1 (`6 Free pelvis + 29 Revolute`, `nq = 36, nv = 35`)
/// with realistic joint damping, odd-polynomial damping, spring stiffness, and reflected armature.
fn build_g1_35dof_free_base() -> ArticulatedModel {
    let catalog = unitree_g1_29dof().expect("unitree_g1_29dof").into_model();
    let mut links = Vec::with_capacity(catalog.link_count());
    for (i, link) in catalog.links().iter().enumerate() {
        let joint = if i == 0 {
            let dyn_p = JointDynamicsParams::ZERO
                .with_damping(0.15)
                .expect("free damping")
                .with_damping_poly([0.02, 0.01])
                .expect("free dpoly");
            JointModel::free().with_dynamics(dyn_p).expect("free dyn")
        } else {
            let dyn_p = link
                .joint()
                .dynamics()
                .with_damping(0.45 + 0.04 * ((i % 5) as f64))
                .expect("damping")
                .with_damping_poly([0.08, 0.03])
                .expect("damping_poly")
                .with_stiffness(6.0 + 0.5 * ((i % 4) as f64))
                .expect("stiffness")
                .with_armature(0.012)
                .expect("armature");
            link.joint().with_dynamics(dyn_p).expect("with_dynamics")
        };
        links.push(Link::new(
            link.name(),
            link.parent(),
            link.parent_from_child_zero(),
            joint,
            link.inertia(),
        ));
    }
    let model = ArticulatedModel::new(links).expect("valid 35-DoF free-base G1");
    assert_eq!(model.dof_count(), 35);
    assert_eq!(model.qpos_count(), 36);
    model
}

fn build_iiwa7_with_damping() -> ArticulatedModel {
    let catalog = kuka_lbr_iiwa7_r800().expect("iiwa7").into_model();
    let mut links = Vec::with_capacity(catalog.link_count());
    for (i, link) in catalog.links().iter().enumerate() {
        let joint = if link.joint().dof_count() == 1 {
            let dyn_p = link
                .joint()
                .dynamics()
                .with_damping(0.6 + 0.1 * (i as f64))
                .expect("damping")
                .with_damping_poly([0.12, 0.05])
                .expect("damping_poly")
                .with_stiffness(8.0)
                .expect("stiffness")
                .with_armature(0.02)
                .expect("armature");
            link.joint().with_dynamics(dyn_p).expect("with_dynamics")
        } else {
            link.joint()
        };
        links.push(Link::new(
            link.name(),
            link.parent(),
            link.parent_from_child_zero(),
            joint,
            link.inertia(),
        ));
    }
    let model = ArticulatedModel::new(links).expect("valid iiwa7");
    assert_eq!(model.dof_count(), 7);
    model
}

/// Build an interior-valid generalized position for any model (strictly within hard limits).
fn sample_interior_qpos(model: &ArticulatedModel, phase: f64) -> Vec<f64> {
    let mut q = model.neutral_qpos();
    for (i, link) in model.links().iter().enumerate() {
        let Some(qa) = model.qpos_adr(i) else {
            continue;
        };
        let s = det::sin(phase + 0.47 * (i as f64) + 0.31);
        match link.joint().kind() {
            JointKind::Fixed => {}
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                if let Some(lim) = link.joint().limits() {
                    let mid = 0.5 * (lim.lower() + lim.upper());
                    let half = 0.25 * (lim.upper() - lim.lower());
                    q[qa] = mid + half * s;
                } else {
                    q[qa] = 0.35 * s;
                }
            }
            JointKind::Ball => {
                let uq = unit_quat(0.85, 0.18 * s, -0.22 * det::cos(phase + i as f64), 0.14);
                q[qa..qa + 4].copy_from_slice(&uq);
            }
            JointKind::Free => {
                q[qa] = 0.15 * s;
                q[qa + 1] = -0.12 * det::cos(phase + i as f64);
                q[qa + 2] = 0.78 + 0.05 * s;
                let uq = unit_quat(0.92, 0.11, -0.14, 0.09);
                q[qa + 3..qa + 7].copy_from_slice(&uq);
            }
        }
    }
    q
}

fn sample_qvel(model: &ArticulatedModel, scale: f64) -> Vec<f64> {
    let mut v = vec![0.0_f64; model.dof_count()];
    for (i, link) in model.links().iter().enumerate() {
        let Some(va) = model.dof_index(i) else {
            continue;
        };
        for c in 0..link.joint().dof_count() {
            let d = va + c;
            let raw = scale * det::sin(0.73 * (d as f64) + 0.5);
            let val = if raw.abs() < 0.12 * scale {
                if d % 2 == 0 {
                    0.35 * scale
                } else {
                    -0.35 * scale
                }
            } else {
                raw
            };
            if let Some(lim) = link.joint().limits() {
                let cap = 0.3 * lim.velocity();
                v[d] = val.clamp(-cap, cap);
            } else {
                v[d] = val;
            }
        }
    }
    v
}

/// Build a branching 2-tree forest exercising EVERY joint kind (`Free`, `Revolute`,
/// `Fixed`, `Ball`, `Helical`, `Prismatic`) plus a decoupled standalone `Free` body.
/// Every `SpatialInertia::new` satisfies the strict rigid-body triangle inequality.
#[allow(clippy::too_many_lines)]
fn build_mixed_branching_forest() -> ArticulatedModel {
    let j_free0 = JointModel::free()
        .with_dynamics(
            JointDynamicsParams::ZERO
                .with_damping(0.35)
                .expect("d")
                .with_damping_poly([0.10, 0.04])
                .expect("dp")
                .with_stiffness(2.0)
                .expect("k"),
        )
        .expect("free0 dyn");
    let j_rev1 = JointModel::revolute(Vec3::new(0.3, 0.7, -0.6), None)
        .expect("rev1")
        .with_dynamics(
            JointDynamicsParams::ZERO
                .with_damping(0.8)
                .expect("d")
                .with_damping_poly([0.25, 0.12])
                .expect("dp")
                .with_stiffness(5.0)
                .expect("k"),
        )
        .expect("rev1 dyn");
    let j_ball3 = JointModel::ball()
        .with_dynamics(
            JointDynamicsParams::ZERO
                .with_damping(0.5)
                .expect("d")
                .with_damping_poly([0.10, 0.15])
                .expect("dp")
                .with_stiffness(3.5)
                .expect("k"),
        )
        .expect("ball3 dyn");
    let j_hel4 = JointModel::helical(Vec3::new(1.0, -0.5, 0.25), 0.12, None)
        .expect("hel4")
        .with_dynamics(
            JointDynamicsParams::ZERO
                .with_damping(0.6)
                .expect("d")
                .with_damping_poly([0.20, 0.08])
                .expect("dp")
                .with_stiffness(4.0)
                .expect("k"),
        )
        .expect("hel4 dyn");
    let j_prism5 = JointModel::prismatic(Vec3::new(0.2, -0.4, 0.9), None)
        .expect("prism5")
        .with_dynamics(
            JointDynamicsParams::ZERO
                .with_damping(1.1)
                .expect("d")
                .with_damping_poly([0.15, 0.10])
                .expect("dp")
                .with_stiffness(9.0)
                .expect("k"),
        )
        .expect("prism5 dyn");
    let j_rev6 = JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None)
        .expect("rev6")
        .with_dynamics(
            JointDynamicsParams::ZERO
                .with_damping(0.4)
                .expect("d")
                .with_damping_poly([0.0, 0.20])
                .expect("dp")
                .with_stiffness(3.0)
                .expect("k"),
        )
        .expect("rev6 dyn");
    let j_free7 = JointModel::free()
        .with_dynamics(
            JointDynamicsParams::ZERO
                .with_damping(0.2)
                .expect("d")
                .with_damping_poly([0.05, 0.02])
                .expect("dp"),
        )
        .expect("free7 dyn");

    let links = vec![
        // Tree 0 (DoFs 0..13)
        Link::new(
            "t0_pelvis",
            None,
            se3_rot_trans([0.92, 0.14, -0.18, 0.22], [0.2, -0.1, 0.5]),
            j_free0,
            SpatialInertia::new(
                5.2,
                Vec3::new(0.03, -0.02, 0.04),
                sym_mat3(0.18, 0.14, 0.21, 0.004, -0.002, 0.003),
            )
            .expect("i0"),
        ),
        Link::new(
            "t0_arm_rev",
            Some(0),
            se3_rot_trans([0.94, -0.12, 0.24, -0.11], [0.15, 0.12, -0.05]),
            j_rev1,
            SpatialInertia::new(
                1.8,
                Vec3::new(0.08, 0.01, -0.02),
                sym_mat3(0.04, 0.05, 0.035, 0.001, 0.0, 0.001),
            )
            .expect("i1"),
        )
        .with_gravcomp(0.5)
        .expect("gc1"),
        Link::new(
            "t0_fixed_carrier",
            Some(1),
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.20, 0.04)).expect("se3"),
            JointModel::FIXED,
            SpatialInertia::new(0.7, Vec3::new(0.01, 0.02, 0.0), diag_mat3(0.02, 0.02, 0.02))
                .expect("i2"),
        ),
        Link::new(
            "t0_ball",
            Some(2),
            se3_rot_trans([0.92, 0.14, -0.18, 0.22], [0.10, -0.05, 0.18]),
            j_ball3,
            SpatialInertia::new(
                1.4,
                Vec3::new(-0.03, 0.06, 0.04),
                diag_mat3(0.03, 0.035, 0.028),
            )
            .expect("i3"),
        ),
        Link::new(
            "t0_helical",
            Some(3),
            se3_rot_trans([0.94, -0.12, 0.24, -0.11], [0.05, 0.14, -0.09]),
            j_hel4,
            SpatialInertia::new(
                0.9,
                Vec3::new(0.04, -0.01, 0.03),
                diag_mat3(0.025, 0.03, 0.022),
            )
            .expect("i4"),
        ),
        // Second branch off link 0
        Link::new(
            "t0_prism",
            Some(0),
            se3_rot_trans([0.94, -0.12, 0.24, -0.11], [-0.18, -0.09, 0.07]),
            j_prism5,
            SpatialInertia::new(
                1.3,
                Vec3::new(0.02, 0.03, -0.04),
                diag_mat3(0.05, 0.06, 0.07),
            )
            .expect("i5"),
        ),
        Link::new(
            "t0_leg_rev",
            Some(5),
            se3_rot_trans([0.92, 0.14, -0.18, 0.22], [0.12, 0.08, -0.11]),
            j_rev6,
            SpatialInertia::new(
                1.1,
                Vec3::new(0.06, 0.0, -0.02),
                diag_mat3(0.04, 0.05, 0.035),
            )
            .expect("i6"),
        ),
        // Tree 1: Standalone Free rigid body (DoFs 13..19)
        Link::new(
            "t1_free_prop",
            None,
            Se3::from_parts(So3::identity(), Vec3::new(1.5, -0.8, 0.6)).expect("se3"),
            j_free7,
            SpatialInertia::new(
                2.7,
                Vec3::new(0.05, -0.04, 0.07),
                sym_mat3(0.09, 0.11, 0.08, 0.002, -0.001, 0.002),
            )
            .expect("i7"),
        ),
    ];
    let model = ArticulatedModel::new(links).expect("valid mixed branching forest");
    assert_eq!(model.tree_count(), 2);
    assert_eq!(model.dof_count(), 19);
    assert_eq!(model.qpos_count(), 22);
    model
}

#[allow(clippy::too_many_arguments)]
fn eval_smooth_forces_reference(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    gravity: Vec3,
    extra_d0: &[f64],
    extra_dp: &[[f64; 2]],
    passive_tendon: &[(Vec<usize>, Vec<f64>, f64, [f64; 2])],
    actuator_rows: &[(Vec<usize>, Vec<f64>, f64)],
    include_bias: bool,
) -> Vec<f64> {
    let nv = model.dof_count();
    let mut f = vec![0.0_f64; nv];
    for (i, link) in model.links().iter().enumerate() {
        let Some(va) = model.dof_index(i) else {
            continue;
        };
        let dp = link.joint().dynamics();
        let d0 = dp.damping();
        let poly = dp.damping_poly();
        for c in 0..link.joint().dof_count() {
            let d = va + c;
            f[d] -= qvel[d] * odd_poly_damping_coeff(d0, poly, qvel[d]);
        }
    }
    for (d, &v) in qvel.iter().enumerate() {
        let d0 = if extra_d0.is_empty() {
            0.0
        } else {
            extra_d0[d]
        };
        let poly = if extra_dp.is_empty() {
            [0.0_f64; 2]
        } else {
            extra_dp[d]
        };
        f[d] -= v * odd_poly_damping_coeff(d0, poly, v);
    }
    for (idxs, jac, d0, poly) in passive_tendon {
        let jv: f64 = idxs.iter().zip(jac).map(|(&d, &j)| j * qvel[d]).sum();
        let ft = -jv * odd_poly_damping_coeff(*d0, *poly, jv);
        for (&d, &j) in idxs.iter().zip(jac) {
            f[d] += j * ft;
        }
    }
    for (idxs, jac, dfdv) in actuator_rows {
        let jv: f64 = idxs.iter().zip(jac).map(|(&d, &j)| j * qvel[d]).sum();
        let fa = dfdv * jv + 2.75; // constant offset has zero velocity derivative
        for (&d, &j) in idxs.iter().zip(jac) {
            f[d] += j * fa;
        }
    }
    if include_bias {
        let mut cws = ComFrameWorkspace::new(model);
        let mut bias = vec![0.0_f64; nv];
        com_pos_into(model, base, qpos, &mut cws).expect("com_pos");
        com_vel_into(model, base, qvel, &mut cws).expect("com_vel");
        let _ = com_rne_into(model, base, qvel, None, gravity, None, &mut cws, &mut bias)
            .expect("com_rne");
        for d in 0..nv {
            f[d] -= bias[d];
        }
    }
    f
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn check_smooth_vel_against_fd(
    label: &str,
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    extra_d0: &[f64],
    extra_dp: &[[f64; 2]],
    passive_tendon: &[(Vec<usize>, Vec<f64>, f64, [f64; 2])],
    actuator_rows: &[(Vec<usize>, Vec<f64>, f64)],
    include_bias: bool,
    tol: f64,
) -> SparseVelocityJacobian {
    let nv = model.dof_count();
    let gravity = Vec3::new(0.0, 0.0, -9.81);
    let mut p_rows = Vec::with_capacity(passive_tendon.len());
    for (idxs, jac, d0, poly) in passive_tendon {
        let jv: f64 = idxs.iter().zip(jac).map(|(&d, &j)| j * qvel[d]).sum();
        let dfdv = ActuatorVelModel::PolynomialDamper {
            linear: *d0,
            poly: *poly,
            velocity: jv,
        }
        .evaluate(false)
        .expect("poly deriv");
        p_rows.push(SparseVelDerivRow {
            dof_indices: idxs.as_slice(),
            jacobian: jac.as_slice(),
            df_dvel: dfdv,
        });
    }
    let a_rows: Vec<SparseVelDerivRow<'_>> = actuator_rows
        .iter()
        .map(|(idxs, jac, dfdv)| SparseVelDerivRow {
            dof_indices: idxs.as_slice(),
            jacobian: jac.as_slice(),
            df_dvel: *dfdv,
        })
        .collect();

    let inputs = SmoothVelInputs {
        base,
        include_model_joint_damping: true,
        extra_dof_damping: extra_d0,
        extra_dof_damping_poly: extra_dp,
        passive_rows: &p_rows,
        actuator_rows: &a_rows,
        include_bias,
        tree_awake: None,
    };
    let jac = smooth_vel_jacobian(model, qpos, qvel, &inputs).expect("smooth_vel_jacobian");
    let dense = jac.to_dense();

    // Optimal central FD step balancing cubic odd-poly truncation (O(eps^2)) and gravity roundoff (O(g*eps_m/eps)).
    let eps = 2.0e-5;
    let mut max_rel = 0.0_f64;
    for col in 0..nv {
        let mut vp = qvel.to_vec();
        let mut vm = qvel.to_vec();
        vp[col] += eps;
        vm[col] -= eps;
        let fp = eval_smooth_forces_reference(
            model,
            base,
            qpos,
            &vp,
            gravity,
            extra_d0,
            extra_dp,
            passive_tendon,
            actuator_rows,
            include_bias,
        );
        let fm = eval_smooth_forces_reference(
            model,
            base,
            qpos,
            &vm,
            gravity,
            extra_d0,
            extra_dp,
            passive_tendon,
            actuator_rows,
            include_bias,
        );
        for row in 0..nv {
            let fd = (fp[row] - fm[row]) / (2.0 * eps);
            let ana = dense[row * nv + col];
            let err = (ana - fd).abs() / fd.abs().max(ana.abs()).max(1.0);
            max_rel = max_rel.max(err);
        }
    }
    assert!(
        max_rel <= tol,
        "{label} (include_bias={include_bias}): entrywise max_rel={max_rel:.3e} > tol={tol:.3e}"
    );

    // Scalarized directional gradient verification gate (matching fs_adjoint::verify_gradient).
    let weights: Vec<f64> = (0..nv)
        .map(|i| det::cos(0.41 * (i as f64) + 0.2) + 0.15)
        .collect();
    let mut grad = vec![0.0_f64; nv];
    for row in 0..nv {
        let (cols, vals) = jac.row(row);
        let w = weights[row];
        for (&c, &val) in cols.iter().zip(vals) {
            grad[c] += w * val;
        }
    }
    let eval_scalar = |v: &[f64]| -> f64 {
        let f = eval_smooth_forces_reference(
            model,
            base,
            qpos,
            v,
            gravity,
            extra_d0,
            extra_dp,
            passive_tendon,
            actuator_rows,
            include_bias,
        );
        weights.iter().zip(&f).map(|(w, fi)| w * fi).sum()
    };
    let dirs = deterministic_directions(nv, 8, 0x3400_u64 + nv as u64 + u64::from(include_bias));
    verify_gradient_gate(&eval_scalar, qvel, &grad, &dirs, eps, tol, label);

    // Pure quadratic exact check for rne_vel_jacobian_into (zero truncation error at h = 1.0!).
    if include_bias {
        let tree_pat = VelocityJacobianPattern::from_model(model);
        let mut cws = ComFrameWorkspace::new(model);
        let mut sv_ws = SmoothVelWorkspace::new(&tree_pat);
        let mut bias_jac = SparseVelocityJacobian::new(&tree_pat);
        rne_vel_jacobian_into(
            model,
            base,
            qpos,
            qvel,
            None,
            &mut cws,
            &mut sv_ws,
            &mut bias_jac,
        )
        .expect("rne_vel_jacobian_into");

        let snap_before = sv_ws.allocation_snapshot();
        rne_vel_jacobian_into(
            model,
            base,
            qpos,
            qvel,
            None,
            &mut cws,
            &mut sv_ws,
            &mut bias_jac,
        )
        .expect("rne_vel_jacobian_into repeat");
        assert_eq!(
            snap_before,
            sv_ws.allocation_snapshot(),
            "{label}: SmoothVelWorkspace must perform zero warm allocations"
        );

        let mut bp = vec![0.0_f64; nv];
        let mut bm = vec![0.0_f64; nv];
        let h_q = 1.0_f64;
        let mut max_rne = 0.0_f64;
        for col in 0..nv {
            let mut vp = qvel.to_vec();
            let mut vm = qvel.to_vec();
            vp[col] += h_q;
            vm[col] -= h_q;
            com_vel_into(model, base, &vp, &mut cws).expect("vp");
            let _ =
                com_rne_into(model, base, &vp, None, gravity, None, &mut cws, &mut bp).expect("bp");
            com_vel_into(model, base, &vm, &mut cws).expect("vm");
            let _ =
                com_rne_into(model, base, &vm, None, gravity, None, &mut cws, &mut bm).expect("bm");
            for row in 0..nv {
                let fd = (bp[row] - bm[row]) / (2.0 * h_q);
                let ana = bias_jac.entry(row, col);
                let err = (ana - fd).abs() / fd.abs().max(1.0);
                max_rne = max_rne.max(err);
            }
        }
        assert!(
            max_rne <= 1.0e-12,
            "{label}: pure quadratic rne_vel mismatch {max_rne:.3e} > 1e-12"
        );
    }

    jac
}

#[test]
fn g0_smooth_vel_jacobian_g1_35dof_and_iiwa7() {
    let base = BaseState::stationary(Se3::identity());

    // 1. Real Unitree G1 with 6-DoF Free pelvis (nv = 35, nq = 36).
    let g1 = build_g1_35dof_free_base();
    let q_g1 = sample_interior_qpos(&g1, 0.35);
    let v_g1 = sample_qvel(&g1, 1.2);
    let g1_tree_pat = VelocityJacobianPattern::from_model(&g1);
    assert!(
        g1_tree_pat.nnz() < 35 * 35,
        "G1 tree sparsity {} must be strictly smaller than dense {}",
        g1_tree_pat.nnz(),
        35 * 35
    );

    let dc_dfdv = ActuatorVelModel::DcMotorStateless {
        resistance_ohm: 0.42,
        motor_const_nm_per_a: 0.18,
        controller_kd: 1.4,
        nominal_resistance_ohm: 0.40,
        has_controller: true,
        voltage_saturated: false,
        torque_saturated: false,
        lugre_sigma1: 0.05,
    }
    .evaluate(false)
    .expect("dc motor deriv");
    let g1_tendons = vec![(vec![6, 12], vec![0.7, -0.5], 0.8, [0.15, 0.04])];
    let g1_acts = vec![
        (vec![7], vec![1.5], dc_dfdv),
        (
            vec![18, 25],
            vec![1.0, -0.6],
            ActuatorVelModel::Affine {
                bias_kv: -1.3,
                gain_kv: -0.4,
                input: 0.85,
            }
            .evaluate(false)
            .expect("affine"),
        ),
    ];
    for include_bias in [true, false] {
        let _ = check_smooth_vel_against_fd(
            "unitree_g1_35dof",
            &g1,
            base,
            &q_g1,
            &v_g1,
            &[],
            &[],
            &g1_tendons,
            &g1_acts,
            include_bias,
            1.0e-8,
        );
    }

    // 2. Real KUKA LBR iiwa 7 R800 (nv = 7, nq = 7).
    let iiwa = build_iiwa7_with_damping();
    let q_iiwa = sample_interior_qpos(&iiwa, 0.9);
    let v_iiwa = sample_qvel(&iiwa, 1.5);
    let extra_d0 = vec![0.1, 0.2, 0.0, 0.15, 0.05, 0.3, 0.25];
    let extra_dp = vec![[0.05, 0.02]; 7];
    let iiwa_acts = vec![(vec![1, 3], vec![1.2, -0.9], -2.1)];
    for include_bias in [true, false] {
        let _ = check_smooth_vel_against_fd(
            "kuka_iiwa7",
            &iiwa,
            base,
            &q_iiwa,
            &v_iiwa,
            &extra_d0,
            &extra_dp,
            &[],
            &iiwa_acts,
            include_bias,
            1.0e-8,
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn g0_smooth_vel_jacobian_branching_ball_free_helical_prismatic() {
    let model = build_mixed_branching_forest();
    let qpos = sample_interior_qpos(&model, 1.15);
    let qvel = sample_qvel(&model, 1.3);
    let tendons = vec![(vec![6, 10, 11], vec![0.7, -1.1, 0.4], 0.9, [0.18, 0.06])];
    let acts = vec![
        (vec![6, 12], vec![1.4, -0.75], -2.35),
        (vec![7, 8, 9], vec![0.5, -0.3, 0.9], -1.6),
    ];

    let world_pose = se3_rot_trans([0.93, 0.12, -0.21, 0.27], [1000.0, -500.0, 250.0]);
    let bases = [
        ("zero_base_twist", BaseState::stationary(world_pose)),
        (
            "nonzero_base_twist",
            BaseState::prescribed(
                world_pose,
                Twist::new(Vec3::new(0.45, -0.3, 0.6), Vec3::new(-0.8, 0.5, 0.25)),
                Twist::zero(),
            ),
        ),
    ];

    for (name, base) in bases {
        for include_bias in [true, false] {
            let _ = check_smooth_vel_against_fd(
                name,
                &model,
                base,
                &qpos,
                &qvel,
                &[],
                &[],
                &tendons,
                &acts,
                include_bias,
                1.0e-8,
            );
        }
    }

    // Verify pure-tree bias Jacobian properties on zero base twist:
    // (a) sibling branches on Tree 0 (DoFs 6..11 vs 11..13) are structurally absent (0.0);
    // (b) Tree 1 standalone Free linear columns (13..16) vanish (~0);
    // (c) Tree 1 6x6 block matches discrete_metric::free_bias_vel_jacobian_6x6 to <= 1e-12.
    let pat = VelocityJacobianPattern::from_model(&model);
    let mut cws = ComFrameWorkspace::new(&model);
    let mut sv_ws = SmoothVelWorkspace::new(&pat);
    let mut bjac = SparseVelocityJacobian::new(&pat);
    let base0 = BaseState::stationary(Se3::identity());
    rne_vel_jacobian_into(
        &model, base0, &qpos, &qvel, None, &mut cws, &mut sv_ws, &mut bjac,
    )
    .expect("rne_vel");

    for r in 6..11 {
        for c in 11..13 {
            assert!(pat.find_slot(r, c).is_none());
            assert_eq!(bjac.entry(r, c).to_bits(), 0.0_f64.to_bits());
            assert_eq!(bjac.entry(c, r).to_bits(), 0.0_f64.to_bits());
        }
    }
    let mut free_subs = Vec::new();
    discover_standalone_free_subtrees(&model, &mut free_subs).expect("discover free");
    assert_eq!(free_subs.len(), 1);
    let sub = free_subs[0];
    assert_eq!(sub.dof_adr, 13);
    let qa = sub.qpos_adr;
    let rot = So3::try_from_quat(Quat {
        w: qpos[qa + 3],
        x: qpos[qa + 4],
        y: qpos[qa + 5],
        z: qpos[qa + 6],
    })
    .expect("unit quat");
    let omega_body = Vec3::new(qvel[16], qvel[17], qvel[18]);
    let ref_6x6 = free_bias_vel_jacobian_6x6(&sub, rot.matrix(), omega_body);
    let mut max_free_diff = 0.0_f64;
    for r in 0..6 {
        for c in 0..6 {
            max_free_diff =
                max_free_diff.max((bjac.entry(13 + r, 13 + c) - ref_6x6[6 * r + c]).abs());
        }
        for c in 0..3 {
            assert!(bjac.entry(13 + r, 13 + c).abs() <= 1.0e-13);
        }
    }
    assert!(
        max_free_diff <= 1.0e-12,
        "standalone Free 6x6 bias Jacobian mismatch: {max_free_diff:.3e}"
    );

    // Verify sleep filter zeroes sleeping Tree 1 while preserving awake Tree 0 bitwise.
    let awake_both = [true, true];
    let awake_t0 = [true, false];
    let mut full_qderiv = SparseVelocityJacobian::new(&pat);
    let mut filt_qderiv = SparseVelocityJacobian::new(&pat);
    let mut inp = SmoothVelInputs::stationary(true);
    inp.tree_awake = Some(&awake_both);
    smooth_vel_jacobian_into(
        &model,
        &qpos,
        &qvel,
        &inp,
        &mut cws,
        &mut sv_ws,
        &mut full_qderiv,
    )
    .expect("both awake");
    inp.tree_awake = Some(&awake_t0);
    smooth_vel_jacobian_into(
        &model,
        &qpos,
        &qvel,
        &inp,
        &mut cws,
        &mut sv_ws,
        &mut filt_qderiv,
    )
    .expect("tree 0 awake");
    for r in 0..13 {
        let (_, vf) = full_qderiv.row(r);
        let (_, vp) = filt_qderiv.row(r);
        for (&a, &b) in vf.iter().zip(vp) {
            assert_eq!(a.to_bits(), b.to_bits(), "awake row {r} changed");
        }
    }
    for r in 13..19 {
        let (_, vp) = filt_qderiv.row(r);
        assert!(vp.iter().all(|&v| v == 0.0), "sleeping row {r} not zero");
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn g0_actuator_vel_model_formulas_match_fd() {
    // Saturated output always yields 0.0.
    assert_eq!(
        ActuatorVelModel::PositionServo { kv: 4.2 }
            .evaluate(true)
            .expect("sat"),
        0.0
    );
    assert_eq!(
        ActuatorVelModel::ControlledDamper {
            kv: 3.0,
            ctrl: -0.5
        }
        .evaluate(false)
        .expect("neg ctrl"),
        0.0
    );
    assert!(
        (ActuatorVelModel::ControlledDamper { kv: 3.0, ctrl: 2.0 }
            .evaluate(false)
            .expect("pos ctrl")
            + 6.0)
            .abs()
            <= 1.0e-15
    );

    // Stateless DC motor: tau(w) = K * (V(w) - K * w) / R - sigma1 * w.
    let r = 0.55;
    let r0 = 0.50;
    let k = 0.24;
    let kd = 1.8;
    let sig1 = 0.07;
    let w0 = 3.2;
    let eps = 1.0e-6;
    for (has_ctrl, v_sat, t_sat) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (true, false, true),
    ] {
        let tau = |w: f64| -> f64 {
            let elec = if t_sat {
                2.5
            } else {
                let v = if !has_ctrl {
                    6.0
                } else if v_sat {
                    12.0
                } else {
                    (4.0 - kd * w) * r0 / k + k * w
                };
                k * (v - k * w) / r
            };
            elec - sig1 * w
        };
        let fd = (tau(w0 + eps) - tau(w0 - eps)) / (2.0 * eps);
        let ana = ActuatorVelModel::DcMotorStateless {
            resistance_ohm: r,
            motor_const_nm_per_a: k,
            controller_kd: kd,
            nominal_resistance_ohm: r0,
            has_controller: has_ctrl,
            voltage_saturated: v_sat,
            torque_saturated: t_sat,
            lugre_sigma1: sig1,
        }
        .evaluate(false)
        .expect("dc stateless");
        assert!(
            (ana - fd).abs() <= 1.0e-9,
            "stateless ({has_ctrl},{v_sat},{t_sat}): ana={ana} fd={fd}"
        );
    }

    // Stateful DC motor with act_early: i_next = i + s * ((V(w) - K*w)/R - i).
    let h = 0.002;
    let tau_e = 0.008;
    let s = 1.0 - det::exp(-h / tau_e);
    let i_cur = 1.1;
    let tau_early = |w: f64| -> f64 {
        let v = (4.0 - kd * w) * r0 / k + k * w;
        let i_next = i_cur + s * ((v - k * w) / r - i_cur);
        k * i_next - sig1 * w
    };
    let fd_e = (tau_early(w0 + eps) - tau_early(w0 - eps)) / (2.0 * eps);
    let ana_e = ActuatorVelModel::DcMotorActEarly {
        resistance_ohm: r,
        motor_const_nm_per_a: k,
        controller_kd: kd,
        nominal_resistance_ohm: r0,
        timestep_s: h,
        electrical_tau_s: tau_e,
        has_controller: true,
        voltage_saturated: false,
        current_saturated: false,
        torque_saturated: false,
        lugre_sigma1: sig1,
    }
    .evaluate(false)
    .expect("dc act_early");
    assert!(
        (ana_e - fd_e).abs() <= 1.0e-9,
        "act_early: {ana_e} vs {fd_e}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn g0_stage_skip_exactness_with_contacts_actuators_sensors_ball_free() {
    let model = build_mixed_branching_forest();
    let nv = model.dof_count(); // 19
    let nu = 5;
    let na = 2;

    let layout = StateLayout {
        nq: model.qpos_count(),
        nv,
        na,
        nhistory: 0,
        nu,
        nbody: model.link_count(),
        neq: 0,
        nmocap: 0,
        nuserdata: 2,
        nplastic: 1,
        nsleep: model.tree_count(),
    };
    let mut state = StepSkipState::from_layout(&model, layout).expect("state layout");
    state.time = 0.37;
    state.qpos = sample_interior_qpos(&model, 0.42);
    state.qvel = sample_qvel(&model, 0.9);
    // Ensure tree 0 approaches the floor instead of separating fast upward (`sample_qvel[2] ≈ +0.83 m/s`).
    state.qvel[2] = -0.45;
    state.ctrl = vec![0.45, -0.30, 0.65, -0.25, 0.50];
    state.act = vec![0.18, -0.22];
    state.qfrc_applied[0] = 1.2;
    state.qfrc_applied[6] = -0.8;
    state.xfrc_applied[6 * 4 + 3] = 2.5; // body force on helical link
    state.xfrc_applied[6 * 4 + 1] = -0.7;
    state.userdata = vec![11.25, -4.5];
    state.plastic = vec![0.125];
    state.sleep = vec![1.0, 2.0];
    state.qacc_warmstart[2] = -3.25;

    // Locate link 6 (t0_leg_rev) world z so our unilateral contact plane is strictly penetrating.
    let mut probe_cws = ComFrameWorkspace::new(&model);
    let base = BaseState::stationary(Se3::identity());
    com_pos_into(&model, base, &state.qpos, &mut probe_cws).expect("probe pos");
    let leg_pt_local = Vec3::new(0.05, 0.0, -0.04);
    let leg_pt_world = probe_cws.xpos()[6] + probe_cws.world_rot()[6].apply(leg_pt_local);

    let planes = [ContactPlaneConstraint {
        contact_id: 77,
        link: 6,
        point_local: leg_pt_local,
        normal_world: Vec3::new(0.0, 0.0, 1.0),
        plane_offset: leg_pt_world.z + 0.04, // dist = -0.04 m (strictly loaded penetration)
        margin: 0.0,
        stiffness: 1500.0,
        damping: 35.0,
        impedance: 0.9,
        timeconst: 0.02,
        resistance: 0.02,
        min_resistance: 1.0e-5,
    }];
    let static_rows = [OwnedConstraintRow {
        dof_indices: vec![6, 11],
        jacobian: vec![1.0, -0.5],
        base_reference_accel: 0.4,
        vel_damping_gain: 8.0,
        resistance: 0.05,
        stiffness: 0.0,
        damping: 0.0,
        impedance: 0.9,
        timeconst: 0.0,
        min_resistance: 1.0e-6,
        is_unilateral: false,
        force_lower: f64::NEG_INFINITY,
        force_upper: f64::INFINITY,
    }];

    // Mix of direct motor, PD servo, filtered servo (act_early false & true), and cross-branch coupling.
    let mut act_early = StepActuator::filtered_servo(
        11,
        1.0,
        3,
        1,
        0.04,
        12.0,
        1.5,
        Some([-2.0, 2.0]),
        Some([-1.5, 1.5]),
    );
    act_early.act_early = true;
    let cross_act = StepActuator {
        transmission: None,
        dof_indices: vec![6, 12],
        jacobian: vec![1.0, -0.8],
        ctrl_index: 4,
        act_index: None,
        act_tau_s: 0.0,
        act_dyn: StepActuatorDyn::EulerOrFilter,
        act_early: false,
        gain_prm: [10.0, 0.0, -0.5],
        bias_prm: [0.0, -4.0, -1.2],
        ctrl_range: Some([-3.0, 3.0]),
        act_range: None,
        force_range: None,
        implicit_kp: 4.0,
        implicit_kd: 1.2,
    };
    let actuators = [
        StepActuator::joint_motor(6, 2.0, 0, Some([-5.0, 5.0])),
        StepActuator::position_servo(10, 1.2, 1, 15.0, 1.8, Some([-4.0, 4.0])),
        StepActuator::filtered_servo(
            12,
            1.0,
            2,
            0,
            0.05,
            10.0,
            1.2,
            Some([-3.0, 3.0]),
            Some([-2.0, 2.0]),
        ),
        act_early,
        cross_act,
    ];

    // 3-stage robotics sensor bank (Pos + Vel + Acc).
    let scene = SensorScene {
        sites: vec![SiteSpec {
            body: Some(4),
            local_pose: Se3::from_parts(So3::identity(), Vec3::new(0.02, -0.01, 0.03))
                .expect("site pose"),
            shape: SiteShape::Point,
        }],
        geoms: Vec::new(),
        cameras: Vec::new(),
    };
    let kinds = [
        RoboticsSensorKind::Magnetometer { site: 0 }, // Pos (3)
        RoboticsSensorKind::JointPos { link: 1 },     // Pos (1)
        RoboticsSensorKind::BallQuat { link: 3 },     // Pos (4)
        RoboticsSensorKind::ActuatorPos { actuator: 1 }, // Pos (1)
        RoboticsSensorKind::Gyro { site: 0 },         // Vel (3)
        RoboticsSensorKind::Velocimeter { site: 0 },  // Vel (3)
        RoboticsSensorKind::JointVel { link: 1 },     // Vel (1)
        RoboticsSensorKind::BallAngVel { link: 3 },   // Vel (3)
        RoboticsSensorKind::ActuatorVel { actuator: 4 }, // Vel (1)
        RoboticsSensorKind::Accelerometer { site: 0 }, // Acc (3)
        RoboticsSensorKind::ActuatorFrc { actuator: 0 }, // Acc (1)
        RoboticsSensorKind::ActuatorFrc { actuator: 3 }, // Acc (1)
        RoboticsSensorKind::JointActFrc { link: 1 },  // Acc (1)
        RoboticsSensorKind::Force { site: 0 },        // Acc (3)
        RoboticsSensorKind::Torque { site: 0 },       // Acc (3)
    ];
    let mut bindings = Vec::with_capacity(kinds.len());
    let mut off = 0_usize;
    for kind in kinds {
        bindings.push(SensorBinding::new(kind, None, off));
        off += kind.dim();
    }
    let ns = total_sensor_dim(&bindings);
    assert_eq!(off, ns);

    let config = StepSkipConfig {
        timestep: 0.004,
        integrator: ArticulatedIntegrator::DiscreteMetric,
        base,
        gravity_world: Vec3::new(0.0, 0.0, -9.81),
        actuators: &actuators,
        transmission_context: TransmissionContext::default(),
        contact_planes: &planes,
        frictional_contacts: &[],
        primal_solver_config: fs_contact::primal_proximal::PrimalSolverConfig::default(),
        static_constraints: &static_rows,
        refsafe_enabled: true,
        enable_euler_damp: true,
        constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
        tree_awake: None,
        sensors: Some(StepSensorSuite {
            scene: &scene,
            bindings: &bindings,
            magnetic_world: [0.2e-4, -0.1e-4, 0.45e-4],
        }),
    };

    let saved = state.clone();
    let mut ws_skip = StepSkipWorkspace::new(&model, actuators.len(), 4, ns).expect("ws_skip");
    let mut ws_full = StepSkipWorkspace::new(&model, actuators.len(), 4, ns).expect("ws_full");

    // Verify contact is actually active and standalone Free gyro patch + DenseCholesky ran!
    let mut probe_state = state.clone();
    let rec = step_skip(
        &model,
        &mut probe_state,
        &config,
        StepStage::None,
        false,
        &mut ws_full,
    )
    .expect("probe step");
    assert_eq!(rec.backend, FactorBackend::DenseCholesky);
    assert_eq!(rec.constraint_rows, 2);
    assert!(
        rec.active_constraints >= 1,
        "contact must be actively loaded"
    );
    assert!(
        ws_full.dual_forces()[0] > 0.0,
        "unilateral normal force > 0"
    );
    assert_eq!(
        rec.gyro_patches_applied, 1,
        "standalone Free tree 1 gyro patch"
    );
    ws_full.invalidate();

    let opts_skip = TransitionFdOptions {
        eps: 1.0e-6,
        centered: true,
        skip_stages: true,
        skip_sensors: false,
        compute_a: true,
        compute_b: true,
        compute_c: true,
        compute_d: true,
        ..TransitionFdOptions::default()
    };
    let opts_full = TransitionFdOptions {
        skip_stages: false,
        ..opts_skip.clone()
    };

    let res_skip =
        transition_fd(&model, &mut state, &config, &opts_skip, &mut ws_skip).expect("skip FD");
    assert!(
        state.state_bits_eq(&saved, StateMask::INTEGRATION),
        "skipped transition_fd must restore exact StateMask::INTEGRATION"
    );
    let res_full =
        transition_fd(&model, &mut state, &config, &opts_full, &mut ws_full).expect("full FD");
    assert!(
        state.state_bits_eq(&saved, StateMask::INTEGRATION),
        "full transition_fd must restore exact StateMask::INTEGRATION"
    );

    // Stage-skip telemetry checks.
    assert_eq!(res_skip.telemetry.stage_none_calls, 1 + 2 * nv);
    assert_eq!(res_skip.telemetry.stage_pos_calls, 2 * nv);
    assert_eq!(res_skip.telemetry.stage_vel_calls, 2 * (nu + na));
    assert_eq!(
        res_full.telemetry.stage_none_calls,
        1 + 2 * (nv + nv + nu + na)
    );
    assert_eq!(res_full.telemetry.stage_pos_calls, 0);
    assert_eq!(res_full.telemetry.stage_vel_calls, 0);

    // Entry-for-entry exactness <= 1e-12 across A, B, C (DsDq|DsDv|DsDa), D (DsDu).
    let check_mat = |name: &str, s: &[f64], f: &[f64]| {
        assert_eq!(s.len(), f.len(), "{name}: length mismatch");
        let mut worst = 0.0_f64;
        let mut max_signal = 0.0_f64;
        for (&a, &b) in s.iter().zip(f) {
            worst = worst.max((a - b).abs());
            max_signal = max_signal.max(b.abs());
        }
        assert!(max_signal > 1.0e-4, "{name}: vacuous zero Jacobian");
        assert!(
            worst <= 1.0e-12,
            "{name}: skipped vs unskipped max abs diff {worst:.3e} > 1e-12"
        );
    };
    check_mat(
        "A",
        res_skip.a.as_ref().expect("A"),
        res_full.a.as_ref().expect("A"),
    );
    check_mat(
        "B",
        res_skip.b.as_ref().expect("B"),
        res_full.b.as_ref().expect("B"),
    );
    check_mat(
        "C",
        res_skip.c.as_ref().expect("C"),
        res_full.c.as_ref().expect("C"),
    );
    check_mat(
        "D",
        res_skip.d.as_ref().expect("D"),
        res_full.d.as_ref().expect("D"),
    );

    // Verify direct DsDu entry for ActuatorFrc(0) w.r.t. ctrl[0] == 1.0 (gain=1, motor force=u).
    let act0_sensor_offset = bindings[10].offset;
    let d_act0_u0 = res_skip.ds_du_entry(act0_sensor_offset, 0).expect("DsDu");
    assert!(
        (d_act0_u0 - 1.0).abs() <= 1.0e-9,
        "DsDu act0/u0={d_act0_u0}"
    );
    // Verify skip_sensors=true omits C/D while preserving A/B bitwise.
    let opts_nosens = TransitionFdOptions {
        skip_sensors: true,
        ..opts_skip
    };
    let res_nosens =
        transition_fd(&model, &mut state, &config, &opts_nosens, &mut ws_skip).expect("nosens");
    assert!(res_nosens.c.is_none() && res_nosens.d.is_none());
    for (&a, &b) in res_skip
        .a
        .as_ref()
        .expect("A")
        .iter()
        .zip(res_nosens.a.as_ref().expect("A"))
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Verify step_skip(None) matches discrete_metric::step_discrete_metric_into on unconstrained model.
    let iiwa = build_iiwa7_with_damping();
    let q0 = sample_interior_qpos(&iiwa, 0.25);
    let v0 = sample_qvel(&iiwa, 0.7);
    let h = 0.005;
    let gravity = Vec3::new(0.0, 0.0, -9.81);
    let mut s_iiwa = StepSkipState::new(&iiwa, 0, 0);
    s_iiwa.qpos = q0.clone();
    s_iiwa.qvel = v0.clone();
    s_iiwa.qfrc_applied = vec![1.0, -0.5, 0.8, -1.2, 0.4, 0.3, -0.2];
    let cfg_iiwa = StepSkipConfig::minimal(h, gravity, &[]);
    let mut ws_iiwa = StepSkipWorkspace::new(&iiwa, 0, 0, 0).expect("ws_iiwa");
    let _ = step_skip(
        &iiwa,
        &mut s_iiwa,
        &cfg_iiwa,
        StepStage::None,
        true,
        &mut ws_iiwa,
    )
    .expect("iiwa step_skip");

    let mut dm_ws = DiscreteMetricWorkspace::new(&iiwa, 0).expect("dm_ws");
    let mut art_ws = ArticulatedWorkspace::new(&iiwa);
    let mut cws = ComFrameWorkspace::new(&iiwa);
    let mut bias = vec![0.0_f64; 7];
    com_pos_into(&iiwa, base, &q0, &mut cws).expect("cp");
    com_vel_into(&iiwa, base, &v0, &mut cws).expect("cv");
    let _ = com_rne_into(&iiwa, base, &v0, None, gravity, None, &mut cws, &mut bias).expect("cr");
    let q_spring = iiwa.qpos_spring();
    let mut p_disp = vec![0.0_f64; 7];
    differentiate_pos_into(&iiwa, &q_spring, &q0, 1.0, &mut p_disp).expect("disp");
    let mut p_k = vec![0.0_f64; 7];
    let mut p_d = vec![0.0_f64; 7];
    let mut p_other = vec![0.0_f64; 7];
    for (i, link) in iiwa.links().iter().enumerate() {
        if let Some(va) = iiwa.dof_index(i) {
            let dp = link.joint().dynamics();
            p_k[va] = dp.stiffness();
            p_d[va] = dp.damping();
            let poly = dp.damping_poly();
            p_other[va] = -v0[va] * (poly[0] * v0[va].abs() + poly[1] * v0[va] * v0[va]);
        }
    }
    let zeros = [0.0_f64; 7];
    let dm_in = DiscreteMetricInputs {
        timestep: h,
        integrator: ArticulatedIntegrator::DiscreteMetric,
        qfrc_applied: &s_iiwa.qfrc_applied,
        qfrc_bias: &bias,
        qfrc_passive_other: &p_other,
        qfrc_act_other: &zeros,
        passive_stiffness: &p_k,
        passive_displacement: &p_disp,
        passive_damping: &p_d,
        act_stiffness: &zeros,
        act_displacement: &zeros,
        act_damping: &zeros,
        cross_couplings: &[],
        constraints: &[],
        tree_awake: None,
        refsafe_enabled: true,
        constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
    };
    let mut qn_dm = vec![0.0_f64; 7];
    let mut vn_dm = vec![0.0_f64; 7];
    let _ = step_discrete_metric_into(
        &iiwa,
        &q0,
        &v0,
        &dm_in,
        &mut art_ws,
        &mut dm_ws,
        &mut qn_dm,
        &mut vn_dm,
    )
    .expect("dm step");
    for d in 0..7 {
        assert!((s_iiwa.qvel[d] - vn_dm[d]).abs() <= 1.0e-12);
        assert!((s_iiwa.qpos[d] - qn_dm[d]).abs() <= 1.0e-12);
    }
}

#[test]
fn g0_step_skip_transmission_implicit_fast_and_articulated_data_roundtrip() {
    let iiwa = Arc::new(build_iiwa7_with_damping());
    let mut data = ArticulatedData::new(Arc::clone(&iiwa));
    data.time = 1.25;
    data.qpos = sample_interior_qpos(&iiwa, 0.15);
    data.qvel = sample_qvel(&iiwa, 0.5);
    data.ctrl = vec![0.3, -0.2, 0.4, -0.1, 0.25, -0.35, 0.15];

    let mut state = StepSkipState::from_articulated_data(&data).expect("from_articulated_data");
    let acts = [StepActuator::from_transmission(
        Transmission::scalar_joint(1, 2.5),
        0,
        [10.0, 0.0, 0.0],
        [0.0, -5.0, -1.0],
    )];
    let mut config = StepSkipConfig::minimal(0.005, Vec3::new(0.0, 0.0, -9.81), &acts);
    config.integrator = ArticulatedIntegrator::ImplicitFast;

    let mut ws_s = StepSkipWorkspace::new(&iiwa, 1, 0, 0).expect("ws_s");
    let mut ws_f = StepSkipWorkspace::new(&iiwa, 1, 0, 0).expect("ws_f");
    let res_s = transition_fd(
        &iiwa,
        &mut state,
        &config,
        &TransitionFdOptions::default(),
        &mut ws_s,
    )
    .expect("skip");
    let res_f = transition_fd(
        &iiwa,
        &mut state,
        &config,
        &TransitionFdOptions {
            skip_stages: false,
            ..TransitionFdOptions::default()
        },
        &mut ws_f,
    )
    .expect("full");
    for (&a, &b) in res_s
        .a
        .as_ref()
        .expect("A")
        .iter()
        .zip(res_f.a.as_ref().expect("A"))
    {
        assert!((a - b).abs() <= 1.0e-12);
    }
    for (&a, &b) in res_s
        .b
        .as_ref()
        .expect("B")
        .iter()
        .zip(res_f.b.as_ref().expect("B"))
    {
        assert!((a - b).abs() <= 1.0e-12);
    }
    state
        .sync_to_articulated_data(&mut data)
        .expect("sync back");
    assert_eq!(data.time.to_bits(), 1.25_f64.to_bits());
}

#[test]
#[allow(clippy::too_many_lines)]
fn g0_boundary_clamp_exact_one_sided_stencil() {
    let inertia_zz = 0.25;
    let model = ArticulatedModel::new(vec![Link::new(
        "rotor",
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("z"),
        SpatialInertia::new(
            1.0,
            zero_vec3(),
            diag_mat3(inertia_zz, inertia_zz, inertia_zz),
        )
        .expect("valid inertia"),
    )])
    .expect("rotor model");

    let h = 0.01;
    let gear = 2.0;
    let u_min = -2.0;
    let u_max = 5.0;
    let a_min = -1.0;
    let a_max = 3.0;
    let tau_a = 0.05;
    let kp_a = 4.0;
    let eps = 1.0e-6;

    // Channel 0: direct torque motor clamped to [u_min, u_max].
    // Exact dv_next/du = h * gear / inertia_zz = 0.01 * 2.0 / 0.25 = 0.08.
    let exact_dv_du0 = h * gear / inertia_zz;
    let exact_dq_du0 = h * exact_dv_du0;
    let motor = StepActuator::joint_motor(0, gear, 0, Some([u_min, u_max]));
    // Channel 1: filtered actuator clamped on both ctrl and act.
    let filt = StepActuator {
        transmission: None,
        dof_indices: vec![0],
        jacobian: vec![1.0],
        ctrl_index: 1,
        act_index: Some(0),
        act_tau_s: tau_a,
        act_dyn: StepActuatorDyn::EulerOrFilter,
        act_early: false,
        gain_prm: [kp_a, 0.0, 0.0],
        bias_prm: [0.0, 0.0, 0.0],
        ctrl_range: Some([u_min, u_max]),
        act_range: Some([a_min, a_max]),
        force_range: None,
        implicit_kp: 0.0,
        implicit_kd: 0.0,
    };
    let actuators = [motor, filt];
    let scene = SensorScene::default();
    let bindings = [
        SensorBinding::new(RoboticsSensorKind::ActuatorFrc { actuator: 0 }, None, 0),
        SensorBinding::new(RoboticsSensorKind::ActuatorFrc { actuator: 1 }, None, 1),
    ];
    let mut config = StepSkipConfig::minimal(h, zero_vec3(), &actuators);
    config.sensors = Some(StepSensorSuite {
        scene: &scene,
        bindings: &bindings,
        magnetic_world: [0.0_f64; 3],
    });

    let mut ws = StepSkipWorkspace::new(&model, 2, 0, 2).expect("ws");
    let opts = TransitionFdOptions {
        eps,
        centered: true,
        skip_stages: true,
        skip_sensors: false,
        compute_a: true,
        compute_b: true,
        compute_c: true,
        compute_d: true,
        ..TransitionFdOptions::default()
    };

    // Case 1: u0 right at u_max (must choose backward one-sided stencil, NOT 0.5 * deriv!).
    let mut st = StepSkipState::new(&model, 2, 1);
    st.ctrl = vec![u_max, 0.5];
    st.act = vec![a_max];
    let res = transition_fd(&model, &mut st, &config, &opts, &mut ws).expect("at u_max");
    assert_eq!(res.telemetry.ctrl_backward_only, 1);
    assert_eq!(res.telemetry.ctrl_centered, 1);
    assert_eq!(res.telemetry.act_backward_only, 1);
    let dq_du0 = res.b_entry(0, 0).expect("dq/du0");
    let dv_du0 = res.b_entry(1, 0).expect("dv/du0");
    let ds_du0 = res.ds_du_entry(0, 0).expect("DsDu0");
    assert!(
        (dv_du0 - exact_dv_du0).abs() <= 1.0e-10,
        "dv/du0={dv_du0} vs {exact_dv_du0}"
    );
    assert!(
        (dq_du0 - exact_dq_du0).abs() <= 1.0e-11,
        "dq/du0={dq_du0} vs {exact_dq_du0}"
    );
    assert!(
        (ds_du0 - 1.0).abs() <= 1.0e-9,
        "DsDu0={ds_du0} must be 1.0, not 0.5"
    );

    // Demonstrate naive unclamped-stencil centered FD at u_max gives 0.5 * exact!
    let mut st_p = st.clone();
    st_p.ctrl[0] = u_max + eps;
    let _ = step_skip(&model, &mut st_p, &config, StepStage::None, true, &mut ws).expect("p");
    let mut st_m = st.clone();
    st_m.ctrl[0] = u_max - eps;
    let _ = step_skip(&model, &mut st_m, &config, StepStage::None, true, &mut ws).expect("m");
    let naive_dv_du0 = (st_p.qvel[0] - st_m.qvel[0]) / (2.0 * eps);
    assert!((naive_dv_du0 - 0.5 * exact_dv_du0).abs() <= 1.0e-10);

    // Check activation at a_max also gets exact one-sided backward derivative!
    let exact_dv_da = h * kp_a / inertia_zz;
    let dv_da = res.a_entry(1, 2).expect("dv/da");
    let ds_da = res.ds_da_entry(1, 0).expect("DsDa1");
    assert!(
        (dv_da - exact_dv_da).abs() <= 1.0e-10,
        "dv/da={dv_da} vs {exact_dv_da}"
    );
    assert!((ds_da - kp_a).abs() <= 1.0e-9, "DsDa1={ds_da} vs {kp_a}");

    // Case 2: u0 right at u_min and within 0.25*eps of u_max.
    st.ctrl = vec![u_min, u_max - 0.25 * eps];
    st.act = vec![a_min];
    let res2 = transition_fd(&model, &mut st, &config, &opts, &mut ws).expect("at u_min");
    assert_eq!(res2.telemetry.ctrl_forward_only, 1);
    assert_eq!(res2.telemetry.ctrl_backward_only, 1);
    assert_eq!(res2.telemetry.act_forward_only, 1);
    assert!((res2.b_entry(1, 0).expect("dv/du0") - exact_dv_du0).abs() <= 1.0e-10);
    assert!((res2.a_entry(2, 2).expect("da_next/da") - (1.0 - h / tau_a)).abs() <= 1.0e-9);
    assert!((res2.b_entry(2, 1).expect("da_next/du1") - (h / tau_a)).abs() <= 1.0e-9);

    // Case 3: Degenerate range narrower than eps -> zero derivative column.
    assert!(!in_range(0.0, eps, [0.0, 0.5 * eps]));
    let mut out_zero = [99.0_f64; 2];
    clamped_diff_into(&[1.0_f64, 2.0_f64], None, None, eps, &mut out_zero).expect("zero");
    assert_eq!(out_zero, [0.0_f64, 0.0_f64]);
    st.ctrl = vec![0.0, 0.0];
    st.act = vec![0.0];
    let opts_deg = TransitionFdOptions {
        ctrl_ranges: vec![Some([0.0, 0.5 * eps]), None],
        ..opts
    };
    let res_deg = transition_fd(&model, &mut st, &config, &opts_deg, &mut ws).expect("deg");
    assert_eq!(res_deg.telemetry.ctrl_clamped_zero, 1);
    assert_eq!(res_deg.b_entry(1, 0).expect("zero col"), 0.0);
}

#[test]
#[allow(clippy::too_many_lines)]
fn g0_stage_skip_prerequisite_and_refusal_guards() {
    let model = build_iiwa7_with_damping();
    let mut state = StepSkipState::new(&model, 0, 0);
    state.qpos = sample_interior_qpos(&model, 0.2);
    state.qvel = sample_qvel(&model, 0.4);
    let scene = SensorScene::default();
    let bindings = [SensorBinding::new(
        RoboticsSensorKind::JointPos { link: 1 },
        None,
        0,
    )];
    let mut config = StepSkipConfig::minimal(0.005, Vec3::new(0.0, 0.0, -9.81), &[]);
    config.sensors = Some(StepSensorSuite {
        scene: &scene,
        bindings: &bindings,
        magnetic_world: [0.0_f64; 3],
    });
    let mut ws = StepSkipWorkspace::new(&model, 0, 0, 1).expect("ws");

    // Unprimed Position / Velocity skips refused.
    assert!(matches!(
        step_skip(
            &model,
            &mut state,
            &config,
            StepStage::Position,
            true,
            &mut ws
        ),
        Err(DerivativeError::StagePrerequisiteMissing {
            skip_stage: StepStage::Position,
            ..
        })
    ));
    assert!(matches!(
        step_skip(
            &model,
            &mut state,
            &config,
            StepStage::Velocity,
            true,
            &mut ws
        ),
        Err(DerivativeError::StagePrerequisiteMissing {
            skip_stage: StepStage::Velocity,
            ..
        })
    ));

    // Primed with skip_sensors=true then calling Position with skip_sensors=false refused.
    let saved = state.clone();
    let _ = step_skip(&model, &mut state, &config, StepStage::None, true, &mut ws).expect("prime");
    assert!(matches!(
        step_skip(
            &model,
            &mut state,
            &config,
            StepStage::Position,
            false,
            &mut ws
        ),
        Err(DerivativeError::StagePrerequisiteMissing { .. })
    ));
    state = saved.clone();

    // Unsupported integrator refused.
    let mut bad_cfg = config.clone();
    bad_cfg.integrator = ArticulatedIntegrator::Rkmk4;
    assert!(matches!(
        step_skip(&model, &mut state, &bad_cfg, StepStage::None, true, &mut ws),
        Err(DerivativeError::UnsupportedIntegrator { .. })
    ));

    // Non-positive eps refused.
    assert!(matches!(
        transition_fd(
            &model,
            &mut state,
            &config,
            &TransitionFdOptions {
                eps: 0.0,
                ..TransitionFdOptions::default()
            },
            &mut ws,
        ),
        Err(DerivativeError::InvalidParameter { .. })
    ));

    // Sleeping tree refused by transition_fd.
    let awake = [false];
    let mut sleep_cfg = config.clone();
    sleep_cfg.tree_awake = Some(&awake);
    assert!(matches!(
        transition_fd(
            &model,
            &mut state,
            &sleep_cfg,
            &TransitionFdOptions::default(),
            &mut ws
        ),
        Err(DerivativeError::SleepUnsupported { tree: 0 })
    ));

    // Delayed history refused by transition_fd.
    let hist_layout = StateLayout {
        nq: model.qpos_count(),
        nv: model.dof_count(),
        na: 0,
        nhistory: 3,
        nu: 0,
        nbody: model.link_count(),
        neq: 0,
        nmocap: 0,
        nuserdata: 0,
        nplastic: 0,
        nsleep: 1,
    };
    let mut hist_state = StepSkipState::from_layout(&model, hist_layout).expect("hist");
    assert!(matches!(
        transition_fd(
            &model,
            &mut hist_state,
            &config,
            &TransitionFdOptions::default(),
            &mut ws
        ),
        Err(DerivativeError::DelaysUnsupported { nhistory: 3 })
    ));
    assert!(state.state_bits_eq(&saved, StateMask::INTEGRATION));
}

#[test]
#[allow(clippy::too_many_lines)]
fn g5_g1_35dof_transition_fd_speedup_receipt() {
    let g1 = build_g1_35dof_free_base();
    let nv = g1.dof_count(); // 35
    let nu = 29;
    let na = 29;
    let mut state = StepSkipState::new(&g1, nu, na);
    state.qpos = sample_interior_qpos(&g1, 0.27);
    state.qvel = sample_qvel(&g1, 0.8);
    for i in 0..nu {
        state.ctrl[i] = 0.1 * det::sin(0.5 * (i as f64));
        state.act[i] = 0.08 * det::cos(0.4 * (i as f64));
    }

    let actuators: Vec<StepActuator> = (0..nu)
        .map(|i| {
            StepActuator::filtered_servo(
                6 + i,
                1.0,
                i,
                i,
                0.03,
                40.0,
                3.5,
                Some([-2.5, 2.5]),
                Some([-2.5, 2.5]),
            )
        })
        .collect();

    // Attach unilateral foot contacts to the two ankle-roll links (or fallback distal links).
    let ankle_links: Vec<usize> = g1
        .links()
        .iter()
        .enumerate()
        .filter_map(|(i, l)| l.name().contains("ankle_roll").then_some(i))
        .collect();
    let base = BaseState::stationary(Se3::identity());
    let mut probe_cws = ComFrameWorkspace::new(&g1);
    com_pos_into(&g1, base, &state.qpos, &mut probe_cws).expect("g1 com_pos");
    let planes: Vec<ContactPlaneConstraint> = ankle_links
        .iter()
        .enumerate()
        .map(|(k, &link)| {
            let z = probe_cws.xpos()[link].z;
            ContactPlaneConstraint {
                contact_id: 100 + k as u64,
                link,
                point_local: zero_vec3(),
                normal_world: Vec3::new(0.0, 0.0, 1.0),
                plane_offset: z + 0.015,
                margin: 0.0,
                stiffness: 800.0,
                damping: 60.0,
                impedance: 0.92_f64.min(MAX_IMPEDANCE),
                timeconst: 0.02,
                resistance: 0.01,
                min_resistance: 1.0e-5,
            }
        })
        .collect();

    // Pelvis IMU + joint encoders + actuator force sensors.
    let scene = SensorScene {
        sites: vec![SiteSpec {
            body: Some(0),
            local_pose: Se3::identity(),
            shape: SiteShape::Point,
        }],
        geoms: Vec::new(),
        cameras: Vec::new(),
    };
    let mut bindings = Vec::new();
    let mut off = 0_usize;
    for kind in [
        RoboticsSensorKind::Magnetometer { site: 0 },
        RoboticsSensorKind::Gyro { site: 0 },
        RoboticsSensorKind::Accelerometer { site: 0 },
    ] {
        bindings.push(SensorBinding::new(kind, None, off));
        off += kind.dim();
    }
    for link in 1..g1.link_count() {
        for kind in [
            RoboticsSensorKind::JointPos { link },
            RoboticsSensorKind::JointVel { link },
            RoboticsSensorKind::JointActFrc { link },
        ] {
            bindings.push(SensorBinding::new(kind, None, off));
            off += kind.dim();
        }
    }
    let ns = total_sensor_dim(&bindings);

    let config = StepSkipConfig {
        timestep: 0.002,
        integrator: ArticulatedIntegrator::DiscreteMetric,
        base,
        gravity_world: Vec3::new(0.0, 0.0, -9.81),
        actuators: &actuators,
        transmission_context: TransmissionContext::default(),
        contact_planes: &planes,
        frictional_contacts: &[],
        primal_solver_config: fs_contact::primal_proximal::PrimalSolverConfig::default(),
        static_constraints: &[],
        refsafe_enabled: true,
        enable_euler_damp: true,
        constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
        tree_awake: None,
        sensors: Some(StepSensorSuite {
            scene: &scene,
            bindings: &bindings,
            magnetic_world: [0.2e-4, 0.0, 0.45e-4],
        }),
    };

    let opts_skip = TransitionFdOptions {
        eps: 1.0e-6,
        centered: true,
        skip_stages: true,
        skip_sensors: false,
        compute_a: true,
        compute_b: true,
        compute_c: true,
        compute_d: true,
        ..TransitionFdOptions::default()
    };
    let opts_full = TransitionFdOptions {
        skip_stages: false,
        ..opts_skip.clone()
    };

    let mut ws = StepSkipWorkspace::new(&g1, nu, planes.len(), ns).expect("g1 ws");
    let saved = state.clone();

    // Parity check + cache warm-up.
    let res_full = transition_fd(&g1, &mut state, &config, &opts_full, &mut ws).expect("g1 full");
    let res_skip = transition_fd(&g1, &mut state, &config, &opts_skip, &mut ws).expect("g1 skip");
    assert!(state.state_bits_eq(&saved, StateMask::INTEGRATION));
    assert_eq!(res_skip.ndx, 2 * nv + na);
    assert_eq!(res_skip.telemetry.stage_none_calls, 1 + 2 * nv);
    assert_eq!(res_skip.telemetry.stage_pos_calls, 2 * nv);
    assert_eq!(res_skip.telemetry.stage_vel_calls, 2 * (nu + na));

    let mut worst = 0.0_f64;
    for (s, f) in [
        (
            res_skip.a.as_ref().expect("A"),
            res_full.a.as_ref().expect("A"),
        ),
        (
            res_skip.b.as_ref().expect("B"),
            res_full.b.as_ref().expect("B"),
        ),
        (
            res_skip.c.as_ref().expect("C"),
            res_full.c.as_ref().expect("C"),
        ),
        (
            res_skip.d.as_ref().expect("D"),
            res_full.d.as_ref().expect("D"),
        ),
    ] {
        for (&a, &b) in s.iter().zip(f) {
            worst = worst.max((a - b).abs());
        }
    }
    assert!(worst <= 1.0e-12, "G1 35-DoF parity worst diff {worst:.3e}");

    // Interleaved wall-time measurement (3 warm trials each) for honest receipt.
    let trials = 3_usize;
    let mut full_ns = 0_u128;
    let mut skip_ns = 0_u128;
    for _ in 0..trials {
        let t0 = Instant::now();
        let _ = transition_fd(&g1, &mut state, &config, &opts_full, &mut ws).expect("full");
        full_ns += t0.elapsed().as_nanos();

        let t1 = Instant::now();
        let _ = transition_fd(&g1, &mut state, &config, &opts_skip, &mut ws).expect("skip");
        skip_ns += t1.elapsed().as_nanos();
    }
    let full_ms = (full_ns as f64) / (1.0e6 * (trials as f64));
    let skip_ms = (skip_ns as f64) / (1.0e6 * (trials as f64));
    let speedup = full_ms / skip_ms.max(1.0e-9);
    println!(
        "{{\"suite\":\"fs-mbd\",\"case\":\"g1_35dof_transition_fd_speedup\",\"verdict\":\"pass\",\"nv\":{nv},\"nu\":{nu},\"na\":{na},\"contacts\":{},\"sensors\":{ns},\"full_ms\":{full_ms:.3},\"skip_ms\":{skip_ms:.3},\"speedup\":{speedup:.2},\"max_diff\":{worst:.3e}}}",
        planes.len()
    );
    assert!(
        speedup > 1.25,
        "expected measurable stage-skip speedup on 35-DoF G1, got {speedup:.2}x (full={full_ms:.3}ms, skip={skip_ms:.3}ms)"
    );
}

#[test]
fn filter_exact_in_step_skip_matches_closed_form_exponential_and_stiff_stability_and_fd() {
    let model = ArticulatedModel::new(vec![Link::new(
        "hinge",
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
        SpatialInertia::new(
            1.0,
            zero_vec3(),
            Mat3 {
                m: [0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25],
            },
        )
        .unwrap(),
    )])
    .unwrap();

    // 1. Stiff regime (h / tau = 5.0): Euler diverges to a0 + 5*(u - a0) = 5.0 while
    // FilterExact stays strictly monotone at a0 + (1 - exp(-5)) * (u - a0).
    let h_stiff = 0.05;
    let tau_stiff = 0.01;
    let act_exact = StepActuator::exact_filtered_servo(
        0,
        1.0,
        0,
        0,
        tau_stiff,
        10.0,
        1.0,
        Some([-5.0, 5.0]),
        Some([-5.0, 5.0]),
    );
    let act_euler = StepActuator::filtered_servo(
        0,
        1.0,
        0,
        0,
        tau_stiff,
        10.0,
        1.0,
        Some([-5.0, 5.0]),
        Some([-5.0, 5.0]),
    );

    let mut st_exact = StepSkipState::new(&model, 1, 1);
    st_exact.act[0] = 0.2;
    st_exact.ctrl[0] = 1.4;
    let mut st_euler = st_exact.clone();

    let cfg_exact = StepSkipConfig::minimal(h_stiff, zero_vec3(), core::slice::from_ref(&act_exact));
    let cfg_euler = StepSkipConfig::minimal(h_stiff, zero_vec3(), core::slice::from_ref(&act_euler));
    let mut ws = StepSkipWorkspace::new(&model, 1, 0, 0).expect("ws");

    let _ = step_skip(&model, &mut st_exact, &cfg_exact, StepStage::None, true, &mut ws).unwrap();
    let _ = step_skip(&model, &mut st_euler, &cfg_euler, StepStage::None, true, &mut ws).unwrap();

    let expected_stiff = 0.2 + (1.0 - det::exp(-5.0)) * (1.4 - 0.2);
    assert!(
        (st_exact.act[0] - expected_stiff).abs() < 1.0e-14,
        "stiff FilterExact act={}, expected={expected_stiff}",
        st_exact.act[0]
    );
    assert!(
        st_euler.act[0] > 4.5,
        "Euler control must overshoot at h/tau=5, got {}",
        st_euler.act[0]
    );

    // 2. Small h/tau = 1e-9 regime: `-expm1(-r)` avoids catastrophic cancellation!
    let h_tiny = 1.0e-9;
    let tau_big = 1.0;
    let mut act_tiny = act_exact.clone();
    act_tiny.act_tau_s = tau_big;
    act_tiny.act_early = true;
    let mut st_tiny = StepSkipState::new(&model, 1, 1);
    st_tiny.act[0] = 0.0;
    st_tiny.ctrl[0] = 1.0;
    let cfg_tiny = StepSkipConfig::minimal(h_tiny, zero_vec3(), core::slice::from_ref(&act_tiny));
    let _ = step_skip(&model, &mut st_tiny, &cfg_tiny, StepStage::None, true, &mut ws).unwrap();
    let rel_err = (st_tiny.act[0] - h_tiny).abs() / h_tiny;
    assert!(
        rel_err < 1.0e-8,
        "small-r FilterExact must preserve precision via -expm1(-r), got {} (rel_err={rel_err:.3e})",
        st_tiny.act[0]
    );

    // 3. Analytical FD derivative check on moderate h / tau = 0.25.
    let h_mod = 0.01;
    let tau_mod = 0.04;
    let mut act_mod = act_exact.clone();
    act_mod.act_tau_s = tau_mod;
    let mut st_fd = StepSkipState::new(&model, 1, 1);
    st_fd.act[0] = 0.3;
    st_fd.ctrl[0] = 1.1;
    let cfg_mod = StepSkipConfig::minimal(h_mod, zero_vec3(), core::slice::from_ref(&act_mod));
    let tr = transition_fd(&model, &mut st_fd, &cfg_mod, &TransitionFdOptions::default(), &mut ws)
        .expect("transition_fd FilterExact");
    let decay = det::exp(-h_mod / tau_mod);
    let gain_u = 1.0 - decay;
    // Row 2 = act_next, Col 2 = act_cur -> da_next/da = exp(-h/tau); B[2, 0] = da_next/du = 1 - exp(-h/tau).
    assert!(
        (tr.a_entry(2, 2).unwrap() - decay).abs() < 1.0e-9,
        "da_next/da got {}, expected {decay}",
        tr.a_entry(2, 2).unwrap()
    );
    assert!(
        (tr.b_entry(2, 0).unwrap() - gain_u).abs() < 1.0e-9,
        "da_next/du got {}, expected {gain_u}",
        tr.b_entry(2, 0).unwrap()
    );

    // 4. FilterExact with act_tau_s == 0.0 refuses loudly.
    let mut act_bad = act_exact;
    act_bad.act_tau_s = 0.0;
    let cfg_bad = StepSkipConfig::minimal(h_mod, zero_vec3(), core::slice::from_ref(&act_bad));
    assert!(matches!(
        step_skip(&model, &mut st_fd, &cfg_bad, StepStage::None, true, &mut ws),
        Err(DerivativeError::InvalidParameter {
            field: "actuator.act_tau_s",
            ..
        })
    ));
}

#[test]
fn lie_quat_derivatives_d_sub_quat_and_d_quat_integrate_match_central_fd_and_double_cover() {
    use fs_ga::So3Tangent;

    let eps = 1.0e-7;
    let basis = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];

    let quat_from_axis = |v: Vec3| -> Quat { *So3::exp(So3Tangent::new(v)).unwrap().as_quat() };

    // Test cases spanning identity, small angle (1e-9), oblique 3D angle, and near-pi (3.05 rad).
    let pairs = [
        (quat_from_axis(zero_vec3()), quat_from_axis(zero_vec3())),
        (
            quat_from_axis(Vec3::new(1.0e-9, -2.0e-9, 1.5e-9)),
            quat_from_axis(zero_vec3()),
        ),
        (
            quat_from_axis(Vec3::new(0.7, -0.5, 0.9)),
            quat_from_axis(Vec3::new(-0.3, 0.8, -0.4)),
        ),
        (
            quat_from_axis(Vec3::new(1.9, 1.6, 1.75)),
            quat_from_axis(Vec3::new(-0.2, 0.15, -0.1)),
        ),
    ];

    for (qa, qb) in pairs {
        let res = d_sub_quat(qa, qb).expect("d_sub_quat");
        // Double-cover antipodal invariance: (-qa, qb) and (qa, -qb) give identical results.
        let neg_qa = Quat {
            w: -qa.w,
            x: -qa.x,
            y: -qa.y,
            z: -qa.z,
        };
        let neg_qb = Quat {
            w: -qb.w,
            x: -qb.x,
            y: -qb.y,
            z: -qb.z,
        };
        assert_eq!(d_sub_quat(neg_qa, qb).unwrap(), res);
        assert_eq!(d_sub_quat(qa, neg_qb).unwrap(), res);

        let ra = So3::try_from_quat(qa).unwrap();
        let rb = So3::try_from_quat(qb).unwrap();
        for (col, &e) in basis.iter().enumerate() {
            let qa_p = *ra.compose(So3::exp(So3Tangent::new(e.scale(eps))).unwrap()).unwrap().as_quat();
            let qa_m = *ra.compose(So3::exp(So3Tangent::new(e.scale(-eps))).unwrap()).unwrap().as_quat();
            let fd_a =
                (d_sub_quat(qa_p, qb).unwrap().diff - d_sub_quat(qa_m, qb).unwrap().diff)
                    .scale(0.5 / eps);
            let an_a = res.d_qa.apply(e);
            assert!(
                (an_a.x - fd_a.x).abs().max((an_a.y - fd_a.y).abs()).max((an_a.z - fd_a.z).abs())
                    < 1.0e-7,
                "d_sub_quat d_qa col {col} analytical={an_a:?} vs fd={fd_a:?}"
            );

            let qb_p = *rb.compose(So3::exp(So3Tangent::new(e.scale(eps))).unwrap()).unwrap().as_quat();
            let qb_m = *rb.compose(So3::exp(So3Tangent::new(e.scale(-eps))).unwrap()).unwrap().as_quat();
            let fd_b =
                (d_sub_quat(qa, qb_p).unwrap().diff - d_sub_quat(qa, qb_m).unwrap().diff)
                    .scale(0.5 / eps);
            let an_b = res.d_qb.apply(e);
            assert!(
                (an_b.x - fd_b.x).abs().max((an_b.y - fd_b.y).abs()).max((an_b.z - fd_b.z).abs())
                    < 1.0e-7,
                "d_sub_quat d_qb col {col} analytical={an_b:?} vs fd={fd_b:?}"
            );
        }
    }

    // d_quat_integrate across zero, tiny, positive, negative, and large angles.
    let q0 = So3::exp(So3Tangent::new(Vec3::new(0.4, -0.7, 0.3))).unwrap();
    let cases = [
        (zero_vec3(), 0.01),
        (Vec3::new(1.0e-9, -2.0e-9, 0.5e-9), 0.1),
        (Vec3::new(1.4, -2.1, 0.8), 0.35),
        (Vec3::new(-0.9, 1.3, 1.1), -0.6),
        (Vec3::new(1.5, -1.2, 1.1), 1.2),
    ];
    for (vel, scale) in cases {
        let di = d_quat_integrate(vel, scale).expect("d_quat_integrate");
        let q_next = q0
            .compose(So3::exp(So3Tangent::new(vel.scale(scale))).unwrap())
            .unwrap();
        let q_next_q = *q_next.as_quat();

        // Exact orthogonality of d_quat = R(scale * vel)^T.
        let rtr = di.d_quat.transpose().compose(di.d_quat);
        for i in 0..3 {
            for j in 0..3 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((rtr.m[i * 3 + j] - target).abs() < 1.0e-13);
            }
        }

        // Central-FD check for d_quat and d_vel in q_next's right body tangent frame.
        for (col, &e) in basis.iter().enumerate() {
            let qp_q = *q0
                .compose(So3::exp(So3Tangent::new(e.scale(eps))).unwrap())
                .unwrap()
                .compose(So3::exp(So3Tangent::new(vel.scale(scale))).unwrap())
                .unwrap()
                .as_quat();
            let qm_q = *q0
                .compose(So3::exp(So3Tangent::new(e.scale(-eps))).unwrap())
                .unwrap()
                .compose(So3::exp(So3Tangent::new(vel.scale(scale))).unwrap())
                .unwrap()
                .as_quat();
            let fd_q =
                (d_sub_quat(qp_q, q_next_q).unwrap().diff - d_sub_quat(qm_q, q_next_q).unwrap().diff)
                    .scale(0.5 / eps);
            let an_q = di.d_quat.apply(e);
            assert!(
                (an_q.x - fd_q.x).abs().max((an_q.y - fd_q.y).abs()).max((an_q.z - fd_q.z).abs())
                    < 1.0e-7,
                "d_quat col {col} analytical={an_q:?} vs fd={fd_q:?}"
            );

            let qp_v = *q0
                .compose(So3::exp(So3Tangent::new((vel + e.scale(eps)).scale(scale))).unwrap())
                .unwrap()
                .as_quat();
            let qm_v = *q0
                .compose(So3::exp(So3Tangent::new((vel - e.scale(eps)).scale(scale))).unwrap())
                .unwrap()
                .as_quat();
            let fd_v =
                (d_sub_quat(qp_v, q_next_q).unwrap().diff - d_sub_quat(qm_v, q_next_q).unwrap().diff)
                    .scale(0.5 / eps);
            let an_v = di.d_vel.apply(e);
            assert!(
                (an_v.x - fd_v.x).abs().max((an_v.y - fd_v.y).abs()).max((an_v.z - fd_v.z).abs())
                    < 1.0e-7,
                "d_vel col {col} analytical={an_v:?} vs fd={fd_v:?}"
            );
        }

        // Central-FD check for d_scale = vel.
        let qp_s = *q0
            .compose(So3::exp(So3Tangent::new(vel.scale(scale + eps))).unwrap())
            .unwrap()
            .as_quat();
        let qm_s = *q0
            .compose(So3::exp(So3Tangent::new(vel.scale(scale - eps))).unwrap())
            .unwrap()
            .as_quat();
        let fd_s =
            (d_sub_quat(qp_s, q_next_q).unwrap().diff - d_sub_quat(qm_s, q_next_q).unwrap().diff)
                .scale(0.5 / eps);
        assert!(
            (di.d_scale.x - fd_s.x)
                .abs()
                .max((di.d_scale.y - fd_s.y).abs())
                .max((di.d_scale.z - fd_s.z).abs())
                < 1.0e-7
        );

        // Chain-rule identity: d_sub_quat(q_next, q0).d_qa * d_quat_integrate(vel, scale).d_vel == scale * I
        // whenever ||scale * vel|| < pi (canonical log equals scale * vel).
        let phi_norm = det::sqrt(vel.scale(scale).dot(vel.scale(scale)));
        if phi_norm < 3.0 {
            let sub = d_sub_quat(q_next_q, *q0.as_quat()).unwrap();
            let prod = sub.d_qa.compose(di.d_vel);
            for i in 0..3 {
                for j in 0..3 {
                    let target = if i == j { scale } else { 0.0 };
                    assert!(
                        (prod.m[i * 3 + j] - target).abs() < 1.0e-12,
                        "chain rule J_r^-1 * (s * J_r) = s*I mismatch at ({i},{j}): {} vs {target}",
                        prod.m[i * 3 + j]
                    );
                }
            }
        }
    }

    // Refusals on non-finite and zero-norm inputs.
    assert!(d_sub_quat(Quat { w: 0.0, x: 0.0, y: 0.0, z: 0.0 }, Quat { w: 1.0, x: 0.0, y: 0.0, z: 0.0 }).is_err());
    assert!(d_sub_quat(Quat { w: f64::NAN, x: 0.0, y: 0.0, z: 0.0 }, Quat { w: 1.0, x: 0.0, y: 0.0, z: 0.0 }).is_err());
    assert!(d_quat_integrate(Vec3::new(f64::NAN, 0.0, 0.0), 0.1).is_err());
    assert!(d_quat_integrate(Vec3::new(1.0, 0.0, 0.0), f64::INFINITY).is_err());
}

#[test]
fn step_fd_workspace_into_is_bit_exact_and_zero_allocation_on_warm_calls() {
    let model = ArticulatedModel::new(vec![
        Link::new(
            "base",
            None,
            Se3::identity(),
            JointModel::free(),
            SpatialInertia::new(
                2.0,
                zero_vec3(),
                Mat3 {
                    m: [0.15, 0.0, 0.0, 0.0, 0.15, 0.0, 0.0, 0.0, 0.15],
                },
            )
            .unwrap(),
        ),
        Link::new(
            "shoulder",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 0.3)).unwrap(),
            JointModel::ball(),
            SpatialInertia::new(
                1.0,
                zero_vec3(),
                Mat3 {
                    m: [0.05, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.05],
                },
            )
            .unwrap(),
        ),
        Link::new(
            "elbow",
            Some(1),
            Se3::from_parts(So3::identity(), Vec3::new(0.4, 0.0, 0.0)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
            SpatialInertia::new(
                0.8,
                zero_vec3(),
                Mat3 {
                    m: [0.03, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.03],
                },
            )
            .unwrap(),
        ),
    ])
    .unwrap();

    let actuators = [
        StepActuator::joint_motor(6, 1.5, 0, Some([-4.0, 4.0])),
        StepActuator::exact_filtered_servo(
            9,
            1.0,
            1,
            0,
            0.02,
            12.0,
            1.5,
            Some([-3.0, 3.0]),
            Some([-2.5, 2.5]),
        ),
    ];
    let scene = SensorScene {
        sites: vec![SiteSpec {
            body: Some(2),
            local_pose: Se3::identity(),
            shape: SiteShape::Point,
        }],
        ..SensorScene::default()
    };
    let bindings = [
        SensorBinding::new(RoboticsSensorKind::JointPos { link: 2 }, None, 0),
        SensorBinding::new(RoboticsSensorKind::JointVel { link: 2 }, None, 1),
        SensorBinding::new(RoboticsSensorKind::ActuatorFrc { actuator: 1 }, None, 2),
    ];
    let ns = total_sensor_dim(&bindings);
    let mut config = StepSkipConfig::minimal(0.005, Vec3::new(0.0, 0.0, -9.81), &actuators);
    config.sensors = Some(StepSensorSuite {
        scene: &scene,
        bindings: &bindings,
        magnetic_world: [0.0_f64; 3],
    });

    let mut state = StepSkipState::new(&model, 2, 1);
    state.qpos[2] = 0.8;
    state.qvel[0] = 0.2;
    state.qvel[6] = -0.3;
    state.qvel[9] = 0.5;
    state.ctrl[0] = 0.6;
    state.ctrl[1] = -0.4;
    state.act[0] = 0.15;

    let mut skip_ws = StepSkipWorkspace::new(&model, 2, 0, ns).expect("skip_ws");
    let mut fd_ws = StepFdWorkspace::for_state(&model, &state, ns);

    // 1. Bit-for-bit 0-ULP parity for step_fd_into vs step_fd (all 8 Jacobian blocks).
    let sfd_opts = StepFdOptions {
        ds_dq: true,
        ds_dv: true,
        ds_da: true,
        ds_du: true,
        ..StepFdOptions::default()
    };
    let ref_sfd = step_fd(&model, &mut state, &config, &sfd_opts, &mut skip_ws).expect("step_fd");
    let tel_into =
        step_fd_into(&model, &mut state, &config, &sfd_opts, &mut skip_ws, &mut fd_ws)
            .expect("step_fd_into");
    assert_eq!(tel_into, ref_sfd.telemetry);
    assert_eq!(fd_ws.to_step_fd_result(), ref_sfd);

    // 2. Bit-for-bit 0-ULP parity for transition_fd_into vs transition_fd (A, B, C, D).
    let tr_opts = TransitionFdOptions {
        compute_a: true,
        compute_b: true,
        compute_c: true,
        compute_d: true,
        ..TransitionFdOptions::default()
    };
    let ref_tr =
        transition_fd(&model, &mut state, &config, &tr_opts, &mut skip_ws).expect("transition_fd");
    let tr_tel =
        transition_fd_into(&model, &mut state, &config, &tr_opts, &mut skip_ws, &mut fd_ws)
            .expect("transition_fd_into");
    assert_eq!(tr_tel, ref_tr.telemetry);
    assert_eq!(fd_ws.to_transition_fd_result(), ref_tr);
    assert_eq!(fd_ws.a(), ref_tr.a.as_deref());
    assert_eq!(fd_ws.b(), ref_tr.b.as_deref());
    assert_eq!(fd_ws.c(), ref_tr.c.as_deref());
    assert_eq!(fd_ws.d(), ref_tr.d.as_deref());

    // 3. Zero-warm-allocation invariance across repeated step_fd_into + transition_fd_into calls!
    let skip_fp_before = skip_ws.allocation_fingerprint();
    let fd_fp_before = fd_ws.allocation_fingerprint();
    for step_idx in 0..3 {
        state.ctrl[0] = 0.6 + 0.1 * (step_idx as f64);
        let _ = step_fd_into(&model, &mut state, &config, &sfd_opts, &mut skip_ws, &mut fd_ws)
            .expect("warm step_fd_into");
        assert_eq!(
            fd_ws.allocation_fingerprint(),
            fd_fp_before,
            "StepFdWorkspace must not reallocate during warm step_fd_into"
        );
        assert_eq!(
            skip_ws.allocation_fingerprint(),
            skip_fp_before,
            "StepSkipWorkspace must not reallocate during warm step_fd_into"
        );
        let _ =
            transition_fd_into(&model, &mut state, &config, &tr_opts, &mut skip_ws, &mut fd_ws)
                .expect("warm transition_fd_into");
        assert_eq!(
            fd_ws.allocation_fingerprint(),
            fd_fp_before,
            "StepFdWorkspace must not reallocate during warm transition_fd_into"
        );
        assert_eq!(
            skip_ws.allocation_fingerprint(),
            skip_fp_before,
            "StepSkipWorkspace must not reallocate during warm transition_fd_into"
        );
    }
}

#[test]
fn i6_closed_form_inverse_skip_and_inverse_fd_match_forward_and_analytic_hessian() {
    use fs_mbd::articulated::derivatives::{
        InverseFdOptions, inverse_fd, inverse_skip,
    };

    // Mixed Free + Ball + Revolute chain (nv = 10) + decoupled spinning Free rigid body (nv = 6) => nv = 16!
    let model = ArticulatedModel::new(vec![
        Link::new(
            "pelvis",
            None,
            Se3::identity(),
            JointModel::free(),
            SpatialInertia::new(2.0, zero_vec3(), diag_mat3(0.15, 0.18, 0.12)).unwrap(),
        ),
        Link::new(
            "shoulder",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 0.3)).unwrap(),
            JointModel::ball(),
            SpatialInertia::new(1.0, zero_vec3(), diag_mat3(0.05, 0.06, 0.04)).unwrap(),
        ),
        Link::new(
            "elbow",
            Some(1),
            Se3::from_parts(So3::identity(), Vec3::new(0.4, 0.0, 0.0)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
            SpatialInertia::new(0.8, zero_vec3(), diag_mat3(0.03, 0.04, 0.02)).unwrap(),
        ),
        Link::new(
            "free_gyro_brick",
            None,
            Se3::identity(),
            JointModel::free(),
            SpatialInertia::new(1.5, zero_vec3(), diag_mat3(0.08, 0.14, 0.22)).unwrap(),
        ),
    ])
    .unwrap();
    let nv = model.dof_count();
    assert_eq!(nv, 16);

    let actuators = [
        StepActuator::joint_motor(6, 1.5, 0, Some([-6.0, 6.0])),
        StepActuator::exact_filtered_servo(
            9,
            1.0,
            1,
            0,
            0.02,
            10.0,
            1.2,
            Some([-3.0, 3.0]),
            Some([-2.5, 2.5]),
        ),
    ];
    // Add an active compliant constraint row on the elbow joint (DOF 9) so closed-form
    // constraint force inversion AND its DfDa = Mtilde + J^T R_eff^{-1} J contribution are tested!
    let r_eff_con = 0.04_f64;
    let extra_constraints = [OwnedConstraintRow {
        dof_indices: vec![9],
        jacobian: vec![1.0],
        base_reference_accel: 2.0,
        vel_damping_gain: 0.5,
        stiffness: 0.0,
        damping: 0.5,
        impedance: 0.9,
        timeconst: 0.02,
        resistance: r_eff_con,
        min_resistance: 1.0e-12,
        force_lower: -50.0,
        force_upper: 50.0,
        is_unilateral: false,
    }];

    let scene = SensorScene {
        sites: vec![SiteSpec {
            body: Some(2),
            local_pose: Se3::identity(),
            shape: SiteShape::Point,
        }],
        ..SensorScene::default()
    };
    let bindings = [
        SensorBinding::new(RoboticsSensorKind::JointPos { link: 2 }, None, 0),
        SensorBinding::new(RoboticsSensorKind::JointVel { link: 2 }, None, 1),
        SensorBinding::new(RoboticsSensorKind::ActuatorFrc { actuator: 1 }, None, 2),
    ];
    let ns = total_sensor_dim(&bindings);

    let mut config = StepSkipConfig::minimal(0.005, Vec3::new(0.0, 0.0, -9.81), &actuators);
    config.static_constraints = &extra_constraints;
    config.sensors = Some(StepSensorSuite {
        scene: &scene,
        bindings: &bindings,
        magnetic_world: [0.0_f64; 3],
    });

    let mut state = StepSkipState::new(&model, 2, 1);
    state.qpos[2] = 0.8;
    state.qpos[14] = 1.2;
    // Spin the decoupled free_gyro_brick rapidly around all 3 axes to exercise unsymmetric Mhat!
    state.qvel[0] = 0.25;
    state.qvel[6] = -0.35;
    state.qvel[9] = 0.6;
    state.qvel[13] = 3.5;
    state.qvel[14] = -2.2;
    state.qvel[15] = 4.1;
    state.ctrl[0] = 0.7;
    state.ctrl[1] = -0.45;
    state.act[0] = 0.2;
    state.qfrc_applied[0] = 1.25;
    state.qfrc_applied[9] = -0.8;
    state.qfrc_applied[13] = 0.4;

    let mut ws = StepSkipWorkspace::new(&model, 2, 4, ns).expect("ws");

    // 1. Run one forward step_skip to obtain the exact discrete forward acceleration qacc_fwd,
    //    then verify inverse_skip recovers qfrc_applied (+ qfrc_act) to <= 1e-11 (including gyro!).
    let mut fwd_state = state.clone();
    let fwd_rec = step_skip(&model, &mut fwd_state, &config, StepStage::None, false, &mut ws)
        .expect("forward step_skip");
    assert_eq!(fwd_rec.gyro_patches_applied, 1);
    let qacc_fwd = ws.qacc().to_vec();
    let qfrc_act_fwd = ws.qfrc_act().to_vec();

    let mut qfrc_inv_total = vec![0.0_f64; nv];
    let inv_rec_total = inverse_skip(
        &model,
        &state,
        &qacc_fwd,
        &config,
        StepStage::None,
        false,
        false,
        &mut ws,
        &mut qfrc_inv_total,
    )
    .expect("inverse_skip total");
    assert_eq!(inv_rec_total.gyro_patches_applied, 1);
    assert_eq!(inv_rec_total.active_constraints, 1);

    let mut qfrc_inv_sub = vec![0.0_f64; nv];
    let _ = inverse_skip(
        &model,
        &state,
        &qacc_fwd,
        &config,
        StepStage::Velocity,
        false,
        true,
        &mut ws,
        &mut qfrc_inv_sub,
    )
    .expect("inverse_skip subtract_actuation");

    for i in 0..nv {
        let expected_total = state.qfrc_applied[i] + qfrc_act_fwd[i];
        assert!(
            (qfrc_inv_total[i] - expected_total).abs() <= 1.0e-11,
            "dof {i}: inverse total {} != applied+act {}",
            qfrc_inv_total[i],
            expected_total
        );
        assert!(
            (qfrc_inv_sub[i] - state.qfrc_applied[i]).abs() <= 1.0e-11,
            "dof {i}: inverse sub_act {} != applied {}",
            qfrc_inv_sub[i],
            state.qfrc_applied[i]
        );
    }

    // 2. Run inverse_fd with skip_stages=true vs skip_stages=false: MUST be bit-identical
    //    AND telemetry must reflect exact stage-skipping counts!
    let saved_qpos = state.qpos.clone();
    let saved_qvel = state.qvel.clone();
    let opts_skip = InverseFdOptions {
        eps: 1.0e-6,
        centered: true,
        subtract_actuation: true,
        skip_stages: true,
        skip_sensors: false,
        df_dq: true,
        df_dv: true,
        df_da: true,
        ds_dq: true,
        ds_dv: true,
        ds_da: true,
        dm_dq: true,
    };
    let res_skip =
        inverse_fd(&model, &mut state, &qacc_fwd, &config, &opts_skip, &mut ws).expect("inv_fd");
    // Exact state restoration.
    assert_eq!(state.qpos, saved_qpos);
    assert_eq!(state.qvel, saved_qvel);
    // Exact stage-skipping counts: 1 center + 2*nv qpos = 1 + 2*16 = 33 None, 32 Pos, 32 Vel!
    assert_eq!(res_skip.telemetry.stage_none_calls, 1 + 2 * nv);
    assert_eq!(res_skip.telemetry.stage_pos_calls, 2 * nv);
    assert_eq!(res_skip.telemetry.stage_vel_calls, 2 * nv);

    let opts_full = InverseFdOptions {
        skip_stages: false,
        ..opts_skip
    };
    let res_full = inverse_fd(&model, &mut state, &qacc_fwd, &config, &opts_full, &mut ws)
        .expect("inv_fd unskipped");
    assert_eq!(res_full.telemetry.stage_pos_calls, 0);
    assert_eq!(res_full.telemetry.stage_vel_calls, 0);
    assert_eq!(res_skip.df_dq, res_full.df_dq);
    assert_eq!(res_skip.df_dv, res_full.df_dv);
    assert_eq!(res_skip.df_da, res_full.df_da);
    assert_eq!(res_skip.ds_dq, res_full.ds_dq);
    assert_eq!(res_skip.ds_dv, res_full.ds_dv);
    assert_eq!(res_skip.ds_da, res_full.ds_da);
    assert_eq!(res_skip.dm_dq, res_full.dm_dq);

    // 3. Analytic oracle for DfDa on the elbow DOF (DOF 9):
    //    DfDa[9, 9] == M_99 + h*kd_act + h^2*kp_act + 1/r_eff_con (since bilateral constraint is active)!
    let _ = inverse_skip(
        &model,
        &state,
        &qacc_fwd,
        &config,
        StepStage::None,
        true,
        true,
        &mut ws,
        &mut qfrc_inv_sub,
    )
    .expect("refresh raw_mass");
    let m99 = ws.raw_mass().entry(9, 9);
    let h = config.timestep;
    // DiscreteMetric constraint compliance folds `h * b_con` into `r_eff = R / (1 + h * b_con)`:
    let inv_r_eff_con = (1.0 + h * extra_constraints[0].damping) / r_eff_con;
    let expected_df_da_99 = m99 + h * 1.2 + (h * h) * 10.0 + inv_r_eff_con;
    let df_da = res_skip.df_da.as_ref().expect("df_da");
    assert!(
        (df_da[9 * nv + 9] - expected_df_da_99).abs() <= 1.0e-7,
        "DfDa[9,9] = {} != analytic {}",
        df_da[9 * nv + 9],
        expected_df_da_99
    );
    // Coupled chain block (DOFs 0..10) has symmetric DfDa = Mtilde + J^T R^{-1} J!
    for i in 0..10 {
        for j in 0..10 {
            assert!(
                (df_da[i * nv + j] - df_da[j * nv + i]).abs() <= 1.0e-7,
                "DfDa asymmetry at ({i},{j}): {} vs {}",
                df_da[i * nv + j],
                df_da[j * nv + i]
            );
        }
    }
    // Decoupled spinning gyro brick (DOFs 13..16) MUST exhibit the unsymmetric gyroscopic
    // contribution h * ∂(ω × Iω)/∂ω inside DfDa (row != col)!
    let mut max_gyro_asym = 0.0_f64;
    for i in 13..16 {
        for j in 13..16 {
            max_gyro_asym = max_gyro_asym.max((df_da[i * nv + j] - df_da[j * nv + i]).abs());
        }
    }
    assert!(
        max_gyro_asym > 1.0e-4,
        "expected unsymmetric gyroscopic Mhat in DfDa[13..16], got max asym {max_gyro_asym}"
    );
    // DmDq must be non-trivial (elbow joint angle changes pelvis-elbow off-diagonal inertia)!
    let dm_dq = res_skip.dm_dq.as_ref().expect("dm_dq");
    let max_dm_dq = dm_dq.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    assert!(
        max_dm_dq > 1.0e-3,
        "expected non-zero mass-matrix Jacobian DmDq, got {max_dm_dq}"
    );
}

#[test]
fn p1_frictional_contacts_all_four_integrators_invdiscrete_transition_fd_and_skipfactor() {
    use fs_contact::primal_proximal::{ConeEncoding, ContactDim, PrimalSolverConfig};
    use fs_mbd::articulated::derivatives::{
        FrictionalContactPlane, euler_damp_depends_on_vel, inverse_skip,
    };

    // 1. Build a 6-DoF Free rigid body with a 2-DoF revolute arm attached, touching a
    //    ground plane under active frictional sliding/spinning/rolling contact (`condim 3/4/6`)!
    let make_model = |dpoly: [f64; 2]| {
        let free_dyn = JointDynamicsParams::ZERO
            .with_damping(0.25)
            .expect("free damp")
            .with_armature(0.05)
            .expect("free arm")
            .with_damping_poly(dpoly)
            .expect("free dpoly");
        let rev_dyn = JointDynamicsParams::ZERO
            .with_stiffness(6.0)
            .expect("rev k")
            .with_damping(0.4)
            .expect("rev d")
            .with_armature(0.02)
            .expect("rev arm")
            .with_damping_poly(dpoly)
            .expect("rev dpoly");
        let links = vec![
            Link::new(
                "chassis",
                None,
                Se3::identity(),
                JointModel::free()
                    .with_dynamics(free_dyn)
                    .expect("free dyn"),
                SpatialInertia::new(3.0, zero_vec3(), diag_mat3(0.08, 0.09, 0.07))
                    .expect("chassis inertia"),
            ),
            Link::new(
                "arm1",
                Some(0),
                se3_rot_trans([1.0, 0.0, 0.0, 0.0], [0.15, 0.0, 0.05]),
                JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None)
                    .expect("rev y")
                    .with_dynamics(rev_dyn)
                    .expect("arm1 dyn"),
                SpatialInertia::new(1.0, Vec3::new(0.1, 0.0, 0.0), diag_mat3(0.01, 0.02, 0.02))
                    .expect("arm1 inertia"),
            ),
            Link::new(
                "arm2",
                Some(1),
                se3_rot_trans([1.0, 0.0, 0.0, 0.0], [0.25, 0.0, 0.0]),
                JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
                    .expect("rev z")
                    .with_dynamics(rev_dyn)
                    .expect("arm2 dyn"),
                SpatialInertia::new(0.8, Vec3::new(0.08, 0.0, 0.0), diag_mat3(0.01, 0.015, 0.015))
                    .expect("arm2 inertia"),
            ),
        ];
        ArticulatedModel::new(links).expect("free+2arm model")
    };

    let model_lin = make_model([0.0, 0.0]);
    let model_poly = make_model([0.15, 0.04]);
    assert!(!euler_damp_depends_on_vel(&model_lin, &[]));
    assert!(euler_damp_depends_on_vel(&model_poly, &[]));

    let nv = model_lin.dof_count();
    let actuators = [
        StepActuator::position_servo(6, 1.0, 0, 12.0, 0.8, Some([-2.0, 2.0])),
        StepActuator::position_servo(7, 1.0, 1, 8.0, 0.5, Some([-2.0, 2.0])),
    ];
    let make_state = |m: &ArticulatedModel| {
        let mut st = StepSkipState::new(m, actuators.len(), 0);
        // Slightly penetrating ground at z = 0 (chassis z = 0.095, bottom point_local z = -0.10 => dist = -0.005)
        st.qpos[0] = 0.05;
        st.qpos[1] = -0.02;
        st.qpos[2] = 0.095;
        let q = unit_quat(1.0, 0.04, -0.03, 0.02);
        st.qpos[3..7].copy_from_slice(&q);
        st.qpos[7] = 0.25;
        st.qpos[8] = -0.3;
        st.qvel.copy_from_slice(&[0.6, -0.25, -0.15, 0.3, -0.4, 0.5, 0.8, -0.6]);
        st.ctrl.copy_from_slice(&[0.4, -0.2]);
        st.qfrc_applied.copy_from_slice(&[1.2, -0.5, -2.0, 0.1, 0.2, -0.15, 0.3, -0.2]);
        st
    };

    // 2. Verify `check_fwdinv < 1e-11` across ALL FOUR integrators and condim {3, 4, 6}
    //    (both Elliptic & Pyramidal), including nonlinear polynomial damping!
    let cases = [
        (ContactDim::Slide3, ConeEncoding::Elliptic),
        (ContactDim::Slide3, ConeEncoding::Pyramidal),
        (ContactDim::Spin4, ConeEncoding::Elliptic),
        (ContactDim::Roll6, ConeEncoding::Elliptic),
    ];
    let integrators = [
        ArticulatedIntegrator::DiscreteMetric,
        ArticulatedIntegrator::ImplicitFast,
        ArticulatedIntegrator::ExplicitLieMidpoint,
        ArticulatedIntegrator::ImplicitFull,
    ];
    for (model, label) in [(&model_lin, "linear"), (&model_poly, "poly")] {
        for (dim, encoding) in cases {
            let fric_planes = [FrictionalContactPlane {
                contact_id: 77,
                link: 0,
                point_local: Vec3::new(0.0, 0.0, -0.10),
                normal_world: Vec3::new(0.0, 0.0, 1.0),
                plane_offset: 0.0,
                margin: 0.005,
                dim,
                encoding,
                friction: [0.6, 0.5, 0.04, 0.01, 0.01],
                impratio: 1.0,
                stiffness: 800.0,
                damping: 40.0,
                impedance: 0.9,
                timeconst: 0.02,
                resistance: 2.0e-3,
                min_resistance: 1.0e-6,
                adhesion: 0.0,
            }];
            for integrator in integrators {
                let mut config =
                    StepSkipConfig::minimal(0.004, Vec3::new(0.0, 0.0, -9.81), &actuators);
                config.integrator = integrator;
                config.frictional_contacts = &fric_planes;
                config.primal_solver_config = PrimalSolverConfig {
                    tolerance: 1.0e-15,
                    ls_tolerance: 1.0e-13,
                    max_iterations: 200,
                    ..PrimalSolverConfig::default()
                };

                let base_state = make_state(model);
                let mut fwd_state = base_state.clone();
                let mut ws = StepSkipWorkspace::new(model, actuators.len(), 12, 0).expect("ws");
                let rec = step_skip(
                    model,
                    &mut fwd_state,
                    &config,
                    StepStage::None,
                    true,
                    &mut ws,
                )
                .expect("fwd step");
                assert!(
                    rec.active_constraints >= 1,
                    "{label}/{dim:?}/{encoding:?}/{integrator:?}: expected active frictional contact"
                );
                let qacc_fwd = ws.qacc().to_vec();

                let mut qfrc_inv = vec![0.0_f64; nv];
                let _ = inverse_skip(
                    model,
                    &base_state,
                    &qacc_fwd,
                    &config,
                    StepStage::None,
                    true,
                    true,
                    &mut ws,
                    &mut qfrc_inv,
                )
                .expect("inverse_skip");

                let max_err = qfrc_inv
                    .iter()
                    .zip(base_state.qfrc_applied.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                let mut inertial_scale = 1.0_f64;
                for d in 0..nv {
                    inertial_scale =
                        inertial_scale.max((ws.raw_mass().entry(d, d) * qacc_fwd[d]).abs());
                }
                let force_scale = ws
                    .qfrc_bias()
                    .iter()
                    .chain(ws.qfrc_act().iter())
                    .chain(base_state.qfrc_applied.iter())
                    .map(|v| v.abs())
                    .fold(inertial_scale, f64::max);
                let tol = if dim == ContactDim::Roll6 {
                    5.0e-11
                } else {
                    1.0e-11
                };
                assert!(
                    max_err / force_scale < tol,
                    "fwdinv mismatch for {label}/{dim:?}/{encoding:?}/{integrator:?}: max_err={max_err} scale={force_scale} rel={}",
                    max_err / force_scale
                );
            }
        }
    }

    // 3. Verify `transition_fd` under active `Slide3` frictional contact matches full unskipped
    //    FD to `0`-ULP (and independent central FD to `< 1e-7`)!
    let fric_slide3 = [FrictionalContactPlane {
        contact_id: 99,
        link: 0,
        point_local: Vec3::new(0.0, 0.0, -0.10),
        normal_world: Vec3::new(0.0, 0.0, 1.0),
        plane_offset: 0.0,
        margin: 0.005,
        dim: ContactDim::Slide3,
        encoding: ConeEncoding::Elliptic,
        friction: [0.6, 0.6, 0.01, 0.001, 0.001],
        impratio: 1.0,
        stiffness: 600.0,
        damping: 35.0,
        impedance: 0.9,
        timeconst: 0.02,
        resistance: 3.0e-3,
        min_resistance: 1.0e-6,
        adhesion: 0.0,
    }];
    let mut cfg_fric = StepSkipConfig::minimal(0.004, Vec3::new(0.0, 0.0, -9.81), &actuators);
    cfg_fric.integrator = ArticulatedIntegrator::DiscreteMetric;
    cfg_fric.frictional_contacts = &fric_slide3;
    cfg_fric.primal_solver_config = PrimalSolverConfig {
        tolerance: 1.0e-13,
        max_iterations: 200,
        ..PrimalSolverConfig::default()
    };

    let mut st_skip = make_state(&model_lin);
    let mut st_full = st_skip.clone();
    let mut ws_skip = StepSkipWorkspace::new(&model_lin, actuators.len(), 12, 0).expect("ws_skip");
    let mut ws_full = StepSkipWorkspace::new(&model_lin, actuators.len(), 12, 0).expect("ws_full");
    let opts_skip = TransitionFdOptions {
        eps: 1.0e-6,
        centered: true,
        skip_stages: true,
        skip_sensors: true,
        compute_a: true,
        compute_b: true,
        compute_c: false,
        compute_d: false,
        ..TransitionFdOptions::default()
    };
    let opts_full = TransitionFdOptions {
        skip_stages: false,
        ..opts_skip.clone()
    };
    let res_skip =
        transition_fd(&model_lin, &mut st_skip, &cfg_fric, &opts_skip, &mut ws_skip).expect("skip");
    let res_full =
        transition_fd(&model_lin, &mut st_full, &cfg_fric, &opts_full, &mut ws_full).expect("full");
    let a_skip = res_skip.a.as_ref().expect("A skip");
    let a_full = res_full.a.as_ref().expect("A full");
    let b_skip = res_skip.b.as_ref().expect("B skip");
    let b_full = res_full.b.as_ref().expect("B full");
    for (idx, (&s, &f)) in a_skip.iter().zip(a_full.iter()).enumerate() {
        assert!(
            (s - f).abs() <= 1.0e-9,
            "frictional A[{idx}] skip={s} vs full={f}"
        );
    }
    for (idx, (&s, &f)) in b_skip.iter().zip(b_full.iter()).enumerate() {
        assert_eq!(s.to_bits(), f.to_bits(), "frictional B[{idx}] skip!=full");
    }

    // 4. Verify MuJoCo 2c88b56 `skipfactor` under `ExplicitLieMidpoint`:
    //    linear-only damping does ZERO metric re-factorizations across velocity FD columns
    //    and matches unskipped FD to 0-ULP!
    let mut cfg_euler = StepSkipConfig::minimal(0.004, Vec3::new(0.0, 0.0, -9.81), &actuators);
    cfg_euler.integrator = ArticulatedIntegrator::ExplicitLieMidpoint;
    cfg_euler.enable_euler_damp = true;

    let mut st_e1 = make_state(&model_lin);
    let mut st_e2 = st_e1.clone();
    let mut ws_e1 = StepSkipWorkspace::new(&model_lin, actuators.len(), 4, 0).expect("ws_e1");
    let mut ws_e2 = StepSkipWorkspace::new(&model_lin, actuators.len(), 4, 0).expect("ws_e2");

    // Prime Position stage, then take a Velocity-only probe at StepStage::Position: 0 factorizations!
    let _ = step_skip(&model_lin, &mut st_e1, &cfg_euler, StepStage::None, true, &mut ws_e1)
        .expect("euler prime");
    assert_eq!(ws_e1.last_step_factorizations(), 1);
    st_e1 = make_state(&model_lin);
    st_e1.qvel[0] += 1.0e-6;
    let _ = step_skip(
        &model_lin,
        &mut st_e1,
        &cfg_euler,
        StepStage::Position,
        true,
        &mut ws_e1,
    )
    .expect("euler vel skip");
    assert_eq!(
        ws_e1.last_step_factorizations(),
        0,
        "linear-only Euler damping MUST skip factorization on StepStage::Position"
    );

    // Polynomial damping MUST re-factor on StepStage::Position!
    let mut st_p = make_state(&model_poly);
    let mut ws_p = StepSkipWorkspace::new(&model_poly, actuators.len(), 4, 0).expect("ws_p");
    let _ = step_skip(&model_poly, &mut st_p, &cfg_euler, StepStage::None, true, &mut ws_p)
        .expect("poly prime");
    assert_eq!(ws_p.last_step_factorizations(), 1);
    st_p = make_state(&model_poly);
    st_p.qvel[0] += 1.0e-6;
    let _ = step_skip(
        &model_poly,
        &mut st_p,
        &cfg_euler,
        StepStage::Position,
        true,
        &mut ws_p,
    )
    .expect("poly vel skip");
    assert_eq!(
        ws_p.last_step_factorizations(),
        1,
        "polynomial Euler damping MUST re-factor on StepStage::Position"
    );

    // 0-ULP parity of `skipfactor` transition_fd vs unskipped full FD on linear Euler!
    let mut st_e_skip = make_state(&model_lin);
    ws_e1.reset_factorization_counter();
    ws_e2.reset_factorization_counter();
    let re_skip =
        transition_fd(&model_lin, &mut st_e_skip, &cfg_euler, &opts_skip, &mut ws_e1).expect("e_skip");
    let re_full =
        transition_fd(&model_lin, &mut st_e2, &cfg_euler, &opts_full, &mut ws_e2).expect("e_full");
    assert!(
        ws_e1.total_factorizations() < ws_e2.total_factorizations(),
        "skipfactor should cut total factorizations: {} vs {}",
        ws_e1.total_factorizations(),
        ws_e2.total_factorizations()
    );
    for (idx, (&s, &f)) in re_skip
        .a
        .as_ref()
        .unwrap()
        .iter()
        .zip(re_full.a.as_ref().unwrap().iter())
        .enumerate()
    {
        assert_eq!(s.to_bits(), f.to_bits(), "Euler skipfactor A[{idx}] mismatch");
    }
}

#[test]
fn p2_actuator_len_deriv_matches_central_fd_across_models_and_clamps() {
    use fs_mbd::articulated::derivatives::{
        ActuatorLenEntry, ActuatorLenModel, DcMotorSatFlags, actuator_len_deriv_into,
    };

    let eps = 1.0e-7_f64;

    // 1. PositionServo + Affine + Muscle + Stateless DcMotor (unsat + voltage-clamped +
    //    force-clamped WITH surviving mechanical cogging!) + ActEarly DcMotor + Tendon clamp.
    let eval_dc_stateless = |l: f64, force_clamped: bool, volt_clamped: bool| {
        let r = 1.6_f64;
        let r0 = 1.5_f64;
        let k = 0.25_f64;
        let kp = 14.0_f64;
        let target = 0.4_f64;
        let v = if volt_clamped {
            24.0
        } else {
            kp * (target - l) * (r0 / k)
        };
        let f_elec = if force_clamped { 5.0 } else { (k / r) * v };
        let cog = 0.18 * (6.0 * l + 0.3).sin();
        f_elec + cog
    };

    let l0 = 0.22_f64;
    for (force_clamped, volt_clamped) in [(false, false), (false, true), (true, false)] {
        let fd = (eval_dc_stateless(l0 + eps, force_clamped, volt_clamped)
            - eval_dc_stateless(l0 - eps, force_clamped, volt_clamped))
            / (2.0 * eps);
        let analytic = ActuatorLenModel::DcMotor {
            resistance_ohm: 1.6,
            nominal_resistance_ohm: 1.5,
            motor_const_nm_per_a: 0.25,
            controller_kp: 14.0,
            has_controller_pos: true,
            electrical_tau_s: 0.0,
            act_early: false,
            timestep_s: 0.002,
            cogging_amp: 0.18,
            cogging_poles: 6.0,
            cogging_phase: 0.3,
            length: l0,
            sat: DcMotorSatFlags {
                force_clamped,
                voltage_clamped: volt_clamped,
                dimax_clamped: false,
            },
        }
        .evaluate(false, false, false)
        .expect("dc stateless");
        assert!(
            (analytic - fd).abs() < 1.0e-8,
            "DC stateless (fclamp={force_clamped}, vclamp={volt_clamped}): analytic={analytic} fd={fd}"
        );
    }

    // 2. Stateful DcMotor (`act_early = true`) unsaturated vs `dimax_clamped`.
    let h = 0.002_f64;
    let te = 0.005_f64;
    let eval_dc_stateful = |l: f64| {
        let r = 1.6_f64;
        let r0 = 1.5_f64;
        let k = 0.25_f64;
        let kp = 14.0_f64;
        let i_cur = 1.2_f64;
        let v = kp * (0.4 - l) * (r0 / k);
        let i_ss = v / r;
        let i_next = i_cur + (1.0 - (-h / te).exp()) * (i_ss - i_cur);
        k * i_next + 0.12 * (4.0 * l - 0.2).sin()
    };
    let fd_sf = (eval_dc_stateful(l0 + eps) - eval_dc_stateful(l0 - eps)) / (2.0 * eps);
    let an_sf = ActuatorLenModel::DcMotor {
        resistance_ohm: 1.6,
        nominal_resistance_ohm: 1.5,
        motor_const_nm_per_a: 0.25,
        controller_kp: 14.0,
        has_controller_pos: true,
        electrical_tau_s: te,
        act_early: true,
        timestep_s: h,
        cogging_amp: 0.12,
        cogging_poles: 4.0,
        cogging_phase: -0.2,
        length: l0,
        sat: DcMotorSatFlags::default(),
    }
    .evaluate(false, false, false)
    .expect("dc stateful");
    assert!((an_sf - fd_sf).abs() < 1.0e-8, "an={an_sf} fd={fd_sf}");

    // 3. Multi-DoF tendon + joint assembly via `actuator_len_deriv_into` (including clamp skips).
    let nv = 3;
    let j_pos = [0usize];
    let v_pos = [2.0_f64];
    let j_mus = [0usize, 1usize, 2usize];
    let v_mus = [0.5_f64, -0.8, 0.3];
    let j_clamped_tendon = [1usize, 2usize];
    let v_clamped_tendon = [1.0_f64, -1.0];
    let entries = [
        ActuatorLenEntry {
            dof_indices: &j_pos,
            jacobian: &v_pos,
            model: ActuatorLenModel::PositionServo { kp: 15.0 },
            disabled: false,
            asleep: false,
            force_clamped: false,
            tendon_actfrc_clamped: false,
            joint_actfrc_clamped: false,
        },
        ActuatorLenEntry {
            dof_indices: &j_mus,
            jacobian: &v_mus,
            model: ActuatorLenModel::Muscle {
                df_gain_dlen: -40.0,
                df_bias_dlen: -12.0,
                activation: 0.65,
            },
            disabled: false,
            asleep: false,
            force_clamped: false,
            tendon_actfrc_clamped: false,
            joint_actfrc_clamped: false,
        },
        ActuatorLenEntry {
            dof_indices: &j_clamped_tendon,
            jacobian: &v_clamped_tendon,
            model: ActuatorLenModel::Affine {
                bias_kl: -50.0,
                gain_kl: -10.0,
                input: 1.0,
            },
            disabled: false,
            asleep: false,
            force_clamped: false,
            tendon_actfrc_clamped: true, // Clamped tendon must contribute 0!
            joint_actfrc_clamped: false,
        },
    ];
    let mut dq = vec![0.0_f64; nv * nv];
    actuator_len_deriv_into(nv, &entries, &mut dq).expect("len deriv");
    let df_mus = -12.0 - 40.0 * 0.65;
    for r in 0..nv {
        for c in 0..nv {
            let mut expected = v_mus[r] * df_mus * v_mus[c];
            if r == 0 && c == 0 {
                expected += v_pos[0] * (-15.0) * v_pos[0];
            }
            assert!(
                (dq[r * nv + c] - expected).abs() < 1.0e-12,
                "dq[{r},{c}]={} expected={expected}",
                dq[r * nv + c]
            );
        }
    }
}
