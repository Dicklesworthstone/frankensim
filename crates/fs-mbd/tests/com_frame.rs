//! Gauntlet G0/G3 conformance and roofline op-count/timing tests for
//! `subtree_com`-rooted shared-frame spatial algebra (`cdof` / `cinert`) and
//! `body_simple` / `dof_simplenum` `O(1)` leaf fast paths
//! (bead `frankensim-mujoco-robotics-k6d9k.29`).

#![forbid(unsafe_code)]

use std::time::Instant;

use fs_ga::{Mat3, Quat, Se3, So3, Twist, Vec3, Wrench};
use fs_mbd::articulated::com_frame::{
    ComFrameError, ComFrameWorkspace, ContactWrenchLocal, ContactWrenchWorld,
    SimpleAwareLdltFactor, SimpleBodyConfig, SimpleBodyLevel, classify_simple_bodies,
    com_acc_into, com_apply_ft_into, com_apply_ft_local_into, com_contact_direction_row_into,
    com_crb_into, com_crba_into, com_forward_dynamics_into, com_jac_dif_pair_local_into,
    com_jac_dif_pair_world_into, com_jac_point_axis_local_into, com_jac_point_axis_world_into,
    com_kinetic_energy, com_object_acceleration_into, com_object_velocity_into,
    com_point_jacobian_dot_local_into, com_point_jacobian_dot_world_into,
    com_point_jacobian_local_into, com_point_jacobian_world_into, com_pos_into, com_rne_into,
    com_rne_post_constraint_into, com_subtree_angmom_matrix_into, com_subtree_com_jacobian_into,
    com_subtree_momentum_into, com_vel_into, default_tree_sparsity, shift_wrench_world,
};
use fs_mbd::articulated::tree_sparse::{TreeSparseFactor, TreeSparseMatrix, crba_into};
use fs_mbd::articulated::{
    ArticulatedModel, ArticulatedWorkspace, BaseState, JointDynamicsParams, JointModel, Link,
    SpatialInertia, forward_dynamics_into, forward_kinematics_into, integrate_pos_into,
    inverse_dynamics_into,
};

struct Xorshift64(u64);

impl Xorshift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let bits = self.next_u64() >> 11;
        let u = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
        lo + (hi - lo) * u
    }

    fn unit_vec3(&mut self) -> Vec3 {
        loop {
            let x = self.uniform(-1.0, 1.0);
            let y = self.uniform(-1.0, 1.0);
            let z = self.uniform(-1.0, 1.0);
            let n2 = x * x + y * y + z * z;
            if n2 > 0.05 {
                let inv = 1.0 / n2.sqrt();
                return Vec3::new(x * inv, y * inv, z * inv);
            }
        }
    }

    fn unit_quat(&mut self) -> [f64; 4] {
        loop {
            let w = self.uniform(-1.0, 1.0);
            let x = self.uniform(-1.0, 1.0);
            let y = self.uniform(-1.0, 1.0);
            let z = self.uniform(-1.0, 1.0);
            let n2 = w * w + x * x + y * y + z * z;
            if n2 > 0.05 {
                let inv = 1.0 / n2.sqrt();
                return if w >= 0.0 {
                    [w * inv, x * inv, y * inv, z * inv]
                } else {
                    [-w * inv, -x * inv, -y * inv, -z * inv]
                };
            }
        }
    }

    fn so3(&mut self) -> So3 {
        let q = self.unit_quat();
        So3::try_from_quat(Quat {
            w: q[0],
            x: q[1],
            y: q[2],
            z: q[3],
        })
        .expect("unit quat")
    }

    fn spd_mat3(&mut self, lo: f64, hi: f64) -> Mat3 {
        let r = self.so3().matrix();
        let d0 = self.uniform(lo, hi);
        let d1 = self.uniform(lo, hi);
        let d2 = self.uniform(lo, hi);
        // Satisfy triangle inequality for physical rigid-body principal moments.
        let i0 = d1 + d2;
        let i1 = d0 + d2;
        let i2 = d0 + d1;
        let d = diag_mat3(i0, i1, i2);
        let raw = r.compose(d).compose(r.transpose());
        Mat3 {
            m: [
                raw.m[0],
                0.5 * (raw.m[1] + raw.m[3]),
                0.5 * (raw.m[2] + raw.m[6]),
                0.5 * (raw.m[1] + raw.m[3]),
                raw.m[4],
                0.5 * (raw.m[5] + raw.m[7]),
                0.5 * (raw.m[2] + raw.m[6]),
                0.5 * (raw.m[5] + raw.m[7]),
                raw.m[8],
            ],
        }
    }
}

fn zero_vec3() -> Vec3 {
    Vec3::new(0.0, 0.0, 0.0)
}

fn zero_wrench() -> Wrench {
    Wrench::new(zero_vec3(), zero_vec3())
}

fn diag_mat3(ix: f64, iy: f64, iz: f64) -> Mat3 {
    Mat3 {
        m: [ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz],
    }
}

fn unit_quat_raw(w: f64, x: f64, y: f64, z: f64) -> [f64; 4] {
    let inv = 1.0 / (w * w + x * x + y * y + z * z).sqrt();
    [w * inv, x * inv, y * inv, z * inv]
}

fn rev_with_armature(axis: Vec3, armature: f64) -> JointModel {
    let j = JointModel::revolute(axis, None).expect("revolute");
    if armature > 0.0 {
        let dyn_p = JointDynamicsParams::ZERO
            .with_armature(armature)
            .expect("armature");
        j.with_dynamics(dyn_p).expect("with_dynamics")
    } else {
        j
    }
}

/// Build canonical 35-DoF Unitree G1 humanoid (6 Free pelvis + 12 legs + 3 waist + 14 arms).
fn build_unitree_g1_35dof(extra_clutter_boxes: usize) -> ArticulatedModel {
    let mut links = Vec::with_capacity(30 + extra_clutter_boxes);
    links.push(Link::new(
        "pelvis",
        None,
        Se3::identity(),
        JointModel::free(),
        SpatialInertia::new(
            3.2,
            Vec3::new(0.01, -0.005, 0.02),
            diag_mat3(0.09, 0.07, 0.11),
        )
        .expect("pelvis"),
    ));

    let push_rev = |links: &mut Vec<Link>,
                    name: &str,
                    parent: usize,
                    offset: Vec3,
                    axis: Vec3,
                    mass: f64,
                    com: Vec3,
                    ixyz: (f64, f64, f64),
                    armature: f64|
     -> usize {
        let idx = links.len();
        links.push(Link::new(
            name,
            Some(parent),
            Se3::from_parts(So3::identity(), offset).expect("se3"),
            rev_with_armature(axis, armature),
            SpatialInertia::new(mass, com, diag_mat3(ixyz.0, ixyz.1, ixyz.2)).expect("inertia"),
        ));
        idx
    };

    let ax_x = Vec3::new(1.0, 0.0, 0.0);
    let ax_y = Vec3::new(0.0, 1.0, 0.0);
    let ax_z = Vec3::new(0.0, 0.0, 1.0);

    for (side, sy) in [("l", 1.0_f64), ("r", -1.0_f64)] {
        let hp = push_rev(
            &mut links,
            &format!("{side}_hip_pitch"),
            0,
            Vec3::new(0.0, 0.10 * sy, -0.05),
            ax_y,
            0.9,
            Vec3::new(0.0, 0.0, -0.04),
            (0.012, 0.012, 0.010),
            0.015,
        );
        let hr = push_rev(
            &mut links,
            &format!("{side}_hip_roll"),
            hp,
            Vec3::new(0.0, 0.02 * sy, -0.04),
            ax_x,
            0.8,
            Vec3::new(0.0, 0.0, -0.05),
            (0.011, 0.011, 0.009),
            0.012,
        );
        let hy = push_rev(
            &mut links,
            &format!("{side}_hip_yaw"),
            hr,
            Vec3::new(0.0, 0.0, -0.10),
            ax_z,
            1.6,
            Vec3::new(0.0, 0.0, -0.14),
            (0.028, 0.027, 0.014),
            0.01,
        );
        let kn = push_rev(
            &mut links,
            &format!("{side}_knee"),
            hy,
            Vec3::new(0.0, 0.0, -0.32),
            ax_y,
            1.3,
            Vec3::new(0.0, 0.0, -0.14),
            (0.022, 0.022, 0.010),
            0.02,
        );
        let ap = push_rev(
            &mut links,
            &format!("{side}_ankle_pitch"),
            kn,
            Vec3::new(0.0, 0.0, -0.30),
            ax_y,
            0.5,
            Vec3::new(0.01, 0.0, -0.02),
            (0.005, 0.006, 0.005),
            0.005,
        );
        let _ar = push_rev(
            &mut links,
            &format!("{side}_ankle_roll"),
            ap,
            Vec3::new(0.0, 0.0, -0.03),
            ax_x,
            0.6,
            Vec3::new(0.04, 0.0, -0.02),
            (0.006, 0.011, 0.011),
            0.004,
        );
    }

    let wy = push_rev(
        &mut links,
        "waist_yaw",
        0,
        Vec3::new(0.0, 0.0, 0.08),
        ax_z,
        0.9,
        Vec3::new(0.0, 0.0, 0.04),
        (0.015, 0.015, 0.014),
        0.01,
    );
    let wr = push_rev(
        &mut links,
        "waist_roll",
        wy,
        Vec3::new(0.0, 0.0, 0.06),
        ax_x,
        0.9,
        Vec3::new(0.0, 0.0, 0.04),
        (0.015, 0.015, 0.014),
        0.01,
    );
    let torso = push_rev(
        &mut links,
        "waist_pitch",
        wr,
        Vec3::new(0.0, 0.0, 0.06),
        ax_y,
        3.5,
        Vec3::new(0.01, 0.0, 0.14),
        (0.11, 0.09, 0.08),
        0.02,
    );

    for (side, sy) in [("l", 1.0_f64), ("r", -1.0_f64)] {
        let sp = push_rev(
            &mut links,
            &format!("{side}_shoulder_pitch"),
            torso,
            Vec3::new(0.0, 0.18 * sy, 0.26),
            ax_y,
            0.6,
            Vec3::new(0.0, 0.02 * sy, 0.0),
            (0.008, 0.008, 0.007),
            0.008,
        );
        let sr = push_rev(
            &mut links,
            &format!("{side}_shoulder_roll"),
            sp,
            Vec3::new(0.0, 0.04 * sy, 0.0),
            ax_x,
            0.55,
            Vec3::new(0.0, 0.0, -0.05),
            (0.007, 0.007, 0.006),
            0.008,
        );
        let sy_j = push_rev(
            &mut links,
            &format!("{side}_shoulder_yaw"),
            sr,
            Vec3::new(0.0, 0.0, -0.10),
            ax_z,
            0.7,
            Vec3::new(0.0, 0.0, -0.09),
            (0.010, 0.010, 0.006),
            0.006,
        );
        let el = push_rev(
            &mut links,
            &format!("{side}_elbow"),
            sy_j,
            Vec3::new(0.0, 0.0, -0.18),
            ax_y,
            0.6,
            Vec3::new(0.06, 0.0, 0.0),
            (0.006, 0.008, 0.008),
            0.006,
        );
        let wroll = push_rev(
            &mut links,
            &format!("{side}_wrist_roll"),
            el,
            Vec3::new(0.14, 0.0, 0.0),
            ax_x,
            0.3,
            Vec3::new(0.02, 0.0, 0.0),
            (0.003, 0.003, 0.003),
            0.0,
        );
        let wpitch = push_rev(
            &mut links,
            &format!("{side}_wrist_pitch"),
            wroll,
            Vec3::new(0.04, 0.0, 0.0),
            ax_y,
            0.25,
            Vec3::new(0.02, 0.0, 0.0),
            (0.0025, 0.0025, 0.0025),
            0.0,
        );
        let _wyaw = push_rev(
            &mut links,
            &format!("{side}_wrist_yaw"),
            wpitch,
            Vec3::new(0.04, 0.0, 0.0),
            ax_z,
            0.3,
            Vec3::new(0.03, 0.0, 0.0),
            (0.003, 0.004, 0.004),
            0.0,
        );
    }

    // Optional simple free clutter props (zero CoM offset, diagonal inertia).
    for b in 0..extra_clutter_boxes {
        let m = 0.25 + 0.05 * ((b % 7) as f64);
        let hx = 0.04 + 0.01 * ((b % 3) as f64);
        let hy = 0.05 + 0.01 * ((b % 4) as f64);
        let hz = 0.03 + 0.01 * ((b % 5) as f64);
        let ix = m * (hy * hy + hz * hz) / 3.0;
        let iy = m * (hx * hx + hz * hz) / 3.0;
        let iz = m * (hx * hx + hy * hy) / 3.0;
        links.push(Link::new(
            format!("clutter_box_{b}"),
            None,
            Se3::identity(),
            JointModel::free(),
            SpatialInertia::new(m, zero_vec3(), diag_mat3(ix, iy, iz)).expect("box inertia"),
        ));
    }

    let model = ArticulatedModel::new(links).expect("valid G1 model");
    assert_eq!(model.dof_count(), 35 + 6 * extra_clutter_boxes);
    model
}

/// Build canonical 7-DoF KUKA LBR iiwa 7 R800 arm.
fn build_kuka_iiwa_7() -> ArticulatedModel {
    let specs: [(&str, [f64; 3], [f64; 3], f64, [f64; 3], Mat3, f64); 7] = [
        (
            "iiwa_l1",
            [0.0, 0.0, 0.1575],
            [0.0, 0.0, 1.0],
            3.4,
            [0.0, -0.02, 0.11],
            Mat3 {
                m: [
                    0.04, 0.002, -0.001, 0.002, 0.042, 0.003, -0.001, 0.003, 0.025,
                ],
            },
            0.04,
        ),
        (
            "iiwa_l2",
            [0.0, 0.0, 0.2025],
            [0.0, 1.0, 0.0],
            3.1,
            [0.001, 0.04, 0.05],
            Mat3 {
                m: [
                    0.038, -0.001, 0.002, -0.001, 0.029, -0.002, 0.002, -0.002, 0.036,
                ],
            },
            0.04,
        ),
        (
            "iiwa_l3",
            [0.0, 0.0, 0.2045],
            [0.0, 0.0, 1.0],
            2.6,
            [0.0, 0.02, 0.12],
            diag_mat3(0.031, 0.029, 0.018),
            0.03,
        ),
        (
            "iiwa_l4",
            [0.0, 0.0, 0.2155],
            [0.0, -1.0, 0.0],
            2.4,
            [0.0, 0.05, 0.04],
            Mat3 {
                m: [0.027, 0.0015, 0.0, 0.0015, 0.022, 0.001, 0.0, 0.001, 0.025],
            },
            0.03,
        ),
        (
            "iiwa_l5",
            [0.0, 0.0, 0.1845],
            [0.0, 0.0, 1.0],
            1.7,
            [0.0, 0.01, 0.09],
            diag_mat3(0.018, 0.017, 0.011),
            0.02,
        ),
        (
            "iiwa_l6",
            [0.0, 0.0, 0.2155],
            [0.0, 1.0, 0.0],
            1.5,
            [0.0, 0.004, 0.01],
            diag_mat3(0.011, 0.012, 0.009),
            0.015,
        ),
        (
            "iiwa_l7",
            [0.0, 0.0, 0.081],
            [0.0, 0.0, 1.0],
            0.9,
            [0.0, 0.0, 0.03],
            diag_mat3(0.005, 0.005, 0.004),
            0.01,
        ),
    ];
    let mut links = Vec::with_capacity(7);
    for (i, (name, off, ax, mass, com, icom, arm)) in specs.into_iter().enumerate() {
        let parent = (i > 0).then(|| i - 1);
        links.push(Link::new(
            name,
            parent,
            Se3::from_parts(So3::identity(), Vec3::new(off[0], off[1], off[2])).expect("se3"),
            rev_with_armature(Vec3::new(ax[0], ax[1], ax[2]), arm),
            SpatialInertia::new(mass, Vec3::new(com[0], com[1], com[2]), icom).expect("inertia"),
        ));
    }
    ArticulatedModel::new(links).expect("valid iiwa 7")
}

/// Compute body-frame reference total spatial momentum `[L_com, p_world]` about
/// `tree_root`'s `subtree_com` and body-frame kinetic energy from `forward_kinematics_into`.
fn body_frame_momentum_and_ke(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    subtree_com_world_by_root: &[Vec3],
    art_ws: &mut ArticulatedWorkspace,
) -> (Vec<[f64; 6]>, f64) {
    let fk = forward_kinematics_into(model, base, qpos, qvel, art_ws).expect("fk");
    let mut root_mom = vec![[0.0; 6]; model.link_count()];
    let mut ke = 0.0;
    for (i, link) in model.links().iter().enumerate() {
        let twist = fk.body_twist[i];
        let pose = fk.world_from_link[i];
        let inertia = link.inertia();
        ke += inertia.kinetic_energy(twist).expect("ke");
        let h_body = inertia.momentum(twist).expect("mom");
        let rw = pose.rotation().matrix();
        let hw_ang = rw.apply(h_body.torque);
        let hw_lin = rw.apply(h_body.force);
        let root = model.root_id(i).expect("root");
        let com_w = subtree_com_world_by_root[root];
        let pos_w = pose.translation();
        let lever = Vec3::new(pos_w.x - com_w.x, pos_w.y - com_w.y, pos_w.z - com_w.z);
        let shifted = shift_wrench_world(hw_ang, hw_lin, lever);
        for k in 0..6 {
            root_mom[root][k] += shifted[k];
        }
    }
    for (i, link) in model.links().iter().enumerate() {
        if let Some(va) = model.dof_index(i) {
            let arm = link.joint().effective_armature();
            if arm > 0.0 {
                for c in 0..link.joint().dof_count() {
                    let v = qvel[va + c];
                    ke += 0.5 * arm * v * v;
                }
            }
        }
    }
    (root_mom, ke)
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn vec_inf_norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
}

#[test]
fn g0_unitree_g1_35dof_exact_agreement_crba_rnea_aba_ke_and_momentum() {
    let model = build_unitree_g1_35dof(0);
    let nv = model.dof_count();
    let nlink = model.link_count();
    let pattern = default_tree_sparsity(&model).expect("pattern");

    let mut qpos = model.neutral_qpos();
    qpos[0] = 0.15;
    qpos[1] = -0.22;
    qpos[2] = 0.78;
    let pq = unit_quat_raw(0.96, 0.14, -0.18, 0.16);
    qpos[3..7].copy_from_slice(&pq);
    for (i, slot) in qpos.iter_mut().enumerate().skip(7) {
        *slot = 0.28 * ((i as f64) * 0.67 + 0.1).sin();
    }
    let qvel: Vec<f64> = (0..nv)
        .map(|i| 0.35 * ((i as f64) * 0.83 - 0.3).cos())
        .collect();
    let qacc: Vec<f64> = (0..nv)
        .map(|i| 0.6 * ((i as f64) * 1.17 + 0.4).sin())
        .collect();
    let tau_app: Vec<f64> = (0..nv)
        .map(|i| 1.2 * ((i as f64) * 0.53 - 0.2).cos())
        .collect();

    let mut ext = vec![zero_wrench(); nlink];
    ext[6] = Wrench::new(Vec3::new(0.4, -0.3, 0.2), Vec3::new(2.0, -1.5, 8.0));
    ext[12] = Wrench::new(Vec3::new(-0.2, 0.5, -0.1), Vec3::new(-1.0, 2.0, 7.5));
    ext[22] = Wrench::new(Vec3::new(0.1, 0.15, -0.25), Vec3::new(1.2, -0.8, 0.9));
    let zero_w = vec![zero_wrench(); nlink];
    let zero_acc = vec![0.0; nv];
    let gravity = Vec3::new(0.0, 0.0, -9.81);
    let base = BaseState::stationary(Se3::identity());

    // Reference body-frame CRBA, RNEA (bias + full), ABA, KE, momentum.
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut mass_ref = TreeSparseMatrix::new(&pattern);
    crba_into(&model, &qpos, &mut art_ws, &mut mass_ref).expect("ref crba");
    let mut ref_factor = TreeSparseFactor::new(&pattern);
    ref_factor.factor_into(&mass_ref).expect("ref factor");

    let bias_ref = inverse_dynamics_into(
        &model,
        base,
        &qpos,
        &qvel,
        &zero_acc,
        gravity,
        &zero_w,
        &mut art_ws,
    )
    .expect("ref bias")
    .generalized_force
    .to_vec();
    let rne_ref = inverse_dynamics_into(
        &model,
        base,
        &qpos,
        &qvel,
        &qacc,
        gravity,
        &ext,
        &mut art_ws,
    )
    .expect("ref rne")
    .generalized_force
    .to_vec();
    let aba_ref = forward_dynamics_into(
        &model,
        base,
        &qpos,
        &qvel,
        &tau_app,
        gravity,
        &ext,
        &mut art_ws,
    )
    .expect("ref aba")
    .generalized_acceleration
    .to_vec();

    // Shared-frame subtree_com CRBA, RNE, forward dynamics, KE, momentum.
    let mut ws = ComFrameWorkspace::new(&model);
    assert_eq!(ws.classification().simple_body_count, 0);
    let mut mass_com = TreeSparseMatrix::new(&pattern);
    let mut com_factor = SimpleAwareLdltFactor::new(&pattern);

    com_pos_into(&model, base, &qpos, &mut ws).expect("com_pos");
    com_vel_into(&model, base, &qvel, &mut ws).expect("com_vel");
    let crba_ops = com_crba_into(&model, &pattern, &mut ws, &mut mass_com).expect("com_crba");
    assert_eq!(crba_ops.inertia_adds, nlink - 1);
    assert!(crba_ops.plucker_transforms_eliminated >= nlink - 1);

    let err_m = max_abs_diff(mass_com.values(), mass_ref.values());
    assert!(err_m <= 1.0e-13, "G1 mass matrix err={err_m:.3e}");

    let mut bias_com = vec![0.0; nv];
    com_rne_into(
        &model,
        base,
        &qvel,
        None,
        gravity,
        None,
        &mut ws,
        &mut bias_com,
    )
    .expect("com bias");
    let err_bias = max_abs_diff(&bias_com, &bias_ref);
    assert!(
        err_bias <= 1.0e-13 * vec_inf_norm(&bias_ref).max(1.0) && err_bias <= 1.0e-12,
        "G1 bias err={err_bias:.3e} (norm={:.2})",
        vec_inf_norm(&bias_ref)
    );

    let mut rne_com = vec![0.0; nv];
    com_rne_into(
        &model,
        base,
        &qvel,
        Some(&qacc),
        gravity,
        Some(&ext),
        &mut ws,
        &mut rne_com,
    )
    .expect("com rne");
    let err_rne = max_abs_diff(&rne_com, &rne_ref);
    assert!(
        err_rne <= 1.0e-13 * vec_inf_norm(&rne_ref).max(1.0) && err_rne <= 1.0e-12,
        "G1 full RNE err={err_rne:.3e}"
    );

    // Zero-gravity bias check confirms strict unscaled <= 1e-13 absolute accuracy too.
    let bias_ref_0g = inverse_dynamics_into(
        &model,
        base,
        &qpos,
        &qvel,
        &zero_acc,
        zero_vec3(),
        &zero_w,
        &mut art_ws,
    )
    .expect("ref 0g bias")
    .generalized_force
    .to_vec();
    com_rne_into(
        &model,
        base,
        &qvel,
        None,
        zero_vec3(),
        None,
        &mut ws,
        &mut bias_com,
    )
    .expect("com 0g bias");
    assert!(max_abs_diff(&bias_com, &bias_ref_0g) <= 1.0e-13);

    // Forward dynamics parity vs ABA and TreeSparseFactor.
    let mut qacc_com = vec![0.0; nv];
    com_forward_dynamics_into(
        &model,
        base,
        &qpos,
        &qvel,
        &tau_app,
        gravity,
        Some(&ext),
        &mut ws,
        &mut mass_com,
        &mut com_factor,
        &mut qacc_com,
    )
    .expect("com fd");
    let err_aba = max_abs_diff(&qacc_com, &aba_ref);
    assert!(
        err_aba <= 1.0e-12 && err_aba <= 1.0e-13 * vec_inf_norm(&aba_ref).max(1.0),
        "G1 forward dynamics vs ABA err={err_aba:.3e}"
    );

    let mut x_ref = vec![0.0; nv];
    let mut x_com = vec![0.0; nv];
    ref_factor
        .solve_into(&tau_app, &mut x_ref)
        .expect("ref solve");
    com_factor
        .solve_into(&tau_app, ws.classification(), &mut x_com)
        .expect("com solve");
    let err_x = max_abs_diff(&x_com, &x_ref);
    let norm_x = vec_inf_norm(&x_ref).max(1.0);
    assert!(
        err_x <= 1.0e-12 && err_x <= 1.0e-13 * norm_x,
        "G1 com_factor solve vs ref_factor err={err_x:.3e} norm={norm_x:.3e}"
    );

    // Kinetic energy & subtree momentum parity.
    let ke_com = com_kinetic_energy(&qvel, &ws).expect("ke_com");
    let mut mv = vec![0.0; nv];
    mass_com.mul_vec_into(&qvel, &mut mv).expect("mv");
    let ke_quad: f64 = 0.5 * qvel.iter().zip(&mv).map(|(&a, &b)| a * b).sum::<f64>();
    com_subtree_momentum_into(&mut ws).expect("mom");
    let (ref_mom, ke_body) =
        body_frame_momentum_and_ke(&model, base, &qpos, &qvel, ws.subtree_com(), &mut art_ws);
    assert!((ke_com - ke_quad).abs() <= 1.0e-13);
    assert!((ke_com - ke_body).abs() <= 1.0e-13);
    assert!(max_abs_diff(&ws.subtree_momentum()[0], &ref_mom[0]) <= 1.0e-13);
}

#[test]
fn g0_kuka_iiwa_7_exact_agreement_jacobians_and_rne_post_constraint() {
    let model = build_kuka_iiwa_7();
    let nv = model.dof_count();
    let pattern = default_tree_sparsity(&model).expect("pattern");
    let qpos = [0.4, -0.55, 0.3, -1.1, 0.25, 0.7, -0.35];
    let qvel = [-0.6, 0.45, -0.3, 0.8, -0.5, 0.65, -0.2];
    let qacc = [1.1, -0.7, 0.5, -1.3, 0.9, -0.4, 0.8];
    let tau_app = [2.5, -4.0, 1.8, -3.2, 0.9, 1.1, -0.5];
    let gravity = Vec3::new(0.0, 0.0, -9.81);
    let base = BaseState::stationary(Se3::identity());
    let mut ext = vec![zero_wrench(); 7];
    ext[6] = Wrench::new(Vec3::new(0.3, -0.4, 0.2), Vec3::new(-2.0, 3.5, 5.0));
    let zero_acc = [0.0; 7];
    let zero_w = [zero_wrench(); 7];

    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut ws = ComFrameWorkspace::new(&model);
    let mut m_ref = TreeSparseMatrix::new(&pattern);
    let mut m_com = TreeSparseMatrix::new(&pattern);
    let mut fac = SimpleAwareLdltFactor::new(&pattern);

    crba_into(&model, &qpos, &mut art_ws, &mut m_ref).expect("ref crba");
    com_pos_into(&model, base, &qpos, &mut ws).expect("com_pos");
    com_vel_into(&model, base, &qvel, &mut ws).expect("com_vel");
    com_crba_into(&model, &pattern, &mut ws, &mut m_com).expect("com_crba");
    assert!(max_abs_diff(m_com.values(), m_ref.values()) <= 1.0e-13);

    let bias_ref = inverse_dynamics_into(
        &model,
        base,
        &qpos,
        &qvel,
        &zero_acc,
        gravity,
        &zero_w,
        &mut art_ws,
    )
    .expect("ref bias")
    .generalized_force
    .to_vec();
    let mut bias_com = [0.0; 7];
    com_rne_into(
        &model,
        base,
        &qvel,
        None,
        gravity,
        None,
        &mut ws,
        &mut bias_com,
    )
    .expect("com bias");
    assert!(max_abs_diff(&bias_com, &bias_ref) <= 1.0e-13);

    let rne_ref = inverse_dynamics_into(
        &model,
        base,
        &qpos,
        &qvel,
        &qacc,
        gravity,
        &ext,
        &mut art_ws,
    )
    .expect("ref rne")
    .generalized_force
    .to_vec();
    let mut rne_com = [0.0; 7];
    com_rne_into(
        &model,
        base,
        &qvel,
        Some(&qacc),
        gravity,
        Some(&ext),
        &mut ws,
        &mut rne_com,
    )
    .expect("com rne");
    assert!(max_abs_diff(&rne_com, &rne_ref) <= 1.0e-13);
    let rne_root_wrench = ws.cfrc()[0];

    let aba_ref = forward_dynamics_into(
        &model,
        base,
        &qpos,
        &qvel,
        &tau_app,
        gravity,
        &ext,
        &mut art_ws,
    )
    .expect("aba")
    .generalized_acceleration
    .to_vec();
    let mut qacc_com = [0.0; 7];
    com_forward_dynamics_into(
        &model,
        base,
        &qpos,
        &qvel,
        &tau_app,
        gravity,
        Some(&ext),
        &mut ws,
        &mut m_com,
        &mut fac,
        &mut qacc_com,
    )
    .expect("com fd");
    assert!(max_abs_diff(&qacc_com, &aba_ref) <= 1.0e-13);

    // Verify point Jacobian (local, world, and sparse direction row) vs body FK and central FD.
    let ee = 6;
    let p_local = Vec3::new(0.06, -0.04, 0.11);
    let p_world = ws.xpos()[ee] + ws.world_rot()[ee].apply(p_local);
    let mut j_ang_l = [[0.0; 3]; 7];
    let mut j_lin_l = [[0.0; 3]; 7];
    let mut j_ang_w = [[0.0; 3]; 7];
    let mut j_lin_w = [[0.0; 3]; 7];
    let n_l = com_point_jacobian_local_into(&ws, ee, p_local, &mut j_ang_l, &mut j_lin_l)
        .expect("jac local");
    let n_w = com_point_jacobian_world_into(&ws, ee, p_world, &mut j_ang_w, &mut j_lin_w)
        .expect("jac world");
    assert_eq!(n_l, 7);
    assert_eq!(n_w, 7);
    for d in 0..nv {
        assert!(max_abs_diff(&j_ang_l[d], &j_ang_w[d]) <= 1.0e-14);
        assert!(max_abs_diff(&j_lin_l[d], &j_lin_w[d]) <= 1.0e-14);
    }

    let fk = forward_kinematics_into(&model, base, &qpos, &qvel, &mut art_ws).expect("fk");
    let v_ee_body = fk.body_twist[ee];
    let r_ee = fk.world_from_link[ee].rotation().matrix();
    let v_pt_ref = r_ee.apply(v_ee_body.linear + v_ee_body.angular.cross(p_local));
    let w_pt_ref = r_ee.apply(v_ee_body.angular);
    let mut v_pt_jac = [0.0; 3];
    let mut w_pt_jac = [0.0; 3];
    for d in 0..nv {
        for c in 0..3 {
            v_pt_jac[c] += j_lin_l[d][c] * qvel[d];
            w_pt_jac[c] += j_ang_l[d][c] * qvel[d];
        }
    }
    assert!(max_abs_diff(&v_pt_jac, &[v_pt_ref.x, v_pt_ref.y, v_pt_ref.z]) <= 1.0e-14);
    assert!(max_abs_diff(&w_pt_jac, &[w_pt_ref.x, w_pt_ref.y, w_pt_ref.z]) <= 1.0e-14);

    // Sparse contact direction row matches dir . J_lin in ascending DoF order.
    let dir = Vec3::new(0.6, -0.48, 0.64);
    let mut idxs = [0usize; 7];
    let mut vals = [0.0; 7];
    let nnz =
        com_contact_direction_row_into(&ws, ee, p_local, dir, &mut idxs, &mut vals).expect("row");
    assert_eq!(nnz, 7);
    for d in 0..7 {
        assert_eq!(idxs[d], d);
        let expected = dir.x * j_lin_l[d][0] + dir.y * j_lin_l[d][1] + dir.z * j_lin_l[d][2];
        assert!((vals[d] - expected).abs() <= 1.0e-14);
    }

    // Central FD validation of linear Jacobian.
    let eps = 1.0e-6;
    let mut ws_fd = ComFrameWorkspace::new(&model);
    for d in 0..nv {
        let mut qp = qpos;
        let mut qm = qpos;
        qp[d] += eps;
        qm[d] -= eps;
        com_pos_into(&model, base, &qp, &mut ws_fd).expect("qp");
        let pp = ws_fd.xpos()[ee] + ws_fd.world_rot()[ee].apply(p_local);
        com_pos_into(&model, base, &qm, &mut ws_fd).expect("qm");
        let pm = ws_fd.xpos()[ee] + ws_fd.world_rot()[ee].apply(p_local);
        let fd = [
            (pp.x - pm.x) / (2.0 * eps),
            (pp.y - pm.y) / (2.0 * eps),
            (pp.z - pm.z) / (2.0 * eps),
        ];
        assert!(max_abs_diff(&fd, &j_lin_l[d]) <= 1.0e-8);
    }

    // Post-constraint RNE internal wrench equilibrium with both world and local contacts.
    let cw = [ContactWrenchWorld {
        link_index: ee,
        point_world: p_world,
        torque_world: Vec3::new(0.15, -0.25, 0.1),
        force_world: Vec3::new(4.0, -3.0, 9.0),
    }];
    let cl = [ContactWrenchLocal {
        link_index: 4,
        point_in_link: Vec3::new(0.02, 0.03, -0.04),
        torque_world: Vec3::new(-0.05, 0.1, 0.08),
        force_world: Vec3::new(-1.5, 2.0, 3.0),
    }];
    com_rne_post_constraint_into(
        &model,
        base,
        &qvel,
        &qacc,
        gravity,
        Some(&ext),
        &cw,
        &cl,
        &mut ws,
    )
    .expect("rne post");
    // Subtracting the two contact wrenches shifted to subtree_com[0] from the saved
    // full-RNE root wrench `rne_root_wrench` must equal `cfrc_int[0]`.
    let mut expected_root = rne_root_wrench;
    let com0 = ws.subtree_com()[0];
    let c0_shift = shift_wrench_world(
        cw[0].torque_world,
        cw[0].force_world,
        Vec3::new(p_world.x - com0.x, p_world.y - com0.y, p_world.z - com0.z),
    );
    let p4_rel = ws.rel_pos()[4] + ws.world_rot()[4].apply(cl[0].point_in_link);
    let r4 = ws.rel_subtree_com()[0];
    let c1_shift = shift_wrench_world(
        cl[0].torque_world,
        cl[0].force_world,
        Vec3::new(p4_rel.x - r4.x, p4_rel.y - r4.y, p4_rel.z - r4.z),
    );
    for k in 0..6 {
        expected_root[k] -= c0_shift[k] + c1_shift[k];
    }
    assert!(max_abs_diff(&ws.cfrc_int()[0], &expected_root) <= 1.0e-13);
}

#[test]
fn g0_randomized_branching_trees_all_joint_kinds_and_moving_base() {
    let mut rng = Xorshift64(0x2026_1207_CAFE_BABEu64);
    for trial in 0..6 {
        let mut links = Vec::new();
        let specs: [(Option<usize>, u8); 12] = [
            (None, 5),    // Free root
            (Some(0), 1), // Revolute
            (Some(1), 4), // Ball
            (Some(1), 3), // Helical
            (Some(2), 2), // Prismatic
            (Some(3), 0), // Fixed
            (Some(5), 1), // Revolute under Fixed
            (None, 5),    // Second tree: Free + Fixed cap
            (Some(7), 0),
            (None, 4), // Third tree: Ball + Helical + Prismatic
            (Some(9), 3),
            (Some(9), 2),
        ];
        for (idx, (parent, kind_code)) in specs.into_iter().enumerate() {
            let rot = rng.so3();
            let trans = Vec3::new(
                rng.uniform(-0.25, 0.25),
                rng.uniform(-0.25, 0.25),
                rng.uniform(-0.25, 0.25),
            );
            let tf = Se3::from_parts(rot, trans).expect("tf");
            let mass = rng.uniform(0.4, 2.2);
            let com = Vec3::new(
                rng.uniform(-0.08, 0.08),
                rng.uniform(-0.08, 0.08),
                rng.uniform(-0.08, 0.08),
            );
            let icom = rng.spd_mat3(0.01, 0.08);
            let axis = rng.unit_vec3();
            let pitch = rng.uniform(-0.12, 0.12);
            let arm = if kind_code == 0 {
                0.0
            } else {
                rng.uniform(0.0, 0.03)
            };
            let base_joint = match kind_code {
                0 => JointModel::FIXED,
                1 => JointModel::revolute(axis, None).expect("rev"),
                2 => JointModel::prismatic(axis, None).expect("prism"),
                3 => JointModel::helical(axis, pitch, None).expect("helical"),
                4 => JointModel::ball(),
                _ => JointModel::free(),
            };
            let joint = if arm > 0.0 {
                let dp = JointDynamicsParams::ZERO.with_armature(arm).expect("arm");
                base_joint.with_dynamics(dp).expect("with_dyn")
            } else {
                base_joint
            };
            links.push(Link::new(
                format!("t{trial}_l{idx}"),
                parent,
                tf,
                joint,
                SpatialInertia::new(mass, com, icom).expect("inertia"),
            ));
        }

        let model = ArticulatedModel::new(links).expect("random model");
        let nv = model.dof_count();
        let nlink = model.link_count();
        let pattern = default_tree_sparsity(&model).expect("pat");

        let mut qpos = model.neutral_qpos();
        for (i, link) in model.links().iter().enumerate() {
            let Some(qa) = model.qpos_adr(i) else {
                continue;
            };
            match link.joint().dof_count() {
                1 => qpos[qa] = rng.uniform(-1.0, 1.0),
                3 => qpos[qa..qa + 4].copy_from_slice(&rng.unit_quat()),
                6 => {
                    qpos[qa] = rng.uniform(-0.8, 0.8);
                    qpos[qa + 1] = rng.uniform(-0.8, 0.8);
                    qpos[qa + 2] = rng.uniform(-0.8, 0.8);
                    qpos[qa + 3..qa + 7].copy_from_slice(&rng.unit_quat());
                }
                _ => {}
            }
        }
        let qvel: Vec<f64> = (0..nv).map(|_| rng.uniform(-1.2, 1.2)).collect();
        let qacc: Vec<f64> = (0..nv).map(|_| rng.uniform(-1.5, 1.5)).collect();
        let ext: Vec<Wrench> = (0..nlink)
            .map(|_| {
                let tx = rng.uniform(-1.0, 1.0);
                let ty = rng.uniform(-1.0, 1.0);
                let tz = rng.uniform(-1.0, 1.0);
                let fx = rng.uniform(-1.0, 1.0);
                let fy = rng.uniform(-1.0, 1.0);
                let fz = rng.uniform(-1.0, 1.0);
                Wrench::new(Vec3::new(tx, ty, tz), Vec3::new(fx, fy, fz))
            })
            .collect();
        let zero_acc = vec![0.0; nv];
        let zero_w = vec![zero_wrench(); nlink];
        let gravity = Vec3::new(
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-9.81, -2.0),
        );

        let moving = trial >= 3;
        let base_rot = rng.so3();
        let base_pos = Vec3::new(
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
        );
        let base_pose = Se3::from_parts(base_rot, base_pos).expect("base_pose");
        let base = if moving {
            let wx = rng.uniform(-0.5, 0.5);
            let wy = rng.uniform(-0.5, 0.5);
            let wz = rng.uniform(-0.5, 0.5);
            let vx = rng.uniform(-0.8, 0.8);
            let vy = rng.uniform(-0.8, 0.8);
            let vz = rng.uniform(-0.8, 0.8);
            let ax = rng.uniform(-0.5, 0.5);
            let ay = rng.uniform(-0.5, 0.5);
            let az = rng.uniform(-0.5, 0.5);
            let lx = rng.uniform(-0.8, 0.8);
            let ly = rng.uniform(-0.8, 0.8);
            let lz = rng.uniform(-0.8, 0.8);
            BaseState {
                world_from_base: base_pose,
                twist_body: Twist::new(Vec3::new(wx, wy, wz), Vec3::new(vx, vy, vz)),
                acceleration_body: Twist::new(Vec3::new(ax, ay, az), Vec3::new(lx, ly, lz)),
            }
        } else {
            BaseState::stationary(base_pose)
        };

        let mut art_ws = ArticulatedWorkspace::new(&model);
        let mut ws = ComFrameWorkspace::new(&model);
        let mut m_ref = TreeSparseMatrix::new(&pattern);
        let mut m_com = TreeSparseMatrix::new(&pattern);

        crba_into(&model, &qpos, &mut art_ws, &mut m_ref).expect("ref crba");
        com_pos_into(&model, base, &qpos, &mut ws).expect("com_pos");
        com_vel_into(&model, base, &qvel, &mut ws).expect("com_vel");
        com_crba_into(&model, &pattern, &mut ws, &mut m_com).expect("com_crba");

        let err_m = max_abs_diff(m_com.values(), m_ref.values());
        assert!(err_m <= 1.0e-13, "trial {trial} mass err={err_m:.3e}");

        let bias_ref = inverse_dynamics_into(
            &model,
            base,
            &qpos,
            &qvel,
            &zero_acc,
            gravity,
            &zero_w,
            &mut art_ws,
        )
        .expect("ref bias")
        .generalized_force
        .to_vec();
        let mut bias_com = vec![0.0; nv];
        com_rne_into(
            &model,
            base,
            &qvel,
            None,
            gravity,
            None,
            &mut ws,
            &mut bias_com,
        )
        .expect("com bias");
        let err_bias = max_abs_diff(&bias_com, &bias_ref);
        let bias_tol = 1.0e-13 * vec_inf_norm(&bias_ref).max(1.0);
        assert!(
            err_bias <= bias_tol,
            "trial {trial} bias err={err_bias:.3e} tol={bias_tol:.3e}"
        );

        let rne_ref = inverse_dynamics_into(
            &model,
            base,
            &qpos,
            &qvel,
            &qacc,
            gravity,
            &ext,
            &mut art_ws,
        )
        .expect("ref rne")
        .generalized_force
        .to_vec();
        let mut rne_com = vec![0.0; nv];
        com_rne_into(
            &model,
            base,
            &qvel,
            Some(&qacc),
            gravity,
            Some(&ext),
            &mut ws,
            &mut rne_com,
        )
        .expect("com rne");
        let err_rne = max_abs_diff(&rne_com, &rne_ref);
        let rne_tol = 1.0e-13 * vec_inf_norm(&rne_ref).max(1.0);
        assert!(
            err_rne <= rne_tol,
            "trial {trial} rne err={err_rne:.3e} tol={rne_tol:.3e}"
        );

        // Compare LDL^T factorization & solve against TreeSparseFactor.
        let mut ref_fac = TreeSparseFactor::new(&pattern);
        let mut com_fac = SimpleAwareLdltFactor::new(&pattern);
        ref_fac.factor_into(&m_ref).expect("ref fac");
        com_fac
            .factor_into(&m_com, ws.classification())
            .expect("com fac");
        let mut xr = vec![0.0; nv];
        let mut xc = vec![0.0; nv];
        ref_fac.solve_into(&rne_ref, &mut xr).expect("xr");
        com_fac
            .solve_into(&rne_com, ws.classification(), &mut xc)
            .expect("xc");
        let err_x = max_abs_diff(&xc, &xr);
        assert!(
            err_x <= 1.0e-13 * vec_inf_norm(&xr).max(1.0),
            "trial {trial} solve err={err_x:.3e}"
        );

        // Compare KE and all three tree roots' momenta.
        let ke_com = com_kinetic_energy(&qvel, &ws).expect("ke");
        com_subtree_momentum_into(&mut ws).expect("mom");
        let (ref_mom, ke_body) =
            body_frame_momentum_and_ke(&model, base, &qpos, &qvel, ws.subtree_com(), &mut art_ws);
        assert!((ke_com - ke_body).abs() <= 1.0e-13 * ke_body.abs().max(1.0));
        for root in [0usize, 7, 9] {
            let em = max_abs_diff(&ws.subtree_momentum()[root], &ref_mom[root]);
            assert!(em <= 1.0e-13 * vec_inf_norm(&ref_mom[root]).max(1.0));
        }
        if !moving {
            let mut mv = vec![0.0; nv];
            m_com.mul_vec_into(&qvel, &mut mv).expect("mv");
            let ke_quad: f64 = 0.5 * qvel.iter().zip(&mv).map(|(&a, &b)| a * b).sum::<f64>();
            assert!((ke_com - ke_quad).abs() <= 1.0e-13);
        }
    }
}

#[test]
fn g3_far_from_origin_10000m_translation_invariance() {
    let model = build_unitree_g1_35dof(0);
    let nv = model.dof_count();
    let nlink = model.link_count();
    let pattern = default_tree_sparsity(&model).expect("pattern");

    let mut q_origin = model.neutral_qpos();
    let pq = unit_quat_raw(0.92, -0.21, 0.25, -0.21);
    q_origin[3..7].copy_from_slice(&pq);
    for (i, slot) in q_origin.iter_mut().enumerate().skip(7) {
        *slot = 0.31 * ((i as f64) * 0.59 + 0.2).sin();
    }
    let qvel: Vec<f64> = (0..nv).map(|i| 0.5 * ((i as f64) * 0.77).cos()).collect();
    let tau: Vec<f64> = (0..nv).map(|i| 2.0 * ((i as f64) * 0.91).sin()).collect();
    let mut ext = vec![zero_wrench(); nlink];
    ext[6] = Wrench::new(Vec3::new(0.2, -0.3, 0.1), Vec3::new(1.5, -2.0, 12.0));
    let gravity = Vec3::new(0.0, 0.0, -9.81);
    let cl = [ContactWrenchLocal {
        link_index: 6,
        point_in_link: Vec3::new(0.05, 0.02, -0.03),
        torque_world: Vec3::new(0.1, -0.08, 0.04),
        force_world: Vec3::new(3.0, -1.0, 45.0),
    }];

    let eval_at = |base_shift: Vec3, free_shift: Vec3| {
        let mut q = q_origin.clone();
        q[0] += free_shift.x;
        q[1] += free_shift.y;
        q[2] += free_shift.z;
        let base =
            BaseState::stationary(Se3::from_parts(So3::identity(), base_shift).expect("shift se3"));
        let mut ws = ComFrameWorkspace::new(&model);
        let mut m = TreeSparseMatrix::new(&pattern);
        let mut fac = SimpleAwareLdltFactor::new(&pattern);
        let mut qacc = vec![0.0; nv];
        com_forward_dynamics_into(
            &model,
            base,
            &q,
            &qvel,
            &tau,
            gravity,
            Some(&ext),
            &mut ws,
            &mut m,
            &mut fac,
            &mut qacc,
        )
        .expect("fd");
        let mut bias = vec![0.0; nv];
        com_rne_into(
            &model,
            base,
            &qvel,
            None,
            gravity,
            Some(&ext),
            &mut ws,
            &mut bias,
        )
        .expect("bias");
        com_rne_post_constraint_into(
            &model,
            base,
            &qvel,
            &qacc,
            gravity,
            Some(&ext),
            &[],
            &cl,
            &mut ws,
        )
        .expect("rne_post");
        com_subtree_momentum_into(&mut ws).expect("mom");
        let ke = com_kinetic_energy(&qvel, &ws).expect("ke");
        let mut idxs = vec![0usize; nv];
        let mut vals = vec![0.0; nv];
        let nnz = com_contact_direction_row_into(
            &ws,
            6,
            Vec3::new(0.05, 0.02, -0.03),
            Vec3::new(0.0, 0.0, 1.0),
            &mut idxs,
            &mut vals,
        )
        .expect("row");
        (
            m.values().to_vec(),
            bias,
            qacc,
            ke,
            ws.subtree_momentum()[0],
            ws.cfrc_int()[0],
            vals[..nnz].to_vec(),
            ws.subtree_com()[0],
        )
    };

    let ref_res = eval_at(zero_vec3(), zero_vec3());
    let far = Vec3::new(10_000.0, -5_000.0, 200.0);

    for (base_shift, free_shift, label) in [
        (zero_vec3(), far, "free_root_10km"),
        (far, zero_vec3(), "base_pose_10km"),
        (far, far, "both_20km"),
    ] {
        let cur = eval_at(base_shift, free_shift);
        // Root-relative arithmetic eliminates m ||r||^2 cancellation completely (exact 0.0 diff!).
        assert_eq!(max_abs_diff(&cur.0, &ref_res.0), 0.0, "{label}: M drifted");
        assert_eq!(
            max_abs_diff(&cur.1, &ref_res.1),
            0.0,
            "{label}: bias drifted"
        );
        assert_eq!(
            max_abs_diff(&cur.2, &ref_res.2),
            0.0,
            "{label}: qacc drifted"
        );
        assert_eq!((cur.3 - ref_res.3).abs(), 0.0, "{label}: KE drifted");
        assert_eq!(
            max_abs_diff(&cur.4, &ref_res.4),
            0.0,
            "{label}: momentum drifted"
        );
        assert_eq!(
            max_abs_diff(&cur.5, &ref_res.5),
            0.0,
            "{label}: cfrc_int drifted"
        );
        assert_eq!(
            max_abs_diff(&cur.6, &ref_res.6),
            0.0,
            "{label}: contact row drifted"
        );
        // World subtree_com still accurately reports the shifted world location.
        let shift_sum = base_shift + free_shift;
        assert!((cur.7.x - (ref_res.7.x + shift_sum.x)).abs() <= 1.0e-11);
        assert!((cur.7.y - (ref_res.7.y + shift_sum.y)).abs() <= 1.0e-11);
        assert!((cur.7.z - (ref_res.7.z + shift_sum.z)).abs() <= 1.0e-11);
    }
}

#[test]
fn g0_body_simple_and_dof_simplenum_exact_parity_and_demotions() {
    let mut links = Vec::new();
    // 0: Simple Free box with zero CoM & diagonal inertia (armature = 0.01) -> Simple (6 DoFs)
    let free_arm = JointModel::free()
        .with_dynamics(JointDynamicsParams::ZERO.with_armature(0.01).expect("arm"))
        .expect("wd");
    links.push(Link::new(
        "simple_free_0",
        None,
        Se3::identity(),
        free_arm,
        SpatialInertia::new(2.0, zero_vec3(), diag_mat3(0.12, 0.20, 0.28)).expect("i"),
    ));
    // 1: Simple Ball leaf -> Simple (3 DoFs)
    links.push(Link::new(
        "simple_ball_1",
        None,
        Se3::identity(),
        JointModel::ball(),
        SpatialInertia::new(1.5, zero_vec3(), diag_mat3(0.05, 0.07, 0.09)).expect("i"),
    ));
    // 2: Simple negative-cardinal Revolute leaf -> Simple (1 DoF)
    links.push(Link::new(
        "simple_rev_2",
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, -1.0, 0.0), None).expect("rev"),
        SpatialInertia::new(1.2, zero_vec3(), diag_mat3(0.04, 0.06, 0.08)).expect("i"),
    ));
    // 3: Simple cardinal Prismatic leaf -> SimpleSliderOnly (1 DoF)
    links.push(Link::new(
        "simple_prism_3",
        None,
        Se3::identity(),
        JointModel::prismatic(Vec3::new(0.0, 0.0, 1.0), None).expect("prism"),
        SpatialInertia::new(3.5, zero_vec3(), diag_mat3(0.1, 0.1, 0.1)).expect("i"),
    ));
    // 4: Non-simple offset-CoM Free box -> NotSimple (6 DoFs)
    links.push(Link::new(
        "offset_com_free_4",
        None,
        Se3::identity(),
        JointModel::free(),
        SpatialInertia::new(2.0, Vec3::new(0.03, 0.0, 0.0), diag_mat3(0.12, 0.20, 0.28))
            .expect("i"),
    ));
    // 5: Non-simple off-diagonal inertia Free box -> NotSimple (6 DoFs)
    links.push(Link::new(
        "offdiag_inertia_free_5",
        None,
        Se3::identity(),
        JointModel::free(),
        SpatialInertia::new(
            1.8,
            zero_vec3(),
            Mat3 {
                m: [0.1, 0.01, 0.0, 0.01, 0.2, 0.0, 0.0, 0.0, 0.25],
            },
        )
        .expect("i"),
    ));
    // 6+7: Non-simple Free box with Fixed child cap -> NotSimple (6 DoFs)
    links.push(Link::new(
        "parent_free_6",
        None,
        Se3::identity(),
        JointModel::free(),
        SpatialInertia::new(1.0, zero_vec3(), diag_mat3(0.1, 0.1, 0.1)).expect("i"),
    ));
    links.push(Link::new(
        "fixed_cap_7",
        Some(6),
        Se3::from_parts(So3::identity(), Vec3::new(0.1, 0.0, 0.0)).expect("se3"),
        JointModel::FIXED,
        SpatialInertia::new(0.5, zero_vec3(), diag_mat3(0.02, 0.02, 0.02)).expect("i"),
    ));
    // 8: Non-simple non-cardinal tilted Revolute -> NotSimple (1 DoF)
    links.push(Link::new(
        "tilted_rev_8",
        None,
        Se3::identity(),
        JointModel::revolute(
            Vec3::new(
                core::f64::consts::FRAC_1_SQRT_2,
                core::f64::consts::FRAC_1_SQRT_2,
                0.0,
            ),
            None,
        )
        .expect("rev"),
        SpatialInertia::new(1.0, zero_vec3(), diag_mat3(0.05, 0.08, 0.1)).expect("i"),
    ));
    // 9: Non-simple Helical -> NotSimple (1 DoF)
    links.push(Link::new(
        "helical_9",
        None,
        Se3::identity(),
        JointModel::helical(Vec3::new(0.0, 0.0, 1.0), 0.05, None).expect("helical"),
        SpatialInertia::new(1.0, zero_vec3(), diag_mat3(0.05, 0.05, 0.05)).expect("i"),
    ));
    // 10: Excluded by tendon mask -> demoted to NotSimple (6 DoFs)
    links.push(Link::new(
        "tendon_excluded_10",
        None,
        Se3::identity(),
        JointModel::free(),
        SpatialInertia::new(1.4, zero_vec3(), diag_mat3(0.04, 0.05, 0.06)).expect("i"),
    ));
    // 11: Excluded by explicit nonzero joint offset -> demoted to NotSimple (6 DoFs)
    links.push(Link::new(
        "jnt_offset_excluded_11",
        None,
        Se3::identity(),
        JointModel::free(),
        SpatialInertia::new(1.3, zero_vec3(), diag_mat3(0.04, 0.05, 0.06)).expect("i"),
    ));
    // 12: Trailing Simple Free box -> Simple (6 DoFs)
    links.push(Link::new(
        "simple_free_12",
        None,
        Se3::identity(),
        JointModel::free(),
        SpatialInertia::new(0.9, zero_vec3(), diag_mat3(0.02, 0.03, 0.04)).expect("i"),
    ));

    let model = ArticulatedModel::new(links).expect("mixed model");
    let nlink = model.link_count();
    let nv = model.dof_count();

    let mut excluded_links = vec![false; nlink];
    excluded_links[10] = true;
    let mut joint_offsets = vec![zero_vec3(); nlink];
    joint_offsets[11] = Vec3::new(0.0, 0.02, 0.0);
    let cfg = SimpleBodyConfig {
        excluded_links: Some(&excluded_links),
        excluded_dofs: None,
        joint_offsets: Some(&joint_offsets),
        require_identity_zero_pose: false,
        zero_tolerance: 0.0,
    };
    let cls = classify_simple_bodies(&model, &cfg).expect("classify");
    assert_eq!(cls.body_simple[0], SimpleBodyLevel::Simple);
    assert_eq!(cls.body_simple[1], SimpleBodyLevel::Simple);
    assert_eq!(cls.body_simple[2], SimpleBodyLevel::Simple);
    assert_eq!(cls.body_simple[3], SimpleBodyLevel::SimpleSliderOnly);
    for non_simple in [4usize, 5, 6, 7, 8, 9, 10, 11] {
        assert_eq!(cls.body_simple[non_simple], SimpleBodyLevel::NotSimple);
    }
    assert_eq!(cls.body_simple[12], SimpleBodyLevel::Simple);
    assert_eq!(cls.simple_body_count, 5);
    assert_eq!(cls.simple_dof_count, 6 + 3 + 1 + 1 + 6);
    // Leading contiguous simple run: 11 DoFs (11, 10, ..., 1, 0, ...).
    assert_eq!(cls.dof_simplenum[0], 11);
    assert_eq!(cls.dof_simplenum[10], 1);
    assert_eq!(cls.dof_simplenum[11], 0);
    // Trailing contiguous simple run: 6 DoFs.
    assert_eq!(cls.dof_simplenum[nv - 6], 6);
    assert_eq!(cls.dof_simplenum[nv - 1], 1);
    // Verify precomputed dof_m0 including armature on link 0 and negative-Y axis on link 2.
    assert!((cls.dof_m0[0] - 2.01).abs() <= 1.0e-15);
    assert!((cls.dof_m0[3] - 0.13).abs() <= 1.0e-15);
    assert!((cls.dof_m0[4] - 0.21).abs() <= 1.0e-15);
    assert!((cls.dof_m0[5] - 0.29).abs() <= 1.0e-15);
    assert_eq!(cls.dof_m0[9], 0.06); // Iy for revolute(-Y)
    assert_eq!(cls.dof_m0[10], 3.5); // mass for prismatic(+Z)

    // Compare 20-step semi-implicit Euler trajectory with simple fast path ON vs OFF!
    let pattern = default_tree_sparsity(&model).expect("pat");
    let mut ws_on = ComFrameWorkspace::with_simple_config(&model, &cfg).expect("ws_on");
    let mut ws_off = ComFrameWorkspace::without_simple_fast_path(&model);
    let mut m_on = TreeSparseMatrix::new(&pattern);
    let mut m_off = TreeSparseMatrix::new(&pattern);
    let mut f_on = SimpleAwareLdltFactor::new(&pattern);
    let mut f_off = SimpleAwareLdltFactor::new(&pattern);

    let mut rng = Xorshift64(0x9E37_79B9_7F4A_7C15u64);
    let mut q_on = model.neutral_qpos();
    for (i, link) in model.links().iter().enumerate() {
        let Some(qa) = model.qpos_adr(i) else {
            continue;
        };
        match link.joint().dof_count() {
            1 => q_on[qa] = rng.uniform(-0.8, 0.8),
            3 => q_on[qa..qa + 4].copy_from_slice(&rng.unit_quat()),
            6 => {
                q_on[qa] = rng.uniform(-2.0, 2.0);
                q_on[qa + 1] = rng.uniform(-2.0, 2.0);
                q_on[qa + 2] = rng.uniform(0.5, 3.0);
                q_on[qa + 3..qa + 7].copy_from_slice(&rng.unit_quat());
            }
            _ => {}
        }
    }
    let mut q_off = q_on.clone();
    let mut v_on: Vec<f64> = (0..nv).map(|_| rng.uniform(-1.5, 1.5)).collect();
    let mut v_off = v_on.clone();
    let tau: Vec<f64> = (0..nv).map(|_| rng.uniform(-1.2, 1.2)).collect();
    let mut a_on = vec![0.0; nv];
    let mut a_off = vec![0.0; nv];
    let mut q_tmp = vec![0.0; model.qpos_count()];
    let base = BaseState::stationary(Se3::identity());
    let gravity = Vec3::new(0.0, 0.0, -9.81);
    let dt = 0.002;

    for _ in 0..20 {
        let ops_on = com_forward_dynamics_into(
            &model, base, &q_on, &v_on, &tau, gravity, None, &mut ws_on, &mut m_on, &mut f_on,
            &mut a_on,
        )
        .expect("on");
        let ops_off = com_forward_dynamics_into(
            &model,
            base,
            &q_off,
            &v_off,
            &tau,
            gravity,
            None,
            &mut ws_off,
            &mut m_off,
            &mut f_off,
            &mut a_off,
        )
        .expect("off");
        assert_eq!(ops_on.simple_dof_copies, 17);
        assert_eq!(ops_on.ldlt_simple_skips, 17);
        assert_eq!(ops_off.simple_dof_copies, 0);
        assert!(max_abs_diff(m_on.values(), m_off.values()) <= 1.0e-14);
        assert!(max_abs_diff(&a_on, &a_off) <= 1.0e-13);

        for d in 0..nv {
            v_on[d] += dt * a_on[d];
            v_off[d] += dt * a_off[d];
        }
        integrate_pos_into(&model, &q_on, &v_on, dt, &mut q_tmp).expect("int on");
        q_on.copy_from_slice(&q_tmp);
        integrate_pos_into(&model, &q_off, &v_off, dt, &mut q_tmp).expect("int off");
        q_off.copy_from_slice(&q_tmp);
    }
    assert!(max_abs_diff(&q_on, &q_off) <= 1.0e-13);
    assert!(max_abs_diff(&v_on, &v_off) <= 1.0e-13);
}

#[test]
fn g5_zero_warm_heap_allocations_and_prerequisite_guards() {
    let model = build_unitree_g1_35dof(5);
    let nv = model.dof_count();
    let pattern = default_tree_sparsity(&model).expect("pat");
    let mut ws = ComFrameWorkspace::new(&model);
    let mut mass = TreeSparseMatrix::new(&pattern);
    let mut fac = SimpleAwareLdltFactor::new(&pattern);
    let base = BaseState::stationary(Se3::identity());
    let q = model.neutral_qpos();
    let v = vec![0.1; nv];
    let tau = vec![0.2; nv];
    let mut out = vec![0.0; nv];

    // Prerequisite stage guards.
    assert_eq!(
        com_vel_into(&model, base, &v, &mut ws).unwrap_err(),
        ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into"
        }
    );
    assert_eq!(
        com_crba_into(&model, &pattern, &mut ws, &mut mass).unwrap_err(),
        ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into"
        }
    );
    assert_eq!(
        com_rne_into(&model, base, &v, None, zero_vec3(), None, &mut ws, &mut out).unwrap_err(),
        ComFrameError::PrerequisiteNotComputed {
            required: "com_vel_into"
        }
    );
    assert_eq!(
        fac.solve_into(&tau, ws.classification(), &mut out)
            .unwrap_err(),
        ComFrameError::PrerequisiteNotComputed {
            required: "SimpleAwareLdltFactor::factor_into"
        }
    );

    let ws_snap = ws.allocation_snapshot();
    let fac_snap = fac.allocation_snapshot();
    let mut j_ang = vec![[0.0; 3]; nv];
    let mut j_lin = vec![[0.0; 3]; nv];
    let mut idxs = vec![0usize; nv];
    let mut vals = vec![0.0; nv];
    let cl = [ContactWrenchLocal {
        link_index: 6,
        point_in_link: Vec3::new(0.02, 0.0, -0.02),
        torque_world: zero_vec3(),
        force_world: Vec3::new(0.0, 0.0, 10.0),
    }];

    for _ in 0..30 {
        com_forward_dynamics_into(
            &model,
            base,
            &q,
            &v,
            &tau,
            Vec3::new(0.0, 0.0, -9.81),
            None,
            &mut ws,
            &mut mass,
            &mut fac,
            &mut out,
        )
        .expect("fd");
        com_rne_post_constraint_into(
            &model,
            base,
            &v,
            &out,
            Vec3::new(0.0, 0.0, -9.81),
            None,
            &[],
            &cl,
            &mut ws,
        )
        .expect("post");
        com_subtree_momentum_into(&mut ws).expect("mom");
        let _ = com_kinetic_energy(&v, &ws).expect("ke");
        let _ = com_point_jacobian_local_into(&ws, 6, zero_vec3(), &mut j_ang, &mut j_lin)
            .expect("jac");
        let _ = com_contact_direction_row_into(
            &ws,
            6,
            zero_vec3(),
            Vec3::new(0.0, 0.0, 1.0),
            &mut idxs,
            &mut vals,
        )
        .expect("row");
    }

    assert_eq!(ws.allocation_snapshot(), ws_snap);
    assert_eq!(fac.allocation_snapshot(), fac_snap);
}

#[test]
fn perf_roofline_g1_plus_50_clutter_boxes_op_count_and_timing() {
    let clutter = 50;
    let model = build_unitree_g1_35dof(clutter);
    let nv = model.dof_count(); // 35 + 300 = 335 DoFs across 51 kinematic trees
    assert_eq!(nv, 335);
    assert_eq!(model.tree_count(), 51);
    let pattern = default_tree_sparsity(&model).expect("pattern");

    let mut rng = Xorshift64(0xFEED_FACE_DEAD_BEEFu64);
    let mut qpos = model.neutral_qpos();
    for (i, link) in model.links().iter().enumerate() {
        let Some(qa) = model.qpos_adr(i) else {
            continue;
        };
        match link.joint().dof_count() {
            1 => qpos[qa] = rng.uniform(-0.35, 0.35),
            6 => {
                qpos[qa] = rng.uniform(-3.0, 3.0);
                qpos[qa + 1] = rng.uniform(-3.0, 3.0);
                qpos[qa + 2] = rng.uniform(0.2, 1.8);
                qpos[qa + 3..qa + 7].copy_from_slice(&rng.unit_quat());
            }
            _ => {}
        }
    }
    let qvel: Vec<f64> = (0..nv).map(|_| rng.uniform(-0.6, 0.6)).collect();
    let tau: Vec<f64> = (0..nv).map(|_| rng.uniform(-0.08, 0.08)).collect();
    let zero_acc = vec![0.0; nv];
    let zero_w = vec![zero_wrench(); model.link_count()];
    let base = BaseState::stationary(Se3::identity());
    let gravity = Vec3::new(0.0, 0.0, -9.81);

    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut m_body = TreeSparseMatrix::new(&pattern);
    let mut f_body = TreeSparseFactor::new(&pattern);
    let mut a_body = vec![0.0; nv];

    let mut ws_off = ComFrameWorkspace::without_simple_fast_path(&model);
    let mut m_off = TreeSparseMatrix::new(&pattern);
    let mut f_off = SimpleAwareLdltFactor::new(&pattern);
    let mut a_off = vec![0.0; nv];

    let mut ws_on = ComFrameWorkspace::new(&model);
    let mut m_on = TreeSparseMatrix::new(&pattern);
    let mut f_on = SimpleAwareLdltFactor::new(&pattern);
    let mut a_on = vec![0.0; nv];

    assert_eq!(ws_on.classification().simple_body_count, clutter);
    assert_eq!(ws_on.classification().simple_dof_count, 6 * clutter);
    assert_eq!(ws_on.classification().dof_simplenum[35], 6 * clutter);

    // Exact numerical agreement check across all 3 paths.
    crba_into(&model, &qpos, &mut art_ws, &mut m_body).expect("body crba");
    let bias_b = inverse_dynamics_into(
        &model,
        base,
        &qpos,
        &qvel,
        &zero_acc,
        gravity,
        &zero_w,
        &mut art_ws,
    )
    .expect("body rnea")
    .generalized_force
    .to_vec();
    let rhs_b: Vec<f64> = tau.iter().zip(&bias_b).map(|(t, b)| t - b).collect();
    f_body.factor_into(&m_body).expect("body fac");
    f_body.solve_into(&rhs_b, &mut a_body).expect("body solve");

    let ops_off = com_forward_dynamics_into(
        &model,
        base,
        &qpos,
        &qvel,
        &tau,
        gravity,
        None,
        &mut ws_off,
        &mut m_off,
        &mut f_off,
        &mut a_off,
    )
    .expect("com off");
    let ops_on = com_forward_dynamics_into(
        &model, base, &qpos, &qvel, &tau, gravity, None, &mut ws_on, &mut m_on, &mut f_on,
        &mut a_on,
    )
    .expect("com on");

    assert!(max_abs_diff(m_on.values(), m_body.values()) <= 1.0e-13);
    assert!(max_abs_diff(m_on.values(), m_off.values()) <= 1.0e-14);
    assert!(max_abs_diff(&a_on, &a_off) <= 1.0e-13 * vec_inf_norm(&a_off).max(1.0));
    assert!(max_abs_diff(&a_on, &a_body) <= 1.0e-13 * vec_inf_norm(&a_body).max(1.0));

    // Deterministic roofline op-count assertions (strict reduction via O(1) simple-DOF fast path).
    let crba_fac_flops_off = {
        let c = com_crba_into(&model, &pattern, &mut ws_off, &mut m_off).expect("c off");
        let f = f_off
            .factor_into(&m_off, ws_off.classification())
            .expect("f off");
        c.estimated_flops + f.estimated_flops
    };
    let crba_fac_flops_on = {
        let c = com_crba_into(&model, &pattern, &mut ws_on, &mut m_on).expect("c on");
        let f = f_on
            .factor_into(&m_on, ws_on.classification())
            .expect("f on");
        c.estimated_flops + f.estimated_flops
    };
    let flop_ratio = (crba_fac_flops_off as f64) / (crba_fac_flops_on as f64);
    assert!(
        flop_ratio > 2.5,
        "expected >2.5x CRBA+LDLT FLOP reduction on G1+50 boxes, got {flop_ratio:.2}x ({crba_fac_flops_off} -> {crba_fac_flops_on})"
    );
    assert_eq!(ops_on.simple_dof_copies, 300);
    assert_eq!(ops_on.ldlt_simple_skips, 300);
    assert!(ops_on.estimated_flops < ops_off.estimated_flops);
    assert!(ops_on.arithmetic_intensity() > 0.0);

    // Bounded wall-clock timing loop (RULE 1.1 safe; prints telemetry for roofline report).
    let iters = 100usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        crba_into(&model, &qpos, &mut art_ws, &mut m_body).expect("b crba");
        f_body.factor_into(&m_body).expect("b fac");
        f_body.solve_into(&rhs_b, &mut a_body).expect("b solve");
    }
    let body_us = t0.elapsed().as_secs_f64() * 1.0e6 / (iters as f64);

    com_pos_into(&model, base, &qpos, &mut ws_on).expect("pos");
    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = com_crba_into(&model, &pattern, &mut ws_on, &mut m_on).expect("c crba");
        let _ = f_on
            .factor_into(&m_on, ws_on.classification())
            .expect("c fac");
        f_on.solve_into(&rhs_b, ws_on.classification(), &mut a_on)
            .expect("c solve");
    }
    let com_us = t1.elapsed().as_secs_f64() * 1.0e6 / (iters as f64);
    eprintln!(
        "[com_frame roofline G1+50 boxes nv={nv}] CRBA+LDLT FLOPs: off={crba_fac_flops_off} on={crba_fac_flops_on} ({flop_ratio:.2}x) | AI={:.3} FLOP/B | body={body_us:.1}us com_simple={com_us:.1}us ({:.2}x)",
        ops_on.arithmetic_intensity(),
        if com_us > 0.0 { body_us / com_us } else { 0.0 }
    );
}

/// Wave 6 I1–I4 WBC & Centroidal MPC oracle verification on a BFS-ordered
/// branching mixed-joint tree (`Free` root -> `Ball` + `Prismatic` siblings ->
/// `Revolute` + `Helical` children) + second independent tree, checked against
/// central finite differences, per-body angular/linear momentum, RNEA wrenches,
/// 0-ULP +1000 m translation invariance, prerequisite guards, and zero warm allocs.
#[test]
fn wbc_jac_dot_subtree_com_angmom_matrix_and_apply_ft_oracles() {
    let diag = |ix: f64, iy: f64, iz: f64| Mat3 {
        m: [ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz],
    };
    // Deliberately BFS-ordered branching tree so subtree(1) = {1, 3, 4} is NOT contiguous
    // (link 2 sits between link 1 and its children 3, 4), plus a second disjoint tree (link 5)!
    let links = vec![
        // 0: Free root (nq=7, nv=6)
        Link::new(
            "root_free",
            None,
            Se3::identity(),
            JointModel::free(),
            SpatialInertia::new(6.0, Vec3::new(0.05, -0.02, 0.03), diag(0.4, 0.5, 0.6))
                .expect("i0"),
        ),
        // 1: Ball child of 0 (nq=4, nv=3)
        Link::new(
            "hip_ball",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.25, 0.15, -0.1)).expect("p1"),
            JointModel::ball(),
            SpatialInertia::new(2.5, Vec3::new(0.0, 0.04, -0.12), diag(0.12, 0.15, 0.11))
                .expect("i1"),
        ),
        // 2: Prismatic sibling of 1 under 0 (interleaves subtree(1)!) (nq=1, nv=1)
        Link::new(
            "arm_slide",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(-0.2, 0.1, 0.15)).expect("p2"),
            JointModel::prismatic(Vec3::new(0.0, 1.0, 0.0), None).expect("j2"),
            SpatialInertia::new(1.8, Vec3::new(-0.05, 0.08, 0.02), diag(0.08, 0.09, 0.07))
                .expect("i2"),
        ),
        // 3: Revolute child of 1 (nq=1, nv=1)
        Link::new(
            "knee_rev",
            Some(1),
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, -0.35)).expect("p3"),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("j3"),
            SpatialInertia::new(1.4, Vec3::new(0.02, 0.0, -0.15), diag(0.06, 0.05, 0.04))
                .expect("i3"),
        ),
        // 4: Helical child of 1 (nq=1, nv=1)
        Link::new(
            "screw_child",
            Some(1),
            Se3::from_parts(So3::identity(), Vec3::new(0.1, -0.05, -0.2)).expect("p4"),
            JointModel::helical(Vec3::new(0.0, 0.0, 1.0), 0.08, None).expect("j4"),
            SpatialInertia::new(0.9, Vec3::new(0.01, -0.02, -0.06), diag(0.03, 0.03, 0.025))
                .expect("i4"),
        ),
        // 5: Disjoint second tree (Revolute root, nq=1, nv=1)
        Link::new(
            "other_tree",
            None,
            Se3::from_parts(So3::identity(), Vec3::new(2.0, -1.0, 0.5)).expect("p5"),
            JointModel::revolute(Vec3::new(1.0, 0.0, 0.0), None).expect("j5"),
            SpatialInertia::new(3.0, Vec3::new(0.0, 0.1, 0.0), diag(0.1, 0.1, 0.1)).expect("i5"),
        ),
    ];
    let model = ArticulatedModel::new(links).expect("model");
    let nq = model.qpos_count();
    let nv = model.dof_count();
    assert_eq!((nq, nv), (15, 13));

    let q_root = unit_quat_raw(0.86, 0.25, -0.31, 0.32);
    let q_ball = unit_quat_raw(0.91, -0.22, 0.28, -0.21);
    let qpos = vec![
        0.4, -0.3, 1.1, q_root[0], q_root[1], q_root[2], q_root[3], // 0: Free
        q_ball[0], q_ball[1], q_ball[2], q_ball[3], // 1: Ball
        0.18, // 2: Prismatic
        -0.65, // 3: Revolute
        0.42, // 4: Helical
        0.55, // 5: Disjoint tree
    ];
    let qvel = vec![
        0.7, -0.4, 0.3, 0.5, -0.8, 0.6, // 0: Free
        -0.45, 0.75, -0.35, // 1: Ball
        0.55, // 2: Prismatic
        -1.1, // 3: Revolute
        0.9, // 4: Helical
        -0.7, // 5: Disjoint tree
    ];

    let base = BaseState::stationary(Se3::identity());
    let mut ws = ComFrameWorkspace::new(&model);
    let mut dummy_com = vec![[0.0; 3]; nv];
    let mut dummy_ang = vec![[0.0; 3]; nv];
    let mut dummy_lin = vec![[0.0; 3]; nv];
    let mut dummy_qfrc = vec![0.0; nv];

    // Prerequisite guards fire cleanly before com_pos_into / com_vel_into / com_crb_into.
    assert!(matches!(
        com_crb_into(&mut ws),
        Err(ComFrameError::PrerequisiteNotComputed { required: "com_pos_into" })
    ));
    com_pos_into(&model, base, &qpos, &mut ws).expect("pos");
    assert!(matches!(
        com_subtree_com_jacobian_into(&ws, 0, &mut dummy_com),
        Err(ComFrameError::PrerequisiteNotComputed { required: "com_crb_into" })
    ));
    assert!(matches!(
        com_subtree_angmom_matrix_into(&ws, 0, &mut dummy_ang),
        Err(ComFrameError::PrerequisiteNotComputed { required: "com_crb_into" })
    ));
    assert!(matches!(
        com_point_jacobian_dot_local_into(&ws, 3, Vec3::new(0.0, 0.0, 0.0), &mut dummy_ang, &mut dummy_lin),
        Err(ComFrameError::PrerequisiteNotComputed { required: "com_vel_into" })
    ));

    com_vel_into(&model, base, &qvel, &mut ws).expect("vel");
    com_crb_into(&mut ws).expect("crb");
    com_subtree_momentum_into(&mut ws).expect("momentum");

    // Snapshot capacities to verify strictly zero warm heap allocations across all 5 primitives.
    let snap_before = ws.allocation_snapshot();

    // 1) Point Jacobian time derivative (J_dot) vs central FD along Lie trajectory q(±eps)
    //    on knee (link 3: Free -> Ball -> Revolute) AND screw (link 4: Free -> Ball -> Helical)!
    let eps = 1.0e-7;
    let mut qp = vec![0.0; nq];
    let mut qm = vec![0.0; nq];
    integrate_pos_into(&model, &qpos, &qvel, eps, &mut qp).expect("qp");
    integrate_pos_into(&model, &qpos, &qvel, -eps, &mut qm).expect("qm");
    let mut ws_p = ComFrameWorkspace::new(&model);
    let mut ws_m = ComFrameWorkspace::new(&model);
    com_pos_into(&model, base, &qp, &mut ws_p).expect("pos+");
    com_pos_into(&model, base, &qm, &mut ws_m).expect("pos-");

    for (link_idx, p_local) in [
        (2usize, Vec3::new(0.03, -0.06, 0.04)),
        (3usize, Vec3::new(0.07, -0.05, -0.18)),
        (4usize, Vec3::new(-0.04, 0.06, -0.11)),
    ] {
        let p_world = ws.xpos()[link_idx] + ws.world_rot()[link_idx].apply(p_local);
        let mut jd_ang_l = vec![[0.0; 3]; nv];
        let mut jd_lin_l = vec![[0.0; 3]; nv];
        let mut jd_ang_w = vec![[0.0; 3]; nv];
        let mut jd_lin_w = vec![[0.0; 3]; nv];
        let n_l = com_point_jacobian_dot_local_into(&ws, link_idx, p_local, &mut jd_ang_l, &mut jd_lin_l)
            .expect("jdot local");
        let n_w = com_point_jacobian_dot_world_into(&ws, link_idx, p_world, &mut jd_ang_w, &mut jd_lin_w)
            .expect("jdot world");
        assert_eq!(n_l, n_w);
        for d in 0..nv {
            assert!(max_abs_diff(&jd_ang_l[d], &jd_ang_w[d]) <= 1.0e-13);
            assert!(max_abs_diff(&jd_lin_l[d], &jd_lin_w[d]) <= 1.0e-13);
        }

        let mut jp_ang = vec![[0.0; 3]; nv];
        let mut jp_lin = vec![[0.0; 3]; nv];
        let mut jm_ang = vec![[0.0; 3]; nv];
        let mut jm_lin = vec![[0.0; 3]; nv];
        com_point_jacobian_local_into(&ws_p, link_idx, p_local, &mut jp_ang, &mut jp_lin).expect("jp");
        com_point_jacobian_local_into(&ws_m, link_idx, p_local, &mut jm_ang, &mut jm_lin).expect("jm");
        for d in 0..nv {
            let fd_ang = [
                (jp_ang[d][0] - jm_ang[d][0]) / (2.0 * eps),
                (jp_ang[d][1] - jm_ang[d][1]) / (2.0 * eps),
                (jp_ang[d][2] - jm_ang[d][2]) / (2.0 * eps),
            ];
            let fd_lin = [
                (jp_lin[d][0] - jm_lin[d][0]) / (2.0 * eps),
                (jp_lin[d][1] - jm_lin[d][1]) / (2.0 * eps),
                (jp_lin[d][2] - jm_lin[d][2]) / (2.0 * eps),
            ];
            assert!(
                max_abs_diff(&jd_ang_l[d], &fd_ang) <= 1.0e-7,
                "link {link_idx} dof {d} J_ang_dot mismatch: got {:?} vs fd {:?}",
                jd_ang_l[d],
                fd_ang
            );
            assert!(
                max_abs_diff(&jd_lin_l[d], &fd_lin) <= 1.0e-7,
                "link {link_idx} dof {d} J_lin_dot mismatch: got {:?} vs fd {:?}",
                jd_lin_l[d],
                fd_lin
            );
        }
    }

    // 2) Subtree CoM Jacobian (J_com) and O(nv) Centroidal Angular Momentum Matrix (H_G)
    //    verified for root (link 0), non-contiguous BFS interior subtree (link 1 = {1,3,4}),
    //    leaf (link 3), and disjoint tree (link 5)!
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let fk = forward_kinematics_into(&model, base, &qpos, &qvel, &mut art_ws).expect("fk");

    let subtrees: &[(usize, &[usize])] = &[
        (0, &[0, 1, 2, 3, 4]),
        (1, &[1, 3, 4]),
        (3, &[3]),
        (5, &[5]),
    ];
    for &(sub_root, members) in subtrees {
        com_subtree_com_jacobian_into(&ws, sub_root, &mut dummy_com).expect("jcom");
        com_subtree_angmom_matrix_into(&ws, sub_root, &mut dummy_ang).expect("angmom");

        // (a) J_com * qvel == subtree_momentum[sub_root].lin / subtree_mass[sub_root]
        let mut v_com_jac = [0.0; 3];
        let mut l_hg = [0.0; 3];
        for d in 0..nv {
            for c in 0..3 {
                v_com_jac[c] += dummy_com[d][c] * qvel[d];
                l_hg[c] += dummy_ang[d][c] * qvel[d];
            }
        }
        let m_sub = ws.subtree_mass()[sub_root];
        let p_ref = &ws.subtree_momentum()[sub_root][3..6];
        let v_com_ref = [p_ref[0] / m_sub, p_ref[1] / m_sub, p_ref[2] / m_sub];
        assert!(
            max_abs_diff(&v_com_jac, &v_com_ref) <= 1.0e-13,
            "subtree {sub_root} J_com*v mismatch: {:?} vs {:?}",
            v_com_jac,
            v_com_ref
        );

        // (b) J_com * qvel matches central FD of subtree_com[sub_root](q(±eps))!
        let c_p = ws_p.subtree_com()[sub_root];
        let c_m = ws_m.subtree_com()[sub_root];
        let v_com_fd = [
            (c_p.x - c_m.x) / (2.0 * eps),
            (c_p.y - c_m.y) / (2.0 * eps),
            (c_p.z - c_m.z) / (2.0 * eps),
        ];
        assert!(
            max_abs_diff(&v_com_jac, &v_com_fd) <= 1.0e-7,
            "subtree {sub_root} J_com*v FD mismatch: {:?} vs {:?}",
            v_com_jac,
            v_com_fd
        );

        // (c) H_G * qvel matches independent per-body sum of (I_b w_b + (r_b - c_sub) × m_b v_b)!
        let c_sub = ws.subtree_com()[sub_root];
        let mut l_direct = Vec3::new(0.0, 0.0, 0.0);
        for &b in members {
            let link = &model.links()[b];
            let inert = link.inertia();
            let rot = fk.world_from_link[b].rotation().matrix();
            let tw = fk.body_twist[b];
            let w_b = tw.angular;
            let v_com_b = tw.linear + w_b.cross(inert.center_of_mass());
            let v_com_w = rot.apply(v_com_b);
            let i_w_b = inert.inertia_com().apply(w_b);
            let l_spin_w = rot.apply(i_w_b);
            let r_b = fk.world_from_link[b]
                .transform_point(inert.center_of_mass())
                .expect("com_w");
            let dr = Vec3::new(r_b.x - c_sub.x, r_b.y - c_sub.y, r_b.z - c_sub.z);
            l_direct = l_direct + l_spin_w + dr.cross(v_com_w.scale(inert.mass()));
        }
        let l_direct_arr = [l_direct.x, l_direct.y, l_direct.z];
        assert!(
            max_abs_diff(&l_hg, &l_direct_arr) <= 1.0e-12,
            "subtree {sub_root} H_G*v mismatch: got {:?} vs direct {:?}",
            l_hg,
            l_direct_arr
        );
        // Columns belonging to the disjoint tree (dof 12) must be identically zero for subtrees 0/1/3!
        if sub_root != 5 {
            assert_eq!(dummy_com[12], [0.0; 3]);
            assert_eq!(dummy_ang[12], [0.0; 3]);
        } else {
            for d in 0..12 {
                assert_eq!(dummy_com[d], [0.0; 3]);
                assert_eq!(dummy_ang[d], [0.0; 3]);
            }
        }
    }

    // 3) com_apply_ft_into / com_apply_ft_local_into match J_p^T * [torque; force]
    //    AND accumulate (+=) cleanly over multiple forces without clearing prior values!
    let p_local = Vec3::new(0.05, -0.07, -0.14);
    let p_world = ws.xpos()[3] + ws.world_rot()[3].apply(p_local);
    let f_world = Vec3::new(12.0, -7.5, 19.0);
    let t_world = Vec3::new(-1.3, 2.4, -0.8);
    let mut j_ang = vec![[0.0; 3]; nv];
    let mut j_lin = vec![[0.0; 3]; nv];
    com_point_jacobian_world_into(&ws, 3, p_world, &mut j_ang, &mut j_lin).expect("jac");
    let mut qfrc_ref = vec![0.5; nv];
    for d in 0..nv {
        qfrc_ref[d] += j_lin[d][0] * f_world.x
            + j_lin[d][1] * f_world.y
            + j_lin[d][2] * f_world.z
            + j_ang[d][0] * t_world.x
            + j_ang[d][1] * t_world.y
            + j_ang[d][2] * t_world.z;
    }
    dummy_qfrc.fill(0.5);
    let touched_w = com_apply_ft_into(&ws, 3, f_world, t_world, p_world, &mut dummy_qfrc)
        .expect("apply_ft world");
    assert_eq!(touched_w, 10); // Free(6) + Ball(3) + Rev(1) = 10 ancestor DoFs
    assert!(max_abs_diff(&dummy_qfrc, &qfrc_ref) <= 1.0e-13);

    let mut qfrc_local = vec![0.5; nv];
    let touched_l = com_apply_ft_local_into(&ws, 3, f_world, t_world, p_local, &mut qfrc_local)
        .expect("apply_ft local");
    assert_eq!(touched_l, 10);
    assert!(max_abs_diff(&qfrc_local, &qfrc_ref) <= 1.0e-13);

    // 4) 0-ULP translation invariance at +1000 m world shift for local J_dot, J_com, H_G, and apply_ft_local!
    let mut qpos_far = qpos.clone();
    qpos_far[0] += 1000.0;
    qpos_far[1] -= 2500.0;
    qpos_far[2] += 500.0;
    let mut ws_far = ComFrameWorkspace::new(&model);
    com_pos_into(&model, base, &qpos_far, &mut ws_far).expect("pos far");
    com_vel_into(&model, base, &qvel, &mut ws_far).expect("vel far");
    com_crb_into(&mut ws_far).expect("crb far");

    let mut jd_ang_near = vec![[0.0; 3]; nv];
    let mut jd_lin_near = vec![[0.0; 3]; nv];
    let mut jd_ang_far = vec![[0.0; 3]; nv];
    let mut jd_lin_far = vec![[0.0; 3]; nv];
    com_point_jacobian_dot_local_into(&ws, 3, p_local, &mut jd_ang_near, &mut jd_lin_near)
        .expect("near jdot");
    com_point_jacobian_dot_local_into(&ws_far, 3, p_local, &mut jd_ang_far, &mut jd_lin_far)
        .expect("far jdot");
    assert_eq!(jd_ang_near, jd_ang_far, "0-ULP J_ang_dot translation invariance");
    assert_eq!(jd_lin_near, jd_lin_far, "0-ULP J_lin_dot translation invariance");

    let mut jcom_near = vec![[0.0; 3]; nv];
    let mut jcom_far = vec![[0.0; 3]; nv];
    let mut hg_near = vec![[0.0; 3]; nv];
    let mut hg_far = vec![[0.0; 3]; nv];
    com_subtree_com_jacobian_into(&ws, 1, &mut jcom_near).expect("jcom near");
    com_subtree_com_jacobian_into(&ws_far, 1, &mut jcom_far).expect("jcom far");
    com_subtree_angmom_matrix_into(&ws, 1, &mut hg_near).expect("hg near");
    com_subtree_angmom_matrix_into(&ws_far, 1, &mut hg_far).expect("hg far");
    assert_eq!(jcom_near, jcom_far, "0-ULP J_com translation invariance");
    assert_eq!(hg_near, hg_far, "0-ULP H_G translation invariance");

    let mut qfrc_near = vec![0.0; nv];
    let mut qfrc_far = vec![0.0; nv];
    com_apply_ft_local_into(&ws, 3, f_world, t_world, p_local, &mut qfrc_near).expect("ft near");
    com_apply_ft_local_into(&ws_far, 3, f_world, t_world, p_local, &mut qfrc_far).expect("ft far");
    assert_eq!(qfrc_near, qfrc_far, "0-ULP apply_ft_local translation invariance");

    // 5) Zero warm workspace reallocations across all 5 primitives.
    assert_eq!(ws.allocation_snapshot(), snap_before);
}

#[test]
fn euler_tour_subtree_com_and_angmom_deep_chain_oracle() {
    const N: usize = 64;
    let mut rng = Xorshift64(0x5eed_cafe_1234_5678);
    let mut links = Vec::with_capacity(N);
    for i in 0..N {
        let parent = i.checked_sub(1);
        let offset = if i == 0 {
            zero_vec3()
        } else {
            Vec3::new(0.18, 0.03 * ((i % 3) as f64 - 1.0), -0.02)
        };
        let axis = match i % 3 {
            0 => Vec3::new(0.0, 0.0, 1.0),
            1 => Vec3::new(0.0, 1.0, 0.0),
            _ => Vec3::new(1.0, 0.0, 0.0),
        };
        let mass = 0.7 + 0.05 * ((i % 5) as f64);
        let inertia = SpatialInertia::new(
            mass,
            Vec3::new(0.09, 0.01, -0.005),
            diag_mat3(0.004, 0.006, 0.007),
        )
        .expect("link inertia");
        links.push(Link::new(
            format!("link_{i}"),
            parent,
            Se3::from_parts(So3::identity(), offset).expect("joint pose"),
            JointModel::revolute(axis, None).expect("revolute"),
            inertia,
        ));
    }
    let model = ArticulatedModel::new(links).expect("64-link chain");
    let qpos: Vec<f64> = (0..N).map(|_| rng.uniform(-0.25, 0.25)).collect();
    let qvel: Vec<f64> = (0..N).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let base = BaseState::stationary(Se3::identity());

    let mut ws = ComFrameWorkspace::new(&model);
    let snap = ws.allocation_snapshot();
    com_pos_into(&model, base, &qpos, &mut ws).expect("pos");
    com_vel_into(&model, base, &qvel, &mut ws).expect("vel");
    com_crb_into(&mut ws).expect("crb");
    com_subtree_momentum_into(&mut ws).expect("momentum");

    let c_root = ws.subtree_com()[0];
    let mut jcom = vec![[0.0; 3]; N];
    let mut hg = vec![[0.0; 3]; N];
    for sub in [0, 1, 17, 45, 63] {
        assert_eq!(com_subtree_com_jacobian_into(&ws, sub, &mut jcom).expect("jcom"), N);
        assert_eq!(com_subtree_angmom_matrix_into(&ws, sub, &mut hg).expect("hg"), N);
        let mut v_jac = [0.0; 3];
        let mut l_jac = [0.0; 3];
        for d in 0..N {
            for k in 0..3 {
                v_jac[k] += jcom[d][k] * qvel[d];
                l_jac[k] += hg[d][k] * qvel[d];
            }
        }
        let mom = ws.subtree_momentum()[sub];
        let m_sub = ws.subtree_mass()[sub];
        let v_ref = [mom[3] / m_sub, mom[4] / m_sub, mom[5] / m_sub];
        let c_sub = ws.subtree_com()[sub];
        let shift = Vec3::new(c_sub.x - c_root.x, c_sub.y - c_root.y, c_sub.z - c_root.z);
        let p_lin = Vec3::new(mom[3], mom[4], mom[5]);
        let l_ref_v = Vec3::new(mom[0], mom[1], mom[2]) - shift.cross(p_lin);
        let l_ref = [l_ref_v.x, l_ref_v.y, l_ref_v.z];
        assert!(max_abs_diff(&v_jac, &v_ref) <= 1.0e-11, "sub={sub}: {v_jac:?} vs {v_ref:?}");
        assert!(max_abs_diff(&l_jac, &l_ref) <= 1.0e-11, "sub={sub}: {l_jac:?} vs {l_ref:?}");
    }
    assert_eq!(ws.allocation_snapshot(), snap);
}

#[test]
fn i3_i4_point_axis_dif_pair_object_vel_acc_and_solve_half_oracle() {
    // Two-tree articulated forest:
    // Tree 0: Free base (0) -> Ball torso (1) -> branch A: Revolute (2) -> Prismatic (3)
    //                                         -> branch B: Revolute (4) -> Ball (5)
    // Tree 1 (simple leaf): Revolute (6)
    let links = vec![
        Link::new(
            "root0",
            None,
            Se3::identity(),
            JointModel::free(),
            SpatialInertia::new(5.0, Vec3::new(0.02, -0.01, 0.03), diag_mat3(0.08, 0.09, 0.07))
                .unwrap(),
        ),
        Link::new(
            "torso",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 0.25)).unwrap(),
            JointModel::ball(),
            SpatialInertia::new(3.0, Vec3::new(0.0, 0.01, 0.12), diag_mat3(0.05, 0.06, 0.04))
                .unwrap(),
        ),
        Link::new(
            "arm_a1",
            Some(1),
            Se3::from_parts(So3::identity(), Vec3::new(0.2, 0.0, 0.15)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
            SpatialInertia::new(1.4, Vec3::new(0.15, 0.0, 0.0), diag_mat3(0.01, 0.02, 0.02))
                .unwrap(),
        ),
        Link::new(
            "arm_a2",
            Some(2),
            Se3::from_parts(So3::identity(), Vec3::new(0.3, 0.02, -0.01)).unwrap(),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).unwrap(),
            SpatialInertia::new(0.9, Vec3::new(0.08, -0.01, 0.02), diag_mat3(0.005, 0.007, 0.008))
                .unwrap(),
        ),
        Link::new(
            "arm_b1",
            Some(1),
            Se3::from_parts(So3::identity(), Vec3::new(-0.2, 0.05, 0.15)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            SpatialInertia::new(1.3, Vec3::new(-0.12, 0.02, 0.0), diag_mat3(0.012, 0.018, 0.02))
                .unwrap(),
        ),
        Link::new(
            "arm_b2",
            Some(4),
            Se3::from_parts(So3::identity(), Vec3::new(-0.25, 0.0, 0.04)).unwrap(),
            JointModel::ball(),
            SpatialInertia::new(0.8, Vec3::new(-0.05, 0.03, -0.02), diag_mat3(0.006, 0.007, 0.005))
                .unwrap(),
        ),
        // Second independent tree: simple leaf revolute body (exercises simple-DoF run in solve_half).
        Link::new(
            "simple_leaf",
            None,
            Se3::from_parts(So3::identity(), Vec3::new(1.5, -0.4, 0.0)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            SpatialInertia::new(2.0, zero_vec3(), diag_mat3(0.04, 0.05, 0.06)).unwrap(),
        ),
    ];
    let model = ArticulatedModel::new(links).expect("forest");
    let nv = model.dof_count(); // 6 + 3 + 1 + 1 + 1 + 3 + 1 = 16
    assert_eq!(nv, 16);

    let q_root = unit_quat_raw(0.9, 0.2, -0.3, 0.25);
    let q_torso = unit_quat_raw(0.85, -0.25, 0.35, -0.3);
    let q_b2 = unit_quat_raw(0.8, 0.35, 0.2, -0.45);
    let qpos = vec![
        0.4, -0.7, 1.1, q_root[0], q_root[1], q_root[2], q_root[3], // Free(7)
        q_torso[0], q_torso[1], q_torso[2], q_torso[3], // Ball(4)
        0.55, // Rev(1)
        0.18, // Pris(1)
        -0.42, // Rev(1)
        q_b2[0], q_b2[1], q_b2[2], q_b2[3], // Ball(4)
        0.73, // Simple leaf Rev(1)
    ];
    let qvel = vec![
        0.6, -0.4, 0.25, 0.3, -0.5, 0.4, // Free(6)
        -0.35, 0.2, 0.45, // Ball(3)
        0.8, // Rev(1)
        -0.3, // Pris(1)
        0.65, // Rev(1)
        -0.25, 0.4, -0.5, // Ball(3)
        1.1, // Leaf(1)
    ];
    let qacc = vec![
        -0.8, 1.2, -0.4, 0.5, -0.7, 0.9, // Free(6)
        0.4, -0.6, 0.3, // Ball(3)
        -1.5, // Rev(1)
        0.9, // Pris(1)
        -0.7, // Rev(1)
        0.6, -0.8, 1.1, // Ball(3)
        -2.2, // Leaf(1)
    ];
    let gravity = Vec3::new(0.15, -0.25, -9.81);
    let base = BaseState::stationary(Se3::identity());

    let mut ws = ComFrameWorkspace::new(&model);
    let pat = default_tree_sparsity(&model).expect("pattern");
    let mut mass = TreeSparseMatrix::new(&pat);
    let mut fac = SimpleAwareLdltFactor::new(&pat);
    let snap_ws = ws.allocation_snapshot();
    let snap_fac = fac.allocation_snapshot();

    com_pos_into(&model, base, &qpos, &mut ws).expect("pos");
    com_vel_into(&model, base, &qvel, &mut ws).expect("vel");
    com_crba_into(&model, &pat, &mut ws, &mut mass).expect("crba");
    fac.factor_into(&mass, ws.classification()).expect("factor");

    // 1) `com_jac_point_axis_{local,world}_into` vs central FD of `R(q) * axis_local`.
    let ee = 5;
    let p_loc = Vec3::new(0.07, -0.05, 0.09);
    let axis_loc = Vec3::new(0.3, -0.4, 0.8660254037844386);
    let p_world = ws.xpos()[ee] + ws.world_rot()[ee].apply(p_loc);
    let axis_world = ws.world_rot()[ee].apply(axis_loc);
    let mut jp_l = vec![[0.0; 3]; nv];
    let mut ja_l = vec![[0.0; 3]; nv];
    let mut jp_w = vec![[0.0; 3]; nv];
    let mut ja_w = vec![[0.0; 3]; nv];
    assert_eq!(
        com_jac_point_axis_local_into(&ws, ee, p_loc, axis_loc, Some(&mut jp_l), Some(&mut ja_l))
            .unwrap(),
        13 // Free(6) + Ball(3) + Rev(1) + Ball(3)
    );
    assert_eq!(
        com_jac_point_axis_world_into(
            &ws,
            ee,
            p_world,
            axis_world,
            Some(&mut jp_w),
            Some(&mut ja_w),
        )
        .unwrap(),
        13
    );
    for d in 0..nv {
        assert!(max_abs_diff(&jp_l[d], &jp_w[d]) <= 1.0e-13);
        assert!(max_abs_diff(&ja_l[d], &ja_w[d]) <= 1.0e-13);
    }
    let eps = 1.0e-6;
    let mut ws_fd = ComFrameWorkspace::new(&model);
    let mut q_p = vec![0.0; qpos.len()];
    let mut q_m = vec![0.0; qpos.len()];
    let mut dv = vec![0.0; nv];
    for d in 0..nv {
        dv.fill(0.0);
        dv[d] = 1.0;
        integrate_pos_into(&model, &qpos, &dv, eps, &mut q_p).unwrap();
        integrate_pos_into(&model, &qpos, &dv, -eps, &mut q_m).unwrap();
        com_pos_into(&model, base, &q_p, &mut ws_fd).unwrap();
        let pt_p = ws_fd.xpos()[ee] + ws_fd.world_rot()[ee].apply(p_loc);
        let ax_p = ws_fd.world_rot()[ee].apply(axis_loc);
        com_pos_into(&model, base, &q_m, &mut ws_fd).unwrap();
        let pt_m = ws_fd.xpos()[ee] + ws_fd.world_rot()[ee].apply(p_loc);
        let ax_m = ws_fd.world_rot()[ee].apply(axis_loc);
        let fd_pt = [
            (pt_p.x - pt_m.x) / (2.0 * eps),
            (pt_p.y - pt_m.y) / (2.0 * eps),
            (pt_p.z - pt_m.z) / (2.0 * eps),
        ];
        let fd_ax = [
            (ax_p.x - ax_m.x) / (2.0 * eps),
            (ax_p.y - ax_m.y) / (2.0 * eps),
            (ax_p.z - ax_m.z) / (2.0 * eps),
        ];
        assert!(max_abs_diff(&jp_l[d], &fd_pt) <= 1.0e-8, "d={d} jp");
        assert!(max_abs_diff(&ja_l[d], &fd_ax) <= 1.0e-8, "d={d} ja");
    }

    // 2) `com_jac_dif_pair_{local,world}_into` vs explicit `J_b - J_a` across:
    //    (a) distinct branches sharing LCA (link 3 vs link 5), distinct points & shared point,
    //    (b) same link (3 vs 3), (c) disjoint trees (3 vs 6), (d) world vs link (None vs 5).
    let pa_loc = Vec3::new(0.05, 0.04, -0.02);
    let pb_loc = Vec3::new(-0.03, 0.06, 0.08);
    let pa_w = ws.xpos()[3] + ws.world_rot()[3].apply(pa_loc);
    let pb_w = ws.xpos()[5] + ws.world_rot()[5].apply(pb_loc);
    let mut ja_a = vec![[0.0; 3]; nv];
    let mut jl_a = vec![[0.0; 3]; nv];
    let mut ja_b = vec![[0.0; 3]; nv];
    let mut jl_b = vec![[0.0; 3]; nv];
    com_point_jacobian_local_into(&ws, 3, pa_loc, &mut ja_a, &mut jl_a).unwrap();
    com_point_jacobian_local_into(&ws, 5, pb_loc, &mut ja_b, &mut jl_b).unwrap();

    let mut dif_ang = vec![[0.0; 3]; nv];
    let mut dif_lin = vec![[0.0; 3]; nv];
    com_jac_dif_pair_local_into(
        &ws,
        Some(3),
        pa_loc,
        Some(5),
        pb_loc,
        Some(&mut dif_ang),
        Some(&mut dif_lin),
    )
    .unwrap();
    for d in 0..nv {
        let ref_ang = [
            ja_b[d][0] - ja_a[d][0],
            ja_b[d][1] - ja_a[d][1],
            ja_b[d][2] - ja_a[d][2],
        ];
        let ref_lin = [
            jl_b[d][0] - jl_a[d][0],
            jl_b[d][1] - jl_a[d][1],
            jl_b[d][2] - jl_a[d][2],
        ];
        assert!(max_abs_diff(&dif_ang[d], &ref_ang) <= 1.0e-14, "d={d} ang");
        assert!(max_abs_diff(&dif_lin[d], &ref_lin) <= 1.0e-13, "d={d} lin");
    }
    // Common ancestors (DoFs 0..9: Free + torso Ball) have EXACT zero angular column!
    for d in 0..9 {
        assert_eq!(dif_ang[d], [0.0; 3], "exact zero ang on common ancestor {d}");
    }

    // Shared world point between branch A (link 3) and branch B (link 5): LCA skips DoFs 0..9 completely!
    let shared_pt = Vec3::new(0.25, -0.5, 1.3);
    let touched_shared = com_jac_dif_pair_world_into(
        &ws,
        Some(3),
        shared_pt,
        Some(5),
        shared_pt,
        Some(&mut dif_ang),
        Some(&mut dif_lin),
    )
    .unwrap();
    assert_eq!(touched_shared, 6); // arm_a1(1)+arm_a2(1) + arm_b1(1)+arm_b2(3) = 6 (skipped 9 common DoFs!)
    for d in 0..9 {
        assert_eq!(dif_ang[d], [0.0; 3]);
        assert_eq!(dif_lin[d], [0.0; 3]);
    }
    com_point_jacobian_world_into(&ws, 3, shared_pt, &mut ja_a, &mut jl_a).unwrap();
    com_point_jacobian_world_into(&ws, 5, shared_pt, &mut ja_b, &mut jl_b).unwrap();
    for d in 0..nv {
        let ref_lin = [
            jl_b[d][0] - jl_a[d][0],
            jl_b[d][1] - jl_a[d][1],
            jl_b[d][2] - jl_a[d][2],
        ];
        assert!(max_abs_diff(&dif_lin[d], &ref_lin) <= 1.0e-13);
    }

    // Disjoint trees (link 3 vs link 6) and world vs link (None vs 5).
    com_jac_dif_pair_world_into(
        &ws,
        Some(3),
        pa_w,
        Some(6),
        ws.xpos()[6],
        Some(&mut dif_ang),
        Some(&mut dif_lin),
    )
    .unwrap();
    com_point_jacobian_world_into(&ws, 3, pa_w, &mut ja_a, &mut jl_a).unwrap();
    com_point_jacobian_world_into(&ws, 6, ws.xpos()[6], &mut ja_b, &mut jl_b).unwrap();
    for d in 0..nv {
        let ref_ang = [
            ja_b[d][0] - ja_a[d][0],
            ja_b[d][1] - ja_a[d][1],
            ja_b[d][2] - ja_a[d][2],
        ];
        let ref_lin = [
            jl_b[d][0] - jl_a[d][0],
            jl_b[d][1] - jl_a[d][1],
            jl_b[d][2] - jl_a[d][2],
        ];
        assert!(max_abs_diff(&dif_ang[d], &ref_ang) <= 1.0e-13);
        assert!(max_abs_diff(&dif_lin[d], &ref_lin) <= 1.0e-13);
    }
    com_jac_dif_pair_world_into(
        &ws,
        None,
        zero_vec3(),
        Some(5),
        pb_w,
        Some(&mut dif_ang),
        Some(&mut dif_lin),
    )
    .unwrap();
    com_point_jacobian_world_into(&ws, 5, pb_w, &mut ja_b, &mut jl_b).unwrap();
    for d in 0..nv {
        assert!(max_abs_diff(&dif_ang[d], &ja_b[d]) <= 1.0e-14);
        assert!(max_abs_diff(&dif_lin[d], &jl_b[d]) <= 1.0e-14);
    }

    // 3) `com_object_velocity_into` & `com_object_acceleration_into` (world + local, kinematic + IMU proper).
    // Calling before `com_acc_into` must refuse cleanly.
    assert!(matches!(
        com_object_acceleration_into(&ws, ee, p_loc, None, false, true),
        Err(ComFrameError::PrerequisiteNotComputed { .. })
    ));
    com_acc_into(&model, base, &qvel, &qacc, gravity, &mut ws).expect("acc");

    let r_site = So3::exp(fs_ga::So3Tangent::new(Vec3::new(0.2, -0.3, 0.4)))
        .unwrap()
        .matrix();
    let r_site_world = ws.world_rot()[ee].compose(r_site);

    let obj_vel_w = com_object_velocity_into(&ws, ee, p_loc, Some(r_site), false).unwrap();
    let obj_vel_l = com_object_velocity_into(&ws, ee, p_loc, Some(r_site), true).unwrap();
    let obj_acc_kin_w =
        com_object_acceleration_into(&ws, ee, p_loc, Some(r_site), false, false).unwrap();
    let obj_acc_imu_w =
        com_object_acceleration_into(&ws, ee, p_loc, Some(r_site), false, true).unwrap();
    let obj_acc_imu_l =
        com_object_acceleration_into(&ws, ee, p_loc, Some(r_site), true, true).unwrap();

    // Oracle: `v = J * qvel`, `a_kin = J * qacc + J_dot * qvel`, `a_imu = a_kin - gravity`.
    let mut j_ang = vec![[0.0; 3]; nv];
    let mut j_lin = vec![[0.0; 3]; nv];
    let mut jd_ang = vec![[0.0; 3]; nv];
    let mut jd_lin = vec![[0.0; 3]; nv];
    com_point_jacobian_local_into(&ws, ee, p_loc, &mut j_ang, &mut j_lin).unwrap();
    com_point_jacobian_dot_local_into(&ws, ee, p_loc, &mut jd_ang, &mut jd_lin).unwrap();
    let mut w_ref = [0.0; 3];
    let mut v_ref = [0.0; 3];
    let mut alpha_ref = [0.0; 3];
    let mut a_kin_ref = [0.0; 3];
    for d in 0..nv {
        for c in 0..3 {
            w_ref[c] += j_ang[d][c] * qvel[d];
            v_ref[c] += j_lin[d][c] * qvel[d];
            alpha_ref[c] += j_ang[d][c] * qacc[d] + jd_ang[d][c] * qvel[d];
            a_kin_ref[c] += j_lin[d][c] * qacc[d] + jd_lin[d][c] * qvel[d];
        }
    }
    let a_imu_ref = [
        a_kin_ref[0] - gravity.x,
        a_kin_ref[1] - gravity.y,
        a_kin_ref[2] - gravity.z,
    ];
    assert!(max_abs_diff(&obj_vel_w[0..3], &w_ref) <= 1.0e-13);
    assert!(max_abs_diff(&obj_vel_w[3..6], &v_ref) <= 1.0e-13);
    assert!(max_abs_diff(&obj_acc_kin_w[0..3], &alpha_ref) <= 1.0e-12);
    assert!(max_abs_diff(&obj_acc_kin_w[3..6], &a_kin_ref) <= 1.0e-12);
    assert!(max_abs_diff(&obj_acc_imu_w[3..6], &a_imu_ref) <= 1.0e-12);

    // Local frame matches R_site_world^T * world.
    let w_loc_ref = r_site_world
        .transpose()
        .apply(Vec3::new(w_ref[0], w_ref[1], w_ref[2]));
    let v_loc_ref = r_site_world
        .transpose()
        .apply(Vec3::new(v_ref[0], v_ref[1], v_ref[2]));
    let alpha_loc_ref = r_site_world
        .transpose()
        .apply(Vec3::new(alpha_ref[0], alpha_ref[1], alpha_ref[2]));
    let a_imu_loc_ref = r_site_world
        .transpose()
        .apply(Vec3::new(a_imu_ref[0], a_imu_ref[1], a_imu_ref[2]));
    assert!(max_abs_diff(&obj_vel_l[0..3], &[w_loc_ref.x, w_loc_ref.y, w_loc_ref.z]) <= 1.0e-13);
    assert!(max_abs_diff(&obj_vel_l[3..6], &[v_loc_ref.x, v_loc_ref.y, v_loc_ref.z]) <= 1.0e-13);
    assert!(
        max_abs_diff(
            &obj_acc_imu_l[0..3],
            &[alpha_loc_ref.x, alpha_loc_ref.y, alpha_loc_ref.z]
        ) <= 1.0e-12
    );
    assert!(
        max_abs_diff(
            &obj_acc_imu_l[3..6],
            &[a_imu_loc_ref.x, a_imu_loc_ref.y, a_imu_loc_ref.z]
        ) <= 1.0e-12
    );

    // 4) `SimpleAwareLdltFactor::solve_half_into`: `Y * Y^T == J * M^{-1} * J^T` across complex + simple DoFs!
    // Build 3×nv linear Jacobian rows (plus include simple leaf column so simple-DoF run is exercised).
    let mut rows = vec![vec![0.0; nv]; 4];
    for d in 0..nv {
        for c in 0..3 {
            rows[c][d] = j_lin[d][c];
        }
    }
    rows[3][15] = 2.5; // simple leaf DoF 15
    rows[3][2] = -0.7; // coupled tree 0 DoF
    let mut half_rows = vec![vec![0.0; nv]; 4];
    let mut full_sol = vec![0.0; nv];
    for r in 0..4 {
        fac.solve_half_into(&rows[r], ws.classification(), &mut half_rows[r])
            .expect("solve_half");
    }
    for r in 0..4 {
        fac.solve_into(&rows[r], ws.classification(), &mut full_sol)
            .expect("solve_full");
        for c in 0..4 {
            let yy: f64 = half_rows[r]
                .iter()
                .zip(&half_rows[c])
                .map(|(a, b)| a * b)
                .sum();
            let jmj: f64 = rows[c].iter().zip(&full_sol).map(|(a, b)| a * b).sum();
            assert!(
                (yy - jmj).abs() <= 1.0e-12 * (1.0 + jmj.abs()),
                "Delassus ({r},{c}): Y*Y^T={yy} vs J*M^-1*J^T={jmj}"
            );
        }
    }

    // 5) 0-ULP translation invariance at (+1000, -2500, +500) m and zero warm heap allocations!
    let mut qpos_far = qpos.clone();
    qpos_far[0] += 1000.0;
    qpos_far[1] -= 2500.0;
    qpos_far[2] += 500.0;
    let mut ws_far = ComFrameWorkspace::new(&model);
    com_pos_into(&model, base, &qpos_far, &mut ws_far).unwrap();
    com_vel_into(&model, base, &qvel, &mut ws_far).unwrap();
    com_acc_into(&model, base, &qvel, &qacc, gravity, &mut ws_far).unwrap();

    let mut jp_far = vec![[0.0; 3]; nv];
    let mut ja_far = vec![[0.0; 3]; nv];
    com_jac_point_axis_local_into(&ws_far, ee, p_loc, axis_loc, Some(&mut jp_far), Some(&mut ja_far))
        .unwrap();
    assert_eq!(jp_l, jp_far, "0-ULP jac_point_axis point invariance");
    assert_eq!(ja_l, ja_far, "0-ULP jac_point_axis axis invariance");

    let mut dif_ang_near = vec![[0.0; 3]; nv];
    let mut dif_lin_near = vec![[0.0; 3]; nv];
    let mut dif_ang_far = vec![[0.0; 3]; nv];
    let mut dif_lin_far = vec![[0.0; 3]; nv];
    com_jac_dif_pair_local_into(
        &ws,
        Some(3),
        pa_loc,
        Some(5),
        pb_loc,
        Some(&mut dif_ang_near),
        Some(&mut dif_lin_near),
    )
    .unwrap();
    com_jac_dif_pair_local_into(
        &ws_far,
        Some(3),
        pa_loc,
        Some(5),
        pb_loc,
        Some(&mut dif_ang_far),
        Some(&mut dif_lin_far),
    )
    .unwrap();
    assert_eq!(dif_ang_near, dif_ang_far, "0-ULP jac_dif_pair ang invariance");
    assert_eq!(dif_lin_near, dif_lin_far, "0-ULP jac_dif_pair lin invariance");

    assert_eq!(
        com_object_velocity_into(&ws, ee, p_loc, Some(r_site), true).unwrap(),
        com_object_velocity_into(&ws_far, ee, p_loc, Some(r_site), true).unwrap(),
        "0-ULP object_velocity invariance"
    );
    assert_eq!(
        com_object_acceleration_into(&ws, ee, p_loc, Some(r_site), true, true).unwrap(),
        com_object_acceleration_into(&ws_far, ee, p_loc, Some(r_site), true, true).unwrap(),
        "0-ULP object_acceleration invariance"
    );

    assert_eq!(ws.allocation_snapshot(), snap_ws);
    assert_eq!(fac.allocation_snapshot(), snap_fac);
}

#[test]
fn invweight0_diagexact_full_m_and_normalize_qpos_match_dense_inverse() {
    use fs_mbd::articulated::com_frame::{
        compute_invweight0, exact_delassus_diag_into, normalize_qpos_quats_into,
    };

    // Build a 3-link floating-base + revolute + ball chain.
    let links = vec![
        Link::new(
            "base".to_string(),
            None,
            Se3::identity(),
            JointModel::free(),
            SpatialInertia::new(
                4.0,
                Vec3::new(0.05, -0.02, 0.01),
                diag_mat3(0.25, 0.30, 0.40),
            )
            .unwrap(),
        ),
        Link::new(
            "arm".to_string(),
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.3, 0.0, 0.0)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            SpatialInertia::new(
                1.5,
                Vec3::new(0.15, 0.0, 0.0),
                diag_mat3(0.02, 0.05, 0.06),
            )
            .unwrap(),
        ),
        Link::new(
            "wrist".to_string(),
            Some(1),
            Se3::from_parts(So3::identity(), Vec3::new(0.35, 0.0, 0.0)).unwrap(),
            JointModel::ball(),
            SpatialInertia::new(
                0.8,
                Vec3::new(0.05, 0.02, 0.0),
                diag_mat3(0.01, 0.012, 0.015),
            )
            .unwrap(),
        ),
    ];
    let model = ArticulatedModel::new(links).expect("model");
    let nv = model.dof_count();
    assert_eq!(nv, 10);

    // Perturb Free and Ball quaternions away from unit norm, then normalize in place.
    let mut qpos = vec![
        0.5, -0.3, 1.2, // free pos
        2.0, 0.2, -0.4, 0.1, // unnormalized free quat
        0.35, // revolute angle
        0.0, 1.5, 0.5, -0.5, // unnormalized ball quat
    ];
    normalize_qpos_quats_into(&model, &mut qpos).expect("normalize quats");
    let q_free_n2 = qpos[3] * qpos[3] + qpos[4] * qpos[4] + qpos[5] * qpos[5] + qpos[6] * qpos[6];
    let q_ball_n2 = qpos[8] * qpos[8] + qpos[9] * qpos[9] + qpos[10] * qpos[10] + qpos[11] * qpos[11];
    assert!((q_free_n2 - 1.0).abs() < 1e-14);
    assert!((q_ball_n2 - 1.0).abs() < 1e-14);

    // Compute InvWeight0 and verify against explicit dense M * x = J^T solves.
    let base = BaseState::stationary(Se3::identity());
    let iw0 = compute_invweight0(&model, base, &qpos).expect("invweight0");
    assert_eq!(iw0.body_invweight0.len(), 3);
    assert_eq!(iw0.dof_invweight0.len(), nv);

    let pattern = default_tree_sparsity(&model).unwrap();
    let mut ws = ComFrameWorkspace::new(&model);
    let mut mass = TreeSparseMatrix::new(&pattern);
    let mut fac = SimpleAwareLdltFactor::new(&pattern);
    com_pos_into(&model, base, &qpos, &mut ws).unwrap();
    com_crba_into(&model, &pattern, &mut ws, &mut mass).unwrap();
    fac.factor_into(&mass, ws.classification()).unwrap();

    // Verify TreeSparseMatrix::full_m_into & add_scaled_into.
    let mut dense_m = vec![0.0; nv * nv];
    mass.full_m_into(&mut dense_m).unwrap();
    for i in 0..nv {
        for j in 0..nv {
            assert!((dense_m[i * nv + j] - mass.entry(i, j)).abs() < 1e-15);
            assert!((dense_m[i * nv + j] - dense_m[j * nv + i]).abs() < 1e-15);
        }
    }
    let mut mass2 = TreeSparseMatrix::new(&pattern);
    mass2.values_mut().copy_from_slice(mass.values());
    mass2.add_scaled_into(&mass, 0.5).unwrap();
    for i in 0..nv {
        for j in 0..nv {
            assert!((mass2.entry(i, j) - 1.5 * mass.entry(i, j)).abs() < 1e-14);
        }
    }

    // Verify dof_invweight0[i] == (M^{-1})_{i,i} via direct factor.solve_into.
    let mut rhs = vec![0.0; nv];
    let mut sol = vec![0.0; nv];
    for i in 0..nv {
        rhs.fill(0.0);
        rhs[i] = 1.0;
        fac.solve_into(&rhs, ws.classification(), &mut sol).unwrap();
        assert!(
            (iw0.dof_invweight0[i] - sol[i]).abs() < 1e-12,
            "dof_invweight0[{i}] mismatch: {} vs {}",
            iw0.dof_invweight0[i],
            sol[i]
        );
    }

    // Verify exact_delassus_diag_into == J_r * M^{-1} * J_r^T on 4 multi-link rows,
    // and check body_invweight0[2] matches trace(J_lin M^{-1} J_lin^T) / 3!
    let mut jac_ang = vec![[0.0; 3]; nv];
    let mut jac_lin = vec![[0.0; 3]; nv];
    com_point_jacobian_world_into(&ws, 2, ws.xipos()[2], &mut jac_ang, &mut jac_lin).unwrap();
    let mut j_rows = vec![0.0; 6 * nv];
    for axis in 0..3 {
        for d in 0..nv {
            j_rows[axis * nv + d] = jac_lin[d][axis];
            j_rows[(3 + axis) * nv + d] = jac_ang[d][axis];
        }
    }
    let mut half_scratch = vec![0.0; nv];
    let mut diag_exact = vec![0.0; 6];
    exact_delassus_diag_into(
        &fac,
        ws.classification(),
        &j_rows,
        6,
        &mut half_scratch,
        &mut diag_exact,
    )
    .unwrap();

    for r in 0..6 {
        let row = &j_rows[(r * nv)..((r + 1) * nv)];
        fac.solve_into(row, ws.classification(), &mut sol).unwrap();
        let ref_diag: f64 = row.iter().zip(&sol).map(|(a, b)| a * b).sum();
        assert!(
            (diag_exact[r] - ref_diag).abs() < 1e-12,
            "diagexact[{r}] mismatch: {} vs {ref_diag}",
            diag_exact[r]
        );
    }
    let mean_lin = (diag_exact[0] + diag_exact[1] + diag_exact[2]) / 3.0;
    let mean_ang = (diag_exact[3] + diag_exact[4] + diag_exact[5]) / 3.0;
    assert!((iw0.body_invweight0[2][0] - mean_lin).abs() < 1e-12);
    assert!((iw0.body_invweight0[2][1] - mean_ang).abs() < 1e-12);
    assert!(iw0.body_effective_mass(2).unwrap() > 0.0);
    assert!(iw0.body_effective_rotational_inertia(2).unwrap() > 0.0);
    assert_eq!(iw0.contact_diag_approx(Some(2), None), iw0.body_invweight0[2]);
}

#[test]
fn j4_sparse_constraint_ar_matches_dense_delassus_supernodes_and_zero_alloc() {
    use fs_mbd::articulated::com_frame::{SparseConstraintAr, exact_delassus_diag_into};

    // Two disjoint articulated subtrees so efc_AR is genuinely block-sparse:
    //   Tree A: 2-link arm (links 0, 1) with a 6-row weld on link 1
    //   Tree B: independent 1-link arm (link 2) with a 3-row contact on link 2
    //   plus a 1-row scalar joint-limit on link 0 (coupled with Tree A, disjoint from Tree B).
    let model = ArticulatedModel::new(vec![
        Link::new(
            "arm_base".to_string(),
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            SpatialInertia::new(
                1.2,
                Vec3::new(0.15, 0.0, 0.0),
                diag_mat3(0.02, 0.04, 0.05),
            )
            .unwrap(),
        ),
        Link::new(
            "arm_tip".to_string(),
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.35, 0.0, 0.0)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
            SpatialInertia::new(
                0.9,
                Vec3::new(0.12, 0.03, 0.0),
                diag_mat3(0.015, 0.025, 0.03),
            )
            .unwrap(),
        ),
        Link::new(
            "ball_link".to_string(),
            None,
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 1.0, 0.0)).unwrap(),
            JointModel::ball(),
            SpatialInertia::new(
                0.7,
                Vec3::new(0.0, 0.0, 0.10),
                diag_mat3(0.01, 0.012, 0.008),
            )
            .unwrap(),
        ),
    ])
    .expect("two-tree articulated model");

    let nv = model.dof_count();
    assert_eq!(nv, 5);
    let half = 0.25_f64;
    let qpos = vec![0.4, -0.3, half.cos(), half.sin(), 0.0, 0.0];

    let pattern = default_tree_sparsity(&model).expect("tree sparsity");
    let mut ws = ComFrameWorkspace::new(&model);
    let mut mass = TreeSparseMatrix::new(&pattern);
    com_pos_into(&model, BaseState::stationary(Se3::identity()), &qpos, &mut ws).unwrap();
    com_crba_into(&model, &pattern, &mut ws, &mut mass).unwrap();

    let mut simple_fac = SimpleAwareLdltFactor::new(&pattern);
    simple_fac.factor_into(&mass, ws.classification()).unwrap();
    let mut tree_fac = TreeSparseFactor::new(&pattern);
    tree_fac.factor_into(&mass).unwrap();

    // Build 10 constraint rows:
    //   [0..6]: 6-row spatial weld on link 1 (Tree A)
    //   [6..9]: 3-row point contact on link 2 (Tree B — structurally disjoint from Tree A!)
    //   [9..10]: 1-row scalar joint limit on dof 0 (Tree A)
    let nrows = 10usize;
    let mut jac_rows = vec![0.0_f64; nrows * nv];
    let mut jac_ang = vec![[0.0; 3]; nv];
    let mut jac_lin = vec![[0.0; 3]; nv];

    com_point_jacobian_world_into(&ws, 1, ws.xipos()[1], &mut jac_ang, &mut jac_lin).unwrap();
    for axis in 0..3 {
        for d in 0..nv {
            jac_rows[axis * nv + d] = jac_lin[d][axis];
            jac_rows[(3 + axis) * nv + d] = jac_ang[d][axis];
        }
    }
    com_point_jacobian_world_into(&ws, 2, ws.xipos()[2], &mut jac_ang, &mut jac_lin).unwrap();
    for axis in 0..3 {
        for d in 0..nv {
            jac_rows[(6 + axis) * nv + d] = jac_lin[d][axis];
        }
    }
    jac_rows[9 * nv] = 1.0;

    let diag_r = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10];

    // 1. Symbolic analysis with group_sizes fuses the 6-row weld and 3-row contact into supernodes!
    let mut sparse_ar = SparseConstraintAr::analyze_and_numeric(
        &simple_fac,
        ws.classification(),
        &jac_rows,
        nrows,
        Some(&[6, 3, 1]),
        Some(&diag_r),
    )
    .expect("analyze_and_numeric");

    assert_eq!(sparse_ar.supernodes().len(), 3);
    assert_eq!(sparse_ar.supernodes()[0].width, 6);
    assert_eq!(sparse_ar.supernodes()[1].width, 3);
    assert_eq!(sparse_ar.supernodes()[2].width, 1);
    // Disjoint trees: Tree A (7 rows) × Tree B (3 rows) cross-entries are structurally absent!
    assert_eq!(sparse_ar.ar_nnz(), 7 * 7 + 3 * 3);

    // 2. Compare against dense reference H = J M^{-1} J^T + diag(R) and check bitwise symmetry!
    let mut sol = vec![0.0; nv];
    let mut dense_ref = vec![0.0; nrows * nrows];
    for c in 0..nrows {
        let jc = &jac_rows[c * nv..(c + 1) * nv];
        simple_fac.solve_into(jc, ws.classification(), &mut sol).unwrap();
        for r in 0..nrows {
            let jr = &jac_rows[r * nv..(r + 1) * nv];
            let mut dot = 0.0;
            for d in 0..nv {
                dot += jr[d] * sol[d];
            }
            if r == c {
                dot += diag_r[r];
            }
            dense_ref[r * nrows + c] = dot;
        }
    }
    let sparse_dense = sparse_ar.to_dense();
    for r in 0..nrows {
        for c in 0..nrows {
            let a = sparse_dense[r * nrows + c];
            let b = sparse_dense[c * nrows + r];
            assert_eq!(a.to_bits(), b.to_bits(), "efc_AR[{r},{c}] must be bitwise symmetric");
            let diff = (a - dense_ref[r * nrows + c]).abs();
            assert!(
                diff < 1.0e-13,
                "efc_AR[{r},{c}] mismatch: sparse={a}, dense={}, diff={diff:.3e}",
                dense_ref[r * nrows + c]
            );
        }
    }

    // 3. Verify diag_into matches exact_delassus_diag_into + diag_r AND matvec_into matches dense!
    let mut half_scratch = vec![0.0; nv];
    let mut diag_exact = vec![0.0; nrows];
    exact_delassus_diag_into(
        &simple_fac,
        ws.classification(),
        &jac_rows,
        nrows,
        &mut half_scratch,
        &mut diag_exact,
    )
    .unwrap();
    let mut ar_diag = vec![0.0; nrows];
    sparse_ar.diag_into(&mut ar_diag).unwrap();
    for r in 0..nrows {
        assert!((ar_diag[r] - (diag_exact[r] + diag_r[r])).abs() < 1.0e-13);
    }

    let x = [0.5, -1.2, 0.3, 0.8, -0.4, 1.1, -0.7, 0.2, 0.9, -0.6];
    let mut y_sparse = vec![0.0; nrows];
    sparse_ar.matvec_into(&x, &mut y_sparse).unwrap();
    for r in 0..nrows {
        let y_ref: f64 = (0..nrows).map(|c| dense_ref[r * nrows + c] * x[c]).sum();
        assert!((y_sparse[r] - y_ref).abs() < 1.0e-13);
    }

    // 4. Warm numeric refill with TreeSparseFactor matches SimpleAwareLdltFactor & allocates ZERO bytes!
    let caps_before = sparse_ar.workspace_capacities();
    let vals_simple = sparse_ar.values().to_vec();
    sparse_ar
        .numeric_with_tree_factor_into(&tree_fac, &jac_rows, Some(&diag_r))
        .expect("tree factor refill");
    assert_eq!(sparse_ar.workspace_capacities(), caps_before);
    for (a, b) in sparse_ar.values().iter().zip(vals_simple.iter()) {
        assert!((a - b).abs() < 1.0e-13);
    }
}
