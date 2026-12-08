//! Gauntlet G1 mass-reconciliation test for `unitree_g1_29dof_welded()` vs
//! `unitree_g1_29dof()` against pinned `g1_29dof_mode_11.urdf`
//! (`git_blob_sha1 = ed990a66e6edc15cc398fdbf5be67b1f72e1e8ee`).

use fs_ga::{Mat3, Se3, Vec3, Wrench};
use fs_mbd::articulated::{BaseState, forward_dynamics, forward_kinematics};
use fs_mbd::robot_models::{
    G1_MODEL_ACTUATORS, RobotModelId, g1_welded_attachments, unitree_g1_29dof,
    unitree_g1_29dof_welded,
};

fn origin_inertia(mass: f64, com: Vec3, i_com: Mat3) -> Mat3 {
    let c2 = com.dot(com);
    let shift = [
        c2 - com.x * com.x,
        -com.x * com.y,
        -com.x * com.z,
        -com.x * com.y,
        c2 - com.y * com.y,
        -com.y * com.z,
        -com.x * com.z,
        -com.y * com.z,
        c2 - com.z * com.z,
    ];
    let mut out = Mat3::zero();
    for k in 0..9 {
        out.m[k] = i_com.m[k] + mass * shift[k];
    }
    out
}

#[test]
fn g1_welded_reconciles_exact_upstream_mass_and_parallel_axis_inertia() {
    let base = unitree_g1_29dof().expect("base G1");
    let welded = unitree_g1_29dof_welded().expect("welded G1");

    assert_eq!(base.metadata().id, RobotModelId::UnitreeG1Mode11WholeBody29);
    assert_eq!(
        welded.metadata().id,
        RobotModelId::UnitreeG1Mode11WholeBody29Welded
    );
    assert_eq!(base.model().link_count(), 30);
    assert_eq!(welded.model().link_count(), 30);
    assert_eq!(base.model().dof_count(), G1_MODEL_ACTUATORS);
    assert_eq!(welded.model().dof_count(), G1_MODEL_ACTUATORS);
    assert_eq!(base.joints(), welded.joints());

    let base_mass: f64 = base.model().links().iter().map(|l| l.inertia().mass()).sum();
    let welded_mass: f64 = welded
        .model()
        .links()
        .iter()
        .map(|l| l.inertia().mass())
        .sum();
    assert!(
        (base_mass - 31.96314202).abs() < 1.0e-12,
        "base mass drifted: {base_mass:.12}"
    );
    assert!(
        (welded_mass - 33.34014202).abs() < 1.0e-12,
        "welded mass mismatch: {welded_mass:.12}"
    );
    assert!(
        ((welded_mass - base_mass) - 1.377).abs() < 1.0e-12,
        "delta mass mismatch: {:.12}",
        welded_mass - base_mass
    );

    let attachments = g1_welded_attachments();
    assert_eq!(attachments.len(), 8);
    let massive: Vec<_> = attachments.iter().filter(|a| a.mass_kg > 0.0).collect();
    assert_eq!(massive.len(), 4);
    let attach_sum: f64 = attachments.iter().map(|a| a.mass_kg).sum();
    assert!((attach_sum - 1.377).abs() < 1.0e-15);

    // Every unaffected link must remain 100% bit-identical to unitree_g1_29dof().
    for idx in 0..30 {
        if matches!(idx, 15 | 22 | 29) {
            continue;
        }
        assert_eq!(
            base.model().links()[idx],
            welded.model().links()[idx],
            "unexpected change on link {idx}"
        );
    }

    // Verify exact parallel-axis conservation about each parent link's origin.
    for parent_idx in [15usize, 22, 29] {
        let p_base = base.model().links()[parent_idx].inertia();
        let p_weld = welded.model().links()[parent_idx].inertia();
        let mut ref_m = p_base.mass();
        let mut ref_mc = p_base.center_of_mass().scale(p_base.mass());
        let mut ref_io = origin_inertia(
            p_base.mass(),
            p_base.center_of_mass(),
            p_base.inertia_com(),
        );
        for att in attachments
            .iter()
            .filter(|a| a.parent_link_index == parent_idx && a.mass_kg > 0.0)
        {
            assert_eq!(att.joint_rpy, [0.0, 0.0, 0.0]);
            let c_in_p = Vec3::new(
                att.joint_xyz[0] + att.center_of_mass[0],
                att.joint_xyz[1] + att.center_of_mass[1],
                att.joint_xyz[2] + att.center_of_mass[2],
            );
            let [ixx, ixy, ixz, iyy, iyz, izz] = att.inertia_upper;
            let ic = Mat3 {
                m: [ixx, ixy, ixz, ixy, iyy, iyz, ixz, iyz, izz],
            };
            let cio = origin_inertia(att.mass_kg, c_in_p, ic);
            ref_m += att.mass_kg;
            ref_mc = ref_mc + c_in_p.scale(att.mass_kg);
            for k in 0..9 {
                ref_io.m[k] += cio.m[k];
            }
        }
        let ref_c = ref_mc.scale(1.0 / ref_m);
        let got_io = origin_inertia(
            p_weld.mass(),
            p_weld.center_of_mass(),
            p_weld.inertia_com(),
        );
        assert!((p_weld.mass() - ref_m).abs() < 1.0e-15);
        assert!((p_weld.center_of_mass() - ref_c).norm() < 1.0e-15);
        for k in 0..9 {
            assert!(
                (got_io.m[k] - ref_io.m[k]).abs() < 1.0e-15,
                "link {parent_idx} origin inertia entry {k} mismatch"
            );
        }
        assert!(p_weld.matrix().is_ok());
    }

    // Verify bilateral symmetry of welded left/right wrist+rubber_hand pairs.
    let lw = welded.model().links()[22].inertia();
    let rw = welded.model().links()[29].inertia();
    assert!((lw.mass() - rw.mass()).abs() < 1.0e-15);
    assert!((lw.center_of_mass().x - rw.center_of_mass().x).abs() < 1.0e-15);
    assert!((lw.center_of_mass().y + rw.center_of_mass().y).abs() < 1.0e-15);
    assert!((lw.center_of_mass().z - rw.center_of_mass().z).abs() < 1.0e-15);
    assert!((lw.inertia_com().m[0] - rw.inertia_com().m[0]).abs() < 1.0e-15);
    assert!((lw.inertia_com().m[1] + rw.inertia_com().m[1]).abs() < 1.0e-15);
    assert!((lw.inertia_com().m[5] + rw.inertia_com().m[5]).abs() < 1.0e-15);

    // Deterministic rebuild + neutral kinematics & zero-gravity dynamics sanity.
    let welded2 = unitree_g1_29dof_welded().expect("rebuild");
    assert_eq!(welded, welded2);
    let zero = vec![0.0; G1_MODEL_ACTUATORS];
    assert!(
        forward_kinematics(
            welded.model(),
            BaseState::stationary(Se3::identity()),
            &zero,
            &zero
        )
        .is_ok()
    );
    let ext = vec![Wrench::default(); welded.model().link_count()];
    let fd = forward_dynamics(
        welded.model(),
        BaseState::stationary(Se3::identity()),
        &zero,
        &zero,
        &zero,
        Vec3::new(0.0, 0.0, 0.0),
        &ext,
    )
    .expect("zero-g forward dynamics");
    assert_eq!(fd.generalized_acceleration, zero);
}
