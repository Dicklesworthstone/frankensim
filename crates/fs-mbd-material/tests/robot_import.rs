//! Gauntlet G0/G2 tests for `fs-mbd-material::robot_import` (URDF & MJCF lowering,
//! `fusestatic` parallel-axis welding, `inertiafromgeom`, `<mimic>` -> `JointPoly`,
//! `ComplianceParam` `solref` conversion, and fail-closed `InertiaRepairPolicy`).

use fs_contact::interface_binding::pair_mixing::ComplianceParam;
use fs_evidence::ColorRank;
use fs_ga::{Mat3, Se3, Vec3};
use fs_io::mjcf::MjcfParseOptions;
use fs_io::urdf::{ImportAuthority, InertiaFromGeom, UrdfParseOptions};
use fs_mbd::articulated::equality::EqualityConstraint;
use fs_mbd::articulated::{ArticulatedModel, BaseState, JointKind, forward_kinematics};
use fs_mbd::robot_models::unitree_g1_29dof_welded;
use fs_mbd_material::mesh_inertia::MeshInertiaMode;
use fs_mbd_material::robot_import::{
    ImportError, InertiaRepairPolicy, RobotImportOptions, TriangleMeshData, import_mjcf_str,
    import_urdf_str,
};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Exact composite mass, world CoM, and world-origin 3x3 rotational inertia at neutral `q = 0`.
fn world_composite_inertia(model: &ArticulatedModel) -> (f64, Vec3, Mat3) {
    let q = vec![0.0; model.qpos_count()];
    let v = vec![0.0; model.dof_count()];
    let kin = forward_kinematics(model, BaseState::stationary(Se3::identity()), &q, &v)
        .expect("neutral FK");
    let mut total_m = 0.0_f64;
    let mut weighted_c = Vec3::new(0.0, 0.0, 0.0);
    let mut i_origin = Mat3::zero();
    for (idx, link) in model.links().iter().enumerate() {
        let si = link.inertia();
        let m = si.mass();
        let pose = kin.world_from_link[idx];
        let r = pose.rotation().matrix();
        let c_w = pose.transform_point(si.center_of_mass()).expect("pt");
        let i_w = r.compose(si.inertia_com()).compose(r.transpose());
        let c2 = c_w.dot(c_w);
        let shift = [
            c2 - c_w.x * c_w.x,
            -c_w.x * c_w.y,
            -c_w.x * c_w.z,
            -c_w.x * c_w.y,
            c2 - c_w.y * c_w.y,
            -c_w.y * c_w.z,
            -c_w.x * c_w.z,
            -c_w.y * c_w.z,
            c2 - c_w.z * c_w.z,
        ];
        total_m += m;
        weighted_c = weighted_c + c_w.scale(m);
        for k in 0..9 {
            i_origin.m[k] += i_w.m[k] + m * shift[k];
        }
    }
    (total_m, weighted_c.scale(1.0 / total_m), i_origin)
}

#[test]
fn urdf_fusestatic_preserves_mass_com_and_world_inertia_to_1e_13() {
    let urdf = r#"
<robot name="weld_oracle">
  <link name="base">
    <inertial>
      <origin xyz="0.02 -0.01 0.05" rpy="0.1 -0.2 0.3"/>
      <mass value="4.2"/>
      <inertia ixx="0.08" ixy="0.005" ixz="-0.002" iyy="0.09" iyz="0.004" izz="0.06"/>
    </inertial>
    <collision name="base_box"><geometry><box size="0.2 0.2 0.1"/></geometry></collision>
  </link>
  <link name="bracket">
    <inertial>
      <origin xyz="0.05 0.03 -0.02" rpy="-0.4 0.25 0.6"/>
      <mass value="1.35"/>
      <inertia ixx="0.02" ixy="-0.001" ixz="0.002" iyy="0.025" iyz="-0.0015" izz="0.015"/>
    </inertial>
  </link>
  <link name="sensor_pod">
    <inertial>
      <origin xyz="-0.01 0.04 0.08" rpy="0.5 -0.3 -0.7"/>
      <mass value="0.625"/>
      <inertia ixx="0.004" ixy="0.0002" ixz="-0.0001" iyy="0.005" iyz="0.0003" izz="0.003"/>
    </inertial>
    <collision name="pod_sphere">
      <origin xyz="0.01 0.02 0.03" rpy="0 0 0"/>
      <geometry><sphere radius="0.05"/></geometry>
    </collision>
  </link>
  <link name="imu_frame"/>
  <link name="arm">
    <inertial>
      <origin xyz="0.0 0.0 0.2" rpy="0 0 0"/>
      <mass value="2.1"/>
      <inertia ixx="0.03" ixy="0" ixz="0" iyy="0.03" iyz="0" izz="0.005"/>
    </inertial>
  </link>
  <link name="hand">
    <inertial>
      <origin xyz="0.03 -0.02 0.04" rpy="0.2 0.1 -0.3"/>
      <mass value="0.45"/>
      <inertia ixx="0.0012" ixy="0.0001" ixz="0.0" iyy="0.0015" iyz="-0.0001" izz="0.0011"/>
    </inertial>
  </link>

  <joint name="j_bracket" type="fixed">
    <parent link="base"/><child link="bracket"/>
    <origin xyz="0.15 -0.08 0.12" rpy="0.35 -0.15 0.45"/>
  </joint>
  <joint name="j_pod" type="fixed">
    <parent link="bracket"/><child link="sensor_pod"/>
    <origin xyz="-0.05 0.12 0.18" rpy="-0.2 0.5 -0.1"/>
  </joint>
  <joint name="j_imu" type="fixed">
    <parent link="sensor_pod"/><child link="imu_frame"/>
    <origin xyz="0.02 0.01 -0.01" rpy="0 0 0"/>
  </joint>
  <joint name="j_arm" type="revolute">
    <parent link="bracket"/><child link="arm"/>
    <origin xyz="0.1 0.2 0.05" rpy="0.1 0.0 -0.2"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="20" velocity="5"/>
  </joint>
  <joint name="j_hand" type="fixed">
    <parent link="arm"/><child link="hand"/>
    <origin xyz="0.0 0.0 0.4" rpy="0.0 0.3 0.0"/>
  </joint>
</robot>"#;

    let parse_opts = UrdfParseOptions::default();
    let welded = import_urdf_str(urdf, &parse_opts, &RobotImportOptions::default())
        .expect("welded URDF");
    assert_eq!(welded.model.link_count(), 2, "only base and arm survive");
    assert_eq!(welded.model.dof_count(), 1);
    // 4 welded fixed links: bracket, sensor_pod, imu_frame (0 kg), hand.
    assert_eq!(welded.receipt.welded_links.len(), 4);
    let sum_welded: f64 = welded.receipt.welded_links.iter().map(|w| w.mass_kg).sum();
    assert!((sum_welded - (1.35 + 0.625 + 0.45)).abs() < 1.0e-14);
    assert!((welded.receipt.welded_mass_kg - sum_welded).abs() < 1.0e-14);
    for rec in &welded.receipt.welded_links {
        assert!(
            welded.link_index_by_name.contains_key(&rec.parent_name),
            "welded parent {} must be a surviving link",
            rec.parent_name
        );
    }

    // Compare against explicit unwelded build (strip massless imu_frame since fs-mbd requires mass > 0).
    let urdf_massive = urdf
        .replace("<link name=\"imu_frame\"/>", "")
        .replace(
            r#"<joint name="j_imu" type="fixed">
    <parent link="sensor_pod"/><child link="imu_frame"/>
    <origin xyz="0.02 0.01 -0.01" rpy="0 0 0"/>
  </joint>"#,
            "",
        );
    let unwelded = import_urdf_str(
        &urdf_massive,
        &parse_opts,
        &RobotImportOptions {
            fuse_static: Some(false),
            ..RobotImportOptions::default()
        },
    )
    .expect("unwelded URDF");
    assert_eq!(unwelded.model.link_count(), 5);
    assert!(unwelded.receipt.welded_links.is_empty());

    let (mw, cw, iw) = world_composite_inertia(&welded.model);
    let (mu, cu, iu) = world_composite_inertia(&unwelded.model);
    let expected_mass = 4.2 + 1.35 + 0.625 + 2.1 + 0.45;
    assert!((mw - expected_mass).abs() < 1.0e-14);
    assert!((mw - mu).abs() < 1.0e-14);
    assert!((cw.x - cu.x).abs() < 1.0e-13);
    assert!((cw.y - cu.y).abs() < 1.0e-13);
    assert!((cw.z - cu.z).abs() < 1.0e-13);
    for k in 0..9 {
        assert!(
            (iw.m[k] - iu.m[k]).abs() < 1.0e-13,
            "world inertia entry {k} mismatch: {} vs {}",
            iw.m[k],
            iu.m[k]
        );
    }

    // Verify shifted pod_sphere geom sits at identical world coordinates post-weld.
    let w_pod = welded
        .geoms
        .iter()
        .find(|g| g.name.as_deref() == Some("pod_sphere"))
        .expect("welded pod_sphere");
    assert_eq!(w_pod.link_name, "base");
    let u_kin = forward_kinematics(
        &unwelded.model,
        BaseState::stationary(Se3::identity()),
        &[0.0],
        &[0.0],
    )
    .expect("fk");
    let u_pod = unwelded
        .geoms
        .iter()
        .find(|g| g.name.as_deref() == Some("pod_sphere"))
        .expect("unwelded pod_sphere");
    let u_world = u_kin.world_from_link[u_pod.link_index.expect("link")]
        .compose(u_pod.pose_in_link)
        .expect("compose");
    let dp = w_pod.pose_in_link.translation() - u_world.translation();
    assert!(dp.norm() < 1.0e-13);
}

#[test]
fn urdf_joint_types_mimic_and_g1_torso_weld_parity() {
    let urdf = r#"
<robot name="joints_and_mimic">
  <link name="world"/>
  <link name="root">
    <inertial><mass value="2.0"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
  </link>
  <link name="l_rev">
    <inertial><mass value="1.0"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
  </link>
  <link name="l_mim">
    <inertial><mass value="1.0"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
  </link>
  <link name="l_ball">
    <inertial><mass value="0.5"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
  </link>
  <link name="l_planar">
    <inertial><mass value="0.5"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
  </link>
  <link name="l_cont">
    <inertial><mass value="0.5"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
  </link>
  <joint name="j_free" type="floating"><parent link="world"/><child link="root"/></joint>
  <joint name="j_rev" type="revolute">
    <parent link="root"/><child link="l_rev"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="10" velocity="5"/>
    <dynamics damping="0.3" friction="0.4"/>
  </joint>
  <joint name="j_mim" type="revolute">
    <parent link="l_rev"/><child link="l_mim"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="10" velocity="5"/>
    <mimic joint="j_rev" multiplier="-1.5" offset="0.25"/>
  </joint>
  <joint name="j_ball" type="spherical"><parent link="root"/><child link="l_ball"/></joint>
  <joint name="j_planar" type="planar"><parent link="root"/><child link="l_planar"/></joint>
  <joint name="j_cont" type="continuous"><parent link="root"/><child link="l_cont"/></joint>
</robot>"#;

    let imp = import_urdf_str(urdf, &UrdfParseOptions::default(), &RobotImportOptions::default())
        .expect("import ok");
    assert_eq!(imp.model.links()[0].joint().kind(), JointKind::Free);
    // DoF count: Free(6) + Rev(1) + Mim(1) + Ball(3) + Planar(3) + Cont(1) = 15.
    assert_eq!(imp.model.dof_count(), 15);
    // qpos count: Free(7) + Rev(1) + Mim(1) + Ball(4) + Planar(3) + Cont(1) = 17.
    assert_eq!(imp.model.qpos_count(), 17);
    let rev_idx = imp.joint_link_by_name["j_rev"];
    let mim_idx = imp.joint_link_by_name["j_mim"];
    assert_eq!(imp.model.links()[rev_idx].joint().dynamics().damping(), 0.3);
    assert_eq!(
        imp.model.links()[rev_idx].joint().dynamics().frictionloss(),
        0.4
    );
    assert!(imp.model.links()[imp.joint_link_by_name["j_cont"]].joint().limits().is_none());
    assert_eq!(imp.equalities.constraints().len(), 1);
    assert_eq!(
        imp.equalities.constraints()[0],
        EqualityConstraint::JointPoly {
            link_a: mim_idx,
            link_b: Some(rev_idx),
            coeffs: [0.25, -1.5, 0.0, 0.0, 0.0],
            ref0: 0.0,
            ref1: 0.0,
        }
    );

    // Exact parity between URDF runtime fusestatic and unitree_g1_29dof_welded() torso_link!
    let g1_torso_urdf = r#"
<robot name="g1_torso_subset">
  <link name="torso_link">
    <inertial>
      <origin xyz="0.000931 0.000346 0.15082" rpy="0 0 0"/>
      <mass value="6.78"/>
      <inertia ixx="0.05905" ixy="3.3302e-5" ixz="-0.0017715" iyy="0.047014" iyz="-2.2399e-5" izz="0.025652"/>
    </inertial>
  </link>
  <link name="logo_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.001"/>
      <inertia ixx="1e-7" ixy="0" ixz="0" iyy="1e-7" iyz="0" izz="1e-7"/>
    </inertial>
  </link>
  <link name="head_link">
    <inertial>
      <origin xyz="0.005267 0.000299 0.449869" rpy="0 0 0"/>
      <mass value="1.036"/>
      <inertia ixx="0.004085051" ixy="-2.543E-06" ixz="-6.9455E-05" iyy="0.004185212" iyz="-3.726E-06" izz="0.001807911"/>
    </inertial>
  </link>
  <link name="imu_in_torso"/>
  <joint name="logo_joint" type="fixed">
    <origin xyz="0.0039635 0 -0.044" rpy="0 0 0"/>
    <parent link="torso_link"/><child link="logo_link"/>
  </joint>
  <joint name="head_joint" type="fixed">
    <origin xyz="0.0039635 0 -0.044" rpy="0 0 0"/>
    <parent link="torso_link"/><child link="head_link"/>
  </joint>
  <joint name="imu_in_torso_joint" type="fixed">
    <origin xyz="-0.03959 -0.00224 0.14792" rpy="0 0 0"/>
    <parent link="torso_link"/><child link="imu_in_torso"/>
  </joint>
</robot>"#;
    let torso_imp = import_urdf_str(
        g1_torso_urdf,
        &UrdfParseOptions::default(),
        &RobotImportOptions::default(),
    )
    .expect("torso weld");
    let catalog_welded = unitree_g1_29dof_welded().expect("g1 welded");
    let cat_torso = catalog_welded.model().links()[15].inertia();
    let imp_torso = torso_imp.model.links()[0].inertia();
    assert!((cat_torso.mass() - imp_torso.mass()).abs() < 1.0e-15);
    assert!((cat_torso.center_of_mass() - imp_torso.center_of_mass()).norm() < 1.0e-15);
    for k in 0..9 {
        assert!((cat_torso.inertia_com().m[k] - imp_torso.inertia_com().m[k]).abs() < 1.0e-15);
    }
}

#[test]
fn mjcf_lowering_inertiafromgeom_mesh_and_fail_closed_repair_policy() {
    // 1. MJCF with inertiafromgeom primitives + inline exact mesh + direct/standard solref + actuator armature.
    let mjcf = r#"
<mujoco model="infer_and_contact">
  <compiler angle="radian" inertiafromgeom="auto"/>
  <asset>
    <mesh name="unit_cube" inertia="exact"
      vertex="-0.5 -0.5 -0.5  0.5 -0.5 -0.5  0.5 0.5 -0.5  -0.5 0.5 -0.5  -0.5 -0.5 0.5  0.5 -0.5 0.5  0.5 0.5 0.5  -0.5 0.5 0.5"
      face="0 2 1  0 3 2  4 5 6  4 6 7  0 1 5  0 5 4  2 3 7  2 7 6  0 4 7  0 7 3  1 2 6  1 6 5"/>
  </asset>
  <worldbody>
    <geom name="ground" type="plane" size="0 0 0.1"/>
    <body name="cube_body" pos="0 0 1" gravcomp="1.0">
      <freejoint name="root_j"/>
      <geom name="cube_g" type="mesh" mesh="unit_cube" density="500"/>
      <body name="cap_body" pos="0 0 0.5">
        <joint name="j1" type="hinge" axis="0 1 0" range="-1 1" armature="0.05" damping="0.2" stiffness="4.0" frictionloss="0.1" actuatorgravcomp="true"/>
        <geom name="cap_g" type="capsule" size="0.1 0.3" density="1000"/>
      </body>
    </body>
  </worldbody>
  <contact>
    <pair name="p_direct" geom1="cube_g" geom2="ground" solref="-2500 -50"/>
    <pair name="p_std" geom1="cap_g" geom2="ground" solref="0.015 0.8"/>
    <exclude body1="cube_body" body2="cap_body"/>
  </contact>
  <actuator>
    <motor name="m1" joint="j1" gear="3" armature="0.01"/>
  </actuator>
</mujoco>"#;

    let imp = import_mjcf_str(mjcf, &MjcfParseOptions::default(), &RobotImportOptions::default())
        .expect("mjcf lower ok");
    assert_eq!(imp.receipt.inferred_inertias.len(), 2);
    // Unit cube with density 500 -> mass = 500, I = 500 * (1 + 1) / 12 = 500/6.
    let cube_i = imp.model.links()[0].inertia();
    assert!((cube_i.mass() - 500.0).abs() < 1.0e-12);
    assert!((cube_i.inertia_com().m[0] - 500.0 / 6.0).abs() < 1.0e-12);
    assert_eq!(imp.model.links()[0].body_gravcomp(), 1.0);

    // Check exact capsule inertia: r=0.1, h=0.3, L=0.6, rho=1000.
    let pi = core::f64::consts::PI;
    let r = 0.1_f64;
    let h = 0.3_f64;
    let m_c = 1000.0 * pi * r * r * (2.0 * h);
    let m_s = 1000.0 * (4.0 * pi / 3.0) * r * r * r;
    let iz_exp = 0.5 * m_c * r * r + 0.4 * m_s * r * r;
    let it_exp =
        m_c * (0.25 * r * r + (2.0 * h) * (2.0 * h) / 12.0) + m_s * (0.4 * r * r + 0.75 * r * h + h * h);
    let cap_i = imp.model.links()[1].inertia();
    assert!((cap_i.mass() - (m_c + m_s)).abs() < 1.0e-12);
    assert!((cap_i.inertia_com().m[0] - it_exp).abs() < 1.0e-12);
    assert!((cap_i.inertia_com().m[8] - iz_exp).abs() < 1.0e-12);

    // Reflected actuator armature: 0.05 + 0.01 * 3^2 = 0.14!
    let j1 = imp.model.links()[1].joint();
    assert!((j1.effective_armature() - 0.14).abs() < 1.0e-15);
    assert!(j1.act_gravcomp());

    // Typed ComplianceParam from sign-dependent solref.
    assert!(matches!(
        imp.contact_pairs[0].compliance,
        ComplianceParam::DirectStiffnessDamping { k, c }
            if (k.value() - 2500.0).abs() < 1e-12 && (c.value() - 50.0).abs() < 1e-12
    ));
    assert!(matches!(
        imp.contact_pairs[1].compliance,
        ComplianceParam::TimeConstDampRatio { tau_s, zeta }
            if (tau_s.value() - 0.015).abs() < 1e-12 && (zeta.value() - 0.8).abs() < 1e-12
    ));

    // inertiafromgeom = False refuses missing <inertial>.
    let err = import_mjcf_str(
        mjcf,
        &MjcfParseOptions::default(),
        &RobotImportOptions {
            inertia_from_geom: Some(InertiaFromGeom::False),
            ..RobotImportOptions::default()
        },
    )
    .expect_err("must refuse missing inertial");
    assert!(matches!(err, ImportError::MissingInertial { .. }));

    // 2. Caller-supplied URDF mesh inertia via options.meshes + package:// URI.
    let mesh_urdf = r#"
<robot name="mesh_bot">
  <link name="box_link">
    <collision><geometry><mesh filename="package://demo/cube.stl" scale="2 1 1"/></geometry></collision>
  </link>
</robot>"#;
    let mut popts = UrdfParseOptions::default();
    popts
        .package_roots
        .insert("demo".to_string(), PathBuf::from("/assets/demo"));
    let mut meshes = BTreeMap::new();
    meshes.insert(
        "cube".to_string(),
        TriangleMeshData {
            vertices: vec![
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
            triangles: vec![
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [2, 3, 7],
                [2, 7, 6],
                [0, 4, 7],
                [0, 7, 3],
                [1, 2, 6],
                [1, 6, 5],
            ],
        },
    );
    let mimp = import_urdf_str(
        mesh_urdf,
        &popts,
        &RobotImportOptions {
            meshes,
            default_density_kg_m3: 100.0,
            mesh_inertia_mode: MeshInertiaMode::Exact,
            ..RobotImportOptions::default()
        },
    )
    .expect("urdf mesh inertia");
    assert!((mimp.model.links()[0].inertia().mass() - 200.0).abs() < 1.0e-12);

    // 3. G0 Fail-closed anti-silent-repair inertia policy:
    //    EVEN with XML <compiler balanceinertia="true"/>, default Refuse MUST FAIL!
    let bad_urdf = r#"
<robot name="bad_inertia">
  <mujoco><compiler balanceinertia="true"/></mujoco>
  <link name="bad_link">
    <inertial>
      <mass value="2.0"/>
      <inertia ixx="1.0" ixy="0" ixz="0" iyy="1.0" iyz="0" izz="5.0"/>
    </inertial>
  </link>
</robot>"#;
    let refused = import_urdf_str(
        bad_urdf,
        &UrdfParseOptions::default(),
        &RobotImportOptions::default(),
    )
    .expect_err("bad triangle inertia must refuse by default");
    assert!(matches!(
        refused,
        ImportError::InvalidInertiaTriangle { ref link, .. } if link == "bad_link"
    ));

    // Opt-in BalanceToMean repairs to mean = 7/3 and downgrades authority to Estimated!
    let repaired = import_urdf_str(
        bad_urdf,
        &UrdfParseOptions::default(),
        &RobotImportOptions {
            inertia_repair: InertiaRepairPolicy::BalanceToMean,
            ..RobotImportOptions::default()
        },
    )
    .expect("BalanceToMean opt-in repairs");
    let mean = 7.0 / 3.0;
    assert!((repaired.model.links()[0].inertia().inertia_com().m[0] - mean).abs() < 1.0e-14);
    assert_eq!(repaired.receipt.repaired_inertias.len(), 1);
    assert_eq!(repaired.receipt.repaired_inertias[0].policy, "BalanceToMean");
    assert!(repaired.receipt.authority.is_estimated());
    assert_eq!(repaired.receipt.authority.color_rank(), ColorRank::Estimated);
    assert!(matches!(
        repaired.receipt.authority,
        ImportAuthority::Estimated { ref reasons } if !reasons.is_empty()
    ));

    // Negative trace still refuses even under BalanceToMean.
    let neg_urdf = r#"
<robot name="neg_inertia">
  <link name="neg_link">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="-3.0" ixy="0" ixz="0" iyy="-2.0" iyz="0" izz="1.0"/>
    </inertial>
  </link>
</robot>"#;
    assert!(matches!(
        import_urdf_str(
            neg_urdf,
            &UrdfParseOptions::default(),
            &RobotImportOptions {
                inertia_repair: InertiaRepairPolicy::BalanceToMean,
                ..RobotImportOptions::default()
            },
        ),
        Err(ImportError::NonPositiveInertia { .. })
    ));
}

#[test]
fn mjcf_import_applies_refpos_refquat_maxhullvert_and_post_inertia_discardvisual() {
    use fs_mbd_material::robot_import::{
        MjcfMeshTransform, TriangleMeshData, import_mjcf_str, transform_mjcf_mesh_vertices,
    };

    // Unit cube offset by +[2, 0, 0] in mesh file; refpos="2 0 0" brings COM back to origin!
    let verts = vec![
        [1.5, -0.5, -0.5],
        [2.5, -0.5, -0.5],
        [2.5, 0.5, -0.5],
        [1.5, 0.5, -0.5],
        [1.5, -0.5, 0.5],
        [2.5, -0.5, 0.5],
        [2.5, 0.5, 0.5],
        [1.5, 0.5, 0.5],
    ];
    let tris = vec![
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ];
    let xform = MjcfMeshTransform {
        scale: [1.0, 2.0, 1.0],
        refpos: [2.0, 0.0, 0.0],
        refquat: [1.0, 0.0, 0.0, 0.0],
        max_hull_vert: Some(4),
    };
    let tx = transform_mjcf_mesh_vertices(&verts, &xform).expect("xform");
    assert!((tx[0][0] - (-0.5)).abs() <= 1.0e-12 && (tx[0][1] - (-1.0)).abs() <= 1.0e-12);

    let xml = r#"
<mujoco model="refpos_discard">
  <compiler discardvisual="true" inertiafromgeom="auto"/>
  <asset>
    <mesh name="shifted_cube" refpos="2 0 0" maxhullvert="4"/>
  </asset>
  <worldbody>
    <body name="box_body">
      <joint name="j0" type="hinge" axis="0 1 0"/>
      <geom name="vis_mesh" type="mesh" mesh="shifted_cube" density="1000" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>"#;
    let mut opts = RobotImportOptions::default();
    opts.meshes.insert(
        "shifted_cube".to_string(),
        TriangleMeshData {
            vertices: verts,
            triangles: tris,
        },
    );
    let imported =
        import_mjcf_str(xml, &fs_io::mjcf::MjcfParseOptions::default(), &opts).expect("import");
    let link_inertia = imported.model.links()[0].inertia();
    // 4-vertex tetrahedron inside unit cube has strictly smaller mass than full 1000 kg cube!
    assert!(link_inertia.mass() > 0.0 && link_inertia.mass() < 900.0);
    // refpos=[2,0,0] shifted COM from x=2 near x=0!
    assert!(link_inertia.center_of_mass().x.abs() < 0.6);
    // After inertia was baked, the unreferenced visual geom was pruned!
    assert!(imported.geoms.is_empty());
    assert_eq!(imported.receipt.discarded_visual_geoms, 1);

    // Unnormalized nonzero refquat is normalized (matching MuJoCo user_mesh.cc:1353):
    // +90 deg about +z -> inverse rotates [1, 0, 0] to [0, -1, 0].
    let rot90 = MjcfMeshTransform {
        scale: [1.0, 2.0, 1.0],
        refpos: [0.0; 3],
        refquat: [2.0, 0.0, 0.0, 2.0],
        max_hull_vert: None,
    };
    let r_out = transform_mjcf_mesh_vertices(&[[1.0, 0.0, 0.0]], &rot90).expect("norm refquat");
    assert!(r_out[0][0].abs() < 1.0e-12 && (r_out[0][1] - (-2.0)).abs() < 1.0e-12);
    // Reject zero/non-finite scale, zero/NaN refquat, and non-finite vertices.
    assert!(
        transform_mjcf_mesh_vertices(
            &[[1.0, 0.0, 0.0]],
            &MjcfMeshTransform { scale: [0.0, 1.0, 1.0], ..MjcfMeshTransform::default() }
        )
        .is_err()
    );
    assert!(
        transform_mjcf_mesh_vertices(
            &[[1.0, 0.0, 0.0]],
            &MjcfMeshTransform { refquat: [0.0; 4], ..MjcfMeshTransform::default() }
        )
        .is_err()
    );
    assert!(
        transform_mjcf_mesh_vertices(&[[f64::NAN, 0.0, 0.0]], &MjcfMeshTransform::default())
            .is_err()
    );
}

#[test]
fn mjcf_lowers_tendons_actuators_sensors_and_keyframes_into_typed_fs_mbd() {
    use fs_mbd::articulated::tendon::{TendonKind, TendonSpringLaw};
    use fs_mbd::articulated::transmission::{JointGear, Transmission};
    use fs_mbd::sensors::{CollisionTarget, FrameRef, RoboticsSensorKind};

    let xml = r#"
<mujoco model="aux_lowering">
  <compiler angle="radian" inertiafromgeom="auto"/>
  <asset>
    <mesh name="tri_mesh"
      vertex="0 0 0  1 0 0  0 1 0  0 0 1"
      face="0 2 1  0 1 3  1 2 3  0 3 2"/>
  </asset>
  <worldbody>
    <site name="w_anchor" pos="0 0 0"/>
    <geom name="mesh_first" type="mesh" mesh="tri_mesh" pos="2 0 0"/>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <camera name="cam0" pos="0 -2 1" fovy="1.0"/>
    <body name="base" pos="0 0 1">
      <joint name="j_ball" type="ball"/>
      <geom name="base_sph" type="sphere" size="0.1" density="1000"/>
      <site name="s_base" pos="0.1 0 0" size="0.02"/>
      <body name="arm" pos="0.5 0 0">
        <joint name="j_hinge" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom name="arm_cyl" type="cylinder" size="0.05 0.2" density="1000"/>
        <site name="s_tip" pos="0.3 0 0" size="0.01"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <fixed name="t_fix" stiffness="50" damping="2" springlength="-0.2 0.2" limited="true" range="-1 1">
      <joint joint="j_hinge" coef="2.0"/>
    </fixed>
    <spatial name="t_spat" stiffness="100" damping="1" springlength="-1 -1">
      <site site="w_anchor"/>
      <site site="s_tip"/>
    </spatial>
  </tendon>
  <actuator>
    <motor name="a_hinge" joint="j_hinge" gear="3" ctrllimited="true" ctrlrange="-5 5" forcelimited="true" forcerange="-10 10"/>
    <motor name="a_ball" joint="j_ball" gear="1 2 3"/>
    <motor name="a_tendon" tendon="t_fix" gear="0.5"/>
    <adhesion name="a_grip" body="arm" ctrlrange="0 1"/>
  </actuator>
  <sensor>
    <jointpos name="sp_j" joint="j_hinge"/>
    <ballquat name="sp_b" joint="j_ball"/>
    <tendonpos name="sp_t" tendon="t_spat"/>
    <actuatorfrc name="sf_a" actuator="a_hinge"/>
    <gyro name="imu_g" site="s_base"/>
    <framepos name="fp_tip" objtype="site" objname="s_tip" reftype="body" refname="base"/>
    <distance name="dist_floor" geom1="base_sph" geom2="floor" cutoff="2.0"/>
    <camprojection name="cp_tip" site="s_tip" camera="cam0"/>
    <e_potential name="ep"/>
    <e_kinetic name="ek"/>
    <clock name="clk"/>
  </sensor>
  <keyframe>
    <key name="pose0" time="0.25" qpos="2 0 0 2 0.5" qvel="0 0 0 1.25" ctrl="1 0 -0.5 0.2" mpos="1 2 3" mquat="0 3 0 4"/>
    <key name="defaults"/>
  </keyframe>
</mujoco>"#;

    let imp = import_mjcf_str(
        xml,
        &fs_io::mjcf::MjcfParseOptions::default(),
        &RobotImportOptions::default(),
    )
    .expect("import aux");

    // 1) Tendons lower and compile; spatial auto springlength [-1, -1] resolves to neutral distance.
    let tendons = imp.lower_tendons().expect("lower tendons");
    assert_eq!(tendons.len(), 2);
    assert!(matches!(tendons[0].kind, TendonKind::Fixed { ref terms } if terms == &[(1, 2.0)]));
    assert!(matches!(
        tendons[0].spring,
        TendonSpringLaw::TwoSided { rest_range: [-0.2, 0.2], stiffness: 50.0, damping: 2.0 }
    ));
    let expected_l0 = (0.8_f64 * 0.8 + 1.0_f64 * 1.0).sqrt();
    match tendons[1].spring {
        TendonSpringLaw::TwoSided { rest_range, stiffness, damping } => {
            assert!((rest_range[0] - expected_l0).abs() < 1.0e-12);
            assert!((rest_range[1] - expected_l0).abs() < 1.0e-12);
            assert_eq!(stiffness, 100.0);
            assert_eq!(damping, 1.0);
        }
        other => panic!("unexpected spatial spring: {other:?}"),
    }
    let compiled = imp.compile_tendons().expect("compile tendons");
    assert_eq!(compiled.len(), 2);

    // 2) Actuators lower to typed fs-mbd Transmissions with validated clamps.
    let acts = imp.lower_actuators().expect("lower actuators");
    assert_eq!(acts.len(), 4);
    assert_eq!(acts[0].transmission, Transmission::scalar_joint(1, 3.0));
    assert_eq!(acts[0].ctrl_range, Some([-5.0, 5.0]));
    assert_eq!(acts[0].force_range, Some([-10.0, 10.0]));
    assert!(matches!(
        acts[1].transmission,
        Transmission::Joint { link: 0, gear: JointGear::Ball(v) }
            if v.x == 1.0 && v.y == 2.0 && v.z == 3.0
    ));
    assert_eq!(
        acts[2].transmission,
        Transmission::Tendon { tendon_index: 0, gear: 0.5 }
    );
    assert_eq!(acts[3].transmission, Transmission::BodyAdhesion { link: 1 });

    // 3) Sensors pack contiguous offsets and keep 1:1 geom indexing (mesh_first -> GeomShape::FrameOnly)!
    let bank = imp.lower_sensors().expect("lower sensors");
    assert_eq!(bank.bindings.len(), 11);
    // 1 + 4 + 1 + 1 + 3 + 3 + 1 + 2 + 1 + 1 + 1 = 19 scalars.
    assert_eq!(bank.total_dim, 19);
    assert_eq!(bank.scene.geoms.len(), 4); // mesh_first (FrameOnly), floor, base_sph, arm_cyl
    assert_eq!(bank.scene.geoms[0].shape, fs_mbd::sensors::GeomShape::FrameOnly);
    assert_eq!(
        bank.bindings[5].kind,
        RoboticsSensorKind::FramePos {
            target: FrameRef::Site(2),
            ref_frame: Some(FrameRef::BodyCom(0)),
        }
    );
    assert_eq!(
        bank.bindings[6].kind,
        RoboticsSensorKind::GeomDist {
            target1: CollisionTarget::Geom(2), // base_sph 1:1 with imp.geoms[2]
            target2: CollisionTarget::Geom(1), // floor 1:1 with imp.geoms[1]
        }
    );
    assert_eq!(bank.bindings[6].cutoff, Some(2.0));
    assert_eq!(
        bank.bindings[7].kind,
        RoboticsSensorKind::CamProjection { site: 2, camera: 0 }
    );
    assert_eq!(bank.bindings[8].kind, RoboticsSensorKind::PotentialEnergy);
    assert_eq!(bank.bindings[9].kind, RoboticsSensorKind::KineticEnergy);
    assert_eq!(bank.bindings[10].kind, RoboticsSensorKind::Clock);

    // 4) Keyframes normalize Ball and mquat quaternions and default omitted arrays cleanly.
    let kfs = imp.lower_keyframes().expect("lower keyframes");
    assert_eq!(kfs.len(), 2);
    let inv_s2 = core::f64::consts::FRAC_1_SQRT_2;
    assert!((kfs[0].qpos[0] - inv_s2).abs() < 1.0e-15);
    assert!((kfs[0].qpos[3] - inv_s2).abs() < 1.0e-15);
    assert_eq!(kfs[0].qpos[4], 0.5);
    assert!((kfs[0].mquat[1] - 0.6).abs() < 1.0e-15);
    assert!((kfs[0].mquat[3] - 0.8).abs() < 1.0e-15);
    assert_eq!(kfs[1].qpos, imp.model.neutral_qpos());
    assert_eq!(kfs[1].qvel, vec![0.0; 4]);
    assert_eq!(kfs[1].ctrl, vec![0.0; 4]);

    // 5) Non-primitive mesh geom targets lower cleanly via GeomShape::FrameOnly, while
    //    unknown geom names and bad keyframe lengths still fail closed.
    let mut mesh_sensor = imp.clone();
    mesh_sensor.sensors[6].target = Some("mesh_first".to_string());
    let mesh_bank = mesh_sensor
        .lower_sensors()
        .expect("mesh geom lowers as GeomShape::FrameOnly");
    assert_eq!(
        mesh_bank.bindings[6].kind,
        RoboticsSensorKind::GeomDist {
            target1: CollisionTarget::Geom(0),
            target2: CollisionTarget::Geom(1),
        }
    );
    let mut unknown_sensor = imp.clone();
    unknown_sensor.sensors[6].target = Some("does_not_exist".to_string());
    assert!(matches!(
        unknown_sensor.lower_sensors(),
        Err(ImportError::UnknownReference { context: "sensor geom", .. })
    ));

    let mut bad_kf = imp.clone();
    bad_kf.keyframes[0].qpos = vec![1.0, 0.0];
    assert!(matches!(
        bad_kf.lower_keyframes(),
        Err(ImportError::UnsupportedAuxiliary { context: "keyframe", .. })
    ));

    let mut zero_q_kf = imp;
    zero_q_kf.keyframes[0].qpos[..4].copy_from_slice(&[0.0; 4]);
    assert!(matches!(
        zero_q_kf.lower_keyframes(),
        Err(ImportError::UnsupportedAuxiliary { context: "keyframe", .. })
    ));
}

#[test]
fn mjcf_auxiliary_lowering_handles_nonzero_range_and_refuses_bogus_world_frame() {
    use fs_mbd::articulated::tendon::TendonSpringLaw;

    let mjcf = r#"
<mujoco model="nonzero_range">
  <compiler angle="radian"/>
  <worldbody>
    <body name="knee" pos="0 0 0">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
      <joint name="j_knee" type="hinge" axis="0 1 0" range="0.5 1.5"/>
      <site name="tip" pos="0 0 1"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="t_auto" stiffness="50.0" springlength="-1 -1">
      <joint joint="j_knee" coef="2.0"/>
    </fixed>
  </tendon>
  <sensor>
    <framepos name="bad_world" objtype="world" objname="bogus"/>
  </sensor>
  <keyframe>
    <key name="default_key"/>
  </keyframe>
</mujoco>"#;

    let mut imp =
        import_mjcf_str(mjcf, &MjcfParseOptions::default(), &RobotImportOptions::default())
            .expect("import ok");

    // 1) Auto springlength = [-1, -1] evaluates at clamped neutral q = 0.5 (not 0.0 -> JointLimitViolation).
    let tendons = imp.lower_tendons().expect("lower tendons with nonzero range");
    assert_eq!(tendons.len(), 1);
    assert!(
        matches!(
            tendons[0].spring,
            TendonSpringLaw::TwoSided { rest_range: [lo, hi], .. }
                if (lo - 1.0).abs() < 1.0e-12 && (hi - 1.0).abs() < 1.0e-12
        ),
        "expected rest_range [1.0, 1.0] (2.0 * 0.5), got {:?}",
        tendons[0].spring
    );

    // 2) Omitted keyframe qpos defaults to admissible clamped neutral q = 0.5.
    let kfs = imp.lower_keyframes().expect("lower keyframes");
    assert_eq!(kfs[0].qpos, vec![0.5]);

    // 3) objtype="world" with objname != "world" fails closed with UnknownReference.
    assert!(matches!(
        imp.lower_sensors(),
        Err(ImportError::UnknownReference {
            context: "sensor world frame",
            ref name,
        }) if name == "bogus"
    ));

    // 4) Proximity target with objtype="world" and objname != "world" also fails closed.
    imp.sensors[0].kind = fs_io::mjcf::MjcfSensorKind::Distance;
    imp.sensors[0].reftype = Some("body".to_string());
    imp.sensors[0].refname = Some("world".to_string());
    assert!(matches!(
        imp.lower_sensors(),
        Err(ImportError::UnknownReference {
            context: "sensor proximity world target",
            ref name,
        }) if name == "bogus"
    ));
    imp.sensors[0].target = Some("world".to_string());
    let bank = imp.lower_sensors().expect("world/world distance lowers");
    assert_eq!(bank.bindings.len(), 1);
}

#[test]
fn m3_mjcf_lowers_insidesite_rangefinder_xbody_and_box_site_shapes() {
    use fs_ga::{Se3, Vec3};
    use fs_mbd::articulated::{BaseState, forward_kinematics};
    use fs_mbd::sensors::{
        CollisionTarget, FrameRef, RoboticsSensorKind, SensorEvalCache, SensorInputs, SiteShape,
        evaluate_all_stages,
    };

    let mjcf = r#"
<mujoco model="m3_sensors">
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 -1" size="5 5 0.1"/>
    <geom name="wall" type="box" pos="0 0 2.0" size="0.5 0.5 0.2"/>
    <site name="zone_box" type="box" pos="0 0 0.5" size="0.2 0.2 0.2"/>
    <body name="base_link" pos="0 0 0">
      <joint name="j_slide" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="base_sph" type="sphere" size="0.05"/>
      <site name="lidar" pos="0 0 0" size="0.01"/>
      <body name="tip_link" pos="0 0 0.5">
        <joint name="j_tip" type="slide" axis="0 0 1"/>
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.005 0.005 0.005"/>
        <geom name="tip_sph" type="sphere" size="0.1"/>
      </body>
    </body>
  </worldbody>
  <sensor>
    <insidesite name="tip_in_box" site="zone_box" objtype="body" objname="tip_link"/>
    <rangefinder name="rf_up" site="lidar"/>
    <distance name="sub_dist" subtree1="base_link" geom2="wall"/>
  </sensor>
</mujoco>"#;

    let mut imp =
        import_mjcf_str(mjcf, &MjcfParseOptions::default(), &RobotImportOptions::default())
            .expect("import ok");
    let bank = imp.lower_sensors().expect("lower m3 sensors");
    assert_eq!(bank.bindings.len(), 3);
    assert_eq!(bank.total_dim, 3);
    // Box site shape preserved through MJCF -> LoweredSite -> SensorScene!
    assert_eq!(
        bank.scene.sites[0].shape,
        SiteShape::Box {
            half_extents: [0.2, 0.2, 0.2],
        }
    );
    assert_eq!(
        bank.bindings[0].kind,
        RoboticsSensorKind::InsideSite {
            target: FrameRef::BodyCom(1),
            site: 0,
        }
    );
    assert_eq!(
        bank.bindings[1].kind,
        RoboticsSensorKind::Rangefinder { site: 1 }
    );
    assert_eq!(
        bank.bindings[2].kind,
        RoboticsSensorKind::GeomDist {
            target1: CollisionTarget::XBody(0),
            target2: CollisionTarget::Geom(1),
        }
    );

    // Evaluate end-to-end against real forward_kinematics!
    let base = BaseState::stationary(Se3::identity());
    let qpos = [0.0, 0.0];
    let qvel = [0.0, 0.0];
    let qacc = [0.0, 0.0];
    let kin = forward_kinematics(&imp.model, base, &qpos, &qvel).unwrap();
    let inputs = SensorInputs::minimal(0.0, base, &qpos, &qvel, &qacc, Vec3::new(0.0, 0.0, -9.81), &kin);
    let mut cache = SensorEvalCache::new(&imp.model);
    let mut data = vec![0.0; bank.total_dim];
    evaluate_all_stages(&imp.model, &bank.scene, &inputs, &bank.bindings, &mut cache, &mut data)
        .unwrap();
    // tip_link at (0,0,0.5) is inside zone_box centered at (0,0,0.5).
    assert_eq!(data[0], 1.0);
    // lidar on base_link (z=0) pointing +Z skips base_sph and hits tip_sph (center z=0.5, r=0.1) at 0.40!
    assert!((data[1] - 0.40).abs() <= 1.0e-12, "rf_up got {}", data[1]);
    // XBody(base_link) includes tip_sph (z=0.5, r=0.1) to wall bottom (z=1.8): dist = 1.20!
    assert!((data[2] - 1.20).abs() <= 1.0e-12, "sub_dist got {}", data[2]);

    // enclosed="true" lowers into Hausdorff convex-enclosure InsideSiteEnclosed:
    // tip_link owns tip_sph (r=0.10 centered at (0,0,0.5)) inside zone_box (half=0.20 at (0,0,0.5)),
    // so directed Hausdorff distance d_H(tip_sph -> zone_box) = 0.10 - 0.20 = -0.10 m (strictly enclosed)!
    imp.sensors[0]
        .extra_attrs
        .insert("enclosed".to_string(), "true".to_string());
    let enc_bank = imp.lower_sensors().expect("lower enclosed insidesite");
    assert_eq!(
        enc_bank.bindings[0].kind,
        RoboticsSensorKind::InsideSiteEnclosed {
            target: FrameRef::BodyCom(1),
            site: 0,
        }
    );
    let mut enc_data = vec![0.0; enc_bank.total_dim];
    evaluate_all_stages(
        &imp.model,
        &enc_bank.scene,
        &inputs,
        &enc_bank.bindings,
        &mut cache,
        &mut enc_data,
    )
    .expect("eval enclosed inside");
    assert!(
        (enc_data[0] - (-0.10)).abs() < 1.0e-6,
        "sphere r=0.10 centered in box half=0.20 must have d_H = -0.10 m, got {}",
        enc_data[0]
    );

    // Shift tip_link up by +0.15 m: its center (z=0.65) is STILL inside the box (z<=0.70),
    // so point-mode returns 1.0, yet the top of tip_sph (z=0.75) protrudes by +0.05 m!
    let q_shift = [0.0, 0.15];
    let kin_shift = forward_kinematics(&imp.model, base, &q_shift, &qvel).unwrap();
    let inputs_shift = SensorInputs::minimal(
        0.0,
        base,
        &q_shift,
        &qvel,
        &qacc,
        Vec3::new(0.0, 0.0, -9.81),
        &kin_shift,
    );
    evaluate_all_stages(
        &imp.model,
        &bank.scene,
        &inputs_shift,
        &bank.bindings,
        &mut cache,
        &mut data,
    )
    .unwrap();
    assert_eq!(data[0], 1.0, "center is still inside box in point mode");
    evaluate_all_stages(
        &imp.model,
        &enc_bank.scene,
        &inputs_shift,
        &enc_bank.bindings,
        &mut cache,
        &mut enc_data,
    )
    .unwrap();
    assert!(
        (enc_data[0] - 0.05).abs() < 1.0e-6,
        "sphere protruding 0.05 m past +Z face must report d_H = +0.05 m, got {}",
        enc_data[0]
    );
}

#[test]
fn mjcf_tendon_equalities_lower_into_equalities_for_fixed_and_spatial_tendons() {
    use fs_mbd::articulated::equality::{
        EqualityStabilization, constrained_forward_dynamics, evaluate_equalities,
    };

    let mjcf = r#"
<mujoco model="tendon_eq_test">
  <worldbody>
    <site name="w_anchor" pos="0 0 1.0"/>
    <body name="b0" pos="0 0 0">
      <joint name="j0" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
    </body>
    <body name="b1" pos="0 0.5 0">
      <joint name="j1" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
    </body>
    <body name="b2" pos="0 0 0.2">
      <joint name="j2" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <site name="b2_tip" pos="0 0 0"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="t_left">
      <joint joint="j0" coef="1.0"/>
    </fixed>
    <fixed name="t_right">
      <joint joint="j1" coef="0.5"/>
    </fixed>
    <spatial name="t_cable">
      <site site="w_anchor"/>
      <site site="b2_tip"/>
    </spatial>
  </tendon>
  <equality>
    <tendon name="eq_mirror" tendon1="t_right" tendon2="t_left" polycoef="0.0 -1.0 0.0 0.0 0.0"/>
    <joint name="eq_j2_hold" joint1="j2" polycoef="0.0 0.0 0.0 0.0 0.0"/>
    <tendon name="eq_cable_lock" tendon1="t_cable" active="false" polycoef="0.05 0.0 0.0 0.0 0.0"/>
  </equality>
</mujoco>"#;

    let imp = import_mjcf_str(
        mjcf,
        &MjcfParseOptions::default(),
        &RobotImportOptions::default(),
    )
    .expect("import tendon equalities");

    // Declaration order preserved: [TendonPoly(active), JointPoly(active), TendonPoly(inactive)].
    assert_eq!(imp.tendon_equalities.len(), 2);
    assert_eq!(imp.equalities.constraints().len(), 3);
    assert_eq!(imp.equalities.eq_active(), &[true, true, false]);
    assert_eq!(imp.equalities.active_row_count(), 2);

    match &imp.equalities.constraints()[0] {
        EqualityConstraint::TendonPoly {
            tendon_a,
            tendon_b,
            coeffs,
            ref0,
            ref1,
        } => {
            assert_eq!(tendon_a.name, "t_right");
            assert_eq!(tendon_b.as_ref().expect("t_left").name, "t_left");
            assert_eq!(*coeffs, [0.0, -1.0, 0.0, 0.0, 0.0]);
            assert!(ref0.abs() < 1.0e-12 && ref1.abs() < 1.0e-12);
        }
        other => panic!("expected TendonPoly at slot 0, got {other:?}"),
    }
    assert!(matches!(
        imp.equalities.constraints()[1],
        EqualityConstraint::JointPoly { .. }
    ));
    match &imp.equalities.constraints()[2] {
        EqualityConstraint::TendonPoly {
            tendon_a,
            tendon_b,
            coeffs,
            ref0,
            ..
        } => {
            assert_eq!(tendon_a.name, "t_cable");
            assert!(tendon_b.is_none());
            assert_eq!(coeffs[0], 0.05);
            // Neutral distance from (0,0,1.0) to (0,0,0.2) = 0.80 m.
            assert!((*ref0 - 0.80).abs() < 1.0e-12, "expected ref0=0.80, got {ref0}");
        }
        other => panic!("expected spatial TendonPoly at slot 2, got {other:?}"),
    }

    // Explicit lower_tendon_equalities() matches the lowered TendonPoly slots.
    let direct = imp.lower_tendon_equalities().expect("lower_tendon_equalities");
    assert_eq!(direct.len(), 2);
    assert_eq!(direct[0].0, imp.equalities.constraints()[0]);
    assert!(direct[0].1);
    assert_eq!(direct[1].0, imp.equalities.constraints()[2]);
    assert!(!direct[1].1);

    // Constrained forward dynamics enforces 0.5 * qacc_1 = -qacc_0 => qacc_1 = -2 * qacc_0!
    let base = BaseState::stationary(Se3::identity());
    let q = [0.0, 0.0, 0.0];
    let v = [0.0, 0.0, 0.0];
    let tau = [5.0, 0.0, 0.0];
    let cfd = constrained_forward_dynamics(
        &imp.model,
        base,
        &q,
        &v,
        &tau,
        Vec3::new(0.0, 0.0, 0.0),
        &vec![fs_ga::Wrench::default(); 3],
        &imp.equalities,
        EqualityStabilization::ZERO,
    )
    .expect("cfd");
    let a0 = cfd.generalized_acceleration[0];
    let a1 = cfd.generalized_acceleration[1];
    assert!(
        a0 > 0.5 && (0.5 * a1 + a0).abs() < 1.0e-12,
        "coupled tendon equality must enforce 0.5*a1 = -a0: a0={a0}, a1={a1}"
    );
    let ev = evaluate_equalities(&imp.model, base, &q, &v, &imp.equalities).unwrap();
    assert_eq!(ev.active_rows, 2);

    // Unknown tendon reference fails closed.
    let bad_unknown = r#"
<mujoco model="bad_tendon_eq">
  <worldbody>
    <body name="b0"><joint name="j0" type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/></body>
  </worldbody>
  <equality>
    <tendon tendon1="missing_tendon"/>
  </equality>
</mujoco>"#;
    assert!(matches!(
        import_mjcf_str(
            bad_unknown,
            &MjcfParseOptions::default(),
            &RobotImportOptions::default(),
        ),
        Err(ImportError::UnknownReference {
            context: "tendon equality",
            ..
        })
    ));

    // Self-referential tendon1 == tendon2 fails closed.
    let bad_self = r#"
<mujoco model="bad_self_tendon_eq">
  <worldbody>
    <body name="b0"><joint name="j0" type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/></body>
  </worldbody>
  <tendon>
    <fixed name="t0"><joint joint="j0" coef="1.0"/></fixed>
  </tendon>
  <equality>
    <tendon tendon1="t0" tendon2="t0"/>
  </equality>
</mujoco>"#;
    assert!(matches!(
        import_mjcf_str(
            bad_self,
            &MjcfParseOptions::default(),
            &RobotImportOptions::default(),
        ),
        Err(ImportError::UnsupportedAuxiliary {
            context: "tendon equality",
            ..
        })
    ));
}

#[test]
fn mjcf_joint_stiffnesspoly_dampingpoly_springyield_lower_and_refuse_invalid() {
    let mjcf = r#"
<mujoco model="poly_yield_joints">
  <compiler angle="degree"/>
  <default>
    <joint dampingpoly="0.15 0.02" stiffnesspoly="0.0 12.0"/>
  </default>
  <worldbody>
    <body name="arm" pos="0 0 0">
      <joint name="j_hinge" type="hinge" axis="0 0 1" stiffness="10.0" stiffnesspoly="-1.5 25.0" springyield="30.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
    </body>
    <body name="slider" pos="1 0 0">
      <joint name="j_slide" type="slide" axis="1 0 0" stiffness="50.0" springyield="0.05"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
    </body>
    <body name="shoulder" pos="2 0 0">
      <joint name="j_ball" type="ball" stiffness="20.0" dampingpoly="0.3 0.04" springyield="18.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
    </body>
  </worldbody>
</mujoco>"#;

    let imp = import_mjcf_str(
        mjcf,
        &MjcfParseOptions::default(),
        &RobotImportOptions::default(),
    )
    .expect("import poly/yield joints");

    let d_hinge = imp.model.links()[0].joint().dynamics();
    assert_eq!(d_hinge.stiffness(), 10.0);
    assert_eq!(d_hinge.stiffness_poly(), [-1.5, 25.0]);
    assert_eq!(d_hinge.damping_poly(), [0.15, 0.02]); // inherited from <default>
    assert!((d_hinge.spring_yield().unwrap() - 30.0_f64.to_radians()).abs() < 1.0e-12);

    let d_slide = imp.model.links()[1].joint().dynamics();
    assert_eq!(d_slide.stiffness(), 50.0);
    assert_eq!(d_slide.stiffness_poly(), [0.0, 12.0]); // inherited from <default>
    assert_eq!(d_slide.damping_poly(), [0.15, 0.02]);
    assert!((d_slide.spring_yield().unwrap() - 0.05).abs() < 1.0e-12); // linear, not degree-converted

    let d_ball = imp.model.links()[2].joint().dynamics();
    assert_eq!(d_ball.stiffness(), 20.0);
    assert_eq!(d_ball.stiffness_poly(), [0.0, 12.0]);
    assert_eq!(d_ball.damping_poly(), [0.3, 0.04]);
    assert!((d_ball.spring_yield().unwrap() - 18.0_f64.to_radians()).abs() < 1.0e-12);

    // Free joint with springyield must fail closed.
    let bad_free = r#"
<mujoco model="bad_free_yield">
  <worldbody>
    <body name="b0">
      <joint name="j_free" type="free" stiffness="10.0" springyield="0.1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
    </body>
  </worldbody>
</mujoco>"#;
    assert!(
        import_mjcf_str(
            bad_free,
            &MjcfParseOptions::default(),
            &RobotImportOptions::default(),
        )
        .is_err()
    );

    // Negative dampingpoly must fail closed at MJCF parse.
    let bad_damp = r#"
<mujoco model="bad_dampingpoly">
  <worldbody>
    <body name="b0">
      <joint name="j0" type="hinge" dampingpoly="-0.1 0.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
    </body>
  </worldbody>
</mujoco>"#;
    assert!(
        import_mjcf_str(
            bad_damp,
            &MjcfParseOptions::default(),
            &RobotImportOptions::default(),
        )
        .is_err()
    );
}

#[test]
fn mjcf_mocap_bodies_lower_geoms_sites_and_interleaved_equalities_cleanly() {
    use fs_ga::{Se3, So3, So3Tangent, Vec3};
    use fs_mbd::articulated::equality::evaluate_equalities;
    use fs_mbd::articulated::{BaseState, forward_kinematics};

    let mjcf = r#"
<mujoco model="mocap_lowering">
  <compiler angle="radian"/>
  <worldbody>
    <body name="ee_target" mocap="true" pos="0.5 0.2 0.8" quat="0.7071067811865476 0 0 0.7071067811865476">
      <geom name="target_box" type="box" pos="0.05 0 0" size="0.04 0.04 0.04"/>
      <site name="target_site" pos="0 0.1 0" size="0.01"/>
      <camera name="target_cam" pos="0 0 0.2" fovy="45"/>
      <body name="target_sub" pos="0 0 -0.1">
        <geom name="sub_sph" type="sphere" size="0.02"/>
      </body>
    </body>
    <body name="arm" pos="0.5 0.2 0.8" euler="0.3 -0.2 0.4">
      <joint name="j_free" type="free"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="arm_sph" type="sphere" size="0.05"/>
      <site name="arm_site" pos="0 0 0" size="0.01"/>
    </body>
    <body name="slider" pos="0 0 0">
      <joint name="j_slide" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="t_slide">
      <joint joint="j_slide" coef="1.0"/>
    </fixed>
  </tendon>
  <equality>
    <weld name="w_mocap_first" body1="ee_target" body2="arm"/>
    <tendon name="t_eq_mid" tendon1="t_slide" polycoef="0 0 0 0 0"/>
    <connect name="c_site" site1="arm_site" site2="target_site"/>
    <distance name="d_mocap_first" geom1="target_box" geom2="arm_sph"/>
    <weld name="w_explicit_rel" body1="arm" body2="ee_target" relpose="0 0 0 1 0 0 0"/>
  </equality>
</mujoco>"#;

    let mut imp = import_mjcf_str(
        mjcf,
        &MjcfParseOptions::default(),
        &RobotImportOptions::default(),
    )
    .expect("import mocap mjcf");

    // 1) Mocap body lowered without polluting ArticulatedModel links.
    assert_eq!(imp.mocap_bodies.len(), 1);
    assert_eq!(imp.mocap_bodies[0].name, "ee_target");
    assert_eq!(imp.model.link_count(), 2); // arm + slider only
    assert!(
        (imp.mocap_bodies[0].initial_pose.translation() - Vec3::new(0.5, 0.2, 0.8)).norm()
            < 1.0e-12
    );

    // 2) Mocap geoms (including fixed sub-body), sites, and cameras carry mocap_body == Some(0).
    let target_box = imp
        .geoms
        .iter()
        .find(|g| g.name.as_deref() == Some("target_box"))
        .expect("target_box");
    assert_eq!(target_box.link_index, None);
    assert_eq!(target_box.mocap_body, Some(0));
    assert!((target_box.pose_in_link.translation() - Vec3::new(0.05, 0.0, 0.0)).norm() < 1.0e-12);
    let sub_sph = imp
        .geoms
        .iter()
        .find(|g| g.name.as_deref() == Some("sub_sph"))
        .expect("sub_sph");
    assert_eq!(sub_sph.link_index, None);
    assert_eq!(sub_sph.mocap_body, Some(0));
    assert!((sub_sph.pose_in_link.translation() - Vec3::new(0.0, 0.0, -0.1)).norm() < 1.0e-12);
    let target_site = imp
        .sites
        .iter()
        .find(|s| s.name.as_deref() == Some("target_site"))
        .expect("target_site");
    assert_eq!(target_site.mocap_body, Some(0));
    let target_cam = imp
        .cameras
        .iter()
        .find(|c| c.name.as_deref() == Some("target_cam"))
        .expect("target_cam");
    assert_eq!(target_cam.mocap_body, Some(0));

    // 3) Equality indices align across the interleaved TendonPoly at slot 1!
    assert_eq!(imp.equalities.constraints().len(), 5);
    assert_eq!(imp.mocap_equality_bindings.len(), 4);
    assert_eq!(
        imp.mocap_equality_bindings
            .iter()
            .map(|b| b.equality_index)
            .collect::<Vec<_>>(),
        vec![0, 2, 3, 4]
    );
    assert!(matches!(
        imp.equalities.constraints()[0],
        EqualityConstraint::Weld { link_a: 0, link_b: None, .. }
    ));
    assert!(matches!(
        imp.equalities.constraints()[1],
        EqualityConstraint::TendonPoly { .. }
    ));
    assert!(matches!(
        imp.equalities.constraints()[2],
        EqualityConstraint::Connect { link_a: 0, link_b: None, .. }
    ));
    assert!(matches!(
        imp.equalities.constraints()[3],
        EqualityConstraint::Distance { link_a: 0, link_b: None, .. }
    ));
    assert!(matches!(
        imp.equalities.constraints()[4],
        EqualityConstraint::Weld { link_a: 0, link_b: None, .. }
    ));

    // 4) Default-relpose w_mocap_first (slot 0) has exact zero initial error at neutral q0,
    //    and rotating the mocap body by delta_R shifts its zero-error orientation by exact delta_R!
    let base = BaseState::stationary(Se3::identity());
    let mut q = imp.model.neutral_qpos();
    let v = vec![0.0; imp.model.dof_count()];
    // Keep only slot 0 active to verify its exact residual.
    for i in 1..5 {
        imp.equalities.set_active(i, false).unwrap();
    }
    let ev0 = evaluate_equalities(&imp.model, base, &q, &v, &imp.equalities).expect("ev0");
    assert!(
        ev0.cpos_norm() <= 1.0e-13,
        "default mocap weld must have zero initial error, got {:e}",
        ev0.cpos_norm()
    );

    let b0 = imp.mocap_equality_bindings[0];
    let delta_rot = So3::exp(So3Tangent::new(Vec3::new(0.25, -0.4, 0.6))).expect("delta_rot");
    let m_new_rot = delta_rot
        .compose(imp.mocap_bodies[0].initial_pose.rotation())
        .expect("m_new_rot");
    let m_new_pos = Vec3::new(0.9, -0.1, 1.3);
    let m_new = Se3::from_parts(m_new_rot, m_new_pos).expect("m_new");
    let new_anchor = m_new.transform_point(b0.local_anchor).expect("anchor");
    let new_rel = b0
        .local_rel_rot
        .expect("weld rot")
        .compose(m_new.rotation().inverse())
        .expect("rel");
    imp.equalities
        .update_world_target(b0.equality_index, new_anchor, Some(new_rel))
        .expect("update weld target");
    // Move arm to world pose (m_new_pos, delta_rot * R_arm0) by transforming into
    // arm's neutral frame: T_world = T_arm0 * T_free_joint.
    let arm_pfs = forward_kinematics(&imp.model, base, &q, &v)
        .expect("fk0")
        .world_from_link[0];
    let arm_world_target = Se3::from_parts(
        delta_rot.compose(arm_pfs.rotation()).expect("target rot"),
        m_new_pos,
    )
    .expect("arm world target");
    let arm_q_se3 = arm_pfs
        .inverse()
        .expect("pfs inv")
        .compose(arm_world_target)
        .expect("q se3");
    let dp_q = arm_q_se3.translation();
    q[0] = dp_q.x;
    q[1] = dp_q.y;
    q[2] = dp_q.z;
    let qd = *arm_q_se3.rotation().as_quat();
    q[3] = qd.w;
    q[4] = qd.x;
    q[5] = qd.y;
    q[6] = qd.z;
    let ev1 = evaluate_equalities(&imp.model, base, &q, &v, &imp.equalities).expect("ev1");
    assert!(
        ev1.cpos_norm() <= 1.0e-13,
        "rotated mocap weld must have zero error at exact rigid-body pose, got {:e}",
        ev1.cpos_norm()
    );

    // 5) Fail-closed refusals: mocap body with a joint, nested mocap body.
    let bad_joint = r#"
<mujoco model="bad_mocap_joint">
  <worldbody>
    <body name="m" mocap="true">
      <joint name="j" type="hinge"/>
    </body>
    <body name="b"><joint type="hinge"/><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/></body>
  </worldbody>
</mujoco>"#;
    assert!(matches!(
        import_mjcf_str(bad_joint, &MjcfParseOptions::default(), &RobotImportOptions::default()),
        Err(ImportError::UnsupportedAuxiliary { context: "mocap", .. })
    ));

    let bad_nested = r#"
<mujoco model="bad_mocap_nested">
  <worldbody>
    <body name="b">
      <joint type="hinge"/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      <body name="nested_m" mocap="true"/>
    </body>
  </worldbody>
</mujoco>"#;
    assert!(matches!(
        import_mjcf_str(bad_nested, &MjcfParseOptions::default(), &RobotImportOptions::default()),
        Err(ImportError::UnsupportedAuxiliary { context: "mocap", .. })
    ));
}
