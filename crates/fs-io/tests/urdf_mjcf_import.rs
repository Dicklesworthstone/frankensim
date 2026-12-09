//! Gauntlet G0/G2 tests for `fs-io` pure-Rust XML reader, path quarantine,
//! `AssetCache`, STORED `.mjz`/`.zip` unpacker, URDF parser, and MJCF parser.

use fs_io::asset_cache::{
    AssetCache, AssetCacheError, AssetPathError, ZipReadError, ZipReadLimits, crc32_ieee,
    resolve_asset_uri, unpack_stored_zip,
};
use fs_io::mjcf::{
    ANGULAR_VEL_DIMS, MjcfActuatorKind, MjcfAngleUnit, MjcfEqualityKind, MjcfError, MjcfJointType,
    MjcfParseOptions, MjcfSensorKind, MjcfSolRef, MjcfTendonKind, TransmissionKind,
    lookup_mjcf_attribute_dims, parse_mjcf_str, parse_mjcf_str_with_options, sensor_output_dims,
};
use fs_io::urdf::{
    ImportAuthority, ImportFormat, InertiaFromGeom, ParseMode, UrdfError, UrdfGeomRole,
    UrdfGeometry, UrdfJointType, UrdfParseOptions, parse_urdf_str, parse_urdf_str_with_options,
    rpy_to_matrix_extrinsic_xyz, rpy_to_quat_extrinsic_xyz,
};
use fs_io::xml::{XmlError, XmlLimits, parse_xml_bytes, parse_xml_str, parse_xml_str_with_limits};
use fs_qty::{Acceleration, Dimensionless, Dims, Energy, Force, Length, Time};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn build_stored_zip(entries: &[(&str, &[u8], u16)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut dir = Vec::new();
    for &(name, data, method) in entries {
        let offset = u32::try_from(out.len()).expect("small test zip");
        let crc = crc32_ieee(data);
        let len = u32::try_from(data.len()).expect("small entry");
        let nlen = u16::try_from(name.len()).expect("short name");
        out.extend_from_slice(&[0x50, 0x4B, 0x03, 0x04]);
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
        dir.push((name, offset, crc, len, nlen, method));
    }
    let cd_start = u32::try_from(out.len()).expect("small zip");
    for (name, offset, crc, len, nlen, method) in &dir {
        out.extend_from_slice(&[0x50, 0x4B, 0x01, 0x02]);
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(&[0u8; 8]);
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
    }
    let cd_size = u32::try_from(out.len()).expect("small zip") - cd_start;
    let count = u16::try_from(dir.len()).expect("few entries");
    out.extend_from_slice(&[0x50, 0x4B, 0x05, 0x06]);
    out.extend_from_slice(&[0u8; 4]);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_start.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[test]
fn xml_hardened_features_and_xxe_refusal() {
    let xml = "\u{FEFF}<?xml version=\"1.0\" encoding=\"UTF-8\"?>\r\n\
        <!-- leading comment -->\r\n\
        <root a=\"&lt;ok&gt; &amp; &quot;&#65;&#x21;&apos;\">\r\n\
          <child><![CDATA[raw <tag> & text]]></child>\r\n\
        </root>";
    let doc = parse_xml_str(xml).expect("valid XML");
    assert_eq!(doc.node_count, 2);
    assert_eq!(doc.root.attr("a"), Some("<ok> & \"A!'"));
    assert_eq!(
        doc.root.first_child("child").expect("child").text,
        "raw <tag> & text"
    );

    // G0: XXE DOCTYPE / ENTITY expansion unconditionally refused.
    let xxe = "<!DOCTYPE robot [ <!ENTITY xxe SYSTEM \"file:///etc/passwd\"> ]><robot name=\"&xxe;\"/>";
    assert!(matches!(
        parse_xml_str(xxe),
        Err(XmlError::ForbiddenConstruct {
            construct: "DOCTYPE",
            ..
        })
    ));
    assert!(matches!(
        parse_xml_str("<robot name=\"&custom;\"/>"),
        Err(XmlError::InvalidEntity { .. })
    ));
    assert!(matches!(
        parse_xml_bytes(b"<robot name=\"bad\0\"/>"),
        Err(XmlError::ForbiddenConstruct {
            construct: "NUL",
            ..
        })
    ));
    assert!(matches!(
        parse_xml_str("<a x=\"1\" x=\"2\"/>"),
        Err(XmlError::DuplicateAttribute { .. })
    ));
    assert!(matches!(
        parse_xml_str("<a></b>"),
        Err(XmlError::MismatchedClosingTag { .. })
    ));

    let tight = XmlLimits {
        max_depth: 2,
        ..XmlLimits::default()
    };
    assert!(matches!(
        parse_xml_str_with_limits("<a><b><c/></b></a>", tight),
        Err(XmlError::ResourceBound {
            what: "max_depth",
            limit: 2,
            ..
        })
    ));
}

#[test]
fn quarantine_paths_package_uris_zip_and_asset_cache() {
    let mut pkgs = BTreeMap::new();
    pkgs.insert("unitree_g1".to_string(), PathBuf::from("/opt/ros/g1"));

    let ok = resolve_asset_uri(
        "package://unitree_g1/meshes/pelvis.stl",
        None,
        None,
        &pkgs,
        false,
    )
    .expect("valid package URI");
    assert_eq!(ok.package.as_deref(), Some("unitree_g1"));
    assert_eq!(ok.normalized_relative, "meshes/pelvis.stl");
    assert_eq!(ok.resolved, PathBuf::from("/opt/ros/g1/meshes/pelvis.stl"));
    assert!(!ok.unresolved_package);

    // G0: Path traversal refused everywhere — even with allow_unresolved_packages = true!
    for bad in [
        "../../etc/passwd",
        "meshes/../../../etc/passwd",
        "package://unitree_g1/../../etc/passwd",
        "package://missing_pkg/../../etc/passwd",
    ] {
        assert!(
            matches!(
                resolve_asset_uri(bad, None, None, &pkgs, true),
                Err(AssetPathError::PathTraversal { .. })
            ),
            "expected PathTraversal for {bad}"
        );
    }
    assert!(matches!(
        resolve_asset_uri("/etc/passwd", None, None, &pkgs, false),
        Err(AssetPathError::EscapesRoot { .. })
    ));
    assert!(matches!(
        resolve_asset_uri("meshes\\evil.stl", None, None, &pkgs, false),
        Err(AssetPathError::EscapesRoot { .. })
    ));
    assert!(matches!(
        resolve_asset_uri("file:///etc/passwd", None, None, &pkgs, false),
        Err(AssetPathError::UnsupportedScheme { .. })
    ));
    assert!(matches!(
        resolve_asset_uri("package://unknown/mesh.stl", None, None, &pkgs, false),
        Err(AssetPathError::UnknownPackage { .. })
    ));

    // STORED .mjz / .zip reader round-trip + zip-slip & compression refusal.
    let good_zip = build_stored_zip(&[
        ("model.xml", b"<mujoco model=\"z\"/>", 0),
        ("meshes/a.bin", b"123456", 0),
    ]);
    let unpacked = unpack_stored_zip(&good_zip, ZipReadLimits::default()).expect("valid zip");
    assert_eq!(unpacked.len(), 2);
    assert_eq!(unpacked["meshes/a.bin"], b"123456");

    let slip_zip = build_stored_zip(&[("../escape.xml", b"bad", 0)]);
    assert!(matches!(
        unpack_stored_zip(&slip_zip, ZipReadLimits::default()),
        Err(ZipReadError::UnsafePath {
            source: AssetPathError::PathTraversal { .. },
            ..
        })
    ));

    let deflate_zip = build_stored_zip(&[("model.xml", b"compressed", 8)]);
    assert!(matches!(
        unpack_stored_zip(&deflate_zip, ZipReadLimits::default()),
        Err(ZipReadError::UnsupportedCompression { method: 8, .. })
    ));

    // Content-addressed AssetCache: dedup, pin, deterministic LRU eviction, capacity checks.
    let mut cache = AssetCache::new(10);
    let h1 = cache.insert(b"1234".to_vec()).expect("insert h1");
    let h1_dup = cache.insert(b"1234".to_vec()).expect("dedup h1");
    assert_eq!(h1, h1_dup);
    assert_eq!(cache.used_bytes(), 4);

    let h2 = cache.insert(b"5678".to_vec()).expect("insert h2");
    assert_eq!(cache.used_bytes(), 8);
    // Touch h1 so h2 is strictly least-recently-used.
    assert!(cache.get(h1).is_some());
    // Pin h2 so eviction must pick h1 instead!
    assert_eq!(cache.pin(h2).expect("pin h2"), 1);
    let h3 = cache.insert(b"abcd".to_vec()).expect("insert h3");
    assert!(!cache.contains(h1), "unpinned h1 should be evicted");
    assert!(cache.contains(h2), "pinned h2 must stay resident");
    assert!(cache.contains(h3));
    assert_eq!(cache.eviction_count(), 1);

    // Oversized entry refused.
    assert!(matches!(
        cache.insert(vec![0u8; 11]),
        Err(AssetCacheError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        cache.set_capacity(2),
        Err(AssetCacheError::CapacityExceeded { .. })
    ));
    assert_eq!(cache.unpin(h2).expect("unpin h2"), 0);

    let hm = cache
        .insert_for_model("bot_a", b"xy".to_vec())
        .expect("model asset");
    assert_eq!(cache.ref_count(hm), 1);
    assert_eq!(cache.release_model("bot_a", true), 1);
    assert!(!cache.contains(hm));
}

#[test]
fn urdf_all_joints_mimic_dedup_package_uri_and_fail_closed() {
    let urdf = r#"<?xml version="1.0"?>
<robot name="omni_test">
  <mujoco>
    <compiler meshdir="meshes" fusestatic="true" discardvisual="false" inertiafromgeom="auto"/>
  </mujoco>
  <material name="steel"><color rgba="0.5 0.5 0.6 1.0"/></material>

  <link name="world"/>
  <link name="base">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="5.0"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
    </inertial>
    <visual name="base_vis">
      <geometry><box size="0.4 0.2 0.1"/></geometry>
      <material name="steel"/>
    </visual>
    <collision name="base_col">
      <geometry><mesh filename="package://test_pkg/base.stl" scale="1.0 -0.0 2.0"/></geometry>
    </collision>
  </link>
  <link name="hat">
    <inertial>
      <origin xyz="0 0 0.05" rpy="0 0 0"/>
      <mass value="0.5"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <collision>
      <geometry><cylinder radius="0.08" length="0.3"/></geometry>
    </collision>
  </link>
  <link name="arm1">
    <collision>
      <geometry><capsule radius="0.04" length="0.24"/></geometry>
    </collision>
    <visual>
      <geometry><mesh filename="package://test_pkg/base.stl" scale="1.0 0.0 2.0"/></geometry>
    </visual>
  </link>
  <link name="arm2">
    <collision>
      <geometry><mesh filename="package://test_pkg/base.stl" scale="2.0 1.0 2.0"/></geometry>
    </collision>
  </link>
  <link name="wheel"/>
  <link name="slider"/>
  <link name="gimbal"/>
  <link name="puck"/>

  <joint name="j_float" type="floating">
    <parent link="world"/><child link="base"/>
    <origin xyz="0 0 1" rpy="0.1 0.2 0.3"/>
  </joint>
  <joint name="j_fixed" type="fixed">
    <parent link="base"/><child link="hat"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/>
  </joint>
  <joint name="j_rev" type="revolute">
    <parent link="base"/><child link="arm1"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="50" velocity="10"/>
    <dynamics damping="0.2" friction="0.5"/>
  </joint>
  <joint name="j_mimic" type="revolute">
    <parent link="arm1"/><child link="arm2"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.0" upper="3.0" effort="50" velocity="10"/>
    <mimic joint="j_rev" multiplier="2.0" offset="-0.1"/>
  </joint>
  <joint name="j_cont" type="continuous">
    <parent link="base"/><child link="wheel"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="j_pris" type="prismatic">
    <parent link="base"/><child link="slider"/>
    <axis xyz="1 0 0"/>
    <limit lower="0.0" upper="0.5" effort="100" velocity="2.0"/>
  </joint>
  <joint name="j_sph" type="spherical">
    <parent link="base"/><child link="gimbal"/>
  </joint>
  <joint name="j_planar" type="planar">
    <parent link="base"/><child link="puck"/>
  </joint>
</robot>"#;

    // Wait: scale 0.0 is refused; verify first!
    let mut opts = UrdfParseOptions::default();
    opts.package_roots
        .insert("test_pkg".to_string(), PathBuf::from("/pkgs/test_pkg"));
    assert!(matches!(
        parse_urdf_str_with_options(urdf, &opts),
        Err(UrdfError::InvalidValue {
            attribute,
            ..
        }) if attribute == "scale"
    ));

    // Now use valid nonzero scale (with identical canonical bits for dedup).
    let urdf_ok = urdf
        .replace("scale=\"1.0 -0.0 2.0\"", "scale=\"1.0 1.0 2.0\"")
        .replace("scale=\"1.0 0.0 2.0\"", "scale=\"1.0 1.0 2.0\"");
    let doc = parse_urdf_str_with_options(&urdf_ok, &opts).expect("valid URDF");
    assert_eq!(doc.name, "omni_test");
    assert_eq!(doc.receipt.format, ImportFormat::Urdf);
    assert_eq!(doc.receipt.authority, ImportAuthority::SourceExact);
    assert!(doc.fuse_static);
    assert!(!doc.discard_visual);
    assert_eq!(doc.inertia_from_geom, InertiaFromGeom::Auto);
    assert_eq!(doc.links.len(), 9);
    assert_eq!(doc.joints.len(), 8);
    // Two identical (uri, [1,1,2]) refs deduplicated into 1 asset + one [2,1,2] asset = 2 meshes total.
    assert_eq!(doc.meshes.len(), 2);
    assert_eq!(doc.receipt.deduplicated_mesh_refs, 1);

    // Check visual vs collision flags and full -> half size conversions.
    let base = &doc.links[1];
    assert_eq!(base.visuals[0].role, UrdfGeomRole::Visual);
    assert_eq!(base.visuals[0].contype, 0);
    assert_eq!(base.visuals[0].conaffinity, 0);
    assert_eq!(base.visuals[0].density_kg_m3, Some(0.0));
    assert_eq!(
        base.visuals[0].geometry,
        UrdfGeometry::Box {
            full_size_m: [0.4, 0.2, 0.1],
            half_size_m: [0.2, 0.1, 0.05],
        }
    );
    assert_eq!(base.collisions[0].contype, 1);
    assert_eq!(base.collisions[0].conaffinity, 1);
    assert_eq!(
        doc.links[2].collisions[0].geometry,
        UrdfGeometry::Cylinder {
            radius_m: 0.08,
            length_m: 0.3,
            half_length_m: 0.15,
        }
    );
    assert_eq!(
        doc.links[3].collisions[0].geometry,
        UrdfGeometry::Capsule {
            radius_m: 0.04,
            length_m: 0.24,
            half_length_m: 0.12,
        }
    );

    // Verify all 7 joint kinds + mimic.
    let types: Vec<UrdfJointType> = doc.joints.iter().map(|j| j.joint_type).collect();
    assert_eq!(
        types,
        vec![
            UrdfJointType::Floating,
            UrdfJointType::Fixed,
            UrdfJointType::Revolute,
            UrdfJointType::Revolute,
            UrdfJointType::Continuous,
            UrdfJointType::Prismatic,
            UrdfJointType::Spherical,
            UrdfJointType::Planar,
        ]
    );
    let mimic = doc.joints[3].mimic.as_ref().expect("mimic");
    assert_eq!(mimic.joint, "j_rev");
    assert_eq!(mimic.multiplier, 2.0);
    assert_eq!(mimic.offset, -0.1);

    // Check extrinsic XYZ rpy quaternion matches rotation matrix Rz(y)*Ry(p)*Rx(r).
    let rpy = [0.3, -0.4, 0.7];
    let r = rpy_to_matrix_extrinsic_xyz(rpy);
    let q = rpy_to_quat_extrinsic_xyz(rpy);
    let [w, x, y, z] = q;
    let rq = [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (x * x + y * y),
    ];
    for i in 0..9 {
        assert!((r[i] - rq[i]).abs() < 1.0e-15);
    }

    // Strict mode refuses unknown tag; lenient preview records UnsupportedElement!
    let with_extra = "<robot name=\"x\"><link name=\"a\"/><gazebo reference=\"a\"/></robot>";
    assert!(matches!(
        parse_urdf_str(with_extra),
        Err(UrdfError::UnknownElement { element, .. }) if element == "gazebo"
    ));
    let lenient_opts = UrdfParseOptions {
        parse_mode: ParseMode::LenientPreview,
        ..UrdfParseOptions::default()
    };
    let lenient = parse_urdf_str_with_options(with_extra, &lenient_opts).expect("lenient ok");
    assert_eq!(lenient.receipt.authority, ImportAuthority::PreviewLenient);
    assert_eq!(lenient.receipt.unsupported_elements.len(), 1);
    assert_eq!(lenient.receipt.unsupported_elements[0].element, "gazebo");

    // Path traversal inside URDF mesh filename refused.
    let traversal = r#"<robot name="bad"><link name="a"><collision><geometry>
        <mesh filename="../../etc/passwd"/></geometry></collision></link></robot>"#;
    assert!(matches!(
        parse_urdf_str(traversal),
        Err(UrdfError::AssetPath {
            source: AssetPathError::PathTraversal { .. },
            ..
        })
    ));
}

#[test]
fn mjcf_menagerie_humanoid_quadruped_arm_and_fail_closed() {
    // 1. Humanoid fixture with nested <default>, <frame>, <replicate>, <attach>, fullinertia,
    //    contacts, equalities, tendons, D1+dcmotor actuators, F1 sensors, keyframes.
    let humanoid = r#"
<mujoco model="mini_humanoid">
  <compiler angle="degree" autolimits="true" inertiafromgeom="auto" meshdir="assets"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <default>
    <joint damping="0.5" armature="0.01"/>
    <geom friction="0.8 0.005 0.0001" solref="0.02 1.0"/>
    <default class="limb">
      <joint stiffness="10.0"/>
      <default class="knee">
        <joint range="0 120" frictionloss="0.2"/>
      </default>
    </default>
  </default>
  <asset>
    <mesh name="pelvis_mesh" file="pelvis.stl" scale="1 1 1" inertia="exact"/>
    <material name="mat_body" rgba="0.2 0.3 0.4 1.0"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05"/>
    <body name="pelvis" pos="0 0 1.0" childclass="limb">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="8.0" fullinertia="0.10 0.20 0.30 0.01 0.02 0.03"/>
      <site name="imu_site" pos="0 0 0.05"/>
      <camera name="head_cam" pos="0.1 0 0.5" fovy="60"/>
      <frame pos="0 0 -0.1">
        <body name="thigh" pos="0 0.1 0">
          <joint name="hip" type="ball" range="0 60"/>
          <geom name="thigh_g" type="capsule" fromto="0 0 0 0 0 -0.4" size="0.05"/>
          <body name="shin" pos="0 0 -0.4">
            <joint name="knee_j" class="knee" type="hinge" axis="0 1 0"/>
            <geom name="shin_g" type="capsule" size="0.04 0.2"/>
            <site name="foot_site" pos="0 0 -0.2"/>
          </body>
        </body>
      </frame>
      <body name="torso_slide" pos="0 0 0.2">
        <joint name="spine_s" type="slide" axis="0 0 1" range="-0.05 0.05" stiffness="200" damping="15" armature="0.3" frictionloss="2.0"/>
        <geom name="torso_g" type="box" size="0.12 0.15 0.20"/>
        <replicate count="3" sep="_" offset="0.05 0 0">
          <site name="marker" pos="0 0 0.1"/>
        </replicate>
        <attach model="hand_pack" body="palm" prefix="l_"/>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="pelvis" body2="thigh"/>
    <pair name="foot_floor" geom1="shin_g" geom2="floor" condim="3" friction="0.9 0.9 0.01" solref="-4000 -80"/>
  </contact>
  <equality>
    <connect name="c1" body1="pelvis" anchor="0 0 0" active="false"/>
    <joint name="j_eq" joint1="knee_j" polycoef="0.1 0 0 0 0"/>
    <tendon name="t_eq" tendon1="t_fixed" polycoef="0 1 0 0 0"/>
  </equality>
  <tendon>
    <fixed name="t_fixed" stiffness="5">
      <joint joint="knee_j" coef="1.0"/>
    </fixed>
    <spatial name="t_spatial" width="0.004">
      <site site="imu_site"/>
      <pulley divisor="2"/>
      <site site="foot_site"/>
    </spatial>
  </tendon>
  <actuator>
    <position name="act_knee" joint="knee_j" kp="50" kv="5" forcerange="-80 80" armature="0.02" gear="2"/>
    <dcmotor name="act_spine" joint="spine_s" motorconst="0.12" resistance="0.8" inductance="0.001" ctrlrange="-24 24"/>
  </actuator>
  <sensor>
    <gyro name="s_gyro" site="imu_site"/>
    <accelerometer name="s_acc" site="imu_site"/>
    <touch name="s_touch" site="foot_site"/>
    <jointpos name="s_knee_q" joint="knee_j"/>
    <jointpos name="s_spine_q" joint="spine_s"/>
    <jointvel name="s_spine_v" joint="spine_s"/>
    <actuatorfrc name="s_knee_f" actuator="act_knee"/>
    <actuatorfrc name="s_spine_f" actuator="act_spine"/>
    <subtreecom name="s_com" body="pelvis"/>
    <clock name="s_clk"/>
  </sensor>
  <keyframe>
    <key name="stand" time="0.0" qpos="0 0 1 1 0 0 0 1 0 0 0 0 0"/>
  </keyframe>
</mujoco>"#;

    let doc = parse_mjcf_str(humanoid).expect("valid humanoid MJCF");
    assert_eq!(doc.compiler.angle, MjcfAngleUnit::Degree);
    assert_eq!(doc.receipt.format, ImportFormat::Mjcf);
    assert_eq!(doc.receipt.authority, ImportAuthority::SourceExact);

    // Verify fullinertia reordering [ixx,iyy,izz,ixy,ixz,iyz] -> [ixx,ixy,ixz,iyy,iyz,izz].
    let pelvis = &doc.bodies[0];
    let full = pelvis
        .inertial
        .expect("pelvis inertial")
        .full_inertia_upper
        .expect("fullinertia");
    assert_eq!(full, [0.10, 0.01, 0.02, 0.20, 0.03, 0.30]);

    // Verify <frame> composition into thigh pose.
    let thigh = &pelvis.children[0];
    assert!((thigh.pose.pos[1] - 0.1).abs() < 1e-15);
    assert!((thigh.pose.pos[2] - (-0.1)).abs() < 1e-15);

    // Verify nested <default> cascade (main -> limb -> knee -> explicit) + degree->radian conversion.
    let knee_j = &thigh.children[0].joints[0];
    assert_eq!(knee_j.joint_type, MjcfJointType::Hinge);
    assert_eq!(knee_j.damping, 0.5); // from main
    assert_eq!(knee_j.armature, 0.01); // from main
    assert_eq!(knee_j.stiffness, 10.0); // from limb
    assert_eq!(knee_j.frictionloss, 0.2); // from knee
    assert!(knee_j.limited);
    let r = knee_j.range.expect("knee range");
    assert!((r[1] - 120.0 * core::f64::consts::PI / 180.0).abs() < 1e-14);
    assert_eq!(knee_j.q_dims, Dimensionless::DIMS);
    assert_eq!(knee_j.f_dims, Energy::DIMS);

    // Verify slide joint Q/F duality (L and Force!).
    let torso = &pelvis.children[1];
    let spine_s = &torso.joints[0];
    assert_eq!(spine_s.q_dims, Length::DIMS);
    assert_eq!(spine_s.f_dims, Force::DIMS);
    assert_eq!(
        lookup_mjcf_attribute_dims("joint", "stiffness", TransmissionKind::Rotational),
        Some(vec![Energy::DIMS])
    );
    assert_eq!(
        lookup_mjcf_attribute_dims("joint", "stiffness", TransmissionKind::Translational),
        Some(vec![Dims([0, 1, -2, 0, 0, 0])])
    );

    // Verify <replicate> expanded 3 suffixed marker sites with incremental offset.
    assert_eq!(torso.sites.len(), 3);
    assert_eq!(torso.sites[0].name.as_deref(), Some("marker_0"));
    assert_eq!(torso.sites[2].name.as_deref(), Some("marker_2"));
    assert!((torso.sites[2].pose.pos[0] - 0.10).abs() < 1e-15);
    assert_eq!(torso.attaches.len(), 1);
    assert_eq!(torso.attaches[0].model, "hand_pack");

    // Verify sign-dependent solref on <contact><pair> (-4000, -80) -> DirectStiffnessDamping.
    assert_eq!(doc.contact_excludes.len(), 1);
    assert_eq!(
        doc.contact_pairs[0].solref,
        MjcfSolRef::DirectStiffnessDamping {
            stiffness: 4000.0,
            damping: 80.0
        }
    );
    assert_eq!(doc.equalities.len(), 3);
    assert!(matches!(
        doc.equalities[2].kind,
        MjcfEqualityKind::Tendon { .. }
    ));
    assert!(matches!(doc.tendons[0].kind, MjcfTendonKind::Fixed { .. }));
    assert!(matches!(
        doc.tendons[1].kind,
        MjcfTendonKind::Spatial { .. }
    ));
    assert_eq!(doc.actuators[0].kind, MjcfActuatorKind::Position);
    assert_eq!(doc.actuators[1].kind, MjcfActuatorKind::DcMotor);
    assert_eq!(doc.actuators[1].motor_const, Some(0.12));

    // Verify F1 sensor output_dims.
    assert_eq!(
        sensor_output_dims(MjcfSensorKind::Gyro, TransmissionKind::Rotational),
        Some(ANGULAR_VEL_DIMS)
    );
    assert_eq!(doc.sensors[1].output_dims, Some(Acceleration::DIMS));
    assert_eq!(doc.sensors[2].output_dims, Some(Force::DIMS));
    assert_eq!(doc.sensors[3].output_dims, Some(Dimensionless::DIMS)); // hinge jointpos
    assert_eq!(doc.sensors[4].output_dims, Some(Length::DIMS)); // slide jointpos
    assert_eq!(doc.sensors[6].output_dims, Some(Energy::DIMS)); // hinge torque
    assert_eq!(doc.sensors[7].output_dims, Some(Force::DIMS)); // slide force
    assert_eq!(doc.sensors[9].output_dims, Some(Time::DIMS));
    assert_eq!(doc.keyframes.len(), 1);
    assert!(!doc.receipt.fs_qty_dimensions.is_empty());

    // 2. Quadruped fixture using <replicate> for 4 legs.
    let quadruped = r#"
<mujoco model="mini_quadruped">
  <worldbody>
    <body name="trunk" pos="0 0 0.4">
      <freejoint/>
      <geom type="box" size="0.2 0.1 0.05"/>
      <replicate count="4" sep="_" offset="0.1 0 0">
        <body name="leg" pos="-0.15 0.1 0">
          <joint name="hip_y" type="hinge" axis="0 1 0" range="-60 60"/>
          <geom type="capsule" size="0.02 0.15"/>
        </body>
      </replicate>
    </body>
  </worldbody>
</mujoco>"#;
    let qdoc = parse_mjcf_str(quadruped).expect("valid quadruped");
    assert_eq!(qdoc.bodies[0].children.len(), 4);
    assert_eq!(qdoc.bodies[0].children[3].name, "leg_3");
    assert_eq!(qdoc.bodies[0].children[0].geom_count_check(), 1);

    // 3. 7-DoF arm fixture using <include> via virtual_files (zero disk I/O).
    let arm_xml = r#"
<mujoco model="arm7">
  <compiler angle="radian"/>
  <include file="shared/materials.xml"/>
  <worldbody>
    <body name="link0"><geom type="cylinder" size="0.06 0.05"/></body>
  </worldbody>
</mujoco>"#;
    let mut mopts = MjcfParseOptions::default();
    assert!(parse_mjcf_str_with_options(arm_xml, &mopts).is_err());
    mopts.virtual_files.insert(
        "shared/materials.xml".to_string(),
        "<mujocoinclude><asset><material name=\"silver\" rgba=\"0.8 0.8 0.8 1\"/></asset></mujocoinclude>"
            .to_string(),
    );
    let adoc = parse_mjcf_str_with_options(arm_xml, &mopts).expect("valid arm with include");
    assert_eq!(adoc.assets.materials.len(), 1);
    assert_eq!(adoc.assets.materials[0].name, "silver");
    assert_eq!(adoc.compiler.angle, MjcfAngleUnit::Radian);

    // 4. G0 Fail-closed checks: mixed-sign solref, path traversal, unknown tag, exclusive orient.
    let bad_solref = "<mujoco><worldbody><geom type=\"sphere\" size=\"0.1\" solref=\"0.02 -1.0\"/></worldbody></mujoco>";
    assert!(matches!(
        parse_mjcf_str(bad_solref),
        Err(MjcfError::InvalidSolRef { .. })
    ));
    let bad_zero_solref = "<mujoco><worldbody><geom type=\"sphere\" size=\"0.1\" solref=\"0 0\"/></worldbody></mujoco>";
    assert!(matches!(
        parse_mjcf_str(bad_zero_solref),
        Err(MjcfError::InvalidSolRef { .. })
    ));
    let bad_mesh = "<mujoco><asset><mesh file=\"../../etc/passwd\"/></asset></mujoco>";
    assert!(matches!(
        parse_mjcf_str(bad_mesh),
        Err(MjcfError::AssetPath {
            source: AssetPathError::PathTraversal { .. },
            ..
        })
    ));
    let bad_orient = "<mujoco><worldbody><body name=\"b\" quat=\"1 0 0 0\" euler=\"0 0 90\"/></worldbody></mujoco>";
    assert!(matches!(
        parse_mjcf_str(bad_orient),
        Err(MjcfError::InvalidValue { .. })
    ));
    let bad_tag = "<mujoco><bogus_section/></mujoco>";
    assert!(matches!(
        parse_mjcf_str(bad_tag),
        Err(MjcfError::UnknownElement { element, .. }) if element == "bogus_section"
    ));
    let lenient_opts = MjcfParseOptions {
        parse_mode: ParseMode::LenientPreview,
        ..MjcfParseOptions::default()
    };
    let lenient = parse_mjcf_str_with_options(bad_tag, &lenient_opts).expect("lenient ok");
    assert_eq!(lenient.receipt.authority, ImportAuthority::PreviewLenient);
    assert_eq!(lenient.receipt.unsupported_elements.len(), 1);
}

trait GeomCountExt {
    fn geom_count_check(&self) -> usize;
}

impl GeomCountExt for fs_io::mjcf::MjcfBody {
    fn geom_count_check(&self) -> usize {
        self.geoms.len()
    }
}

#[test]
fn mjcf_recursive_include_cycle_guard_and_reference_preserving_discardvisual() {
    let mut opts = MjcfParseOptions::default();
    opts.virtual_files.insert(
        "nested_geom.xml".to_string(),
        r#"<mujocoinclude>
             <geom name="pair_vis" type="sphere" size="0.1" contype="0" conaffinity="0"/>
             <geom name="wrap_vis" type="cylinder" size="0.05 0.1" contype="0" conaffinity="0"/>
             <geom name="sens_vis" type="box" size="0.05 0.05 0.05" contype="0" conaffinity="0"/>
             <geom name="pure_vis" type="sphere" size="0.05" contype="0" conaffinity="0"/>
           </mujocoinclude>"#
            .to_string(),
    );
    let xml = r#"
<mujoco model="nested_inc_discard">
  <compiler discardvisual="true" inertiafromgeom="auto"/>
  <worldbody>
    <body name="b1">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
      <site name="s0" pos="0 0 0"/>
      <site name="s1" pos="0 0 0.2"/>
      <include file="nested_geom.xml"/>
      <geom name="col" type="sphere" size="0.1"/>
    </body>
    <body name="b_inferred">
      <geom name="vis_for_inertia" type="box" size="0.1 0.1 0.1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="pair_vis" geom2="col"/>
  </contact>
  <tendon>
    <spatial name="t0">
      <site site="s0"/>
      <geom geom="wrap_vis"/>
      <site site="s1"/>
    </spatial>
  </tendon>
  <sensor>
    <distance name="d0" geom1="sens_vis" geom2="col"/>
  </sensor>
</mujoco>"#;
    let doc = parse_mjcf_str_with_options(xml, &opts).expect("nested include parsed");
    let b1_names: Vec<&str> = doc.bodies[0]
        .geoms
        .iter()
        .filter_map(|g| g.name.as_deref())
        .collect();
    assert!(b1_names.contains(&"pair_vis"), "keep <pair> ref");
    assert!(b1_names.contains(&"wrap_vis"), "keep tendon wrap ref");
    assert!(b1_names.contains(&"sens_vis"), "keep <sensor> ref");
    assert!(b1_names.contains(&"col"), "keep collider");
    assert!(!b1_names.contains(&"pure_vis"), "drop unreferenced visual on explicit-inertial body");
    assert_eq!(doc.receipt.discarded_visual_geoms, 1);
    assert_eq!(
        doc.bodies[1].geoms.len(),
        1,
        "retain visual geom on body lacking explicit <inertial> until lowering bakes inertia"
    );

    // Direct/indirect cyclic include is rejected immediately.
    let mut cyc = MjcfParseOptions::default();
    cyc.virtual_files.insert(
        "a.xml".to_string(),
        r#"<mujocoinclude><include file="b.xml"/></mujocoinclude>"#.to_string(),
    );
    cyc.virtual_files.insert(
        "b.xml".to_string(),
        r#"<mujocoinclude><include file="a.xml"/></mujocoinclude>"#.to_string(),
    );
    let cyc_xml = r#"<mujoco model="cyc"><worldbody><include file="a.xml"/></worldbody></mujoco>"#;
    assert!(matches!(
        parse_mjcf_str_with_options(cyc_xml, &cyc),
        Err(MjcfError::InvalidValue { detail, .. }) if detail.contains("cyclic")
    ));

    // Nested subdirectory relative <include> resolves relative to including file's folder
    // and rejects relative cycles (`robots/arm.xml` -> `finger.xml` -> `arm.xml`).
    let mut sub = MjcfParseOptions::default();
    sub.virtual_files.insert(
        "robots/arm.xml".to_string(),
        r#"<mujocoinclude><body name="arm"><include file="finger.xml"/></body></mujocoinclude>"#
            .to_string(),
    );
    sub.virtual_files.insert(
        "robots/finger.xml".to_string(),
        r#"<mujocoinclude><body name="finger"><geom type="sphere" size="0.02"/></body></mujocoinclude>"#
            .to_string(),
    );
    let sub_xml =
        r#"<mujoco model="sub"><worldbody><include file="robots/arm.xml"/></worldbody></mujoco>"#;
    let sub_doc = parse_mjcf_str_with_options(sub_xml, &sub).expect("relative nested include");
    assert_eq!(sub_doc.bodies[0].name, "arm");
    assert_eq!(sub_doc.bodies[0].children[0].name, "finger");

    sub.virtual_files.insert(
        "robots/finger.xml".to_string(),
        r#"<mujocoinclude><include file="arm.xml"/></mujocoinclude>"#.to_string(),
    );
    assert!(matches!(
        parse_mjcf_str_with_options(sub_xml, &sub),
        Err(MjcfError::InvalidValue { detail, .. }) if detail.contains("cyclic")
    ));
}
