//! Out-of-process CLI invocation test verifying ADPT-2026-07 quarantine contract (`S2`).

#![forbid(unsafe_code)]

use std::fs;
use std::process::Command;

#[test]
fn s2_cli_out_of_process_decode_and_blake3_receipt_verification() {
    let bin = env!("CARGO_BIN_EXE_fs-adapter-usd");
    let ver = Command::new(bin).arg("version").output().expect("run version");
    assert!(ver.status.success());
    let ver_str = String::from_utf8_lossy(&ver.stdout);
    assert!(ver_str.contains("fs-adapter-usd"));
    assert!(ver_str.contains("ADPT-2026-07"));
    assert!(ver_str.contains("authority=Estimated"));

    let tmp_dir = std::env::temp_dir().join(format!(
        "fs_adapter_usd_cli_test_{}",
        std::process::id()
    ));
    fs::create_dir_all(&tmp_dir).expect("create temp dir");
    let in_usda = tmp_dir.join("arm.usda");
    let out_xml = tmp_dir.join("arm.xml");
    let out_rcpt = tmp_dir.join("arm.receipt.json");

    let stage_text = r#"#usda 1.0
(defaultPrim = "Arm")
def Xform "Arm" {
    def PhysicsScene "Scene" {
        uniform double newton:timeStepsPerSecond = 500
    }
    def Xform "Link0" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {
        float physics:mass = 1.5
        def Cube "Box0" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {
            double size = 0.2
            bool physics:collisionEnabled = true
        }
    }
    def PhysicsRevoluteJoint "Joint0" {
        rel physics:body1 = </Arm/Link0>
        uniform token physics:axis = "Z"
        uniform double newton:damping = 0.25
    }
}
"#;
    fs::write(&in_usda, stage_text).expect("write input usda");
    let status = Command::new(bin)
        .args([
            "decode",
            in_usda.to_str().unwrap(),
            out_xml.to_str().unwrap(),
            out_rcpt.to_str().unwrap(),
        ])
        .status()
        .expect("run decode");
    assert!(status.success(), "fs-adapter-usd decode must succeed");

    let xml = fs::read_to_string(&out_xml).expect("read xml");
    let rcpt = fs::read_to_string(&out_rcpt).expect("read receipt");
    let expected_in_hash = fs_blake3::hash_bytes(stage_text.as_bytes()).to_hex();
    let expected_out_hash = fs_blake3::hash_bytes(xml.as_bytes()).to_hex();

    assert!(xml.contains("timestep=\"0.002\""));
    assert!(xml.contains("damping=\"0.25\""));
    assert!(rcpt.contains("\"authority\": \"Estimated\""));
    assert!(rcpt.contains(&format!("\"input_blake3\": \"{expected_in_hash}\"")));
    assert!(rcpt.contains(&format!("\"output_mjcf_blake3\": \"{expected_out_hash}\"")));
}

#[test]
fn s2_cli_layer_sink_nonuniform_2_1_1_override_usda() {
    let bin = env!("CARGO_BIN_EXE_fs-adapter-usd");
    let tmp_dir = std::env::temp_dir().join(format!(
        "fs_adapter_usd_sink_test_{}",
        std::process::id()
    ));
    fs::create_dir_all(&tmp_dir).expect("create temp dir");
    let in_usda = tmp_dir.join("rig.usda");
    let in_traj = tmp_dir.join("traj.txt");
    let out_override = tmp_dir.join("override.usda");

    let stage_text = r#"#usda 1.0
(defaultPrim = "World" timeCodesPerSecond = 60)
def Xform "World" {
    def Xform "NonUniform" {
        double3 xformOp:scale = (2.0, 1.0, 1.0)
        uniform token[] xformOpOrder = ["xformOp:scale"]
        def Xform "Link" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {
            double3 xformOp:translate = (0.0, 0.0, 0.5)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
    }
}
"#;
    let traj_text = "\
bodies /World/NonUniform/Link
0.0 0.0 0.0 0.5 1.0 0.0 0.0 0.0
1.0 0.2 0.0 0.6 0.7071067811865476 0.0 0.7071067811865476 0.0
";
    fs::write(&in_usda, stage_text).expect("write stage");
    fs::write(&in_traj, traj_text).expect("write traj");
    let status = Command::new(bin)
        .args([
            "layer-sink",
            in_usda.to_str().unwrap(),
            in_traj.to_str().unwrap(),
            out_override.to_str().unwrap(),
        ])
        .status()
        .expect("run layer-sink");
    assert!(status.success(), "fs-adapter-usd layer-sink must succeed");
    let out = fs::read_to_string(&out_override).expect("read override");
    assert!(out.contains("uniform matrix4d xformOp:transform:mujocoParentInv"));
    assert!(out.contains("xformOp:translate:mujoco.timeSamples"));
    assert!(out.contains("xformOp:orient:mujoco.timeSamples"));
    assert!(out.contains("xformOp:scale:mujoco"));
}
