//! Official quarantined out-of-process OpenUSD + Newton Physics adapter (`S2`,
//! ruling `ADPT-2026-07` in `fs-govern::adapter_policy`).
//!
//! - Standalone crate outside the native FrankenSim Cargo workspace (`check-deps` stays
//!   100% Franken-only; no workspace crate ever links this crate).
//! - Translates `.usda` stages (3-tier `UsdPhysics` → `Newton` → `MjcPhysics` precedence +
//!   DFS 2-pass `BuildKinematicTree`) into canonical MJCF XML + BLAKE3 quarantine receipt
//!   strictly stamped `authority: "Estimated"`.
//! - Provides MuJoCo `a6a603c` non-destructive `LayerSink` trajectory write-back with
//!   `uniform matrix4d xformOp:transform:mujocoParentInv` canceling non-uniform ancestor
//!   scale so rotated children remain strictly shear-free even during subframe SLERP.

#![forbid(unsafe_code)]

pub mod kinematic_tree;
pub mod layer_sink;
pub mod math;
pub mod mjcf_emit;
pub mod usda;

use kinematic_tree::{DecodedKinematicModel, build_kinematic_model};
use mjcf_emit::{UsdQuarantineReceipt, emit_mjcf_and_receipt};
use usda::{UsdAdapterError, UsdaLimits, parse_usda_with_limits};

/// Decode a `.usda` OpenUSD stage into canonical MJCF XML, structured model metadata, and an
/// `ADPT-2026-07` `Estimated`-only BLAKE3 quarantine receipt.
pub fn decode_usda_to_mjcf(
    usda_src: &str,
) -> Result<(String, UsdQuarantineReceipt, DecodedKinematicModel), UsdAdapterError> {
    decode_usda_to_mjcf_with_limits(usda_src, &UsdaLimits::default())
}

/// Decode a `.usda` OpenUSD stage with explicit [`UsdaLimits`].
pub fn decode_usda_to_mjcf_with_limits(
    usda_src: &str,
    limits: &UsdaLimits,
) -> Result<(String, UsdQuarantineReceipt, DecodedKinematicModel), UsdAdapterError> {
    let stage = parse_usda_with_limits(usda_src, limits)?;
    let model = build_kinematic_model(&stage)?;
    let (mjcf, receipt) = emit_mjcf_and_receipt(usda_src.as_bytes(), &model);
    Ok((mjcf, receipt, model))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kinematic_tree::SchemaTier;
    use crate::layer_sink::{LayerSink, SinkFrame};
    use crate::math::quat_from_axis_angle;
    use crate::usda::parse_usda;

    const NONUNIFORM_ROBOT_USDA: &str = r#"#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
    timeCodesPerSecond = 60
)

def Xform "World"
{
    def PhysicsScene "Scene" (
        prepend apiSchemas = ["NewtonSceneAPI", "MjcSceneAPI"]
    )
    {
        vector3f physics:gravityDirection = (0, 0, -1)
        float physics:gravityMagnitude = 9.81
        uniform double newton:timeStepsPerSecond = 250
        uniform double mjc:option:timestep = 0.002
        uniform int newton:maxSolverIterations = 40
        uniform token mjc:option:integrator = "implicitfast"
        uniform token mjc:option:cone = "elliptic"
    }

    def Xform "ScaledRig"
    {
        double3 xformOp:scale = (2.0, 1.0, 1.0)
        uniform token[] xformOpOrder = ["xformOp:scale"]

        def Xform "Base" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI"]
        )
        {
            double3 xformOp:translate = (0.0, 0.0, 0.5)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            float physics:mass = 2.5
            float3 physics:diagonalInertia = (0.05, 0.05, 0.04)

            def Cube "BaseGeom" (
                prepend apiSchemas = ["PhysicsCollisionAPI", "NewtonCollisionAPI"]
            )
            {
                double size = 0.2
                bool physics:collisionEnabled = true
                float physics:dynamicFriction = 0.7
                uniform double newton:torsionalFriction = 0.012
                uniform double mjc:rollingfriction = 0.0005
                uniform double newton:contactMargin = 0.002
                uniform double mjc:gap = 0.001
                uniform int mjc:condim = 4
            }

            def Xform "Arm" (
                prepend apiSchemas = ["PhysicsRigidBodyAPI"]
            )
            {
                double3 xformOp:translate = (0.0, 0.0, 0.3)
                uniform token[] xformOpOrder = ["xformOp:translate"]
                float physics:mass = 1.0

                def Capsule "ArmGeom" (
                    prepend apiSchemas = ["PhysicsCollisionAPI"]
                )
                {
                    double radius = 0.04
                    double height = 0.3
                    bool physics:collisionEnabled = true
                }

                def Xform "TipSite" (
                    prepend apiSchemas = ["NewtonSiteAPI"]
                )
                {
                    double3 xformOp:translate = (0.0, 0.0, 0.2)
                    uniform token[] xformOpOrder = ["xformOp:translate"]
                }
            }
        }
    }

    def PhysicsRevoluteJoint "ShoulderJoint" (
        prepend apiSchemas = ["NewtonJointAPI"]
    )
    {
        rel physics:body0 = </World/ScaledRig/Base>
        rel physics:body1 = </World/ScaledRig/Base/Arm>
        uniform token physics:axis = "Y"
        float physics:lowerLimit = -90.0
        float physics:upperLimit = 90.0
        uniform double newton:armature = 0.02
        uniform double newton:damping = 0.35
        uniform double mjc:damping = 0.5
        uniform double newton:friction = 0.05
    }

    def MjcPhysicsActuator "ShoulderMotor"
    {
        rel mjc:target = </World/ShoulderJoint>
        uniform double[] mjc:gear = [12.0, 0, 0, 0, 0, 0]
        uniform double mjc:ctrlRange:min = -1.0
        uniform double mjc:ctrlRange:max = 1.0
    }
}
"#;

    #[test]
    fn s2_three_tier_precedence_kinematic_tree_and_estimated_receipt() {
        let (mjcf, receipt, model) =
            decode_usda_to_mjcf(NONUNIFORM_ROBOT_USDA).expect("decode USDA");

        // 1. ADPT-2026-07 quarantine receipt invariants.
        assert_eq!(receipt.adapter_id, "fs-adapter-usd");
        assert_eq!(receipt.policy_ruling, "ADPT-2026-07");
        assert_eq!(receipt.authority, "Estimated");
        assert_eq!(receipt.input_blake3.len(), 64);
        assert_eq!(receipt.output_mjcf_blake3.len(), 64);
        assert!(model.tiers_used.contains(&SchemaTier::UsdPhysics));
        assert!(model.tiers_used.contains(&SchemaTier::Newton));
        assert!(model.tiers_used.contains(&SchemaTier::MjcPhysics));
        assert_eq!(receipt.body_count, 2);
        assert_eq!(receipt.joint_count, 1);
        assert_eq!(receipt.geom_count, 2);
        assert_eq!(receipt.site_count, 1);
        assert_eq!(receipt.actuator_count, 1);

        // 2. 3-tier precedence: mjc:option:timestep (0.002) beats newton:timeStepsPerSecond (250 -> 0.004),
        //    newton:maxSolverIterations (40) fills missing mjc:option:iterations,
        //    mjc:damping (0.5) beats newton:damping (0.35), newton:armature (0.02) fills missing mjc:armature.
        assert!((model.options.timestep_s - 0.002).abs() < 1e-12);
        assert_eq!(model.options.iterations, Some(40));
        let arm = model
            .bodies
            .iter()
            .find(|b| b.body_path == "/World/ScaledRig/Base/Arm")
            .expect("Arm body");
        assert_eq!(arm.joints.len(), 1);
        assert!((arm.joints[0].damping.unwrap() - 0.5).abs() < 1e-12);
        assert!((arm.joints[0].armature.unwrap() - 0.02).abs() < 1e-12);
        assert!((arm.joints[0].frictionloss.unwrap() - 0.05).abs() < 1e-12);
        assert!(mjcf.contains("<mujoco model=\"World\">"));
        assert!(mjcf.contains("condim=\"4\""));
        assert!(mjcf.contains("<motor name=\"World_ShoulderMotor\""));

        // 3. Receipt canonical JSON stays strictly Estimated.
        let json = receipt.to_canonical_json();
        assert!(json.contains("\"authority\": \"Estimated\""));
        assert!(json.contains("\"policy_ruling\": \"ADPT-2026-07\""));
    }

    #[test]
    fn s2_layer_sink_a6a603c_zero_shear_under_nonuniform_2_1_1_ancestor_and_subframe_slerp() {
        let stage = parse_usda(NONUNIFORM_ROBOT_USDA).expect("parse stage");
        let body_paths = vec![
            "/World/ScaledRig/Base".to_owned(),
            "/World/ScaledRig/Base/Arm".to_owned(),
        ];
        let sink = LayerSink::bind(&stage, &body_paths);
        assert_eq!(sink.bodies.len(), 2);
        // Base lives under ScaledRig with non-uniform scale (2, 1, 1) -> must emit mujocoParentInv!
        assert!(
            sink.bodies[0].parent_inv.is_some(),
            "Base under (2, 1, 1) ScaledRig must carry uniform mujocoParentInv"
        );
        // Arm lives under simulated Base whose world scale is (2, 1, 1) -> must also cancel parent scale!
        assert!(
            sink.bodies[1].parent_inv.is_some(),
            "Arm under non-uniformly scaled Base must carry uniform mujocoParentInv"
        );

        let q_base_0 = quat_from_axis_angle([0.0, 0.0, 1.0], 0.1);
        let q_base_1 = quat_from_axis_angle([0.0, 0.0, 1.0], 0.9);
        let q_arm_0 = quat_from_axis_angle([0.0, 1.0, 0.0], 0.2);
        let q_arm_1 = quat_from_axis_angle([0.0, 1.0, 0.0], 1.4);

        let frames = vec![
            SinkFrame {
                time_code: 0.0,
                poses: vec![
                    ([0.0, 0.0, 0.5], q_base_0),
                    ([0.0, 0.0, 0.8], q_arm_0),
                ],
            },
            SinkFrame {
                time_code: 1.0,
                poses: vec![
                    ([0.2, -0.1, 0.5], q_base_1),
                    ([0.3, -0.1, 0.75], q_arm_1),
                ],
            },
        ];
        let tracks = sink.build_tracks(&frames);
        let override_usda = sink.write_override_usda(&tracks);
        assert!(override_usda.contains("uniform matrix4d xformOp:transform:mujocoParentInv"));
        assert!(override_usda.contains("xformOp:scale:mujoco"));

        // Verify ZERO shear at keyframes AND intermediate subframes (SLERP t = 0.0, 0.25, 0.5, 0.75, 1.0)!
        // Note: `Arm`'s own inherited world scale is preserved by `xformOp:scale:mujoco` BEFORE
        // rotation, so the linear rows `(r0, r1, r2)` must remain mutually ORTHOGONAL (`err < 1e-12`)
        // with ZERO skew/shear at EVERY subframe!
        for &tc in &[0.0_f64, 0.25, 0.5, 0.75, 1.0] {
            for target in &body_paths {
                let m_world = sink.compose_world_xform_at(&tracks, target, tc);
                let ortho_err = m_world.orthogonality_error_after_removing_row_norms();
                assert!(
                    ortho_err < 1.0e-12,
                    "prim {target} at subframe t={tc} exhibited shear (ortho_err={ortho_err:e})!"
                );
            }
        }

        // Exact world translation match at keyframes t=0 and t=1.
        let m_arm_1 = sink.compose_world_xform_at(&tracks, "/World/ScaledRig/Base/Arm", 1.0);
        let p1 = m_arm_1.translation();
        assert!((p1[0] - 0.3).abs() < 1.0e-12);
        assert!((p1[1] + 0.1).abs() < 1.0e-12);
        assert!((p1[2] - 0.75).abs() < 1.0e-12);
    }

    #[test]
    fn s2_refuses_self_referencing_joint_cycle() {
        let cyclic = r#"#usda 1.0
def Xform "World" {
    def Xform "A" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {}
    def PhysicsRevoluteJoint "BadLoop" {
        rel physics:body0 = </World/A>
        rel physics:body1 = </World/A>
    }
}
"#;
        let err = decode_usda_to_mjcf(cyclic).expect_err("self-loop must be refused");
        assert!(matches!(err, UsdAdapterError::KinematicTree { .. }));
    }

    #[test]
    fn s2_uniform_and_singular_ancestor_scales_and_weld_equality() {
        let usda = r#"#usda 1.0
(defaultPrim = "World")
def Xform "World" {
    def Xform "UniformParent" {
        double3 xformOp:scale = (2.0, 2.0, 2.0)
        uniform token[] xformOpOrder = ["xformOp:scale"]
        def Xform "BodyU" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {
            double3 xformOp:translate = (0.5, 0.0, 0.0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
    }
    def Xform "SingularParent" {
        double3 xformOp:scale = (0.0, 1.0, 1.0)
        uniform token[] xformOpOrder = ["xformOp:scale"]
        def Xform "BodyS" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {}
    }
    def PhysicsFixedJoint "WeldConstraint" {
        rel physics:body0 = </World/UniformParent/BodyU>
        rel physics:body1 = </World/SingularParent/BodyS>
        bool physics:excludeFromArticulation = true
    }
}
"#;
        let stage = parse_usda(usda).expect("parse");
        let sink = LayerSink::bind(
            &stage,
            &[
                "/World/UniformParent/BodyU".to_owned(),
                "/World/SingularParent/BodyS".to_owned(),
            ],
        );
        // Uniform (2,2,2) parent: no mujocoParentInv needed, parent_scale == 2.0!
        assert!(sink.bodies[0].parent_inv.is_none());
        assert!(!sink.bodies[0].reset_xform_stack);
        assert!((sink.bodies[0].parent_scale - 2.0).abs() < 1e-12);
        // Singular (0,1,1) parent: safely falls back to !resetXformStack! without NaN!
        assert!(sink.bodies[1].reset_xform_stack);
        assert!(sink.bodies[1].parent_inv.is_none());

        let (mjcf, receipt, model) = decode_usda_to_mjcf(usda).expect("decode");
        assert_eq!(model.equalities.len(), 1);
        assert_eq!(model.equalities[0].kind, "weld");
        assert!(mjcf.contains("<weld name=\"World_WeldConstraint\""));
        assert_eq!(receipt.equality_count, 1);

        // Hostile oversized / truncated inputs fail closed cleanly.
        let tiny = UsdaLimits {
            max_bytes: 16,
            ..UsdaLimits::default()
        };
        assert!(matches!(
            decode_usda_to_mjcf_with_limits(usda, &tiny),
            Err(UsdAdapterError::ResourceBound { .. })
        ));
        assert!(matches!(
            decode_usda_to_mjcf("def Xform \"Broken\" { "),
            Err(UsdAdapterError::Malformed { .. })
        ));
    }
}
