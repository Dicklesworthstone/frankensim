#![forbid(unsafe_code)]
//! Gauntlet G0/G3/G5 tests for `fs_fsim::authoring` (`default`, `frame`, `attach`,
//! `replicate`, `keyframe`, `mocap`) and `fs_fsim::recompile` (transactional
//! stable-ID-keyed recompile with atomic rollback), bead
//! `frankensim-mujoco-robotics-k6d9k.26`.

use core::f64::consts::PI;

use fs_fsim::authoring::{
    AuthoringError, AuthoringWarning, EffectiveScale, FlatResetState, FrameScalingMode,
    KeyframeLayout, PrimitiveDimensions, SubAssemblyRegistry, expand_and_admit_assembly,
    expand_assembly_source, reset_to_keyframe,
};
use fs_fsim::recompile::{
    CompiledJointKind, CompiledModelSnapshot, RecompileError, RecompileWarning, recompile_source,
};
use fs_fsim::{PackCatalog, admit_assembly_source, json, sexpr};

const STEEL_PACK: &[u8] = include_bytes!(
    "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
);

const HEADER: &str = r#"
  (version 1) (units "SI") (seed 0x2601)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 600s) (mem 256MiB))
  (capability :cores 1cores :mem 256MiB :wall 600s :ops (assembly.*))
  (reference-state assembled) (environment earth-lab-air)
  (time-plan :horizon 1.0s :dt 0.001s :sample-rate 200Hz)
"#;

fn steel_packs() -> PackCatalog {
    PackCatalog::from_raw_bytes(&[STEEL_PACK]).expect("valid steel card pack")
}

#[test]
fn free_root_authoring_uses_declared_pose_and_compiles_seven_by_six_coordinates() {
    let packs = steel_packs();
    let registry = SubAssemblyRegistry::new();
    let source = format!(
        r#"(assembly "floating_body" {HEADER}
  (frame "placement" :pos (1m 0m 0m)
    (part "body" :kind rigid-body :geometry (box 0.1m 0.2m 0.3m)
      :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
      :physics (mechanics) :fidelity lumped
      :initial (:position (0.25m -0.5m 2m) :orientation (0.6 0 0.8 0)
        :linear-velocity (1m/s -2m/s 0.5m/s)
        :angular-velocity (-3rad/s 0.25rad/s 2rad/s)))
    (joint "floating" :kind free :parent root :child "body")))"#
    );
    let admitted = expand_and_admit_assembly(&source, &registry, &packs)
        .expect("free joint survives authoring expansion and codec admission");
    let draft = admitted.admitted.draft.input();
    let joint = &draft.joints[0];
    assert_eq!(
        CompiledJointKind::from_draft_kind(joint.kind),
        CompiledJointKind::Free
    );
    assert_eq!(joint.parent, draft.root);
    assert_eq!(joint.axis, [0.0; 3]);
    let initial = draft.parts[0].initial.as_ref().unwrap();
    assert_eq!(initial.position.map(|q| q.value), [1.25, -0.5, 2.0]);
    assert_eq!(initial.linear_velocity.map(|q| q.value), [1.0, -2.0, 0.5]);
    assert_eq!(initial.angular_velocity.map(|q| q.value), [-3.0, 0.25, 2.0]);
    let compiled = CompiledModelSnapshot::from_admitted(&admitted).unwrap();
    let free = &compiled.joints["floating"];
    assert_eq!(free.kind, CompiledJointKind::Free);
    assert_eq!((free.nq, free.nv), (7, 6));
    assert_eq!(&free.qpos0[..3], &[1.25, -0.5, 2.0]);
    assert_eq!(&free.qpos0[3..], &initial.orientation);
    let layout = compiled.keyframe_layout();
    assert_eq!((layout.nq, layout.nv), (7, 6));
}

#[test]
fn g3_attach_expansion_equivalence_byte_identical_canonical_and_plan_hash() {
    let packs = steel_packs();

    // Modular sub-assemblies: `arm` (2 links + revolute joints + probe + requirement)
    // and `gripper` (palm + 2 prismatic fingers + source + PID controller).
    let arm_src = r#"
(sub-assembly "arm"
  (part "upper" :kind rigid-body :geometry (box 0.04m 0.04m 0.25m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0.0m 0.0m 0.25m)
              :orientation (1 0 0 0)
              :linear-velocity (0m/s 0m/s 0m/s)
              :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (part "wrist" :kind rigid-body :geometry (box 0.04m 0.04m 0.25m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0.0m 0.0m 0.5m)
              :orientation (1 0 0 0)
              :linear-velocity (0m/s 0m/s 0m/s)
              :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (joint "shoulder" :kind revolute :parent root :child "upper" :axis (0 1 0))
  (joint "elbow" :kind revolute :parent "upper" :child "wrist" :axis (0 1 0))
  (probe "wrist_wy" :kind field-quantity :target "wrist"
    :quantity "angular-velocity-y" :dims (0 0 -1 0 0 0) :sample-rate 200Hz)
  (requirement "wrist_bound" :probe "wrist_wy" :stat max :relation at-most :limit 25rad/s))
"#;

    // Gripper uses local coordinates relative to its attachment anchor (`arm_wrist` at z = 0.5m).
    // Binary-exact fractions (0.5 + 0.25 = 0.75, 0.5 + 0.375 = 0.875) test exact byte equality!
    let gripper_src = r#"
(assembly "gripper"
  (version 1) (units "SI") (seed 0x9999)
  (part "palm" :kind rigid-body :geometry (box 0.1m 0.04m 0.04m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0.0m 0.0m 0.25m)
              :orientation (1 0 0 0)
              :linear-velocity (0m/s 0m/s 0m/s)
              :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (part "finger_l" :kind rigid-body :geometry (box 0.02m 0.02m 0.125m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0.05m 0.0m 0.375m)
              :orientation (1 0 0 0)
              :linear-velocity (0m/s 0m/s 0m/s)
              :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (joint "mount" :kind fixed :parent root :child "palm" :axis (0 0 1))
  (joint "slide_l" :kind prismatic :parent "palm" :child "finger_l" :axis (1 0 0)
    :limits (-0.05m 0.05m))
  (source "pinch" :part "finger_l" :port "mechanics" :history (constant 10N))
  (controller "servo" :sensor ("finger_l" "position") :actuator ("finger_l" "mechanics")
    :sample-rate 200Hz :law (pid :kp 72N/m :ki 36N/m/s :kd 38.4N*s/m :setpoint 0.05m)))
"#;

    let mut reg = SubAssemblyRegistry::new();
    reg.insert("arm", arm_src);
    reg.insert("gripper", gripper_src);

    let composed_src = format!(
        r#"(assembly "robot_manipulator" {HEADER}
  (attach "arm" :at root :prefix "arm_")
  (attach "gripper" :at "arm_wrist" :prefix "grip_"))"#
    );

    let manual_src = format!(
        r#"(assembly "robot_manipulator" {HEADER}
  (part "arm_upper" :kind rigid-body :geometry (box 0.04m 0.04m 0.25m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0.0m 0.0m 0.25m)
              :orientation (1 0 0 0)
              :linear-velocity (0m/s 0m/s 0m/s)
              :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (part "arm_wrist" :kind rigid-body :geometry (box 0.04m 0.04m 0.25m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0.0m 0.0m 0.5m)
              :orientation (1 0 0 0)
              :linear-velocity (0m/s 0m/s 0m/s)
              :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (joint "arm_shoulder" :kind revolute :parent root :child "arm_upper" :axis (0 1 0))
  (joint "arm_elbow" :kind revolute :parent "arm_upper" :child "arm_wrist" :axis (0 1 0))
  (probe "arm_wrist_wy" :kind field-quantity :target "arm_wrist"
    :quantity "angular-velocity-y" :dims (0 0 -1 0 0 0) :sample-rate 200Hz)
  (requirement "arm_wrist_bound" :probe "arm_wrist_wy" :stat max :relation at-most :limit 25rad/s)
  (part "grip_palm" :kind rigid-body :geometry (box 0.1m 0.04m 0.04m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0.0m 0.0m 0.75m)
              :orientation (1 0 0 0)
              :linear-velocity (0m/s 0m/s 0m/s)
              :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (part "grip_finger_l" :kind rigid-body :geometry (box 0.02m 0.02m 0.125m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0.05m 0.0m 0.875m)
              :orientation (1 0 0 0)
              :linear-velocity (0m/s 0m/s 0m/s)
              :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (joint "grip_mount" :kind fixed :parent "arm_wrist" :child "grip_palm" :axis (0 0 1))
  (joint "grip_slide_l" :kind prismatic :parent "grip_palm" :child "grip_finger_l" :axis (1 0 0)
    :limits (-0.05m 0.05m))
  (source "grip_pinch" :part "grip_finger_l" :port "mechanics" :history (constant 10N))
  (controller "grip_servo" :sensor ("grip_finger_l" "position") :actuator ("grip_finger_l" "mechanics")
    :sample-rate 200Hz :law (pid :kp 72N/m :ki 36N/m/s :kd 38.4N*s/m :setpoint 0.05m)))"#
    );

    let composed = expand_and_admit_assembly(&composed_src, &reg, &packs).unwrap();
    let manual =
        expand_and_admit_assembly(&manual_src, &SubAssemblyRegistry::new(), &packs).unwrap();
    let direct_manual = admit_assembly_source(manual_src.as_bytes(), &packs).unwrap();

    // Byte-identical canonical source, BLAKE3 source hash, DraftAssembly content hash & plan digest!
    assert_eq!(
        composed.expanded.canonical_source,
        manual.expanded.canonical_source
    );
    assert_eq!(
        composed.expanded.canonical_hash,
        manual.expanded.canonical_hash
    );
    assert_eq!(composed.admitted.source_hash, direct_manual.source_hash);
    assert_eq!(
        composed.admitted.draft.content_hash(),
        direct_manual.draft.content_hash()
    );
    assert_eq!(composed.plan_digest, manual.plan_digest);

    // JSON concrete syntax equivalence.
    let ast_json = json::print_checked(&sexpr::parse(&composed_src).unwrap()).unwrap();
    let via_json = expand_and_admit_assembly(&ast_json, &reg, &packs).unwrap();
    assert_eq!(via_json.plan_digest, composed.plan_digest);

    // Site-anchored attach with :suffix also resolves parent body and pose cleanly.
    let via_site = format!(
        r#"(assembly "robot_manipulator" {HEADER}
  (attach "arm" :at root :prefix "arm_")
  (site "tool_flange" :parent "arm_wrist" :pos (0.0m 0.0m 0.0m))
  (attach "gripper" :at "tool_flange" :prefix "grip_" :suffix "_r"))"#
    );
    let site_exp = expand_and_admit_assembly(&via_site, &reg, &packs).unwrap();
    assert!(site_exp.expanded.parts.contains_key("grip_palm_r"));
    assert_eq!(site_exp.expanded.joints["grip_mount_r"].parent, "arm_wrist");
    let sp = site_exp.expanded.parts["grip_palm_r"].world_pose.pos_m;
    assert_eq!(sp[0].to_bits(), 0.0_f64.to_bits());
    assert_eq!(sp[1].to_bits(), 0.0_f64.to_bits());
    assert_eq!(sp[2].to_bits(), 0.75_f64.to_bits());
}

#[test]
fn g0_replicate_staircase_linear_and_spiral_se3() {
    let packs = steel_packs();

    // 1. 10-step linear staircase admitted end-to-end through `admit_assembly_source`.
    let linear_src = format!(
        r#"(assembly "staircase_10" {HEADER}
  (replicate :count 10 :offset (0.3m 0.0m 0.18m) :sep "_"
    (part "tread" :kind rigid-body :geometry (box 0.3m 1.0m 0.04m)
      :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
      :physics (mechanics) :fidelity lumped)
    (joint "anchor" :kind fixed :parent root :child "tread" :axis (0 0 1))))"#
    );
    let linear =
        expand_and_admit_assembly(&linear_src, &SubAssemblyRegistry::new(), &packs).unwrap();
    assert_eq!(linear.expanded.part_order.len(), 10);
    assert_eq!(linear.expanded.joint_order.len(), 10);
    assert_eq!(linear.admitted.draft.input().parts.len(), 10);
    for i in 0..10_usize {
        let pname = format!("tread_{i}");
        let jname = format!("anchor_{i}");
        assert_eq!(linear.expanded.part_order[i], pname);
        assert_eq!(linear.expanded.joint_order[i], jname);
        let pos = linear.expanded.parts[&pname].world_pose.pos_m;
        assert!((pos[0] - 0.3_f64 * (i as f64)).abs() <= 1.0e-15_f64);
        assert!(pos[1].abs() <= 1.0e-15_f64);
        assert!((pos[2] - 0.18_f64 * (i as f64)).abs() <= 1.0e-15_f64);
    }

    // 2. 10-step rotated spiral staircase (offset = (0.3, 0, 0.18), euler = (0, 0, pi/10 = 18deg)).
    let spiral_src = format!(
        r#"(assembly "spiral_stair_10" {HEADER}
  (replicate :count 10 :offset (0.3m 0.0m 0.18m) :euler (0deg 0deg 18deg) :sep "_"
    (part "step" :kind rigid-body :geometry (box 0.3m 0.8m 0.04m)
      :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
      :physics (mechanics) :fidelity lumped
      :initial (:position (0m 0m 0m) :orientation (1 0 0 0)
                :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)))))"#
    );
    let spiral =
        expand_and_admit_assembly(&spiral_src, &SubAssemblyRegistry::new(), &packs).unwrap();
    let dtheta = PI / 10.0_f64;
    for k in 0..10_usize {
        let pname = format!("step_{k}");
        let pose = spiral.expanded.parts[&pname].world_pose;
        let mut ex = 0.0_f64;
        let mut ey = 0.0_f64;
        for j in 0..k {
            let (sj, cj) = ((j as f64) * dtheta).sin_cos();
            ex += 0.3_f64 * cj;
            ey += 0.3_f64 * sj;
        }
        let ez = 0.18_f64 * (k as f64);
        let (sh, ch) = (0.5_f64 * (k as f64) * dtheta).sin_cos();
        assert!((pose.pos_m[0] - ex).abs() <= 1.0e-14_f64);
        assert!((pose.pos_m[1] - ey).abs() <= 1.0e-14_f64);
        assert!((pose.pos_m[2] - ez).abs() <= 1.0e-14_f64);
        assert!((pose.quat[0] - ch).abs() <= 1.0e-14_f64);
        assert!(pose.quat[1].abs() <= 1.0e-14_f64);
        assert!(pose.quat[2].abs() <= 1.0e-14_f64);
        assert!((pose.quat[3] - sh).abs() <= 1.0e-14_f64);
    }

    // 3. Replicating a named sub-assembly carrying its own local `(default ...)` does NOT collide,
    //    and count = 12 zero-pads indices 00..11; count = 0 emits zero parts.
    let mut reg = SubAssemblyRegistry::new();
    reg.insert(
        "bay",
        r#"(sub-assembly "bay"
  (default "local_shelf" (part :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped))
  (part "plank" :class "local_shelf" :kind rigid-body :geometry (box 1.0m 0.4m 0.02m)))"#,
    );
    let shelves_src = format!(
        r#"(assembly "warehouse" {HEADER}
  (replicate "bay" :count 12 :offset (0m 0m 0.5m) :sep "_")
  (replicate "bay" :count 0 :offset (1m 0m 0m) :prefix "none_"))"#
    );
    let shelves = expand_and_admit_assembly(&shelves_src, &reg, &packs).unwrap();
    assert_eq!(shelves.expanded.part_order.len(), 12);
    assert_eq!(shelves.expanded.part_order[0], "plank_00");
    assert_eq!(shelves.expanded.part_order[11], "plank_11");

    // Negative count refused cleanly.
    let bad = format!(r#"(assembly "bad" {HEADER} (replicate :count -1 (part "x")))"#);
    assert!(matches!(
        expand_assembly_source(&bad, &reg),
        Err(AuthoringError::InvalidForm { .. })
    ));
}

#[test]
fn g0_default_cascade_and_frame_similar_vs_geometry_scaling() {
    let packs = steel_packs();

    // Test both flat :parent and nested MuJoCo-style (default ...) cascade + :childclass +
    // deep :initial merging + similar vs geometry frame scaling.
    let src = format!(
        r#"(assembly "cascade_and_scale" {HEADER}
  (default "main"
    (part :kind rigid-body
          :material "steel-music-wire-ligo-p1400229"
          :query-temp 293.15K
          :physics (mechanics)
          :fidelity lumped
          :initial (:position (0m 0m 0m)
                    :orientation (1 0 0 0)
                    :linear-velocity (0m/s 0m/s 0m/s)
                    :angular-velocity (0rad/s 0rad/s 0rad/s)))
    (joint :kind revolute :axis (0 1 0) :damping 0.2N*m*s/rad :limits (-2.0rad 2.0rad))
    (default "arm"
      (joint :damping 0.8N*m*s/rad)))
  (default "wrist" :parent "arm"
    (joint :limits (-0.9rad 0.9rad)))

  ; Unscaled reference box: 0.2 x 0.3 x 0.5 m, explicit mass 10 kg, inertia (1.0, 2.0, 2.5)
  (part "base" :geometry (box 0.2m 0.3m 0.5m) :mass 10kg :inertia (1.0 2.0 2.5))

  ; Similar scaling s = 2: length 2x, mass 2^3 = 8x, inertia 2^5 = 32x!
  (frame "sim_frame" :pos (1m 0m 0m) :scale 2 :scaling similar :childclass "arm"
    (part "sim_box" :geometry (box 0.2m 0.3m 0.5m) :mass 10kg :inertia (1.0 2.0 2.5)
      :initial (:position (0.1m 0m 0m)))
    (joint "sim_j" :parent "base" :child "sim_box")
    ; Nested geometry frame s = 1.5 inside similar s = 2 -> length 3x, mass 8x, inertia 8*9 = 72x!
    (frame "nested_geo" :scale 1.5 :scaling geometry :childclass "wrist"
      (part "nest_box" :geometry (box 0.2m 0.3m 0.5m) :mass 10kg :inertia (1.0 2.0 2.5))
      (joint "nest_j" :parent "sim_box" :child "nest_box")))

  ; Geometry scaling s = 2: length 2x, mass 1x (fixed!), inertia 2^2 = 4x!
  (frame "geo_frame" :pos (0m 2m 0m) :scale 2 :scaling geometry
    (part "geo_box" :geometry (box 0.2m 0.3m 0.5m) :mass 10kg :inertia (1.0 2.0 2.5))
    (joint "geo_slide" :kind prismatic :parent "base" :child "geo_box" :axis (0 0 1)
      :limits (-0.1m 0.2m)))

  ; Explicit :mass-scale override on similar s = 2 -> mass 5x, inertia 5 * 2^2 = 20x!
  (frame "ovr_frame" :scale 2 :scaling similar :mass-scale 5.0
    (part "ovr_box" :geometry (box 0.2m 0.3m 0.5m) :mass 10kg :inertia (1.0 2.0 2.5)))

  ; Anisotropic box scaling (2 3 4) with similar mode -> mass 24x, exact second-moment inertia!
  (frame "aniso_frame" :scale (2 3 4) :scaling similar
    (part "aniso_box" :geometry (box 0.2m 0.3m 0.5m))))"#
    );

    let adm = expand_and_admit_assembly(&src, &SubAssemblyRegistry::new(), &packs).unwrap();
    let exp = &adm.expanded;

    // Default cascade verification:
    // - `sim_j` inherits `arm` damping 0.8 AND `main` limits (-2, 2).
    // - `nest_j` inherits `wrist` limits (-0.9, 0.9) AND `arm` damping 0.8 AND `main` kind/axis!
    let sim_j = adm
        .admitted
        .draft
        .input()
        .joints
        .iter()
        .find(|j| j.name == "sim_j")
        .unwrap();
    assert!((sim_j.damping.unwrap().value - 0.8_f64).abs() <= 1.0e-15_f64);
    assert!((sim_j.limits.as_ref().unwrap().upper.value - 2.0_f64).abs() <= 1.0e-15_f64);

    let nest_j = adm
        .admitted
        .draft
        .input()
        .joints
        .iter()
        .find(|j| j.name == "nest_j")
        .unwrap();
    assert!((nest_j.damping.unwrap().value - 0.8_f64).abs() <= 1.0e-15_f64);
    assert!((nest_j.limits.as_ref().unwrap().upper.value - 0.9_f64).abs() <= 1.0e-15_f64);

    // Prismatic joint limits scaled by 2x inside geo_frame.
    let geo_slide = adm
        .admitted
        .draft
        .input()
        .joints
        .iter()
        .find(|j| j.name == "geo_slide")
        .unwrap();
    assert!((geo_slide.limits.as_ref().unwrap().lower.value - (-0.2_f64)).abs() <= 1.0e-15_f64);
    assert!((geo_slide.limits.as_ref().unwrap().upper.value - 0.4_f64).abs() <= 1.0e-15_f64);

    // Similar s = 2: mass 8x (80 kg), inertia 32x, child pos 1.0 + 2 * 0.1 = 1.2 m!
    let base = &exp.parts["base"];
    let sim = &exp.parts["sim_box"];
    assert_eq!(sim.effective_scale.mode, FrameScalingMode::Similar);
    assert!((sim.world_pose.pos_m[0] - 1.2_f64).abs() <= 1.0e-15_f64);
    assert!((sim.scaled_mass_kg.unwrap() / base.base_mass_kg.unwrap() - 8.0_f64).abs() <= 1.0e-14);
    for (got, orig) in sim
        .scaled_inertia_kg_m2
        .unwrap()
        .iter()
        .zip(base.base_inertia_kg_m2.unwrap())
    {
        assert!(((got / orig) - 32.0_f64).abs() / 32.0_f64 <= 1.0e-14_f64);
    }
    assert_eq!(
        sim.scaled_geometry,
        Some(PrimitiveDimensions::Box {
            lx: 0.4_f64,
            ly: 0.6_f64,
            lz: 1.0_f64,
        })
    );

    // Geometry s = 2: mass 1x (10 kg!), inertia 4x!
    let geo = &exp.parts["geo_box"];
    assert_eq!(geo.effective_scale.mode, FrameScalingMode::Geometry);
    assert!((geo.scaled_mass_kg.unwrap() / base.base_mass_kg.unwrap() - 1.0_f64).abs() <= 1.0e-14);
    for (got, orig) in geo
        .scaled_inertia_kg_m2
        .unwrap()
        .iter()
        .zip(base.base_inertia_kg_m2.unwrap())
    {
        assert!(((got / orig) - 4.0_f64).abs() / 4.0_f64 <= 1.0e-14_f64);
    }

    // Explicit :mass-scale 5.0 override on similar s = 2: mass 5x, inertia 20x.
    let ovr = &exp.parts["ovr_box"];
    assert!((ovr.scaled_mass_kg.unwrap() / base.base_mass_kg.unwrap() - 5.0_f64).abs() <= 1.0e-14);
    for (got, orig) in ovr
        .scaled_inertia_kg_m2
        .unwrap()
        .iter()
        .zip(base.base_inertia_kg_m2.unwrap())
    {
        assert!(((got / orig) - 20.0_f64).abs() / 20.0_f64 <= 1.0e-14_f64);
    }

    // Nested similar(2) -> geometry(1.5): length 3x, mass 8x, inertia 72x.
    let nest = &exp.parts["nest_box"];
    assert!((nest.scaled_mass_kg.unwrap() - 80.0_f64).abs() <= 1.0e-13_f64);
    assert!((nest.effective_scale.uniform_inertia_scale().unwrap() - 72.0_f64).abs() <= 1.0e-13);

    // Density-derived analytical box inertia under anisotropic (2, 3, 4) similar scaling.
    let aniso = &exp.parts["aniso_box"];
    let rho = 7800.0_f64;
    let (m_got, i_got) = aniso
        .base_geometry
        .unwrap()
        .scaled_mass_and_inertia(rho, &aniso.effective_scale, "aniso")
        .unwrap();
    let (m_exp, i_exp) = aniso.scaled_geometry.unwrap().mass_and_diag_inertia(rho);
    assert!((m_got - m_exp).abs() / m_exp <= 1.0e-15_f64);
    for (a, b) in i_got.iter().zip(i_exp) {
        assert!((a - b).abs() / b <= 1.0e-14_f64);
    }

    // Also verify cylinder, sphere, and tube exact 8x/32x (similar) vs 1x/4x (geometry).
    let s_sim = EffectiveScale::new([2.0_f64; 3], FrameScalingMode::Similar, None, "t").unwrap();
    let s_geo = EffectiveScale::new([2.0_f64; 3], FrameScalingMode::Geometry, None, "t").unwrap();
    for prim in [
        PrimitiveDimensions::Cylinder {
            radius: 0.05_f64,
            height: 0.4_f64,
        },
        PrimitiveDimensions::Sphere { radius: 0.1_f64 },
        PrimitiveDimensions::Tube {
            inner_radius: 0.03_f64,
            outer_radius: 0.05_f64,
            length: 0.5_f64,
        },
    ] {
        let (m0, i0) = prim.mass_and_diag_inertia(rho);
        let (ms, is) = prim.scaled_mass_and_inertia(rho, &s_sim, "sim").unwrap();
        let (mg, ig) = prim.scaled_mass_and_inertia(rho, &s_geo, "geo").unwrap();
        assert!((ms / m0 - 8.0_f64).abs() / 8.0_f64 <= 1.0e-14_f64);
        assert!((mg / m0 - 1.0_f64).abs() <= 1.0e-14_f64);
        for k in 0..3 {
            assert!((is[k] / i0[k] - 32.0_f64).abs() / 32.0_f64 <= 1.0e-14_f64);
            assert!((ig[k] / i0[k] - 4.0_f64).abs() / 4.0_f64 <= 1.0e-14_f64);
        }
    }

    // Refusals: unknown default class, duplicate class, default cycle, non-uniform sphere, 2-arg scale.
    let reg = SubAssemblyRegistry::new();
    assert!(matches!(
        expand_assembly_source(r#"(assembly "a" (part "p" :class "ghost"))"#, &reg),
        Err(AuthoringError::UnknownDefaultClass { class, .. }) if class == "ghost"
    ));
    assert!(matches!(
        expand_assembly_source(r#"(assembly "a" (default "dup") (default "dup"))"#, &reg),
        Err(AuthoringError::DuplicateDefaultClass { class }) if class == "dup"
    ));
    assert!(matches!(
        expand_assembly_source(
            r#"(assembly "a" (default "c1" :parent "c2") (default "c2" :parent "c1"))"#,
            &reg
        ),
        Err(AuthoringError::DefaultCycle { cycle }) if cycle.len() >= 3 && cycle.first() == cycle.last()
    ));
    assert!(matches!(
        expand_assembly_source(
            r#"(assembly "a" (frame "f" :scale (1 2 1) (part "ball" :geometry (sphere 0.1m))))"#,
            &reg
        ),
        Err(AuthoringError::InvalidScale { .. })
    ));
    assert!(matches!(
        expand_assembly_source(r#"(assembly "a" (frame "f" :scale (2 2)))"#, &reg),
        Err(AuthoringError::InvalidScale { .. })
    ));
}

#[test]
fn g0_keyframe_and_mocap_validation_and_wake_semantics() {
    let packs = steel_packs();
    let src = format!(
        r#"(assembly "kf_mocap" {HEADER}
  (part "link" :kind rigid-body :geometry (box 0.04m 0.04m 0.4m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0.2m) :orientation (1 0 0 0)
              :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (part "target_cart" :mocap true :kind rigid-body :geometry (box 0.2m 0.2m 0.1m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0.5m 0.25m 0.05m) :orientation (1 0 0 0)
              :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (joint "hinge" :kind revolute :parent root :child "link" :axis (0 1 0)
    :stiffness 1.0N*m/rad :rest 0.1rad)
  (source "motor" :part "link" :port "mechanics" :history (constant 0N*m) :act-width 1)
  (keyframe "ready" :time 0.5s :qpos (0.75) :qvel (-0.2) :ctrl (1.5) :act (0.4)
    :mpos (1.0 0.5 0.2) :mquat (1 0 0 0))
  (keyframe "bad_len" :qpos (0.1 0.2)))"#
    );

    let reg = SubAssemblyRegistry::new();
    let snap = CompiledModelSnapshot::compile_source(&src, &reg, Some(&packs)).unwrap();
    assert_eq!(snap.mocap_bodies.len(), 1);
    assert!(snap.mocap_bodies["target_cart"].wakes_sleeping);
    assert!(!snap.parts["link"].is_mocap);
    assert!(snap.parts["target_cart"].is_mocap);

    // KeyedRuntimeState::reset_to_keyframe applies cleanly.
    let mut state = snap.default_state();
    assert_eq!(state.qpos["hinge"].len(), 1);
    assert_eq!(state.qpos["hinge"][0].to_bits(), 0.1_f64.to_bits());
    state.reset_to_keyframe(&snap, "ready").unwrap();
    assert_eq!(state.time_s.to_bits(), 0.5_f64.to_bits());
    assert_eq!(state.qpos["hinge"][0].to_bits(), 0.75_f64.to_bits());
    assert_eq!(state.qvel["hinge"][0].to_bits(), (-0.2_f64).to_bits());
    assert_eq!(state.ctrl["motor"][0].to_bits(), 1.5_f64.to_bits());
    assert_eq!(state.act["motor"][0].to_bits(), 0.4_f64.to_bits());
    let mp = state.mocap["target_cart"].pose.pos_m;
    assert!((mp[0] - 1.0_f64).abs() <= 1.0e-15_f64);
    assert!((mp[1] - 0.5_f64).abs() <= 1.0e-15_f64);
    assert!((mp[2] - 0.2_f64).abs() <= 1.0e-15_f64);

    // Refusal on bad length or unknown keyframe leaves state 100% bit-unchanged!
    let before = state.clone();
    assert!(matches!(
        state.reset_to_keyframe(&snap, "bad_len"),
        Err(AuthoringError::InvalidKeyframe { .. })
    ));
    assert!(state.bit_eq(&before));
    assert!(matches!(
        state.reset_to_keyframe(&snap, "nonexistent"),
        Err(AuthoringError::InvalidKeyframe { .. })
    ));
    assert!(state.bit_eq(&before));

    // Flat reset_to_keyframe rejects NaN atomically.
    let mut bad_kf = snap.keyframes["ready"].clone();
    bad_kf.qvel = Some(vec![f64::NAN]);
    let mut flat = FlatResetState {
        time_s: 9.0_f64,
        qpos: vec![0.3_f64],
        qvel: vec![0.4_f64],
        ctrl: vec![0.5_f64],
        act: vec![0.6_f64],
        mpos: vec![[0.0_f64; 3]],
        mquat: vec![[1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64]],
    };
    let flat_before = flat.clone();
    assert!(matches!(
        reset_to_keyframe(
            &bad_kf,
            KeyframeLayout {
                nq: 1,
                nv: 1,
                nu: 1,
                na: 1,
                nmocap: 1,
            },
            None,
            &mut flat
        ),
        Err(AuthoringError::InvalidKeyframe { .. })
    ));
    assert_eq!(flat, flat_before);

    // Mocap wake-flag semantics.
    let mc = state.mocap.get_mut("target_cart").unwrap();
    assert!(!mc.dirty_wake);
    // Setting identical pose does NOT wake.
    assert!(
        !mc.set_pose(
            "target_cart",
            [1.0_f64, 0.5_f64, 0.2_f64],
            [1.0, 0.0, 0.0, 0.0]
        )
        .unwrap()
    );
    assert!(!mc.dirty_wake);
    // Moving pose wakes sleeping bodies.
    assert!(
        mc.set_pose(
            "target_cart",
            [1.1_f64, 0.5_f64, 0.2_f64],
            [1.0, 0.0, 0.0, 0.0]
        )
        .unwrap()
    );
    assert!(mc.dirty_wake);
    mc.clear_wake();
    assert!(!mc.dirty_wake);
    // Zero-norm quaternion refused atomically.
    let mc_before = *mc;
    assert!(matches!(
        mc.set_pose("target_cart", [2.0_f64, 0.0_f64, 0.0_f64], [0.0; 4]),
        Err(AuthoringError::InvalidMocap { .. })
    ));
    assert!(mc.bit_eq(&mc_before));

    // Dynamic revolute joint with mocap child is refused.
    let bad_mocap = format!(
        r#"(assembly "bad_mc" {HEADER}
  (part "cart" :mocap true :kind rigid-body :geometry (box 0.1m 0.1m 0.1m))
  (joint "j" :kind revolute :parent root :child "cart" :axis (0 0 1)))"#
    );
    assert!(matches!(
        expand_assembly_source(&bad_mocap, &reg),
        Err(AuthoringError::InvalidMocap { body, .. }) if body == "cart"
    ));
}

#[test]
fn g0_g5_transactional_recompile_preserves_state_and_rolls_back_on_error() {
    let packs = steel_packs();
    let mut reg = SubAssemblyRegistry::new();
    reg.insert("cycle_a", r#"(sub-assembly "cycle_a" (attach "cycle_b"))"#);
    reg.insert("cycle_b", r#"(sub-assembly "cycle_b" (attach "cycle_a"))"#);

    let v1_src = format!(
        r#"(assembly "cell" {HEADER}
  (frame "arm_mount" :scale 1.0
    (part "link_1" :kind rigid-body :geometry (box 0.04m 0.04m 0.4m)
      :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
      :physics (mechanics) :fidelity lumped)
    (part "link_2" :kind rigid-body :geometry (box 0.04m 0.04m 0.3m)
      :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
      :physics (mechanics) :fidelity lumped)
    (part "tool" :kind rigid-body :geometry (box 0.05m 0.05m 0.05m)
      :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
      :physics (mechanics) :fidelity lumped)
    (joint "j1" :kind revolute :parent root :child "link_1" :axis (0 1 0))
    (joint "j2" :kind revolute :parent "link_1" :child "link_2" :axis (0 1 0))
    (joint "j_tool" :kind revolute :parent "link_2" :child "tool" :axis (0 0 1)))
  (part "old_prop" :kind rigid-body :geometry (sphere 0.05m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped)
  (joint "j_old" :kind prismatic :parent root :child "old_prop" :axis (1 0 0))
  (part "cart" :mocap true :kind rigid-body :geometry (box 0.2m 0.2m 0.1m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped)
  (source "drive_1" :part "link_1" :port "mechanics" :history (constant 1N*m)
    :ctrl-width 1 :act-width 2 :history-width 3)
  (probe "p_link_1" :kind field-quantity :target "link_1"
    :quantity "angular-velocity-y" :dims (0 0 -1 0 0 0) :sample-rate 200Hz :history-width 2))"#
    );

    let mut model = CompiledModelSnapshot::compile_source(&v1_src, &reg, Some(&packs)).unwrap();
    let mut state = model.default_state();
    // Inject synthetic equality channel to test `eq_active` preservation in addition to all joints.
    model.equalities.insert("weld_base".to_owned(), true);
    state.eq_active.insert("weld_base".to_owned(), false);

    // Populate mid-rollout non-trivial IEEE-754 state on every channel!
    state.time_s = 1.234_567_89_f64;
    state
        .qpos
        .insert("j1".to_owned(), vec![0.612_345_678_912_3_f64]);
    state.qvel.insert("j1".to_owned(), vec![-1.987_654_321_f64]);
    state.warmstart.insert("j1".to_owned(), vec![4.25_f64]);
    state
        .qpos
        .insert("j2".to_owned(), vec![-0.444_444_444_444_f64]);
    state
        .qvel
        .insert("j2".to_owned(), vec![2.718_281_828_459_f64]);
    state.warmstart.insert("j2".to_owned(), vec![-0.3125_f64]);
    state.qpos.insert("j_tool".to_owned(), vec![1.111_f64]);
    state.qvel.insert("j_tool".to_owned(), vec![0.555_f64]);
    state.qpos.insert("j_old".to_owned(), vec![0.999_f64]);
    state
        .ctrl
        .insert("drive_1".to_owned(), vec![-3.141_592_65_f64]);
    state
        .act
        .insert("drive_1".to_owned(), vec![0.125_f64, 0.875_f64]);
    state
        .history
        .insert("drive_1".to_owned(), vec![1.1_f64, 2.2_f64, 3.3_f64]);
    state
        .history
        .insert("p_link_1".to_owned(), vec![-7.5_f64, 8.25_f64]);
    state
        .mocap
        .get_mut("cart")
        .unwrap()
        .set_pose(
            "cart",
            [0.42_f64, -0.17_f64, 0.88_f64],
            [0.96_f64, 0.0, 0.28_f64, 0.0],
        )
        .unwrap();

    // 1. FIRST verify transactional rollback on 6 distinct error classes!
    let saved_model = model.clone();
    let saved_state = state.clone();
    let saved_digest = state.digest();
    let bad_sources = [
        // (a) syntax error (unclosed paren)
        format!(r#"(assembly "cell" {HEADER} (part "link_1""#),
        // (b) unit / dimension error (time quantity in geometry box length)
        format!(
            r#"(assembly "cell" {HEADER}
  (part "link_1" :kind rigid-body :geometry (box 5s 0.04m 0.4m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped))"#
        ),
        // (c) unknown default class
        format!(
            r#"(assembly "cell" {HEADER}
  (part "link_1" :class "missing_cls" :kind rigid-body :geometry (box 0.04m 0.04m 0.4m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped))"#
        ),
        // (d) circular attach cycle A -> B -> A
        format!(r#"(assembly "cell" {HEADER} (attach "cycle_a"))"#),
        // (e) duplicate name conflict under default :conflict error
        format!(
            r#"(assembly "cell" {HEADER}
  (part "dup" :kind rigid-body :geometry (box 0.1m 0.1m 0.1m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped)
  (part "dup" :kind rigid-body :geometry (box 0.1m 0.1m 0.1m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped))"#
        ),
        // (f) unknown material card rejected during PackCatalog admission
        format!(
            r#"(assembly "cell" {HEADER}
  (part "link_1" :kind rigid-body :geometry (box 0.04m 0.04m 0.4m)
    :material "unobtainium-card" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped))"#
        ),
    ];
    for (idx, bad) in bad_sources.iter().enumerate() {
        let res = recompile_source(&mut model, &mut state, bad, &reg, Some(&packs));
        assert!(res.is_err(), "bad source #{idx} unexpectedly succeeded");
        assert!(
            model.bit_eq(&saved_model),
            "bad source #{idx} mutated live model"
        );
        assert!(
            state.bit_eq(&saved_state),
            "bad source #{idx} mutated live state"
        );
        assert_eq!(state.digest(), saved_digest);
    }

    // 2. Successful mid-rollout recompile:
    //    - Adds `new_prop` + `j_new` (with :stiffness + :rest 0.35rad -> qpos0 = 0.35!) BEFORE robot!
    //    - Removes `old_prop` + `j_old`!
    //    - REORDERS `j2` before `j1`!
    //    - Changes `j_tool` from `revolute` to `prismatic` (resets its qpos/qvel)!
    //    - Scales `arm_mount` from `1.0` to `2.0` (emits ScaleChanged warnings, does NOT rescale qpos)!
    let v2_src = format!(
        r#"(assembly "cell" {HEADER}
  (part "new_prop" :kind rigid-body :geometry (box 0.1m 0.1m 0.1m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped)
  (joint "j_new" :kind revolute :parent root :child "new_prop" :axis (0 0 1)
    :stiffness 0.5N*m/rad :rest 0.35rad)
  (part "cart" :mocap true :kind rigid-body :geometry (box 0.2m 0.2m 0.1m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped)
  (frame "arm_mount" :scale 2.0
    (part "link_2" :kind rigid-body :geometry (box 0.04m 0.04m 0.3m)
      :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
      :physics (mechanics) :fidelity lumped)
    (part "link_1" :kind rigid-body :geometry (box 0.04m 0.04m 0.4m)
      :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
      :physics (mechanics) :fidelity lumped)
    (part "tool" :kind rigid-body :geometry (box 0.05m 0.05m 0.05m)
      :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
      :physics (mechanics) :fidelity lumped)
    (joint "j2" :kind revolute :parent "link_1" :child "link_2" :axis (0 1 0))
    (joint "j_tool" :kind prismatic :parent "link_2" :child "tool" :axis (0 0 1))
    (joint "j1" :kind revolute :parent root :child "link_1" :axis (0 1 0)))
  (probe "p_link_1" :kind field-quantity :target "link_1"
    :quantity "angular-velocity-y" :dims (0 0 -1 0 0 0) :sample-rate 200Hz :history-width 2)
  (source "drive_1" :part "link_1" :port "mechanics" :history (constant 1N*m)
    :ctrl-width 1 :act-width 2 :history-width 3))"#
    );

    let receipt = recompile_source(&mut model, &mut state, &v2_src, &reg, Some(&packs)).unwrap();
    assert_ne!(receipt.old_plan_digest, receipt.new_plan_digest);
    assert_eq!(receipt.preserved_joints, vec!["j1", "j2"]);
    assert_eq!(receipt.added_joints, vec!["j_new"]);
    assert_eq!(receipt.removed_joints, vec!["j_old"]);
    assert_eq!(receipt.reset_kind_changed_joints.len(), 1);
    assert_eq!(receipt.reset_kind_changed_joints[0].name, "j_tool");
    assert_eq!(
        receipt.reset_kind_changed_joints[0].old_kind,
        CompiledJointKind::Revolute
    );
    assert_eq!(
        receipt.reset_kind_changed_joints[0].new_kind,
        CompiledJointKind::Prismatic
    );
    assert_eq!(receipt.preserved_actuators, vec!["drive_1"]);
    assert_eq!(receipt.preserved_mocap, vec!["cart"]);
    assert_eq!(receipt.preserved_history, vec!["drive_1", "p_link_1"]);
    assert_eq!(receipt.removed_eq, vec!["weld_base"]);

    // Verify exact bit-identical survival (NOT auto-rescaled!) despite reordering & prop insertion.
    assert_eq!(state.time_s.to_bits(), saved_state.time_s.to_bits());
    assert_eq!(
        state.qpos["j1"][0].to_bits(),
        saved_state.qpos["j1"][0].to_bits()
    );
    assert_eq!(
        state.qvel["j1"][0].to_bits(),
        saved_state.qvel["j1"][0].to_bits()
    );
    assert_eq!(
        state.warmstart["j1"][0].to_bits(),
        saved_state.warmstart["j1"][0].to_bits()
    );
    assert_eq!(
        state.qpos["j2"][0].to_bits(),
        saved_state.qpos["j2"][0].to_bits()
    );
    assert_eq!(
        state.qvel["j2"][0].to_bits(),
        saved_state.qvel["j2"][0].to_bits()
    );
    assert_eq!(
        state.warmstart["j2"][0].to_bits(),
        saved_state.warmstart["j2"][0].to_bits()
    );
    assert_eq!(
        state.ctrl["drive_1"][0].to_bits(),
        saved_state.ctrl["drive_1"][0].to_bits()
    );
    for (g, s) in state.act["drive_1"].iter().zip(&saved_state.act["drive_1"]) {
        assert_eq!(g.to_bits(), s.to_bits());
    }
    for (g, s) in state.history["drive_1"]
        .iter()
        .zip(&saved_state.history["drive_1"])
    {
        assert_eq!(g.to_bits(), s.to_bits());
    }
    for (g, s) in state.history["p_link_1"]
        .iter()
        .zip(&saved_state.history["p_link_1"])
    {
        assert_eq!(g.to_bits(), s.to_bits());
    }
    assert!(state.mocap["cart"].bit_eq(&saved_state.mocap["cart"]));
    assert!(state.mocap["cart"].dirty_wake);

    // Newly added joint initialized to qpos0 = 0.35; kind-changed joint reset to 0; old removed.
    assert_eq!(state.qpos["j_new"][0].to_bits(), 0.35_f64.to_bits());
    assert_eq!(state.qvel["j_new"][0].to_bits(), 0.0_f64.to_bits());
    assert_eq!(state.qpos["j_tool"][0].to_bits(), 0.0_f64.to_bits());
    assert_eq!(state.qvel["j_tool"][0].to_bits(), 0.0_f64.to_bits());
    assert!(!state.qpos.contains_key("j_old"));

    // Explicit ScaleChanged warnings emitted for `arm_mount`'s surviving parts and joints.
    assert!(receipt.has_scale_change_warning());
    let link1_warn = receipt.warnings.iter().any(|w| {
        matches!(
            w,
            RecompileWarning::ScaleChanged {
                element,
                element_kind: "part",
                old_scale,
                new_scale,
                ..
            } if element == "link_1"
                && (old_scale[0] - 1.0_f64).abs() <= 1.0e-15_f64
                && (new_scale[0] - 2.0_f64).abs() <= 1.0e-15_f64
        )
    });
    assert!(link1_warn, "expected ScaleChanged warning for link_1");

    // Verify `eq_active` survival using standalone `equality` clause (no card pack needed).
    let eq_src_1 =
        r#"(assembly "eq_test" (equality "lock_a" :active true) (equality "lock_b" :active true))"#;
    let eq_src_2 = r#"(assembly "eq_test" (equality "lock_b" :active true) (equality "lock_c" :active false))"#;
    let mut eq_m = CompiledModelSnapshot::compile_source(eq_src_1, &reg, None).unwrap();
    let mut eq_s = eq_m.default_state();
    eq_s.eq_active.insert("lock_b".to_owned(), false);
    let eq_r = recompile_source(&mut eq_m, &mut eq_s, eq_src_2, &reg, None).unwrap();
    assert_eq!(eq_r.preserved_eq, vec!["lock_b"]);
    assert_eq!(eq_r.added_eq, vec!["lock_c"]);
    assert_eq!(eq_r.removed_eq, vec!["lock_a"]);
    assert!(!eq_s.eq_active["lock_b"]);
    assert!(!eq_s.eq_active["lock_c"]);

    // Non-finite live state aborts cleanly without altering model or state.
    eq_s.time_s = f64::NAN;
    let err = recompile_source(&mut eq_m, &mut eq_s, eq_src_1, &reg, None).unwrap_err();
    assert!(matches!(err, RecompileError::InvalidLiveState { .. }));
    assert!(eq_s.time_s.is_nan());
}

#[test]
fn g0_attach_cycle_and_conflict_policies() {
    // 1. Recursive self-attach cycles: A -> B -> A, 3-node A -> B -> C -> A, and A -> A.
    let mut reg = SubAssemblyRegistry::new();
    reg.insert("a", r#"(sub-assembly "a" (attach "b"))"#);
    reg.insert("b", r#"(sub-assembly "b" (attach "a"))"#);
    let err = expand_assembly_source(r#"(assembly "top" (attach "a"))"#, &reg).unwrap_err();
    assert_eq!(
        err,
        AuthoringError::AttachCycle {
            cycle: vec!["a".to_owned(), "b".to_owned(), "a".to_owned()],
        }
    );

    reg.insert("x", r#"(sub-assembly "x" (attach "y"))"#);
    reg.insert("y", r#"(sub-assembly "y" (attach "z"))"#);
    reg.insert("z", r#"(sub-assembly "z" (attach "x"))"#);
    let err3 = expand_assembly_source(r#"(assembly "top" (attach "x"))"#, &reg).unwrap_err();
    assert_eq!(
        err3,
        AuthoringError::AttachCycle {
            cycle: vec![
                "x".to_owned(),
                "y".to_owned(),
                "z".to_owned(),
                "x".to_owned(),
            ],
        }
    );

    reg.insert(
        "self_loop",
        r#"(sub-assembly "self_loop" (attach "self_loop"))"#,
    );
    let err_self =
        expand_assembly_source(r#"(assembly "top" (attach "self_loop"))"#, &reg).unwrap_err();
    assert_eq!(
        err_self,
        AuthoringError::AttachCycle {
            cycle: vec!["self_loop".to_owned(), "self_loop".to_owned()],
        }
    );

    // Unknown sub-assembly & unknown :at anchor fail closed.
    assert!(matches!(
        expand_assembly_source(r#"(assembly "top" (attach "missing"))"#, &reg),
        Err(AuthoringError::UnknownSubAssembly { name, .. }) if name == "missing"
    ));
    reg.insert(
        "box_sub",
        r#"(sub-assembly "box_sub" (part "p" :kind rigid-body :geometry (box 0.2m 0.2m 0.2m) :mass 4kg))"#,
    );
    assert!(matches!(
        expand_assembly_source(r#"(assembly "top" (attach "box_sub" :at "no_such_anchor"))"#, &reg),
        Err(AuthoringError::UnknownAttachmentTarget { target, .. }) if target == "no_such_anchor"
    ));

    // 2. Conflict policies: error, warn, merge.
    reg.insert(
        "box_override",
        r#"(sub-assembly "box_override" (part "p" :kind rigid-body :geometry (box 0.5m 0.5m 0.5m) :mass 9kg))"#,
    );
    let src_err = r#"(assembly "c" (attach "box_sub") (attach "box_override" :conflict error))"#;
    assert!(matches!(
        expand_assembly_source(src_err, &reg),
        Err(AuthoringError::NameConflict { kind, name, .. }) if kind == "part" && name == "p"
    ));

    let src_warn = r#"(assembly "c" (attach "box_sub") (attach "box_override" :conflict warn))"#;
    let exp_warn = expand_assembly_source(src_warn, &reg).unwrap();
    assert_eq!(exp_warn.part_order, vec!["p"]);
    assert_eq!(
        exp_warn.parts["p"].base_mass_kg.map(f64::to_bits),
        Some(4.0_f64.to_bits())
    );
    assert!(exp_warn.warnings.iter().any(|w| matches!(
        w,
        AuthoringWarning::DuplicateNameKept { kind, name, .. } if kind == "part" && name == "p"
    )));

    let src_merge = r#"(assembly "c" (attach "box_sub") (attach "box_override" :conflict merge))"#;
    let exp_merge = expand_assembly_source(src_merge, &reg).unwrap();
    assert_eq!(exp_merge.part_order, vec!["p"]);
    assert_eq!(
        exp_merge.parts["p"].base_mass_kg.map(f64::to_bits),
        Some(9.0_f64.to_bits())
    );
    assert!(exp_merge.canonical_source.contains("0.5m"));
    assert!(exp_merge.warnings.iter().any(|w| matches!(
        w,
        AuthoringWarning::DuplicateNameMerged { kind, name, .. } if kind == "part" && name == "p"
    )));
}

#[test]
fn admit_assembly_source_auto_expands_authoring_sugar_and_registry() {
    let packs = steel_packs();
    let src = format!(
        r#"(assembly "auto_sugar"
          {HEADER}
          (default "steel_link"
            (part :kind rigid-body :material "steel-music-wire-ligo-p1400229"
                  :query-temp 293.15K :physics (mechanics) :fidelity lumped))
          (frame "mount" :pos (0.0m 0.0m 0.5m)
            (part "pend" :class "steel_link" :geometry (box 0.04m 0.04m 0.25m)
              :initial (:position (0.0m 0.0m 0.0m) :orientation (1 0 0 0)
                        :linear-velocity (0m/s 0m/s 0m/s)
                        :angular-velocity (0rad/s 0rad/s 0rad/s))))
          (joint "hinge" :kind revolute :parent root :child "pend" :axis (0 1 0)))"#
    );
    let via_admit = admit_assembly_source(src.as_bytes(), &packs).expect("auto-expanded admit");
    let via_explicit =
        expand_and_admit_assembly(&src, &SubAssemblyRegistry::new(), &packs).expect("explicit");
    assert_eq!(via_admit.source_hash, via_explicit.admitted.source_hash);
    assert_eq!(via_admit.draft.input().parts.len(), 1);

    // Top-level part using `:scale` without `default`/`frame` must also trigger auto-expansion.
    let scaled_src = format!(
        r#"(assembly "scaled_part"
          {HEADER}
          (part "blk" :kind rigid-body :material "steel-music-wire-ligo-p1400229"
                :query-temp 293.15K :physics (mechanics) :fidelity lumped
                :scale 2.0 :geometry (box 0.1m 0.1m 0.1m)
                :initial (:position (0.0m 0.0m 0.0m) :orientation (1 0 0 0)
                          :linear-velocity (0m/s 0m/s 0m/s)
                          :angular-velocity (0rad/s 0rad/s 0rad/s))))"#
    );
    let scaled_admit = admit_assembly_source(scaled_src.as_bytes(), &packs).expect("scaled admit");
    let scaled_exp = expand_and_admit_assembly(&scaled_src, &SubAssemblyRegistry::new(), &packs)
        .expect("scaled explicit");
    assert_eq!(scaled_admit.source_hash, scaled_exp.admitted.source_hash);
}

#[test]
fn l4_transactional_semantic_attach_option_resolution_and_canonical_admission() {
    use fs_fsim::resolver::{OptionField, OptionMergeRule};

    let mut reg = SubAssemblyRegistry::new();
    // High-stiffness dexterous gripper needs smaller timestep, tighter tolerance,
    // larger iteration budget, additional enable flag bit, and matching gravity/integrator.
    reg.insert(
        "dexterous_gripper",
        r#"(sub-assembly "dexterous_gripper"
             (option :timestep 0.001s :tolerance 1e-10 :iterations 150
                     :ccd-iterations 80 :enable-flags 4 :gravity (0 0 -9.81)
                     :integrator "implicitfast")
             (part "finger" :mass 0.2kg :geometry (box 0.02m 0.02m 0.08m)))"#,
    );
    // Incompatible sub-assembly with lunar gravity and Euler integrator.
    reg.insert(
        "lunar_payload",
        r#"(sub-assembly "lunar_payload"
             (option :timestep 0.0005s :gravity (0 0 -1.62) :integrator "Euler")
             (part "lander" :mass 5.0kg :geometry (box 0.2m 0.2m 0.2m)))"#,
    );

    // 1. `:conflict merge` applies Min (timestep/tolerance), Max (iterations/ccd_iterations),
    //    BitOr (enable_flags), and preserves matching RequireEqual (gravity/integrator).
    let src_merge = r#"(assembly "kitchen_robot"
        (option :timestep 0.002s :tolerance 1e-8 :iterations 60
                :enable-flags 3 :gravity (0 0 -9.81) :integrator "implicitfast")
        (part "base" :mass 10.0kg :geometry (box 0.3m 0.3m 0.3m))
        (attach "dexterous_gripper" :at "base" :prefix "g_" :conflict merge))"#;
    let exp = expand_assembly_source(src_merge, &reg).expect("merge options");
    assert!((exp.options.timestep - 0.001).abs() < 1.0e-15, "Min rule: 0.001 wins");
    assert!((exp.options.tolerance - 1.0e-10).abs() < 1.0e-22, "Min rule: 1e-10 wins");
    assert_eq!(exp.options.iterations, 150, "Max rule: 150 wins");
    assert_eq!(exp.options.ccd_iterations, 80, "child-only adoption under Merge");
    assert_eq!(exp.options.enable_flags, 3 | 4, "BitOr rule: 3 | 4 = 7");
    assert_eq!(exp.options.gravity, [0.0, 0.0, -9.81]);
    assert_eq!(exp.options.integrator, "implicitfast");
    assert!(exp.options.is_authored(OptionField::Timestep));
    assert!(exp.options.is_authored(OptionField::CcdIterations));
    // `(option ...)` compiles away cleanly from canonical v2 .fsim output!
    assert!(!exp.canonical_source.contains("(option"));
    assert_eq!(exp.part_order, vec!["base", "g_finger"]);
    assert!(exp.warnings.iter().any(|w| matches!(
        w,
        AuthoringWarning::OptionResolved { field: OptionField::Timestep, .. }
    )));

    // 2. `:conflict merge` STILL fails closed on RequireEqual conflicts (gravity & integrator)!
    let src_bad_merge = r#"(assembly "conflict_robot"
        (option :timestep 0.002s :gravity (0 0 -9.81) :integrator "implicitfast")
        (part "base" :mass 10.0kg :geometry (box 0.3m 0.3m 0.3m))
        (attach "lunar_payload" :at "base" :conflict merge))"#;
    match expand_assembly_source(src_bad_merge, &reg) {
        Err(AuthoringError::OptionConflict { error, .. }) => {
            assert_eq!(error.conflicts.len(), 2);
            assert!(error.conflicts.iter().any(|c| {
                c.field == OptionField::Gravity && c.rule == OptionMergeRule::RequireEqual
            }));
            assert!(error.conflicts.iter().any(|c| {
                c.field == OptionField::Integrator && c.rule == OptionMergeRule::RequireEqual
            }));
        }
        other => panic!("expected OptionConflict on differing gravity/integrator, got {other:?}"),
    }

    // 3. `:conflict warn` keeps parent options and emits OptionResolved warnings.
    let src_warn = r#"(assembly "warn_robot"
        (option :timestep 0.002s :iterations 60 :gravity (0 0 -9.81) :integrator "implicitfast")
        (part "base" :mass 10.0kg :geometry (box 0.3m 0.3m 0.3m))
        (attach "dexterous_gripper" :at "base" :prefix "g_" :conflict warn))"#;
    let exp_warn = expand_assembly_source(src_warn, &reg).expect("warn keeps parent");
    assert!((exp_warn.options.timestep - 0.002).abs() < 1.0e-15);
    assert_eq!(exp_warn.options.iterations, 60);
    assert!(exp_warn.warnings.iter().any(|w| matches!(
        w,
        AuthoringWarning::OptionResolved { field: OptionField::Timestep, .. }
    )));

    // 4. `:conflict error` refuses differing timestep cleanly.
    let src_err = r#"(assembly "err_robot"
        (option :timestep 0.002s)
        (attach "dexterous_gripper" :conflict error))"#;
    assert!(matches!(
        expand_assembly_source(src_err, &reg),
        Err(AuthoringError::OptionConflict { .. })
    ));

    // 5. Full admission through `admit_assembly_source` auto-expands `(option ...)` cleanly!
    let packs = steel_packs();
    let full_src = format!(
        r#"(assembly "option_admit"
          {HEADER}
          (option :timestep 0.001s :iterations 120)
          (part "pend" :kind rigid-body :material "steel-music-wire-ligo-p1400229"
                :query-temp 293.15K :physics (mechanics) :fidelity lumped
                :geometry (box 0.04m 0.04m 0.25m)
                :initial (:position (0.0m 0.0m 0.0m) :orientation (1 0 0 0)
                          :linear-velocity (0m/s 0m/s 0m/s)
                          :angular-velocity (0rad/s 0rad/s 0rad/s))))"#
    );
    let admitted = admit_assembly_source(full_src.as_bytes(), &packs).expect("admit with option");
    assert_eq!(admitted.draft.input().parts.len(), 1);
    assert!((admitted.resolved_options.timestep - 0.001).abs() < 1.0e-15);
    assert_eq!(admitted.resolved_options.iterations, 120);
    assert!(admitted.resolved_options.is_authored(OptionField::Timestep));
    assert!(admitted.resolved_options.is_authored(OptionField::Iterations));

    // 6. CompiledModelSnapshot preserves resolved L4 options across transactional compile/recompile,
    //    while canonical v2 sources without `(option ...)` report `authored_mask() == 0`.
    let snap = CompiledModelSnapshot::compile_source(&full_src, &reg, Some(&packs))
        .expect("compile snapshot with option");
    assert_eq!(snap.options, admitted.resolved_options);
    let canonical_only = admit_assembly_source(&admitted.canonical_source, &packs)
        .expect("admit canonical source");
    assert_eq!(canonical_only.resolved_options.authored_mask(), 0);

    // `CompiledModelSnapshot::bit_eq` distinguishes option-only edits even though
    // `(option ...)` desugars out of canonical v2 S-expression bytes.
    let full_src_dt2 = full_src.replace(":timestep 0.001s", ":timestep 0.0005s");
    let snap_dt2 = CompiledModelSnapshot::compile_source(&full_src_dt2, &reg, Some(&packs))
        .expect("compile snapshot with tighter timestep");
    assert_eq!(snap.canonical_hash, snap_dt2.canonical_hash);
    assert!(!snap.bit_eq(&snap_dt2));
    assert!(snap.bit_eq(&snap));
}
