//! Scene-level batched `multi_ray` and optical hazard integration tests
//! (bead `frankensim-mujoco-robotics-k6d9k.25`).

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use std::time::Instant;

use fs_query::primitives::{ColliderPose, ColliderShape};
use fs_query::ray_batch::generate_camera_rays_into;
use fs_scene::{
    BodyRole, CameraSpec, MultiRayOptions, MultiRayOutput, OpticalDropoutMode, OpticalSurfaceClass,
    OpticalSurfaceProperties, RAY_MISS_DISTANCE, RayDataFieldMask, RayOpticalFlag,
    RayOpticalPolicy, SceneBody, SceneError, SceneRayWorkspace, SensorOpticalConfig, StaticScene,
};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit_f64()
    }

    fn body(&mut self, pos: [f64; 3]) -> SceneBody {
        match self.next_u64() % 6 {
            0 => {
                let hx = self.range(0.1, 0.8);
                let hy = self.range(0.1, 0.8);
                let hz = self.range(0.1, 1.0);
                let yaw = self.range(-PI, PI);
                SceneBody::Box {
                    center_m: pos,
                    half_extents_m: [hx, hy, hz],
                    yaw_rad: yaw,
                }
            }
            1 => SceneBody::primitive(
                ColliderShape::Sphere {
                    radius: self.range(0.1, 0.6),
                },
                ColliderPose::from_translation(pos),
            ),
            2 => {
                let r = self.range(0.08, 0.35);
                let hl = self.range(0.15, 0.8);
                let angle = self.range(-PI, PI);
                let pose =
                    ColliderPose::from_axis_angle(pos, [0.3, -0.7, 0.6], angle).expect("pose");
                SceneBody::primitive(
                    ColliderShape::Capsule {
                        radius: r,
                        half_length: hl,
                    },
                    pose,
                )
            }
            3 => {
                let r = self.range(0.08, 0.4);
                let hl = self.range(0.15, 0.9);
                let angle = self.range(-PI, PI);
                let pose =
                    ColliderPose::from_axis_angle(pos, [-0.5, 0.4, 0.8], angle).expect("pose");
                SceneBody::primitive(
                    ColliderShape::Cylinder {
                        radius: r,
                        half_length: hl,
                    },
                    pose,
                )
            }
            4 => {
                let rx = self.range(0.1, 0.6);
                let ry = self.range(0.1, 0.6);
                let rz = self.range(0.1, 0.6);
                let angle = self.range(-PI, PI);
                let pose =
                    ColliderPose::from_axis_angle(pos, [0.8, 0.2, -0.5], angle).expect("pose");
                SceneBody::primitive(
                    ColliderShape::Ellipsoid {
                        radii: [rx, ry, rz],
                    },
                    pose,
                )
            }
            _ => {
                let hx = self.range(0.1, 0.7);
                let hy = self.range(0.1, 0.7);
                let hz = self.range(0.1, 0.7);
                let angle = self.range(-PI, PI);
                let pose =
                    ColliderPose::from_axis_angle(pos, [0.2, 0.9, 0.4], angle).expect("pose");
                SceneBody::primitive(
                    ColliderShape::Box {
                        half_extents: [hx, hy, hz],
                    },
                    pose,
                )
            }
        }
    }
}

fn unit3(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

fn scan_187_directions() -> Vec<[f64; 3]> {
    let mut dirs = Vec::with_capacity(187);
    for iy in 0..11 {
        let y = (f64::from(iy) - 5.0) * 0.16;
        for ix in 0..17 {
            let x = (f64::from(ix) - 8.0) * 0.16;
            dirs.push(unit3([x, y, -1.0]));
        }
    }
    dirs
}

#[test]
fn scene_optical_class_default_and_mutators() {
    let ground = SceneBody::ground_plane(0.0);
    assert_eq!(ground.default_optical_class(), OpticalSurfaceClass::Diffuse);

    let mut scene = StaticScene::new();
    let idx0 = scene
        .push(ground, BodyRole::Support, 0.01)
        .expect("ground admits");
    assert_eq!(
        scene.optical_class(idx0),
        Some(OpticalSurfaceClass::Diffuse)
    );
    assert_eq!(scene.geom_group(idx0), Some(0));

    let card = OpticalSurfaceProperties::new(0.12, 0.82, 0.95, 0.0).expect("valid glass card");
    let idx1 = scene
        .push_optical_card(
            SceneBody::Box {
                center_m: [2.0, 0.0, 1.0],
                half_extents_m: [0.05, 1.5, 1.0],
                yaw_rad: 0.0,
            },
            BodyRole::KeepOut,
            0.0,
            OpticalSurfaceClass::GlassTransparent,
            card,
            3,
        )
        .expect("glass admits");
    assert_eq!(
        scene.optical_class(idx1),
        Some(OpticalSurfaceClass::GlassTransparent)
    );
    assert_eq!(scene.optical_properties(idx1), Some(card));
    assert_eq!(scene.geom_group(idx1), Some(3));

    scene
        .set_optical_class(idx0, OpticalSurfaceClass::Glossy)
        .expect("set class");
    scene.set_geom_group(idx0, 2).expect("set group");
    let prepared = scene.prepare();
    assert_eq!(prepared[idx0].optical_class, OpticalSurfaceClass::Glossy);
    assert_eq!(prepared[idx0].geom_group, 2);

    assert_eq!(
        scene.set_optical_class(99, OpticalSurfaceClass::Metallic),
        Err(SceneError::BodyIndexOutOfBounds { index: 99, len: 2 })
    );
    assert_eq!(
        scene.set_geom_group(idx0, 32),
        Err(SceneError::InvalidGeomGroup { group: 32 })
    );
    let bad_card = OpticalSurfaceProperties {
        reflectivity: 0.8,
        transmittance: 0.5,
        specular_fraction: 0.0,
        scattering_coeff: 0.0,
    };
    assert!(matches!(
        scene.set_optical_properties(idx0, bad_card),
        Err(SceneError::InvalidOpticalProperties { .. })
    ));
}

#[test]
fn scene_geometric_vs_sensor_physical_all_seven_classes() {
    let mut scene = StaticScene::new();
    // 0: Diffuse ground floor z = 0
    scene
        .push(SceneBody::ground_plane(0.0), BodyRole::Support, 0.01)
        .expect("floor");
    // 1: GlassTransparent sliding door at x = 2.0 (front face x = 1.96)
    scene
        .push_optical(
            SceneBody::Box {
                center_m: [2.0, 0.0, 1.2],
                half_extents_m: [0.04, 1.0, 1.2],
                yaw_rad: 0.0,
            },
            BodyRole::KeepOut,
            0.0,
            OpticalSurfaceClass::GlassTransparent,
        )
        .expect("glass");
    // 2: Diffuse wall behind glass at x = 5.0 (front face x = 4.9)
    scene
        .push_optical(
            SceneBody::Box {
                center_m: [5.0, 0.0, 1.2],
                half_extents_m: [0.1, 2.0, 1.2],
                yaw_rad: 0.0,
            },
            BodyRole::KeepOut,
            0.0,
            OpticalSurfaceClass::Diffuse,
        )
        .expect("back wall");
    // 3: MirrorSpecular wall at y = +2.5 (front face y = 2.45), reflects -Y to Metallic pillar at y = -1.5 (face y = -1.2)
    scene
        .push_optical(
            SceneBody::Box {
                center_m: [0.0, 2.5, 1.2],
                half_extents_m: [1.5, 0.05, 1.2],
                yaw_rad: 0.0,
            },
            BodyRole::KeepOut,
            0.0,
            OpticalSurfaceClass::MirrorSpecular,
        )
        .expect("mirror");
    // 4: Metallic pillar behind origin at y = -1.5 (radius 0.3 -> +Y surface at y = -1.2)
    scene
        .push_optical(
            SceneBody::primitive(
                ColliderShape::Cylinder {
                    radius: 0.3,
                    half_length: 1.2,
                },
                ColliderPose::from_translation([0.0, -1.5, 1.2]),
            ),
            BodyRole::KeepOut,
            0.0,
            OpticalSurfaceClass::Metallic,
        )
        .expect("pillar");
    // 5: BlackMatte server rack along -X at x = -2.0 (face x = -1.7)
    scene
        .push_optical(
            SceneBody::Box {
                center_m: [-2.0, 0.0, 1.2],
                half_extents_m: [0.3, 0.5, 1.2],
                yaw_rad: 0.0,
            },
            BodyRole::KeepOut,
            0.0,
            OpticalSurfaceClass::BlackMatte,
        )
        .expect("rack");
    // 6: SteamScattering kitchen plume along (+1, +1)
    scene
        .push_optical(
            SceneBody::primitive(
                ColliderShape::Sphere { radius: 0.5 },
                ColliderPose::from_translation([2.0, 2.0, 1.2]),
            ),
            BodyRole::KeepOut,
            0.0,
            OpticalSurfaceClass::SteamScattering,
        )
        .expect("steam");
    // 7: Glossy wet floor mat patch along (-1, -1)
    scene
        .push_optical(
            SceneBody::Box {
                center_m: [-2.0, -2.0, 1.2],
                half_extents_m: [0.3, 0.3, 1.2],
                yaw_rad: 0.0,
            },
            BodyRole::KeepOut,
            0.0,
            OpticalSurfaceClass::Glossy,
        )
        .expect("glossy");

    let origin = [0.0, 0.0, 1.2];
    let dirs = [
        [0.0, 0.0, -1.0],         // 0: floor (Diffuse)
        [1.0, 0.0, 0.0],          // 1: glass door -> back wall
        [0.0, 1.0, 0.0], // 2: mirror -> reflects back to Metallic pillar (2.45 + 3.65 = 6.10 m!)
        [-1.0, 0.0, 0.0], // 3: BlackMatte rack
        unit3([1.0, 1.0, 0.0]), // 4: SteamScattering plume
        unit3([-1.0, -1.0, 0.0]), // 5: Glossy cabinet
    ];

    let geo_out = scene
        .multi_ray(
            origin,
            &dirs,
            &MultiRayOptions {
                field_mask: RayDataFieldMask::ALL,
                optical_policy: RayOpticalPolicy::Geometric,
                ..MultiRayOptions::DEFAULT
            },
        )
        .expect("geo");
    assert_eq!(geo_out.geom_ids(), &[0, 1, 3, 5, 6, 7]);
    assert!((geo_out.distance(1).unwrap() - 1.96).abs() < 1.0e-14);
    assert!((geo_out.distance(2).unwrap() - 2.45).abs() < 1.0e-14);

    let phys_out = scene
        .multi_ray(
            origin,
            &dirs,
            &MultiRayOptions {
                field_mask: RayDataFieldMask::ALL,
                optical_policy: RayOpticalPolicy::sensor_physical(),
                ..MultiRayOptions::DEFAULT
            },
        )
        .expect("phys");
    // Floor direct hit.
    assert_eq!(phys_out.geom_ids()[0], 0);
    assert!((phys_out.distance(0).unwrap() - 1.2).abs() < 1.0e-14);
    // Glass transmitted to back wall at x = 4.9 m.
    assert_eq!(phys_out.geom_ids()[1], 2);
    assert!((phys_out.distance(1).unwrap() - 4.9).abs() < 1.0e-14);
    assert_eq!(phys_out.flags()[1], RayOpticalFlag::GlassTransmitted);
    // Mirror virtual-image hit on Metallic pillar: 2.45 + (2.45 - (-1.2)) = 6.10 m!
    assert_eq!(phys_out.geom_ids()[2], 4);
    assert!((phys_out.distance(2).unwrap() - 6.10).abs() < 1.0e-13);
    assert_eq!(
        phys_out.optical_classes()[2],
        Some(OpticalSurfaceClass::Metallic)
    );
    assert_eq!(phys_out.flags()[2], RayOpticalFlag::MirrorReflected);
    // BlackMatte & SteamScattering dropout to -1.0 with explicit flags.
    assert_eq!(
        phys_out.distance(3).unwrap().to_bits(),
        RAY_MISS_DISTANCE.to_bits()
    );
    assert_eq!(phys_out.flags()[3], RayOpticalFlag::DropoutBlackMatte);
    assert_eq!(
        phys_out.distance(4).unwrap().to_bits(),
        RAY_MISS_DISTANCE.to_bits()
    );
    assert_eq!(phys_out.flags()[4], RayOpticalFlag::DropoutSteamScattering);
    // Glossy direct hit preserved.
    assert_eq!(phys_out.geom_ids()[5], 7);
    assert_eq!(
        phys_out.optical_classes()[5],
        Some(OpticalSurfaceClass::Glossy)
    );
    assert_eq!(phys_out.flags()[5], RayOpticalFlag::DirectHit);

    // FlaggedHit keeps geometric distance on BlackMatte & SteamScattering.
    let flagged_out = scene
        .multi_ray(
            origin,
            &dirs,
            &MultiRayOptions {
                field_mask: RayDataFieldMask::DIST,
                optical_policy: RayOpticalPolicy::SensorPhysical(SensorOpticalConfig {
                    dropout_mode: OpticalDropoutMode::FlaggedHit,
                    ..SensorOpticalConfig::DEFAULT
                }),
                ..MultiRayOptions::DEFAULT
            },
        )
        .expect("flagged");
    assert_eq!(flagged_out.geom_ids()[3], 5);
    assert!((flagged_out.distance(3).unwrap() - 1.7).abs() < 1.0e-14);
    assert_eq!(flagged_out.flags()[3], RayOpticalFlag::DropoutBlackMatte);
    assert_eq!(flagged_out.geom_ids()[4], 6);
    assert_eq!(
        flagged_out.flags()[4],
        RayOpticalFlag::DropoutSteamScattering
    );
}

#[test]
fn scene_187_ray_200_body_interior_scan_zero_warm_allocs_and_bit_exact() {
    let mut rng = Rng(0x5C3E_0200_0187_0025);
    let mut scene = StaticScene::new();
    scene
        .push(SceneBody::ground_plane(0.0), BodyRole::Support, 0.01)
        .expect("floor");
    for i in 1..200_usize {
        let pos = [
            rng.range(-10.0, 10.0),
            rng.range(-10.0, 10.0),
            rng.range(0.15, 2.5),
        ];
        let body = rng.body(pos);
        let cls = OpticalSurfaceClass::ALL[i % OpticalSurfaceClass::ALL.len()];
        let group = (i % 4) as u8;
        scene
            .push_optical_card(
                body,
                BodyRole::KeepOut,
                0.0,
                cls,
                OpticalSurfaceProperties::for_class(cls),
                group,
            )
            .expect("body");
    }
    scene.rebuild_index();
    assert_eq!(scene.len(), 200);

    let dirs = scan_187_directions();
    let mask = RayDataFieldMask::ALL;
    let opts = MultiRayOptions {
        cutoff: 12.0,
        field_mask: mask,
        optical_policy: RayOpticalPolicy::sensor_physical(),
        ..MultiRayOptions::DEFAULT
    };

    let mut ws = SceneRayWorkspace::with_capacity(scene.len());
    let mut out = MultiRayOutput::with_capacity(dirs.len(), mask);
    let mut brute = MultiRayOutput::with_capacity(dirs.len(), mask);

    scene
        .multi_ray_into([0.0, 0.0, 1.1], &dirs, &opts, &mut ws, &mut out)
        .expect("cold");
    let ws_fp = ws.allocation_fingerprint();
    let out_fp = out.allocation_fingerprint();

    let n_iters = 100_usize;
    let start = Instant::now();
    for step in 0..n_iters {
        let s = step as f64;
        let origin = [0.03 * s - 1.5, 0.4 * (0.2 * s).cos(), 1.1];
        scene
            .multi_ray_into(origin, &dirs, &opts, &mut ws, &mut out)
            .expect("warm");
        assert_eq!(ws.allocation_fingerprint(), ws_fp, "scene ws reallocated");
        assert_eq!(
            out.allocation_fingerprint(),
            out_fp,
            "scene out reallocated"
        );
        if step % 25 == 0 {
            scene
                .multi_ray_brute_force_into(origin, &dirs, &opts, &mut ws, &mut brute)
                .expect("brute");
            assert!(out.bitwise_eq(&brute), "step {step} bit mismatch");
        }
    }
    let mean_us = start.elapsed().as_secs_f64() * 1.0e6 / (n_iters as f64);
    eprintln!(
        "scene_187_ray_200_body_interior: {n_iters} scans, mean = {mean_us:.2} us/scan (0 warm allocs)"
    );

    // Filtering checks: include_static = false omits entire StaticScene.
    let no_static = MultiRayOptions {
        include_static: false,
        ..opts
    };
    scene
        .multi_ray_into([0.0, 0.0, 1.1], &dirs, &no_static, &mut ws, &mut out)
        .expect("no static");
    assert!(out.geom_ids().iter().all(|&id| id == -1));
    assert_eq!(ws.ray_workspace().active_geom_count(), 0);
}

#[test]
fn scene_orthographic_per_origin_camera_scan() {
    let mut scene = StaticScene::new();
    scene
        .push(SceneBody::ground_plane(0.0), BodyRole::Support, 0.0)
        .expect("floor");
    scene
        .push(
            SceneBody::Box {
                center_m: [0.0, 0.0, 0.5],
                half_extents_m: [0.4, 0.4, 0.5],
                yaw_rad: 0.0,
            },
            BodyRole::KeepOut,
            0.0,
        )
        .expect("pedestal");

    let cam = CameraSpec::orthographic(4, 4, 2.0).expect("ortho");
    let cam_pose = ColliderPose::from_translation([0.0, 0.0, 3.0]);
    let mut origins = Vec::with_capacity(16);
    let mut dirs = Vec::with_capacity(16);
    generate_camera_rays_into(&cam, &cam_pose, &mut origins, &mut dirs).expect("gen");

    let mask = RayDataFieldMask::DIST | RayDataFieldMask::DEPTH;
    let opts = MultiRayOptions {
        field_mask: mask,
        camera_depth_axis: Some((cam_pose.position, cam_pose.axis(2))),
        ..MultiRayOptions::DEFAULT
    };
    let mut ws = SceneRayWorkspace::with_capacity(2);
    let mut out = MultiRayOutput::with_capacity(16, mask);
    scene
        .multi_ray_per_origin_into(&origins, &dirs, &opts, &mut ws, &mut out)
        .expect("cold");
    let ws_fp = ws.allocation_fingerprint();
    let out_fp = out.allocation_fingerprint();
    scene
        .multi_ray_per_origin_into(&origins, &dirs, &opts, &mut ws, &mut out)
        .expect("warm");
    assert_eq!(ws.allocation_fingerprint(), ws_fp);
    assert_eq!(out.allocation_fingerprint(), out_fp);

    // Inner 2x2 pixels (x,y in {-0.25, +0.25}) hit pedestal top at z = 1.0 (dist = depth = 2.0);
    // outer 12 pixels hit ground plane at z = 0.0 (dist = depth = 3.0).
    let mut pedestal_hits = 0_usize;
    let mut floor_hits = 0_usize;
    for i in 0..16 {
        let d = out.distance(i).unwrap();
        let z = out.depth(i).unwrap();
        assert!((d - z).abs() < 1.0e-14);
        if out.geom_ids()[i] == 1 {
            assert!((d - 2.0).abs() < 1.0e-14);
            pedestal_hits += 1;
        } else {
            assert_eq!(out.geom_ids()[i], 0);
            assert!((d - 3.0).abs() < 1.0e-14);
            floor_hits += 1;
        }
    }
    assert_eq!(pedestal_hits, 4);
    assert_eq!(floor_hits, 12);
}
