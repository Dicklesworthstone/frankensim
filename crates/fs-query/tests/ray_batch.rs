//! Gauntlet G0/G1/G2/G3 integration tests for `fs_query::ray_batch`
//! (bead `frankensim-mujoco-robotics-k6d9k.25`).

#![forbid(unsafe_code)]

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::time::Instant;

use fs_geom::heightfield::{HeightFieldChart, PrismSurface};
use fs_query::primitives::{ColliderPose, ColliderShape};
use fs_query::ray_batch::{
    CameraProjection, CameraSpec, MultiRayOptions, MultiRayOutput, MultiRayWorkspace,
    OpticalDropoutMode, OpticalSurfaceClass, OpticalSurfaceProperties, RAY_MISS_DISTANCE,
    RayBatchError, RayDataFieldMask, RayGeom, RayOpticalFlag, RayOpticalPolicy, SdfRayConfig,
    SensorOpticalConfig, generate_camera_directions_into, generate_camera_rays_into, multi_ray,
    multi_ray_brute_force, multi_ray_per_origin, multi_ray_prepare, multi_ray_prepared,
    project_camera_point, project_point_velocity_camera, ray_azimuth, ray_elevation, ray_geom,
    ray_hfield, ray_mesh, ray_sdf,
    unproject_camera_pixel, wrap_azimuth_diff,
};
use fs_query::sdf::octree_sdf::{OctreeSdf, OctreeSdfConfig, TriangleBvh};
use fs_query::sdf::{PosedSdf, SdfGeometry};

/// Deterministic SplitMix64 PRNG (zero external deps, zero float FMA).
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

    fn unit_vec3(&mut self) -> [f64; 3] {
        loop {
            let z = self.range(-1.0, 1.0);
            let phi = self.range(-PI, PI);
            let r = (1.0 - z * z).max(0.0).sqrt();
            let (s, c) = phi.sin_cos();
            let v = [r * c, r * s, z];
            let n = norm3(v);
            if n > 0.5 {
                return [v[0] / n, v[1] / n, v[2] / n];
            }
        }
    }

    fn quat(&mut self) -> [f64; 4] {
        let u1 = self.unit_f64();
        let u2 = self.range(0.0, 2.0 * PI);
        let u3 = self.range(0.0, 2.0 * PI);
        let a = (1.0 - u1).sqrt();
        let b = u1.sqrt();
        let (s2, c2) = u2.sin_cos();
        let (s3, c3) = u3.sin_cos();
        [b * c3, a * s2, a * c2, b * s3]
    }

    fn pose(&mut self, pos: [f64; 3]) -> ColliderPose {
        let q = self.quat();
        ColliderPose::from_quaternion(pos, q).expect("valid random SO(3) pose")
    }

    fn shape(&mut self, allow_plane: bool) -> ColliderShape {
        let kind = if allow_plane {
            self.next_u64() % 6
        } else {
            1 + (self.next_u64() % 5)
        };
        match kind {
            0 => ColliderShape::Plane,
            1 => ColliderShape::Sphere {
                radius: self.range(0.08, 1.2),
            },
            2 => {
                let radius = self.range(0.08, 0.7);
                let half_length = self.range(0.1, 1.1);
                ColliderShape::Capsule {
                    radius,
                    half_length,
                }
            }
            3 => {
                let radius = self.range(0.08, 0.7);
                let half_length = self.range(0.1, 1.1);
                ColliderShape::Cylinder {
                    radius,
                    half_length,
                }
            }
            4 => {
                let rx = self.range(0.1, 1.2);
                let ry = self.range(0.1, 1.2);
                let rz = self.range(0.1, 1.2);
                ColliderShape::Ellipsoid {
                    radii: [rx, ry, rz],
                }
            }
            _ => {
                let hx = self.range(0.08, 1.1);
                let hy = self.range(0.08, 1.1);
                let hz = self.range(0.08, 1.1);
                ColliderShape::Box {
                    half_extents: [hx, hy, hz],
                }
            }
        }
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add_scaled3(a: [f64; 3], b: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn unit3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    [a[0] / n, a[1] / n, a[2] / n]
}

fn unit_cube_mesh(half: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let verts = vec![
        [-half, -half, -half],
        [half, -half, -half],
        [half, half, -half],
        [-half, half, -half],
        [-half, -half, half],
        [half, -half, half],
        [half, half, half],
        [-half, half, half],
    ];
    // Outward CCW winding on all 6 faces.
    let tris = vec![
        [0, 2, 1],
        [0, 3, 2], // -Z
        [4, 5, 6],
        [4, 6, 7], // +Z
        [0, 1, 5],
        [0, 5, 4], // -Y
        [2, 3, 7],
        [2, 7, 6], // +Y
        [0, 4, 7],
        [0, 7, 3], // -X
        [1, 2, 6],
        [1, 6, 5], // +X
    ];
    (verts, tris)
}

fn build_187_height_scan_rays() -> Vec<[f64; 3]> {
    // 17 x 11 downward-fanning height scan matching franken_robotics 187-ray 50 Hz layout.
    let mut dirs = Vec::with_capacity(187);
    for iy in 0..11 {
        let y = (f64::from(iy) - 5.0) * 0.16;
        for ix in 0..17 {
            let x = (f64::from(ix) - 8.0) * 0.16;
            dirs.push(unit3([x, y, -1.0]));
        }
    }
    assert_eq!(dirs.len(), 187);
    dirs
}

fn assert_vec_close(actual: [f64; 3], expected: [f64; 3], tol: f64, label: &str) {
    let err = norm3(sub3(actual, expected));
    assert!(
        err <= tol,
        "{label}: actual={actual:?} expected={expected:?} err={err:.3e} > tol={tol:.3e}"
    );
}

#[test]
fn g0_culling_soundness_10k_rays_seam_poles_inside_grazing_bit_exact() {
    let mut rng = Rng(0x5EED_C0DE_2026_0025);
    let origin = [0.35, -0.25, 0.55];
    let cutoff = 9.5;

    // Build heterogeneous charts: heightfield + mesh BVH + OctreeSdf.
    let hf = HeightFieldChart::from_meters(
        5,
        5,
        1.2,
        1.2,
        0.5,
        (0..25).map(|i| 0.08 * ((i % 5) as f64)).collect(),
    )
    .expect("valid heightfield");
    let (verts, tris) = unit_cube_mesh(0.45);
    let cube_bvh = TriangleBvh::from_mesh(&verts, &tris).expect("valid cube BVH");
    let oct_sdf = OctreeSdf::from_bvh(
        &cube_bvh,
        OctreeSdfConfig {
            max_depth: 3,
            ..OctreeSdfConfig::default()
        },
    )
    .expect("valid octree SDF");

    let mut geoms: Vec<RayGeom<'_>> = vec![
        // 0: straddles azimuth +/-pi seam directly along -X
        RayGeom::primitive(
            ColliderShape::Sphere { radius: 0.55 },
            ColliderPose::from_translation([origin[0] - 3.0, origin[1], origin[2]]),
        ),
        // 1: rotated box crossing +/-pi seam
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [0.35, 0.9, 0.4],
            },
            ColliderPose::from_axis_angle(
                [origin[0] - 2.2, origin[1] + 1.0e-12, origin[2] - 0.1],
                [0.2, -0.5, 0.8],
                0.4,
            )
            .expect("pose"),
        ),
        // 2: covers zenith pole el = 0
        RayGeom::primitive(
            ColliderShape::Sphere { radius: 0.65 },
            ColliderPose::from_translation([origin[0], origin[1], origin[2] + 2.6]),
        ),
        // 3: barely grazes zenith Z axis
        RayGeom::primitive(
            ColliderShape::Cylinder {
                radius: 0.5,
                half_length: 0.35,
            },
            ColliderPose::from_translation([origin[0] + 0.499_999_999, origin[1], origin[2] + 3.4]),
        ),
        // 4: covers nadir pole el = pi
        RayGeom::primitive(
            ColliderShape::Capsule {
                radius: 0.4,
                half_length: 0.5,
            },
            ColliderPose::from_axis_angle(
                [origin[0], origin[1], origin[2] - 2.3],
                [1.0, -0.4, 0.0],
                0.08,
            )
            .expect("pose"),
        ),
        // 5: strictly contains scan origin (exit hit test)
        RayGeom::primitive(
            ColliderShape::Sphere { radius: 1.4 },
            ColliderPose::from_translation([origin[0] + 0.25, origin[1] - 0.15, origin[2] + 0.2]),
        )
        .with_optical_class(OpticalSurfaceClass::GlassTransparent),
        // 6: origin sits exactly ON sphere boundary
        RayGeom::primitive(
            ColliderShape::Sphere { radius: 1.0 },
            ColliderPose::from_translation([origin[0] + 1.0, origin[1], origin[2]]),
        ),
        // 7: beyond cutoff (must be eliminated by multi_ray_prepare)
        RayGeom::primitive(
            ColliderShape::Sphere { radius: 0.5 },
            ColliderPose::from_translation([origin[0] + 20.0, origin[1], origin[2]]),
        ),
        // 8: rotated heightfield
        RayGeom::heightfield(
            &hf,
            ColliderPose::from_axis_angle(
                [origin[0] + 2.8, origin[1] - 1.4, origin[2] - 0.8],
                [0.3, 0.7, -0.2],
                0.35,
            )
            .expect("pose"),
        ),
        // 9: posed TriangleBvh mesh on mirror surface
        RayGeom::mesh(
            &cube_bvh,
            ColliderPose::from_axis_angle(
                [origin[0] - 1.5, origin[1] + 2.7, origin[2] + 0.4],
                [0.4, -0.2, 0.9],
                0.65,
            )
            .expect("pose"),
        )
        .with_optical_class(OpticalSurfaceClass::MirrorSpecular),
        // 10: posed OctreeSdf
        RayGeom::sdf(
            SdfGeometry::Octree(&oct_sdf),
            ColliderPose::from_axis_angle(
                [origin[0] + 1.9, origin[1] + 2.4, origin[2] - 0.3],
                [-0.5, 0.3, 0.7],
                0.45,
            )
            .expect("pose"),
        ),
        // 11: excluded body
        RayGeom::primitive(
            ColliderShape::Sphere { radius: 0.4 },
            ColliderPose::from_translation([origin[0] + 0.8, origin[1] + 0.8, origin[2]]),
        )
        .with_body(99, false),
        // 12: invisible geom
        RayGeom::primitive(
            ColliderShape::Sphere { radius: 0.4 },
            ColliderPose::from_translation([origin[0], origin[1] - 1.0, origin[2]]),
        )
        .with_visible(false),
        // 13: excluded by group mask (group 4)
        RayGeom::primitive(
            ColliderShape::Sphere { radius: 0.5 },
            ColliderPose::from_translation([origin[0] + 1.5, origin[1], origin[2] + 1.0]),
        )
        .with_group(4),
        // 14: unbounded floor plane
        RayGeom::primitive(
            ColliderShape::Plane,
            ColliderPose::from_translation([0.0, 0.0, -4.2]),
        ),
    ];

    for i in 0..55 {
        let pos = [
            rng.range(-10.0, 10.0),
            rng.range(-10.0, 10.0),
            rng.range(-5.5, 5.5),
        ];
        let pose = rng.pose(pos);
        let shape = rng.shape(false);
        let cls = OpticalSurfaceClass::ALL[i % OpticalSurfaceClass::ALL.len()];
        geoms.push(
            RayGeom::primitive(shape, pose)
                .with_body((i as u32) + 1, i % 3 == 0)
                .with_group((i % 3) as u8)
                .with_optical_class(cls),
        );
    }

    // Build 10,000 rays covering every corner case.
    let mut dirs = Vec::with_capacity(10_000);
    // Exact pole & seam directions.
    dirs.extend_from_slice(&[
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [-1.0, -1.0e-15, 0.0],
        [-1.0, 1.0e-15, 0.0],
        [1.0e-16, -1.0e-16, 1.0],
        [-1.0e-16, 1.0e-16, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
    ]);
    // Exact grazing tangent rays (+/- 1e-12 rad) to every sphere geom.
    for g in &geoms {
        if let fs_query::ray_batch::RayGeomShape::Primitive(ColliderShape::Sphere { radius }) =
            g.shape
        {
            let d = sub3(g.pose.position, origin);
            let dist = norm3(d);
            if dist > radius {
                let u = [d[0] / dist, d[1] / dist, d[2] / dist];
                let ref_axis = if u[2].abs() < 0.9 {
                    [0.0, 0.0, 1.0]
                } else {
                    [1.0, 0.0, 0.0]
                };
                let tang = unit3(cross3(u, ref_axis));
                let alpha = (radius / dist).asin();
                for delta in [-1.0e-12, 0.0, 1.0e-12] {
                    let (sa, ca) = (alpha + delta).sin_cos();
                    dirs.push(unit3([
                        u[0] * ca + tang[0] * sa,
                        u[1] * ca + tang[1] * sa,
                        u[2] * ca + tang[2] * sa,
                    ]));
                }
            }
        }
    }
    // 2,000 azimuth +/-pi seam rays.
    for i in 0..2_000 {
        let eps = rng.range(0.0, 2.0e-4);
        let az = if i % 2 == 0 { PI - eps } else { -PI + eps };
        let el = rng.range(0.0, PI);
        let (se, ce) = el.sin_cos();
        let (sa, ca) = az.sin_cos();
        dirs.push([se * ca, se * sa, ce]);
    }
    // 1,500 zenith/nadir near-pole rays.
    for i in 0..1_500 {
        let eps = rng.range(0.0, 2.0e-4);
        let el = if i % 2 == 0 { eps } else { PI - eps };
        let az = rng.range(-PI, PI);
        let (se, ce) = el.sin_cos();
        let (sa, ca) = az.sin_cos();
        dirs.push([se * ca, se * sa, ce]);
    }
    while dirs.len() < 10_000 {
        dirs.push(rng.unit_vec3());
    }
    assert_eq!(dirs.len(), 10_000);

    let mut ws = MultiRayWorkspace::with_capacity(geoms.len());
    let mut culled = MultiRayOutput::with_capacity(dirs.len(), RayDataFieldMask::ALL);
    let mut brute = MultiRayOutput::with_capacity(dirs.len(), RayDataFieldMask::ALL);

    // Verify helper conventions on seam & poles.
    assert_eq!(ray_elevation([0.0, 0.0, 1.0]).to_bits(), 0.0_f64.to_bits());
    assert!((ray_elevation([0.0, 0.0, -1.0]) - PI).abs() < 1.0e-15);
    assert!((ray_azimuth([-1.0, 0.0, 0.0]) - PI).abs() < 1.0e-15);
    assert!((wrap_azimuth_diff(-PI + 0.05, PI - 0.05) - 0.1).abs() < 1.0e-14);
    assert!((wrap_azimuth_diff(-PI, 0.0) - PI).abs() < 1.0e-15);

    let base_opts = MultiRayOptions {
        geom_group_mask: Some(0b0111), // groups 0, 1, 2 (excludes group 4)
        include_static: true,
        exclude_body: Some(99),
        cutoff,
        field_mask: RayDataFieldMask::ALL,
        optical_policy: RayOpticalPolicy::Geometric,
        camera_depth_axis: Some((origin, [0.0, 0.0, 1.0])),
        sdf_config: SdfRayConfig::DEFAULT,
    };

    multi_ray_prepare(&geoms, origin, &base_opts, &mut ws).expect("prepare");
    // Check pole-covering, origin-inside, cutoff-eliminated, and filtered flags.
    assert_eq!(ws.geom_bounds()[2][0].to_bits(), (-PI).to_bits());
    assert_eq!(ws.geom_bounds()[2][2].to_bits(), PI.to_bits());
    assert_eq!(ws.geom_bounds()[4][0].to_bits(), (-PI).to_bits());
    assert_eq!(ws.geom_bounds()[4][2].to_bits(), PI.to_bits());
    assert_eq!(ws.geom_bounds()[5], [-PI, 0.0, PI, PI]);
    assert!(ws.geom_eliminated()[7], "beyond cutoff must be eliminated");
    assert!(ws.geom_eliminated()[11], "excluded body must be eliminated");
    assert!(ws.geom_eliminated()[12], "invisible must be eliminated");
    assert!(ws.geom_eliminated()[13], "group 4 must be eliminated");

    multi_ray_prepared(&geoms, &dirs, &base_opts, &ws, &mut culled).expect("culled geo");
    multi_ray_brute_force(&geoms, origin, &dirs, &base_opts, &mut brute).expect("brute geo");
    assert!(
        culled.bitwise_eq(&brute),
        "Geometric 10,000-ray culled output diverged from unculled brute force"
    );

    // Repeat 10,000 rays under SensorPhysical (with glass pass-through, mirror bounce, dropouts).
    let phys_opts = MultiRayOptions {
        optical_policy: RayOpticalPolicy::sensor_physical(),
        ..base_opts
    };
    multi_ray(&geoms, origin, &dirs, &phys_opts, &mut ws, &mut culled).expect("culled phys");
    multi_ray_brute_force(&geoms, origin, &dirs, &phys_opts, &mut brute).expect("brute phys");
    assert!(
        culled.bitwise_eq(&brute),
        "SensorPhysical 10,000-ray culled output diverged from unculled brute force"
    );
    assert!(
        culled
            .flags()
            .iter()
            .any(|&f| f == RayOpticalFlag::GlassTransmitted),
        "origin inside GlassTransparent sphere should produce GlassTransmitted rays"
    );
}

#[test]
fn g1_analytic_primitives_and_outward_unit_normals() {
    // 1. Plane (one-sided +z front face).
    let plane_pose =
        ColliderPose::from_axis_angle([0.0, 0.0, 2.0], [1.0, 0.0, 0.0], FRAC_PI_4).expect("pose");
    let pn = plane_pose.axis(2);
    let p_origin = add_scaled3(plane_pose.position, pn, 3.5);
    let p_dir = [-pn[0] * 4.0, -pn[1] * 4.0, -pn[2] * 4.0]; // unnormalized dir
    let ph = ray_geom(&ColliderShape::Plane, &plane_pose, p_origin, p_dir)
        .expect("ok")
        .expect("plane hit");
    assert!((ph.distance - 3.5).abs() < 1.0e-14);
    assert_vec_close(ph.normal, pn, 1.0e-14, "plane normal");
    // Back-face miss from below the plane.
    let below = add_scaled3(plane_pose.position, pn, -1.0);
    assert!(
        ray_geom(&ColliderShape::Plane, &plane_pose, below, pn)
            .expect("ok")
            .is_none()
    );

    // 2. Sphere (entry, exit from inside, and distant 1e5 m cancellation immunity).
    let sphere = ColliderShape::Sphere { radius: 0.5 };
    let sp_far = ray_geom(
        &sphere,
        &ColliderPose::IDENTITY,
        [-1.0e5, 0.3, 0.0],
        [1.0, 0.0, 0.0],
    )
    .expect("ok")
    .expect("far sphere hit");
    assert!((sp_far.distance - (1.0e5 - 0.4)).abs() < 1.0e-10);
    assert_vec_close(sp_far.normal, [-0.8, 0.6, 0.0], 1.0e-11, "far sphere n");
    let sp_in = ray_geom(
        &sphere,
        &ColliderPose::IDENTITY,
        [0.1, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    )
    .expect("ok")
    .expect("inside sphere exit");
    assert!((sp_in.distance - 0.4).abs() < 1.0e-15);
    assert_vec_close(sp_in.normal, [1.0, 0.0, 0.0], 1.0e-15, "inside sphere n");

    // 3. Capsule (barrel, top hemisphere, exact z = +half_length seam, axial).
    let cap = ColliderShape::Capsule {
        radius: 0.5,
        half_length: 1.0,
    };
    let cap_seam = ray_geom(
        &cap,
        &ColliderPose::IDENTITY,
        [2.5, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
    )
    .expect("ok")
    .expect("capsule seam hit");
    assert!((cap_seam.distance - 2.0).abs() < 1.0e-14);
    assert_vec_close(cap_seam.normal, [1.0, 0.0, 0.0], 1.0e-14, "capsule seam n");
    let cap_top = ray_geom(
        &cap,
        &ColliderPose::IDENTITY,
        [0.0, 0.0, 4.0],
        [0.0, 0.0, -1.0],
    )
    .expect("ok")
    .expect("capsule top hit");
    assert!((cap_top.distance - 2.5).abs() < 1.0e-14);
    assert_vec_close(cap_top.normal, [0.0, 0.0, 1.0], 1.0e-14, "capsule top n");

    // 4. Cylinder (top cap, barrel, exact circular rim).
    let cyl = ColliderShape::Cylinder {
        radius: 1.0,
        half_length: 1.0,
    };
    let cyl_rim = ray_geom(
        &cyl,
        &ColliderPose::IDENTITY,
        [2.0, 0.0, 2.0],
        [-1.0, 0.0, -1.0],
    )
    .expect("ok")
    .expect("cylinder exact rim hit");
    assert!((cyl_rim.distance - 2.0_f64.sqrt()).abs() < 1.0e-14);
    let cyl_cap = ray_geom(
        &cyl,
        &ColliderPose::IDENTITY,
        [0.3, -0.2, 3.0],
        [0.0, 0.0, -1.0],
    )
    .expect("ok")
    .expect("cylinder cap");
    assert!((cyl_cap.distance - 2.0).abs() < 1.0e-15);
    assert_vec_close(cyl_cap.normal, [0.0, 0.0, 1.0], 1.0e-15, "cyl cap n");

    // 5. Ellipsoid (rotated, exact gradient normal).
    let ell = ColliderShape::Ellipsoid {
        radii: [2.0, 1.0, 0.5],
    };
    let eh = ray_geom(
        &ell,
        &ColliderPose::IDENTITY,
        [0.0, 0.0, 3.5],
        [0.0, 0.0, -1.0],
    )
    .expect("ok")
    .expect("ellipsoid hit");
    assert!((eh.distance - 3.0).abs() < 1.0e-14);
    assert_vec_close(eh.normal, [0.0, 0.0, 1.0], 1.0e-14, "ellipsoid z n");

    // 6. Box (exact corner hit, inside exit, face normal).
    let bx = ColliderShape::Box {
        half_extents: [1.0, 1.0, 1.0],
    };
    let bh = ray_geom(
        &bx,
        &ColliderPose::IDENTITY,
        [2.0, 2.0, 2.0],
        [-1.0, -1.0, -1.0],
    )
    .expect("ok")
    .expect("box corner hit");
    assert!((bh.distance - 3.0_f64.sqrt()).abs() < 1.0e-14);
    let bh_in = ray_geom(
        &bx,
        &ColliderPose::IDENTITY,
        [0.2, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    )
    .expect("ok")
    .expect("box inside exit");
    assert!((bh_in.distance - 0.8).abs() < 1.0e-15);
    assert_vec_close(bh_in.normal, [1.0, 0.0, 0.0], 1.0e-15, "box inside n");

    // Randomized SO(3) residual sweep across all 6 primitive types (600 trials).
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    for trial in 0..600 {
        let pos = [
            rng.range(-4.0, 4.0),
            rng.range(-4.0, 4.0),
            rng.range(-4.0, 4.0),
        ];
        let pose = rng.pose(pos);
        let shape = rng.shape(true);
        let o = [
            pos[0] + rng.range(-3.0, 3.0),
            pos[1] + rng.range(-3.0, 3.0),
            pos[2] + rng.range(-3.0, 3.0),
        ];
        let d = rng.unit_vec3();
        if let Some(hit) = ray_geom(&shape, &pose, o, d).expect("valid") {
            assert!(hit.distance >= 0.0, "trial {trial}");
            assert!(
                (norm3(hit.normal) - 1.0).abs() < 1.0e-13,
                "trial {trial} non-unit normal"
            );
            let pw = add_scaled3(o, d, hit.distance);
            let pl = pose.inverse_transform_point(pw);
            let sd = shape.signed_distance_local(pl).abs();
            assert!(sd < 1.0e-10, "trial {trial} {shape:?} sd={sd:.3e}");
        }
    }
}

#[test]
fn g1_rotated_heightfield_triangle_bvh_and_sdf_oracles() {
    // 1. Sloped planar heightfield z(x, y) = 0.5 * (x + 1.0) rotated 90 deg about +Z.
    let hf = HeightFieldChart::from_meters(
        3,
        3,
        1.0,
        1.0,
        0.5,
        vec![
            0.0, 0.5, 1.0, // row 0 (y = -1)
            0.0, 0.5, 1.0, // row 1 (y =  0)
            0.0, 0.5, 1.0, // row 2 (y = +1)
        ],
    )
    .expect("valid sloped hf");
    let hf_pose =
        ColliderPose::from_axis_angle([1.0, -2.0, 0.5], [0.0, 0.0, 1.0], FRAC_PI_2).expect("pose");
    // Local (0, 0, 0.5) maps to world (1.0, -2.0, 1.0).
    let hhit = ray_hfield(&hf, &hf_pose, [1.0, -2.0, 4.0], [0.0, 0.0, -1.0], 10.0)
        .expect("ok")
        .expect("hf top hit");
    assert!((hhit.distance - 3.0).abs() < 1.0e-12);
    assert_eq!(hhit.surface, PrismSurface::Top);
    // Local normal of z = 0.5*x + 0.5 is normalize([-0.5, 0, 1]); rotated +90 deg about Z -> [0, -0.5, 1].
    assert_vec_close(
        hhit.normal,
        unit3([0.0, -0.5, 1.0]),
        1.0e-12,
        "rotated hf normal",
    );
    // Cutoff miss before hitting surface.
    assert!(
        ray_hfield(&hf, &hf_pose, [1.0, -2.0, 4.0], [0.0, 0.0, -1.0], 2.5)
            .expect("ok")
            .is_none()
    );

    // 2. TriangleBvh raycast + deterministic (distance, tri_id) tie-break on coplanar triangles.
    let (verts, tris) = unit_cube_mesh(0.5);
    let bvh = TriangleBvh::from_mesh(&verts, &tris).expect("cube bvh");
    let mesh_pose =
        ColliderPose::from_axis_angle([2.0, 0.0, 0.0], [0.0, 1.0, 0.0], FRAC_PI_4).expect("pose");
    let mhit = ray_mesh(&bvh, &mesh_pose, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 10.0)
        .expect("ok")
        .expect("rotated cube mesh hit");
    // Exact distance along +X to cube rotated 45 deg about Y: 2.0 - 0.5 * sqrt(2).
    assert!((mhit.distance - (2.0 - 0.5 * 2.0_f64.sqrt())).abs() < 1.0e-12);

    // Overlapping coplanar triangles at z = 0: tri_id 0 must win deterministically over 1 & 2.
    let dup_verts = vec![
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let dup_tris = vec![[3, 4, 5], [0, 1, 2], [0, 1, 2]];
    let dup_bvh = TriangleBvh::from_mesh(&dup_verts, &dup_tris).expect("dup bvh");
    let thit = ray_mesh(
        &dup_bvh,
        &ColliderPose::IDENTITY,
        [0.0, 0.0, 3.0],
        [0.0, 0.0, -1.0],
        10.0,
    )
    .expect("ok")
    .expect("coplanar hit");
    assert_eq!(thit.triangle_index, 0);
    assert!((thit.distance - 3.0).abs() < 1.0e-14);
    assert_vec_close(thit.normal, [0.0, 0.0, 1.0], 1.0e-14, "coplanar normal");

    // 3. Conservative SDF sphere trace: analytic sphere + discretized C^0 OctreeSdf cube.
    let cfg = SdfRayConfig::DEFAULT;
    let posed_sphere_sdf = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.75 }),
        ColliderPose::from_translation([0.0, 3.0, 0.0]),
    )
    .expect("sdf");
    let shit = ray_sdf(
        &posed_sphere_sdf,
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        10.0,
        &cfg,
    )
    .expect("ok")
    .expect("analytic sdf hit");
    assert!((shit.distance - 2.25).abs() < 1.0e-8);
    assert_vec_close(shit.normal, [0.0, -1.0, 0.0], 1.0e-8, "analytic sdf n");

    let oct = OctreeSdf::from_bvh(
        &bvh,
        OctreeSdfConfig {
            max_depth: 4,
            ..OctreeSdfConfig::default()
        },
    )
    .expect("octree");
    let posed_oct =
        PosedSdf::from_octree(&oct, ColliderPose::from_translation([0.0, 0.0, -2.5])).expect("ok");
    let ohit = ray_sdf(&posed_oct, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 10.0, &cfg)
        .expect("ok")
        .expect("octree sdf hit");
    assert!(
        (ohit.distance - 2.0).abs() < 1.0e-4,
        "octree cube top face expected ~2.0, got {}",
        ohit.distance
    );
    assert_vec_close(ohit.normal, [0.0, 0.0, 1.0], 1.0e-3, "octree sdf n");
}

#[test]
fn g2_optical_hazards_glass_mirror_blackmatte_steam_and_cards() {
    let mut ws = MultiRayWorkspace::with_capacity(8);
    let mut out = MultiRayOutput::with_capacity(4, RayDataFieldMask::ALL);

    // 1. GlassTransparent slab at x = 2.0 (half thickness 0.05 -> front face x = 1.95) in front of Diffuse wall at x = 5.0.
    let glass_scene = [
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [0.05, 2.0, 2.0],
            },
            ColliderPose::from_translation([2.0, 0.0, 0.0]),
        )
        .with_optical_class(OpticalSurfaceClass::GlassTransparent),
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [0.1, 3.0, 3.0],
            },
            ColliderPose::from_translation([5.1, 0.0, 0.0]),
        )
        .with_optical_class(OpticalSurfaceClass::Diffuse),
    ];
    let geo_opts = MultiRayOptions {
        field_mask: RayDataFieldMask::ALL,
        optical_policy: RayOpticalPolicy::Geometric,
        ..MultiRayOptions::DEFAULT
    };
    let phys_opts = MultiRayOptions {
        field_mask: RayDataFieldMask::ALL,
        optical_policy: RayOpticalPolicy::sensor_physical(),
        ..MultiRayOptions::DEFAULT
    };

    multi_ray(
        &glass_scene,
        [0.0; 3],
        &[[1.0, 0.0, 0.0]],
        &geo_opts,
        &mut ws,
        &mut out,
    )
    .expect("geo");
    assert_eq!(out.geom_ids()[0], 0);
    assert!((out.distance(0).unwrap() - 1.95).abs() < 1.0e-14);
    assert_eq!(
        out.optical_classes()[0],
        Some(OpticalSurfaceClass::GlassTransparent)
    );

    multi_ray(
        &glass_scene,
        [0.0; 3],
        &[[1.0, 0.0, 0.0]],
        &phys_opts,
        &mut ws,
        &mut out,
    )
    .expect("phys glass");
    assert_eq!(out.geom_ids()[0], 1);
    assert!((out.distance(0).unwrap() - 5.0).abs() < 1.0e-14);
    assert_vec_close(out.normal(0).unwrap(), [-1.0, 0.0, 0.0], 1.0e-14, "wall n");
    assert_eq!(out.optical_classes()[0], Some(OpticalSurfaceClass::Diffuse));
    assert_eq!(out.flags()[0], RayOpticalFlag::GlassTransmitted);

    // Frosted glass card override (transmittance = 0.20 < 0.50 -> solid return).
    let frosted_props = OpticalSurfaceProperties::new(0.65, 0.20, 0.2, 0.0).expect("card");
    let frosted_scene = [
        glass_scene[0].with_optical_properties(frosted_props),
        glass_scene[1],
    ];
    multi_ray(
        &frosted_scene,
        [0.0; 3],
        &[[1.0, 0.0, 0.0]],
        &phys_opts,
        &mut ws,
        &mut out,
    )
    .expect("frosted");
    assert_eq!(out.geom_ids()[0], 0);
    assert!((out.distance(0).unwrap() - 1.95).abs() < 1.0e-14);
    assert_eq!(out.flags()[0], RayOpticalFlag::DirectHit);

    // 2. MirrorSpecular 45-degree bounce: ray +X hits mirror at (3, 0, 0), reflects +Y to wall at (3, 4, 0).
    // True virtual-image total optical path length = 3.0 + 4.0 = 7.0 m!
    let mirror_normal = unit3([-1.0, 1.0, 0.0]);
    let mirror_t1 = unit3([1.0, 1.0, 0.0]);
    // Columns: [0,0,1], [1/sqrt2,1/sqrt2,0], [-1/sqrt2,1/sqrt2,0] -> det = +1.
    let mirror_pose = ColliderPose::from_rotation_matrix(
        [3.0, 0.0, 0.0],
        [
            [0.0, mirror_t1[0], mirror_normal[0]],
            [0.0, mirror_t1[1], mirror_normal[1]],
            [1.0, 0.0, 0.0],
        ],
    )
    .expect("proper mirror frame");
    let mirror_scene = [
        RayGeom::primitive(ColliderShape::Plane, mirror_pose)
            .with_optical_class(OpticalSurfaceClass::MirrorSpecular),
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [2.0, 0.5, 2.0],
            },
            ColliderPose::from_translation([3.0, 4.5, 0.0]),
        )
        .with_optical_class(OpticalSurfaceClass::Metallic),
    ];
    multi_ray(
        &mirror_scene,
        [0.0; 3],
        &[[1.0, 0.0, 0.0]],
        &phys_opts,
        &mut ws,
        &mut out,
    )
    .expect("mirror bounce");
    assert_eq!(out.flags()[0], RayOpticalFlag::MirrorReflected);
    assert_eq!(out.geom_ids()[0], 1);
    assert_eq!(
        out.optical_classes()[0],
        Some(OpticalSurfaceClass::Metallic)
    );
    assert!((out.distance(0).unwrap() - 7.0).abs() < 1.0e-13);
    assert_vec_close(
        out.point(0).unwrap(),
        [7.0, 0.0, 0.0],
        1.0e-13,
        "virtual pt",
    );
    assert_vec_close(
        out.normal(0).unwrap(),
        [0.0, -1.0, 0.0],
        1.0e-13,
        "target n",
    );

    // Cutoff between mirror (3 m) and virtual image (7 m) -> MirrorReflectedMiss.
    let short_cutoff = MultiRayOptions {
        cutoff: 6.0,
        ..phys_opts
    };
    multi_ray(
        &mirror_scene,
        [0.0; 3],
        &[[1.0, 0.0, 0.0]],
        &short_cutoff,
        &mut ws,
        &mut out,
    )
    .expect("mirror cutoff");
    assert_eq!(out.geom_ids()[0], -1);
    assert_eq!(
        out.distance(0).unwrap().to_bits(),
        RAY_MISS_DISTANCE.to_bits()
    );
    assert_eq!(out.flags()[0], RayOpticalFlag::MirrorReflectedMiss);

    // Double opposing mirrors terminate cleanly at max_mirror_bounces = 1 (MirrorBounceLimit).
    let hall_of_mirrors = [
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [0.1, 2.0, 2.0],
            },
            ColliderPose::from_translation([2.1, 0.0, 0.0]),
        )
        .with_optical_class(OpticalSurfaceClass::MirrorSpecular),
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [0.1, 2.0, 2.0],
            },
            ColliderPose::from_translation([-1.1, 0.0, 0.0]),
        )
        .with_optical_class(OpticalSurfaceClass::MirrorSpecular),
    ];
    multi_ray(
        &hall_of_mirrors,
        [0.0; 3],
        &[[1.0, 0.0, 0.0]],
        &phys_opts,
        &mut ws,
        &mut out,
    )
    .expect("hall of mirrors");
    assert_eq!(out.flags()[0], RayOpticalFlag::MirrorBounceLimit);
    assert_eq!(out.geom_ids()[0], 1);
    assert!((out.distance(0).unwrap() - 5.0).abs() < 1.0e-14);

    // 3. BlackMatte & SteamScattering occlude background wall under NoHit and FlaggedHit.
    let hazard_scene = [
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [0.2, 0.5, 0.5],
            },
            ColliderPose::from_translation([2.2, 0.0, 0.0]),
        )
        .with_optical_class(OpticalSurfaceClass::BlackMatte),
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [0.2, 0.5, 0.5],
            },
            ColliderPose::from_translation([2.2, 2.0, 0.0]),
        )
        .with_optical_class(OpticalSurfaceClass::SteamScattering),
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [0.1, 4.0, 4.0],
            },
            ColliderPose::from_translation([5.1, 0.0, 0.0]),
        )
        .with_optical_class(OpticalSurfaceClass::Glossy),
    ];
    let hazard_dirs = [
        [1.0, 0.0, 0.0],
        unit3([2.0, 2.0, 0.0]),
        unit3([5.0, -2.0, 0.0]),
    ];
    multi_ray(
        &hazard_scene,
        [0.0; 3],
        &hazard_dirs,
        &phys_opts,
        &mut ws,
        &mut out,
    )
    .expect("nohit dropouts");
    assert_eq!(out.geom_ids()[0], -1);
    assert_eq!(out.flags()[0], RayOpticalFlag::DropoutBlackMatte);
    assert_eq!(out.geom_ids()[1], -1);
    assert_eq!(out.flags()[1], RayOpticalFlag::DropoutSteamScattering);
    assert_eq!(out.geom_ids()[2], 2);
    assert_eq!(out.optical_classes()[2], Some(OpticalSurfaceClass::Glossy));
    assert_eq!(out.flags()[2], RayOpticalFlag::DirectHit);

    let flagged_opts = MultiRayOptions {
        field_mask: RayDataFieldMask::ALL,
        optical_policy: RayOpticalPolicy::SensorPhysical(SensorOpticalConfig {
            dropout_mode: OpticalDropoutMode::FlaggedHit,
            ..SensorOpticalConfig::DEFAULT
        }),
        ..MultiRayOptions::DEFAULT
    };
    multi_ray(
        &hazard_scene,
        [0.0; 3],
        &hazard_dirs,
        &flagged_opts,
        &mut ws,
        &mut out,
    )
    .expect("flagged dropouts");
    assert_eq!(out.geom_ids()[0], 0);
    assert!((out.distance(0).unwrap() - 2.0).abs() < 1.0e-14);
    assert_eq!(out.flags()[0], RayOpticalFlag::DropoutBlackMatte);
    assert_eq!(out.geom_ids()[1], 1);
    assert_eq!(out.flags()[1], RayOpticalFlag::DropoutSteamScattering);
}

#[test]
fn g2_selectable_field_masks_filters_and_camera_depth() {
    assert_eq!(RayDataFieldMask::ALL.stride(), 16);
    let mask = RayDataFieldMask::DIST
        | RayDataFieldMask::ORIGIN
        | RayDataFieldMask::DEPTH
        | RayDataFieldMask::GEOM_ID
        | RayDataFieldMask::OPTICAL_CLASS;
    assert_eq!(mask.stride(), 7);
    assert_eq!(mask.field_offset(RayDataFieldMask::DIST), Some(0));
    assert_eq!(mask.field_offset(RayDataFieldMask::ORIGIN), Some(1));
    assert_eq!(mask.field_offset(RayDataFieldMask::DEPTH), Some(4));
    assert_eq!(mask.field_offset(RayDataFieldMask::GEOM_ID), Some(5));
    assert_eq!(mask.field_offset(RayDataFieldMask::OPTICAL_CLASS), Some(6));
    assert_eq!(mask.field_offset(RayDataFieldMask::NORMAL), None);

    // Wall plane at z = -4.0 (camera at origin looking along -Z, so cam_z = +Z).
    let geoms = [
        RayGeom::primitive(
            ColliderShape::Plane,
            ColliderPose::from_translation([0.0, 0.0, -4.0]),
        )
        .with_body(0, true)
        .with_group(1)
        .with_optical_class(OpticalSurfaceClass::Metallic),
        RayGeom::primitive(
            ColliderShape::Sphere { radius: 0.5 },
            ColliderPose::from_translation([0.0, 0.0, -2.0]),
        )
        .with_body(7, false)
        .with_group(2),
    ];
    let opts = MultiRayOptions {
        geom_group_mask: Some(1 << 1),
        include_static: true,
        exclude_body: None,
        cutoff: 20.0,
        field_mask: mask,
        optical_policy: RayOpticalPolicy::Geometric,
        camera_depth_axis: Some(([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])),
        sdf_config: SdfRayConfig::DEFAULT,
    };
    let mut ws = MultiRayWorkspace::with_capacity(2);
    let mut out = MultiRayOutput::with_capacity(2, mask);
    // 45-degree off-axis ray hits z = -4 at dist = 4*sqrt(2), depth = 4.0 exact.
    let dirs = [unit3([1.0, 0.0, -1.0]), [0.0, 0.0, 1.0]];
    multi_ray(&geoms, [0.0; 3], &dirs, &opts, &mut ws, &mut out).expect("ok");
    assert!((out.distance(0).unwrap() - 4.0 * 2.0_f64.sqrt()).abs() < 1.0e-13);
    assert!((out.depth(0).unwrap() - 4.0).abs() < 1.0e-13);
    assert_eq!(out.origin(0), Some([0.0, 0.0, 0.0]));
    assert_eq!(out.ray_slice(0).unwrap()[5].to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        out.ray_slice(0).unwrap()[6].to_bits(),
        f64::from(OpticalSurfaceClass::Metallic.code()).to_bits()
    );
    // Miss sentinels on ray 1.
    assert_eq!(
        out.distance(1).unwrap().to_bits(),
        RAY_MISS_DISTANCE.to_bits()
    );
    assert_eq!(out.depth(1).unwrap().to_bits(), RAY_MISS_DISTANCE.to_bits());
    assert_eq!(out.geom_ids()[1], -1);
    assert_eq!(out.optical_classes()[1], None);

    // include_static = false keeps only dynamic body 7.
    let dyn_opts = MultiRayOptions {
        geom_group_mask: None,
        include_static: false,
        ..opts
    };
    multi_ray(
        &geoms,
        [0.0; 3],
        &[[0.0, 0.0, -1.0]],
        &dyn_opts,
        &mut ws,
        &mut out,
    )
    .expect("dyn");
    assert_eq!(out.geom_ids()[0], 1);
    assert!((out.distance(0).unwrap() - 1.5).abs() < 1.0e-14);
}

#[test]
fn g2_camera_rays_pinhole_orthographic_and_wide_fov_fisheye() {
    let cam_pose =
        ColliderPose::from_axis_angle([1.0, -0.5, 1.2], [0.2, -0.6, 0.7], 0.55).expect("pose");

    // 1. Distorted Pinhole (full 8-coeff OpenCV/MuJoCo rational Brown-Conrady).
    let dist8 = [-0.18, 0.06, 0.002, -0.0015, -0.01, 0.05, -0.02, 0.005];
    let pinhole =
        CameraSpec::pinhole_from_intrinsics(9, 7, 12.0, 12.0, 4.5, 3.5, dist8).expect("pinhole");
    let mut dirs = Vec::with_capacity(63);
    let dir_fp = (dirs.as_ptr() as usize, dirs.capacity());
    generate_camera_directions_into(&pinhole, &cam_pose, &mut dirs).expect("gen pinhole");
    assert_eq!((dirs.as_ptr() as usize, dirs.capacity()), dir_fp);
    assert_eq!(dirs.len(), 63);
    for row in 0..pinhole.height {
        for col in 0..pinhole.width {
            let d = dirs[(row * pinhole.width + col) as usize];
            assert!((norm3(d) - 1.0).abs() < 1.0e-14);
            let wp = add_scaled3(cam_pose.position, d, 3.7);
            let uv = project_camera_point(&pinhole, &cam_pose, wp)
                .expect("ok")
                .expect("in front");
            assert!((uv[0] - (f64::from(col) + 0.5)).abs() < 1.0e-11);
            assert!((uv[1] - (f64::from(row) + 0.5)).abs() < 1.0e-11);
        }
    }

    // Also check sensor-size constructor matches MuJoCo mju_camIntrinsics.
    let from_sensor = CameraSpec::from_sensor_size(
        10,
        8,
        [0.01, 0.008],
        [0.006, 0.006, 0.005, 0.004],
        CameraProjection::Pinhole,
        [0.0; 8],
    )
    .expect("sensor size");
    assert!((from_sensor.fx - 6.0).abs() < 1.0e-14);
    assert!((from_sensor.fy - 6.0).abs() < 1.0e-14);

    // 2. Orthographic parallel rays + per-origin scene raycast.
    let ortho = CameraSpec::orthographic(4, 2, 2.0).expect("ortho");
    let mut origins = Vec::with_capacity(8);
    let mut ortho_dirs = Vec::with_capacity(8);
    generate_camera_rays_into(
        &ortho,
        &ColliderPose::IDENTITY,
        &mut origins,
        &mut ortho_dirs,
    )
    .expect("gen ortho");
    assert_eq!(origins.len(), 8);
    for d in &ortho_dirs {
        assert_vec_close(*d, [0.0, 0.0, -1.0], 1.0e-15, "ortho dir");
    }
    // Check top-left pixel (col=0, row=0) -> x = -1.5, y = +0.5 (extent_x = 4, extent_y = 2).
    assert_vec_close(origins[0], [-1.5, 0.5, 0.0], 1.0e-14, "ortho origin (0,0)");
    let floor = [RayGeom::primitive(
        ColliderShape::Plane,
        ColliderPose::from_translation([0.0, 0.0, -3.0]),
    )];
    let mut ws = MultiRayWorkspace::with_capacity(1);
    let mut out = MultiRayOutput::with_capacity(8, RayDataFieldMask::DIST);
    multi_ray_per_origin(
        &floor,
        &origins,
        &ortho_dirs,
        &MultiRayOptions::DEFAULT,
        &mut ws,
        &mut out,
    )
    .expect("ortho cast");
    for i in 0..8 {
        assert!((out.distance(i).unwrap() - 3.0).abs() < 1.0e-14);
    }

    // 3. Kannala-Brandt Fisheye >= 180 deg (210 deg vertical FOV + 4-term KB distortion).
    let kb_dist = [0.025, -0.008, 0.002, 0.0002, 0.0, 0.0, 0.0, 0.0];
    let fovy_210 = 210.0_f64.to_radians();
    let fisheye = CameraSpec::fisheye_from_fov(11, 11, fovy_210, kb_dist).expect("fisheye 210");
    let mut fish_dirs = Vec::with_capacity(121);
    let fish_fp = (fish_dirs.as_ptr() as usize, fish_dirs.capacity());
    generate_camera_directions_into(&fisheye, &ColliderPose::IDENTITY, &mut fish_dirs)
        .expect("gen fisheye");
    assert_eq!((fish_dirs.as_ptr() as usize, fish_dirs.capacity()), fish_fp);

    // Center pixel (5, 5) points dead along -Z.
    let center_d = fish_dirs[5 * 11 + 5];
    assert_vec_close(center_d, [0.0, 0.0, -1.0], 1.0e-15, "fisheye center");
    // Top-center pixel (col=5, row=0) is near theta ~ 95.45 deg (> 90 deg!), so z > 0 (past 180 deg FOV!).
    let top_d = fish_dirs[5];
    assert!(
        top_d[2] > 0.0,
        "210-deg fisheye edge pixel must look behind camera plane (z > 0), got {top_d:?}"
    );
    // Exact forward/inverse round-trip for every pixel of the 210-deg fisheye.
    for row in 0..fisheye.height {
        for col in 0..fisheye.width {
            let (o, d) = unproject_camera_pixel(&fisheye, &cam_pose, col, row).expect("unproj");
            assert!((norm3(d) - 1.0).abs() < 1.0e-14);
            let wp = add_scaled3(o, d, 2.5);
            let uv = project_camera_point(&fisheye, &cam_pose, wp)
                .expect("proj ok")
                .expect("inside dome");
            assert!(
                (uv[0] - (f64::from(col) + 0.5)).abs() < 1.0e-11
                    && (uv[1] - (f64::from(row) + 0.5)).abs() < 1.0e-11,
                "fisheye round-trip mismatch at ({col}, {row}): {uv:?}"
            );
        }
    }

    // Exact 180-deg ideal equidistant fisheye edge check (optional 8-coeff radial also tested).
    let kb_180 = CameraSpec::fisheye_from_fov(20, 20, PI, [0.0; 8]).expect("fisheye 180");
    let (_, edge_d) = unproject_camera_pixel(&kb_180, &ColliderPose::IDENTITY, 10, 0).expect("ok");
    let edge_theta = (edge_d[0] * edge_d[0] + edge_d[1] * edge_d[1])
        .sqrt()
        .atan2(-edge_d[2]);
    // Pixel (10, 0) center is at (0.5, -9.5) from (10, 10) -> r_d = sqrt(0.25 + 90.25) * (PI/20).
    let expected_theta = (0.25_f64 + 90.25).sqrt() * (PI / 20.0);
    assert!((edge_theta - expected_theta).abs() < 1.0e-14);

    let kb8 = [0.02, -0.005, 0.001, -0.0002, 0.0001, 0.0, 0.0, 0.0];
    let fish8 = CameraSpec::fisheye_from_fov(5, 5, 190.0_f64.to_radians(), kb8).expect("kb8");
    let (o8, d8) = unproject_camera_pixel(&fish8, &ColliderPose::IDENTITY, 0, 0).expect("unproj8");
    let uv8 = project_camera_point(&fish8, &ColliderPose::IDENTITY, add_scaled3(o8, d8, 4.0))
        .expect("ok")
        .expect("valid");
    assert!((uv8[0] - 0.5).abs() < 1.0e-11 && (uv8[1] - 0.5).abs() < 1.0e-11);
}

#[test]
fn r2_analytical_optical_flow_matches_central_fd_all_projections() {
    let base_pose = ColliderPose::from_axis_angle([0.25, -0.4, 1.1], [0.3, -0.7, 0.6], 0.42)
        .expect("pose");
    let cam_lin_vel = [0.45, -0.22, 0.31];
    let cam_ang_vel = [-0.35, 0.52, -0.18];
    let point_w = [0.85, -0.12, -1.65];
    let point_vel = [-0.6, 0.75, 0.4];

    let step_pose = |dt: f64| -> ColliderPose {
        let pos = [
            base_pose.position[0] + dt * cam_lin_vel[0],
            base_pose.position[1] + dt * cam_lin_vel[1],
            base_pose.position[2] + dt * cam_lin_vel[2],
        ];
        // R(dt) = exp(dt * [omega]_x) * R0
        let wn = norm3(cam_ang_vel);
        let dpose = ColliderPose::from_axis_angle([0.0; 3], cam_ang_vel, dt * wn).expect("drot");
        let r_d = dpose.rotation;
        let r0 = base_pose.rotation;
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = r_d[i][0] * r0[0][j] + r_d[i][1] * r0[1][j] + r_d[i][2] * r0[2][j];
            }
        }
        ColliderPose::from_rotation_matrix(pos, r).expect("rot")
    };
    let step_point = |dt: f64| -> [f64; 3] {
        [
            point_w[0] + dt * point_vel[0],
            point_w[1] + dt * point_vel[1],
            point_w[2] + dt * point_vel[2],
        ]
    };

    let bc_dist = [-0.14, 0.035, 0.004, -0.003, -0.008, 0.012, -0.002, 0.0005];
    let pinhole = CameraSpec::pinhole_from_intrinsics(320, 240, 295.0, 290.0, 152.3, 124.7, bc_dist)
        .expect("pinhole");
    let ortho = CameraSpec::orthographic(320, 240, 2.4).expect("ortho");
    let kb_dist = [0.04, -0.012, 0.003, -0.0005, 0.0, 0.0, 0.0, 0.0];
    let fisheye = CameraSpec::fisheye_from_intrinsics(320, 240, 140.0, 138.0, 163.5, 117.2, kb_dist)
        .expect("fisheye");

    let eps = 1.0e-7;
    for (label, cam) in [("pinhole_bc8", &pinhole), ("orthographic", &ortho), ("fisheye_kb", &fisheye)] {
        let flow = project_point_velocity_camera(
            cam,
            &base_pose,
            point_w,
            point_vel,
            cam_lin_vel,
            cam_ang_vel,
        )
        .expect("flow ok")
        .expect("visible");
        let uv_p = project_camera_point(cam, &step_pose(eps), step_point(eps))
            .expect("proj+")
            .expect("vis+");
        let uv_m = project_camera_point(cam, &step_pose(-eps), step_point(-eps))
            .expect("proj-")
            .expect("vis-");
        let fd = [(uv_p[0] - uv_m[0]) / (2.0 * eps), (uv_p[1] - uv_m[1]) / (2.0 * eps)];
        let err = (flow[0] - fd[0]).abs().max((flow[1] - fd[1]).abs());
        assert!(
            err < 1.0e-6,
            "{label} optical flow mismatch: analytic={flow:?}, fd={fd:?}, err={err:e}"
        );
    }

    // Also test optical-axis limit (r_xy == 0) on fisheye.
    let axis_point = [0.0, 0.0, -2.0];
    let axis_vel = [0.3, -0.4, 0.2];
    let f_axis = project_point_velocity_camera(
        &fisheye,
        &ColliderPose::IDENTITY,
        axis_point,
        axis_vel,
        [0.0; 3],
        [0.0; 3],
    )
    .expect("axis ok")
    .expect("axis vis");
    let uv_ap = project_camera_point(
        &fisheye,
        &ColliderPose::IDENTITY,
        [eps * axis_vel[0], eps * axis_vel[1], -2.0 + eps * axis_vel[2]],
    )
    .expect("ap")
    .expect("vis");
    let uv_am = project_camera_point(
        &fisheye,
        &ColliderPose::IDENTITY,
        [-eps * axis_vel[0], -eps * axis_vel[1], -2.0 - eps * axis_vel[2]],
    )
    .expect("am")
    .expect("vis");
    let fd_axis = [(uv_ap[0] - uv_am[0]) / (2.0 * eps), (uv_ap[1] - uv_am[1]) / (2.0 * eps)];
    assert!(
        (f_axis[0] - fd_axis[0]).abs().max((f_axis[1] - fd_axis[1]).abs()) < 1.0e-6,
        "fisheye optical-axis flow mismatch: analytic={f_axis:?}, fd={fd_axis:?}"
    );
}

#[test]
fn g2_benchmark_187_ray_200_body_interior_zero_warm_allocs() {
    let mut rng = Rng(0xBADC_0FFE_0200_0187);
    let mut geoms = Vec::with_capacity(200);
    // Floor + 4 perimeter walls + optical hazards.
    geoms.push(RayGeom::primitive(
        ColliderShape::Plane,
        ColliderPose::from_translation([0.0, 0.0, 0.0]),
    ));
    geoms.push(
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [0.05, 3.0, 1.5],
            },
            ColliderPose::from_translation([2.5, 0.0, 1.5]),
        )
        .with_optical_class(OpticalSurfaceClass::GlassTransparent),
    );
    geoms.push(
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [0.05, 2.5, 1.5],
            },
            ColliderPose::from_translation([-2.5, 0.0, 1.5]),
        )
        .with_optical_class(OpticalSurfaceClass::MirrorSpecular),
    );
    geoms.push(
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [0.4, 0.6, 0.5],
            },
            ColliderPose::from_translation([0.8, -1.2, 0.5]),
        )
        .with_optical_class(OpticalSurfaceClass::BlackMatte),
    );
    geoms.push(
        RayGeom::primitive(
            ColliderShape::Sphere { radius: 0.45 },
            ColliderPose::from_translation([-0.9, 1.1, 0.6]),
        )
        .with_optical_class(OpticalSurfaceClass::SteamScattering),
    );
    while geoms.len() < 200 {
        let pos = [
            rng.range(-12.0, 12.0),
            rng.range(-12.0, 12.0),
            rng.range(0.15, 2.8),
        ];
        let pose = rng.pose(pos);
        let shape = rng.shape(false);
        let cls = match geoms.len() % 10 {
            0 => OpticalSurfaceClass::Metallic,
            1 => OpticalSurfaceClass::Glossy,
            _ => OpticalSurfaceClass::Diffuse,
        };
        geoms.push(RayGeom::primitive(shape, pose).with_optical_class(cls));
    }
    assert_eq!(geoms.len(), 200);

    let dirs = build_187_height_scan_rays();
    let mask = RayDataFieldMask::DIST
        | RayDataFieldMask::NORMAL
        | RayDataFieldMask::GEOM_ID
        | RayDataFieldMask::OPTICAL_CLASS;
    let opts = MultiRayOptions {
        cutoff: 12.0,
        field_mask: mask,
        optical_policy: RayOpticalPolicy::sensor_physical(),
        ..MultiRayOptions::DEFAULT
    };

    let mut ws = MultiRayWorkspace::with_capacity(geoms.len());
    let mut out = MultiRayOutput::with_capacity(dirs.len(), mask);
    let mut brute = MultiRayOutput::with_capacity(dirs.len(), mask);

    // Cold call then record allocation fingerprints.
    multi_ray(&geoms, [0.0, 0.0, 1.1], &dirs, &opts, &mut ws, &mut out).expect("cold");
    let ws_fp = ws.allocation_fingerprint();
    let out_fp = out.allocation_fingerprint();

    let n_iters = 200_usize;
    let start = Instant::now();
    for step in 0..n_iters {
        let s = step as f64;
        let origin = [0.02 * s - 2.0, 0.5 * (0.15 * s).sin(), 1.05];
        multi_ray(&geoms, origin, &dirs, &opts, &mut ws, &mut out).expect("warm");
        assert_eq!(ws.allocation_fingerprint(), ws_fp, "workspace reallocated");
        assert_eq!(out.allocation_fingerprint(), out_fp, "output reallocated");
        if step % 50 == 0 {
            multi_ray_brute_force(&geoms, origin, &dirs, &opts, &mut brute).expect("brute");
            assert!(out.bitwise_eq(&brute), "step {step} bit mismatch");
        }
    }
    let elapsed_us = start.elapsed().as_secs_f64() * 1.0e6;
    let mean_us = elapsed_us / (n_iters as f64);
    eprintln!(
        "g2_benchmark_187_ray_200_body_interior: {n_iters} scans, mean = {mean_us:.2} us/scan (0 warm allocs)"
    );
    assert_eq!(out.ray_count(), 187);
}

#[test]
fn g3_typed_refusals() {
    let unit_sphere = ColliderShape::Sphere { radius: 1.0 };
    assert!(matches!(
        ray_geom(
            &unit_sphere,
            &ColliderPose::IDENTITY,
            [f64::NAN, 0.0, 0.0],
            [1.0, 0.0, 0.0]
        ),
        Err(RayBatchError::InvalidOrigin)
    ));
    assert!(matches!(
        ray_geom(&unit_sphere, &ColliderPose::IDENTITY, [0.0; 3], [0.0; 3]),
        Err(RayBatchError::DegenerateDirection)
    ));
    assert!(matches!(
        ray_geom(
            &ColliderShape::Sphere { radius: -1.0 },
            &ColliderPose::IDENTITY,
            [0.0; 3],
            [1.0, 0.0, 0.0]
        ),
        Err(RayBatchError::InvalidShape(_))
    ));
    assert!(matches!(
        OpticalSurfaceProperties::new(0.7, 0.5, 0.0, 0.0),
        Err(RayBatchError::InvalidOpticalProperties { .. })
    ));
    assert!(matches!(
        OpticalSurfaceProperties::new(-0.1, 0.0, 0.0, 0.0),
        Err(RayBatchError::InvalidOpticalProperties { .. })
    ));
    assert!(matches!(
        SensorOpticalConfig {
            max_mirror_bounces: 5,
            ..SensorOpticalConfig::DEFAULT
        }
        .validate(),
        Err(RayBatchError::InvalidOpticalPolicy { .. })
    ));
    assert!(matches!(
        SdfRayConfig {
            max_steps: 0,
            ..SdfRayConfig::DEFAULT
        }
        .validate(),
        Err(RayBatchError::InvalidSdfConfig { .. })
    ));
    assert!(matches!(
        SdfRayConfig {
            step_safety: 1.5,
            ..SdfRayConfig::DEFAULT
        }
        .validate(),
        Err(RayBatchError::InvalidSdfConfig { .. })
    ));
    assert!(matches!(
        RayDataFieldMask::from_bits(1 << 12),
        Err(RayBatchError::InvalidFieldMask { .. })
    ));

    let bad_group = [RayGeom::primitive(unit_sphere, ColliderPose::IDENTITY).with_group(32)];
    let mut ws = MultiRayWorkspace::with_capacity(2);
    let mut out = MultiRayOutput::with_capacity(2, RayDataFieldMask::DIST);
    assert!(matches!(
        multi_ray(
            &bad_group,
            [0.0; 3],
            &[[1.0, 0.0, 0.0]],
            &MultiRayOptions::DEFAULT,
            &mut ws,
            &mut out
        ),
        Err(RayBatchError::InvalidGeomGroup {
            geom_index: 0,
            group: 32
        })
    ));

    let good = [RayGeom::primitive(unit_sphere, ColliderPose::IDENTITY)];
    let neg_cutoff = MultiRayOptions {
        cutoff: -0.1,
        ..MultiRayOptions::DEFAULT
    };
    assert!(matches!(
        multi_ray(
            &good,
            [0.0; 3],
            &[[1.0, 0.0, 0.0]],
            &neg_cutoff,
            &mut ws,
            &mut out
        ),
        Err(RayBatchError::InvalidCutoff { .. })
    ));
    let bad_cam_axis = MultiRayOptions {
        camera_depth_axis: Some(([0.0; 3], [0.0; 3])),
        ..MultiRayOptions::DEFAULT
    };
    assert!(matches!(
        multi_ray(
            &good,
            [0.0; 3],
            &[[1.0, 0.0, 0.0]],
            &bad_cam_axis,
            &mut ws,
            &mut out
        ),
        Err(RayBatchError::InvalidCameraDepthAxis)
    ));
    assert!(matches!(
        multi_ray(
            &good,
            [0.0; 3],
            &[[0.0; 3]],
            &MultiRayOptions::DEFAULT,
            &mut ws,
            &mut out
        ),
        Err(RayBatchError::InvalidRay { ray_index: 0, .. })
    ));
    assert!(matches!(
        multi_ray_per_origin(
            &good,
            &[[0.0; 3]],
            &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &MultiRayOptions::DEFAULT,
            &mut ws,
            &mut out
        ),
        Err(RayBatchError::RaySliceLengthMismatch {
            origins: 1,
            directions: 2
        })
    ));
    multi_ray_prepare(&good, [0.0; 3], &MultiRayOptions::DEFAULT, &mut ws).expect("prep");
    assert!(matches!(
        multi_ray_prepared(
            &[],
            &[[1.0, 0.0, 0.0]],
            &MultiRayOptions::DEFAULT,
            &ws,
            &mut out
        ),
        Err(RayBatchError::PreparedGeomCountMismatch {
            prepared: 1,
            actual: 0
        })
    ));

    // Camera refusals.
    assert!(matches!(
        CameraSpec::pinhole_from_fovy(0, 4, 1.0),
        Err(RayBatchError::InvalidCamera { .. })
    ));
    assert!(matches!(
        CameraSpec::pinhole_from_fovy(4, 4, PI),
        Err(RayBatchError::InvalidCamera { .. })
    ));
    let mut bad_ortho = CameraSpec::orthographic(4, 4, 2.0).expect("ok");
    bad_ortho.distortion[0] = 0.05;
    assert!(matches!(
        bad_ortho.validate(),
        Err(RayBatchError::InvalidCamera { .. })
    ));
    let ortho = CameraSpec::orthographic(4, 4, 2.0).expect("ok");
    let mut dirs = Vec::new();
    assert!(matches!(
        generate_camera_directions_into(&ortho, &ColliderPose::IDENTITY, &mut dirs),
        Err(RayBatchError::OrthographicRequiresPerRayOrigins)
    ));
    // Strong negative k1 folds over fisheye polynomial inside 200-deg FOV -> refused.
    assert!(matches!(
        CameraSpec::fisheye_from_fov(
            8,
            8,
            200.0_f64.to_radians(),
            [-0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ),
        Err(RayBatchError::InvalidCamera { .. })
    ));
    // Fisheye pixel beyond max_fisheye_theta_rad -> DistortionOutOfDomain.
    let tight_fish = CameraSpec::fisheye_from_intrinsics(10, 10, 2.0, 2.0, 5.0, 5.0, [0.0; 8])
        .expect("ok")
        .with_max_fisheye_theta(1.0)
        .expect("ok");
    assert!(matches!(
        unproject_camera_pixel(&tight_fish, &ColliderPose::IDENTITY, 0, 0),
        Err(RayBatchError::DistortionOutOfDomain { col: 0, row: 0 })
    ));
}
