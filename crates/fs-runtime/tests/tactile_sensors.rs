//! Gauntlet G0/G1/G5 integration tests for frontier `[F]` tactile sensors:
//! `TactileTaxelSensor` (`mjSENS_TACTILE`, analytic + `fs-rep-sdf` `OctreeSdf`)
//! and `TouchGridSensor` (spherical foveal wrench grid)
//! (bead `frankensim-mujoco-robotics-k6d9k.37`).
//!
//! Compiles and passes cleanly both without `--features tactile-sensors`
//! (smoke gate) and with `--features tactile-sensors` (full Gauntlet suite).

#[cfg(not(feature = "tactile-sensors"))]
#[test]
fn tactile_sensors_feature_disabled_smoke() {}

#[cfg(feature = "tactile-sensors")]
mod enabled {
    use core::f64::consts::{FRAC_PI_2, FRAC_PI_3, FRAC_PI_4, PI, TAU};
    use std::alloc::{GlobalAlloc, Layout, System as SystemAllocator};
    use std::cell::Cell;

    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_rep_sdf::{OctreeSdf, OctreeSdfConfig};
    use fs_runtime::tactile::{
        DIMS_FORCE, DIMS_LENGTH, DIMS_TORQUE, DIMS_VELOCITY, MAX_TACTILE_THREADS, RigidPose,
        RigidTwist, SlipReduction, TACTILE_PARALLEL_THRESHOLD, TactileError, TactileEvalConfig,
        TactileScratch, TactileTargetGeom, TactileTargetShape, TactileTaxelDescriptor,
        TactileTaxelSensor, TouchGridContact, TouchGridDeposition, TouchGridDescriptor,
        TouchGridSensor, TouchGridTarget, TouchGridWrenchFrame, cartesian_to_spherical_neg_z,
        eval_shape_sdf_local,
    };

    // -----------------------------------------------------------------------
    // Thread-local allocation counter (matches `tests/no_alloc.rs`).
    // -----------------------------------------------------------------------

    struct Counting;

    thread_local! {
        static TRACK: Cell<bool> = const { Cell::new(false) };
        static ALLOCS: Cell<usize> = const { Cell::new(0) };
    }

    fn note_alloc() {
        if TRACK.get() {
            ALLOCS.set(ALLOCS.get() + 1);
        }
    }

    fn start_counting() {
        ALLOCS.set(0);
        TRACK.set(true);
    }

    fn stop_counting() -> usize {
        TRACK.set(false);
        ALLOCS.get()
    }

    #[allow(unsafe_code)]
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            note_alloc();
            unsafe { SystemAllocator.alloc(layout) }
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            note_alloc();
            unsafe { SystemAllocator.alloc_zeroed(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { SystemAllocator.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            note_alloc();
            unsafe { SystemAllocator.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: Counting = Counting;

    // -----------------------------------------------------------------------
    // Deterministic helpers
    // -----------------------------------------------------------------------

    fn with_cx<T>(seed: u64, f: impl FnOnce(&Cx<'_>, &CancelGate) -> T) -> T {
        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();
        let key = StreamKey {
            seed,
            kernel_id: 37,
            tile: 0,
            iteration: 0,
        };
        pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            f(&cx, &gate)
        })
    }

    fn rot_z(angle: f64) -> [[f64; 3]; 3] {
        let c = angle.cos();
        let s = angle.sin();
        [
            [c, -s, 0.0_f64],
            [s, c, 0.0_f64],
            [0.0_f64, 0.0_f64, 1.0_f64],
        ]
    }

    fn rot_x(angle: f64) -> [[f64; 3]; 3] {
        let c = angle.cos();
        let s = angle.sin();
        [
            [1.0_f64, 0.0_f64, 0.0_f64],
            [0.0_f64, c, -s],
            [0.0_f64, s, c],
        ]
    }

    fn normalize3(v: [f64; 3]) -> [f64; 3] {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    }

    fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
        (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
    }

    /// Build a closed, consistently outward-oriented subdivided icosphere mesh
    /// sharing vertex indices along every edge (zero `HashMap`).
    fn build_icosphere(radius: f64, subdivisions: usize) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let phi = 0.5_f64 * (1.0_f64 + 5.0_f64.sqrt());
        let raw = [
            [-1.0_f64, phi, 0.0_f64],
            [1.0_f64, phi, 0.0_f64],
            [-1.0_f64, -phi, 0.0_f64],
            [1.0_f64, -phi, 0.0_f64],
            [0.0_f64, -1.0_f64, phi],
            [0.0_f64, 1.0_f64, phi],
            [0.0_f64, -1.0_f64, -phi],
            [0.0_f64, 1.0_f64, -phi],
            [phi, 0.0_f64, -1.0_f64],
            [phi, 0.0_f64, 1.0_f64],
            [-phi, 0.0_f64, -1.0_f64],
            [-phi, 0.0_f64, 1.0_f64],
        ];
        let mut verts: Vec<[f64; 3]> = raw.iter().map(|&p| normalize3(p)).collect();
        let mut tris: Vec<[usize; 3]> = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];

        for _ in 0..subdivisions {
            let mut edge_cache: Vec<((usize, usize), usize)> = Vec::new();
            let mut midpoint = |a: usize, b: usize, verts: &mut Vec<[f64; 3]>| -> usize {
                let key = if a < b { (a, b) } else { (b, a) };
                for &(k, idx) in &edge_cache {
                    if k == key {
                        return idx;
                    }
                }
                let pa = verts[a];
                let pb = verts[b];
                let m = normalize3([
                    0.5_f64 * (pa[0] + pb[0]),
                    0.5_f64 * (pa[1] + pb[1]),
                    0.5_f64 * (pa[2] + pb[2]),
                ]);
                let idx = verts.len();
                verts.push(m);
                edge_cache.push((key, idx));
                idx
            };
            let mut next = Vec::with_capacity(tris.len() * 4);
            for [a, b, c] in tris {
                let ab = midpoint(a, b, &mut verts);
                let bc = midpoint(b, c, &mut verts);
                let ca = midpoint(c, a, &mut verts);
                next.push([a, ab, ca]);
                next.push([b, bc, ab]);
                next.push([c, ca, bc]);
                next.push([ab, bc, ca]);
            }
            tris = next;
        }

        // Enforce strictly outward triangle winding relative to the origin.
        for tri in &mut tris {
            let a = verts[tri[0]];
            let b = verts[tri[1]];
            let c = verts[tri[2]];
            let n = cross3(
                [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
            );
            let centroid = [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]];
            if dot3(n, centroid) < 0.0_f64 {
                tri.swap(1, 2);
            }
        }

        for v in &mut verts {
            v[0] *= radius;
            v[1] *= radius;
            v[2] *= radius;
        }
        (verts, tris)
    }

    // -----------------------------------------------------------------------
    // G1: Indentation footprint, peak depth, and slip velocity (analytic SDF)
    // -----------------------------------------------------------------------

    #[test]
    fn g1_sphere_indentation_analytic_footprint_depth_and_slip() {
        let radius = 0.10_f64;
        let delta = 0.02_f64;
        let r_exact = (2.0_f64 * radius * delta - delta * delta).sqrt(); // 0.06 m exact

        let nx = 41usize;
        let ny = 41usize;
        let half = 0.08_f64;
        let grid_step = (2.0_f64 * half) / ((nx - 1) as f64); // 0.004 m
        let desc = TactileTaxelDescriptor::flat_grid_patch(
            "fingertip_pad",
            1,
            10,
            nx,
            ny,
            half,
            half,
            0.0_f64,
            true,
        )
        .expect("valid flat grid");
        let sensor = TactileTaxelSensor::new(desc).expect("valid sensor");

        let sensor_pose = RigidPose::IDENTITY;
        let sensor_twist = RigidTwist::pure_linear([0.10_f64, -0.05_f64, 0.0_f64]);
        let target_twist = RigidTwist::pure_linear([-0.35_f64, 0.22_f64, 0.0_f64]);
        let want_vx = -0.45_f64;
        let want_vy = 0.27_f64;

        let target = TactileTargetGeom {
            geom_id: 2,
            body_id: 20,
            pose: RigidPose::from_translation([0.0_f64, 0.0_f64, radius - delta]),
            twist: target_twist,
            shape: TactileTargetShape::Sphere { radius },
        };

        let mut scratch = TactileScratch::with_capacity(4);
        let mut out = vec![0.0_f64; sensor.output_len()];
        let receipt = with_cx(101, |cx, _| {
            sensor
                .eval_into(
                    &sensor_pose,
                    &sensor_twist,
                    &[target],
                    TactileEvalConfig::default(),
                    &mut scratch,
                    cx,
                    &mut out,
                )
                .expect("eval succeeds")
        });

        assert_eq!(receipt.taxel_count, nx * ny);
        assert_eq!(receipt.channel_count, 3);
        assert_eq!(receipt.evaluated_target_count, 1);
        assert!(!receipt.has_skipped_unsupported());
        assert!(
            (receipt.max_depth - delta).abs() <= 1.0e-15_f64,
            "peak depth {} != delta {delta}",
            receipt.max_depth
        );

        let depth = sensor.depth_channel(&out);
        let slip1 = sensor.slip_t1_channel(&out).expect("3-ch mode");
        let slip2 = sensor.slip_t2_channel(&out).expect("3-ch mode");

        let mut max_active_r = 0.0_f64;
        let mut min_inactive_r = f64::INFINITY;
        for (j, p) in sensor.descriptor().taxel_positions.iter().enumerate() {
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            let dz = radius - delta;
            let dist = (r * r + dz * dz).sqrt();
            let expected_depth = (radius - dist).max(0.0_f64);
            assert!(
                (depth[j] - expected_depth).abs() <= 1.0e-14_f64,
                "taxel {j} depth {} != {expected_depth}",
                depth[j]
            );
            if depth[j] > 0.0_f64 {
                if r > max_active_r {
                    max_active_r = r;
                }
                assert!(
                    (slip1[j] - want_vx).abs() <= 1.0e-14_f64,
                    "slip1[{j}]={} != {want_vx}",
                    slip1[j]
                );
                assert!(
                    (slip2[j] - want_vy).abs() <= 1.0e-14_f64,
                    "slip2[{j}]={} != {want_vy}",
                    slip2[j]
                );
            } else {
                if r < min_inactive_r {
                    min_inactive_r = r;
                }
                assert_eq!(slip1[j], 0.0_f64);
                assert_eq!(slip2[j], 0.0_f64);
            }
        }
        assert!(max_active_r <= r_exact + 1.0e-14_f64);
        assert!(r_exact - max_active_r <= grid_step);
        assert!(min_inactive_r >= r_exact - 1.0e-14_f64);
        assert!(min_inactive_r - r_exact <= grid_step);

        // Verify rotated sensor pose (90 deg about +z) + angular velocity contribution:
        // local t1 = +x -> world +y, local t2 = +y -> world -x.
        let origin = [1.2_f64, -0.4_f64, 0.5_f64];
        let rot_pose = RigidPose {
            position: origin,
            rotation: rot_z(FRAC_PI_2),
        };
        let rot_sensor_twist = RigidTwist {
            origin,
            linear: [0.05_f64, 0.02_f64, 0.0_f64],
            angular: [0.0_f64, 0.0_f64, 1.5_f64],
        };
        let sphere_center = [origin[0], origin[1], origin[2] + (radius - delta)];
        let rot_target = TactileTargetGeom {
            geom_id: 2,
            body_id: 20,
            pose: RigidPose::from_translation(sphere_center),
            twist: RigidTwist {
                origin: sphere_center,
                linear: [0.30_f64, -0.10_f64, 0.0_f64],
                angular: [2.0_f64, -1.0_f64, 0.4_f64],
            },
            shape: TactileTargetShape::Sphere { radius },
        };
        with_cx(102, |cx, _| {
            sensor
                .eval_into(
                    &rot_pose,
                    &rot_sensor_twist,
                    &[rot_target],
                    TactileEvalConfig::default(),
                    &mut scratch,
                    cx,
                    &mut out,
                )
                .expect("rotated eval succeeds")
        });
        let depth_r = sensor.depth_channel(&out);
        let s1_r = sensor.slip_t1_channel(&out).unwrap();
        let s2_r = sensor.slip_t2_channel(&out).unwrap();
        let t1_w = rot_pose.rotate_vec([1.0_f64, 0.0_f64, 0.0_f64]);
        let t2_w = rot_pose.rotate_vec([0.0_f64, 1.0_f64, 0.0_f64]);
        for (j, &p_loc) in sensor.descriptor().taxel_positions.iter().enumerate() {
            if depth_r[j] > 0.0_f64 {
                let pw = rot_pose.transform_point(p_loc);
                let vs = rot_sensor_twist.velocity_at(pw);
                let vt = rot_target.twist.velocity_at(pw);
                let vrel = [vt[0] - vs[0], vt[1] - vs[1], vt[2] - vs[2]];
                assert!((s1_r[j] - dot3(vrel, t1_w)).abs() <= 1.0e-13_f64);
                assert!((s2_r[j] - dot3(vrel, t2_w)).abs() <= 1.0e-13_f64);
            }
        }

        // Verify target-order invariance under UnsignedSum reduction with 2 overlapping spheres.
        let mut desc_sum = TactileTaxelDescriptor::flat_grid_patch(
            "sum_pad", 1, 10, 9, 9, 0.04_f64, 0.04_f64, 0.0_f64, true,
        )
        .unwrap();
        desc_sum.slip_reduction = SlipReduction::UnsignedSum;
        let sensor_sum = TactileTaxelSensor::new(desc_sum).unwrap();
        let tg_a = TactileTargetGeom {
            geom_id: 5,
            body_id: 50,
            pose: RigidPose::from_translation([0.0_f64, 0.0_f64, 0.08_f64]),
            twist: RigidTwist::pure_linear([-0.3_f64, 0.1_f64, 0.0_f64]),
            shape: TactileTargetShape::Sphere { radius: 0.10_f64 },
        };
        let tg_b = TactileTargetGeom {
            geom_id: 9,
            body_id: 90,
            pose: RigidPose::from_translation([0.01_f64, 0.0_f64, 0.085_f64]),
            twist: RigidTwist::pure_linear([0.2_f64, -0.4_f64, 0.0_f64]),
            shape: TactileTargetShape::Sphere { radius: 0.10_f64 },
        };
        let mut out_ab = vec![0.0_f64; sensor_sum.output_len()];
        let mut out_ba = vec![0.0_f64; sensor_sum.output_len()];
        with_cx(103, |cx, _| {
            sensor_sum
                .eval_into(
                    &RigidPose::IDENTITY,
                    &RigidTwist::ZERO,
                    &[tg_a, tg_b],
                    TactileEvalConfig::default(),
                    &mut scratch,
                    cx,
                    &mut out_ab,
                )
                .unwrap();
            sensor_sum
                .eval_into(
                    &RigidPose::IDENTITY,
                    &RigidTwist::ZERO,
                    &[tg_b, tg_a],
                    TactileEvalConfig::default(),
                    &mut scratch,
                    cx,
                    &mut out_ba,
                )
                .unwrap();
        });
        for (a, b) in out_ab.iter().zip(out_ba.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "target order altered output bits");
        }
        // Center taxel sees both spheres -> unsigned slip sums to (0.3+0.2, 0.1+0.4).
        let center = (9 * 9) / 2;
        assert!((sensor_sum.slip_t1_channel(&out_ab).unwrap()[center] - 0.5_f64).abs() <= 1.0e-14);
        assert!((sensor_sum.slip_t2_channel(&out_ab).unwrap()[center] - 0.5_f64).abs() <= 1.0e-14);
    }

    // -----------------------------------------------------------------------
    // G1: Indentation footprint, depth, and slip over `fs-rep-sdf::OctreeSdf`
    // -----------------------------------------------------------------------

    #[test]
    fn g1_sphere_indentation_octree_sdf_footprint_depth_and_slip() {
        let radius = 0.10_f64;
        let delta = 0.025_f64;
        let r_exact = (2.0_f64 * radius * delta - delta * delta).sqrt();

        let (verts, tris) = build_icosphere(radius, 2);
        let oct_cfg = OctreeSdfConfig {
            max_depth: 4,
            aabb_padding_factor: 1.15_f64,
            max_nodes: 32_768,
            balance_2_to_1: true,
            ..OctreeSdfConfig::default()
        };
        let octree =
            OctreeSdf::from_triangle_mesh(&verts, &tris, oct_cfg).expect("build octree SDF");

        let desc = TactileTaxelDescriptor::flat_grid_patch(
            "octree_fingertip",
            1,
            10,
            41,
            41,
            0.09_f64,
            0.09_f64,
            0.0_f64,
            true,
        )
        .unwrap();
        let sensor = TactileTaxelSensor::new(desc).unwrap();
        let target = TactileTargetGeom {
            geom_id: 42,
            body_id: 42,
            pose: RigidPose::from_translation([0.0_f64, 0.0_f64, radius - delta]),
            twist: RigidTwist::pure_linear([0.40_f64, -0.25_f64, 0.0_f64]),
            shape: TactileTargetShape::OctreeSdf(&octree),
        };

        let mut scratch = TactileScratch::with_capacity(2);
        let mut out = vec![0.0_f64; sensor.output_len()];
        let receipt = with_cx(201, |cx, _| {
            sensor
                .eval_into(
                    &RigidPose::IDENTITY,
                    &RigidTwist::ZERO,
                    &[target],
                    TactileEvalConfig::default(),
                    &mut scratch,
                    cx,
                    &mut out,
                )
                .expect("octree eval succeeds")
        });

        assert_eq!(receipt.evaluated_target_count, 1);
        assert!(!receipt.has_skipped_unsupported());
        assert!(receipt.active_taxel_count > 50);
        // Subdiv-2 icosphere + depth-4 C^0 trilinear octree matches delta within ~4 mm.
        assert!(
            (receipt.max_depth - delta).abs() <= 4.5e-3_f64,
            "octree peak depth {} far from analytic delta {delta}",
            receipt.max_depth
        );

        let depth = sensor.depth_channel(&out);
        let s1 = sensor.slip_t1_channel(&out).unwrap();
        let s2 = sensor.slip_t2_channel(&out).unwrap();
        let mut max_active_r = 0.0_f64;
        for (j, p) in sensor.descriptor().taxel_positions.iter().enumerate() {
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            if depth[j] > 0.0_f64 {
                if r > max_active_r {
                    max_active_r = r;
                }
                assert!((s1[j] - 0.40_f64).abs() <= 1.0e-14_f64);
                assert!((s2[j] + 0.25_f64).abs() <= 1.0e-14_f64);
            } else {
                assert_eq!(s1[j], 0.0_f64);
                assert_eq!(s2[j], 0.0_f64);
            }
        }
        assert!(
            (max_active_r - r_exact).abs() <= 1.0e-2_f64,
            "octree footprint radius {max_active_r} far from analytic {r_exact}"
        );
        // Outer corners lie well outside the sphere -> exact zero.
        assert_eq!(depth[0], 0.0_f64);
        assert_eq!(depth[41 * 41 - 1], 0.0_f64);
    }

    // -----------------------------------------------------------------------
    // G1: All analytic primitive SDFs including interior Eberly ellipsoid
    // -----------------------------------------------------------------------

    #[test]
    fn g1_all_analytic_primitive_sdfs_match_exact_oracles() {
        assert_eq!(
            eval_shape_sdf_local(&TactileTargetShape::Plane, [3.0_f64, -2.0_f64, -0.25_f64]),
            Some(-0.25_f64)
        );
        let bx = TactileTargetShape::Box {
            half_extents: [1.0_f64, 2.0_f64, 3.0_f64],
        };
        assert!(
            (eval_shape_sdf_local(&bx, [0.5_f64, 0.0_f64, 0.0_f64]).unwrap() + 0.5_f64).abs()
                <= 1e-14
        );
        assert!(
            (eval_shape_sdf_local(&bx, [4.0_f64, 6.0_f64, 3.0_f64]).unwrap() - 5.0_f64).abs()
                <= 1e-14
        );

        let cap = TactileTargetShape::Capsule {
            radius: 0.2_f64,
            half_length: 0.5_f64,
        };
        assert!(
            (eval_shape_sdf_local(&cap, [0.1_f64, 0.0_f64, 0.3_f64]).unwrap() + 0.1_f64).abs()
                <= 1e-14
        );
        assert!(
            (eval_shape_sdf_local(&cap, [0.0_f64, 0.0_f64, 0.9_f64]).unwrap() - 0.2_f64).abs()
                <= 1e-14
        );

        let cyl = TactileTargetShape::Cylinder {
            radius: 0.3_f64,
            half_length: 0.4_f64,
        };
        assert!(
            (eval_shape_sdf_local(&cyl, [0.1_f64, 0.0_f64, 0.35_f64]).unwrap() + 0.05_f64).abs()
                <= 1e-14
        );
        assert!(
            (eval_shape_sdf_local(&cyl, [0.6_f64, 0.0_f64, 0.8_f64]).unwrap() - 0.5_f64).abs()
                <= 1e-14
        );

        // Triaxial ellipsoid: origin, axes, exterior, and interior principal-plane evolute exit.
        let radii = [0.4_f64, 1.0_f64, 0.7_f64]; // unsorted semi-axes!
        let ell = TactileTargetShape::Ellipsoid { radii };
        // Origin closest point is along shortest axis (0.4).
        assert!(
            (eval_shape_sdf_local(&ell, [0.0_f64, 0.0_f64, 0.0_f64]).unwrap() + 0.4_f64).abs()
                <= 1e-14
        );
        // Surface point on largest axis.
        assert!(
            eval_shape_sdf_local(&ell, [0.0_f64, -1.0_f64, 0.0_f64])
                .unwrap()
                .abs()
                <= 1e-14
        );
        // Exterior along shortest axis.
        assert!(
            (eval_shape_sdf_local(&ell, [0.9_f64, 0.0_f64, 0.0_f64]).unwrap() - 0.5_f64).abs()
                <= 1e-14
        );
        // Interior point on x = 0 plane strictly inside the evolute: closest point leaves x = 0!
        // With sorted e = (1.0, 0.7, 0.4), y = (0.3, 0.0, 0.0):
        // x0 = e0^2 * y0 / (e0^2 - e2^2) = 0.3 / 0.84, x2 = 0.4 * sqrt(1 - x0^2).
        let x0 = 0.3_f64 / (1.0_f64 - 0.16_f64);
        let x2 = 0.4_f64 * (1.0_f64 - x0 * x0).sqrt();
        let expected_sd = -((x0 - 0.3_f64) * (x0 - 0.3_f64) + x2 * x2).sqrt();
        let got_sd = eval_shape_sdf_local(&ell, [0.0_f64, 0.3_f64, 0.0_f64]).unwrap();
        assert!(
            (got_sd - expected_sd).abs() <= 1.0e-13_f64,
            "ellipsoid evolute sd {got_sd} != {expected_sd}"
        );

        // Unsupported shapes return None cleanly.
        assert_eq!(
            eval_shape_sdf_local(&TactileTargetShape::HeightField, [0.0_f64; 3]),
            None
        );
        assert_eq!(
            eval_shape_sdf_local(&TactileTargetShape::MeshWithoutSdf, [0.0_f64; 3]),
            None
        );
    }

    // -----------------------------------------------------------------------
    // G0: TouchGridSensor exact force/torque conservation (uniform & foveal)
    // -----------------------------------------------------------------------

    #[test]
    fn g0_touch_grid_force_conservation_uniform_and_foveal_6ch() {
        let site_pose = RigidPose {
            position: [0.25_f64, -0.15_f64, 0.80_f64],
            rotation: rot_x(0.35_f64),
        };
        let fov_az = 2.0_f64 * FRAC_PI_3; // 120 deg full span -> [-60, +60] deg
        let fov_el = FRAC_PI_2; // 90 deg full span -> [-45, +45] deg
        let half_az = 0.5_f64 * fov_az;
        let half_el = 0.5_f64 * fov_el;

        // Build deterministic in-FOV, boundary, out-of-FOV, origin, self, and unrelated contacts.
        let mut contacts = Vec::new();
        let sph_to_world = |az: f64, el: f64, r: f64| -> [f64; 3] {
            let local = [
                r * el.cos() * az.sin(),
                r * el.sin(),
                -r * el.cos() * az.cos(),
            ];
            site_pose.transform_point(local)
        };

        // 15 in-FOV contacts including near-boundary corners (nudged 1e-12 rad
        // inward so rotated SE(3) round-trip ULP noise never crosses the FOV edge).
        let eps_fov = 1.0e-12_f64;
        for k in 0..15usize {
            let kf = k as f64;
            let (az, el) = match k {
                0 => (-half_az + eps_fov, -half_el + eps_fov),
                1 => (half_az - eps_fov, half_el - eps_fov),
                2 => (0.0_f64, 0.0_f64), // exact -z boresight
                _ => (
                    -0.85_f64 * half_az + (1.70_f64 * half_az) * ((kf - 2.0_f64) / 12.0_f64),
                    0.78_f64 * half_el * (kf * 1.13_f64).sin(),
                ),
            };
            let pos = sph_to_world(az, el, 0.03_f64 + 0.002_f64 * kf);
            // Alternate whether sensor body (7) is body1 (sign flipped) or body2.
            let (b1, b2, g1, g2) = if k % 2 == 0 {
                (7_u32, 100 + k as u32, 70_u32, 200 + k as u32)
            } else {
                (100 + k as u32, 7_u32, 200 + k as u32, 70_u32)
            };
            let n = normalize3([
                0.2_f64 * (kf * 0.7_f64).sin(),
                -0.15_f64 * kf.cos(),
                1.0_f64,
            ]);
            let tmp = [1.0_f64, 0.0_f64, 0.0_f64];
            let t2 = normalize3(cross3(n, tmp));
            let t1 = cross3(t2, n);
            contacts.push(TouchGridContact {
                body1_id: b1,
                body2_id: b2,
                geom1_id: g1,
                geom2_id: g2,
                position_world: pos,
                normal_world: n,
                tangent1_world: t1,
                tangent2_world: t2,
                wrench_contact: [
                    4.0_f64 + 0.9_f64 * kf,
                    -0.8_f64 + 0.25_f64 * kf,
                    0.6_f64 * (kf * 0.5_f64).cos(),
                    0.05_f64 * (kf + 1.0_f64),
                    -0.03_f64 * kf.sin(),
                    0.02_f64 * kf.cos(),
                ],
            });
        }
        // 3 out-of-FOV contacts (behind sensor or past elevation limit).
        for (idx, (az, el)) in [
            (0.95_f64 * PI, 0.0_f64),
            (0.0_f64, 0.45_f64 * PI),
            (-0.85_f64 * PI, -0.35_f64 * PI),
        ]
        .iter()
        .enumerate()
        {
            contacts.push(TouchGridContact {
                body1_id: 300 + idx as u32,
                body2_id: 7,
                geom1_id: 400 + idx as u32,
                geom2_id: 70,
                position_world: sph_to_world(*az, *el, 0.04_f64),
                normal_world: [0.0_f64, 0.0_f64, 1.0_f64],
                tangent1_world: [1.0_f64, 0.0_f64, 0.0_f64],
                tangent2_world: [0.0_f64, 1.0_f64, 0.0_f64],
                wrench_contact: [2.5_f64, 0.4_f64, -0.3_f64, 0.01_f64, 0.02_f64, -0.01_f64],
            });
        }
        // 1 degenerate origin contact (radius == 0 -> counted in out_of_fov + degenerate_origin).
        contacts.push(TouchGridContact {
            body1_id: 350,
            body2_id: 7,
            geom1_id: 450,
            geom2_id: 70,
            position_world: site_pose.position,
            normal_world: [0.0_f64, 0.0_f64, 1.0_f64],
            tangent1_world: [1.0_f64, 0.0_f64, 0.0_f64],
            tangent2_world: [0.0_f64, 1.0_f64, 0.0_f64],
            wrench_contact: [1.25_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64],
        });
        // 1 self-contact (ignored & counted).
        contacts.push(TouchGridContact {
            body1_id: 7,
            body2_id: 7,
            geom1_id: 70,
            geom2_id: 70,
            position_world: sph_to_world(0.0_f64, 0.0_f64, 0.03_f64),
            normal_world: [0.0_f64, 0.0_f64, 1.0_f64],
            tangent1_world: [1.0_f64, 0.0_f64, 0.0_f64],
            tangent2_world: [0.0_f64, 1.0_f64, 0.0_f64],
            wrench_contact: [99.0_f64; 6],
        });
        // 2 unrelated contacts (ignored).
        for u in 0..2_u32 {
            contacts.push(TouchGridContact {
                body1_id: 500 + u,
                body2_id: 600 + u,
                geom1_id: 510 + u,
                geom2_id: 610 + u,
                position_world: sph_to_world(0.0_f64, 0.0_f64, 0.03_f64),
                normal_world: [0.0_f64, 0.0_f64, 1.0_f64],
                tangent1_world: [1.0_f64, 0.0_f64, 0.0_f64],
                tangent2_world: [0.0_f64, 1.0_f64, 0.0_f64],
                wrench_contact: [50.0_f64; 6],
            });
        }

        // Verify -z boresight spherical coordinate convention directly.
        assert_eq!(cartesian_to_spherical_neg_z([0.0_f64; 3]), None);
        let (az0, el0) = cartesian_to_spherical_neg_z([0.0_f64, 0.0_f64, -1.0_f64]).unwrap();
        assert!(az0.abs() <= 1e-15_f64 && el0.abs() <= 1e-15_f64);

        for &gamma in &[1.0_f64, 2.2_f64, 0.6_f64] {
            for deposition in [
                TouchGridDeposition::NearestBin,
                TouchGridDeposition::Bilinear,
            ] {
                for wrench_frame in [
                    TouchGridWrenchFrame::SiteFrame,
                    TouchGridWrenchFrame::ContactFrame,
                ] {
                    let desc = TouchGridDescriptor {
                        name: "finger_touch_grid".to_owned(),
                        target: TouchGridTarget::Body(7),
                        n_az: 9,
                        n_el: 7,
                        fov_az_rad: fov_az,
                        fov_el_rad: fov_el,
                        gamma,
                        channels: 6,
                        deposition,
                        wrench_frame,
                    };
                    let grid = TouchGridSensor::new(desc).expect("valid touch grid");

                    // Foveal gamma > 1 concentrates resolution near the center cell.
                    if gamma > 1.5_f64 {
                        let e = grid.az_edges();
                        let center_w = e[5] - e[4];
                        let edge_w = e[1] - e[0];
                        assert!(
                            center_w < edge_w,
                            "expected foveal center width {center_w} < edge width {edge_w}"
                        );
                    }

                    let mut out = vec![0.0_f64; grid.output_len()];
                    let receipt = grid
                        .eval_into(&site_pose, &contacts, &mut out)
                        .expect("eval succeeds");

                    assert_eq!(receipt.matched_contact_count, 19);
                    assert_eq!(receipt.deposited_contact_count, 15);
                    assert_eq!(receipt.out_of_fov_count, 4);
                    assert_eq!(receipt.degenerate_origin_count, 1);
                    assert_eq!(receipt.skipped_self_contact_count, 1);

                    for ch in 0..6 {
                        let slice = grid.channel_slice(&out, ch).unwrap();
                        let sum: f64 = slice.iter().copied().sum();
                        assert!(
                            (sum - receipt.deposited_wrench[ch]).abs() <= 1.0e-13_f64,
                            "ch {ch} conservation fail (gamma={gamma}, {deposition:?}, {wrench_frame:?}): sum={sum} vs dep={}",
                            receipt.deposited_wrench[ch]
                        );
                        let recon = receipt.deposited_wrench[ch] + receipt.out_of_fov_wrench[ch];
                        assert!(
                            (recon - receipt.total_matched_wrench[ch]).abs() <= 1.0e-13_f64,
                            "ch {ch} total accounting fail"
                        );
                    }
                }
            }
        }

        // Verify ContactFrame scalar normal sum equals exact analytic sum of first 15 contacts.
        let want_fn: f64 = (0..15).map(|k| 4.0_f64 + 0.9_f64 * (k as f64)).sum();
        let grid_geom = TouchGridSensor::new(TouchGridDescriptor {
            name: "geom_grid".to_owned(),
            target: TouchGridTarget::Geom(70),
            n_az: 8,
            n_el: 8,
            fov_az_rad: fov_az,
            fov_el_rad: fov_el,
            gamma: 1.8_f64,
            channels: 1,
            deposition: TouchGridDeposition::Bilinear,
            wrench_frame: TouchGridWrenchFrame::ContactFrame,
        })
        .unwrap();
        let mut out1 = vec![0.0_f64; grid_geom.output_len()];
        let r_geom = grid_geom
            .eval_into(&site_pose, &contacts, &mut out1)
            .unwrap();
        let sum_fn: f64 = out1.iter().copied().sum();
        assert!((sum_fn - want_fn).abs() <= 1.0e-13_f64);
        assert_eq!(r_geom.deposited_contact_count, 15);
        assert_eq!(grid_geom.channel_slice(&out1, 1), None);

        // Exact inclusive FOV endpoints at identity pose: atan2(+-1, 0) == +-pi/2 exact.
        let exact_grid = TouchGridSensor::new(TouchGridDescriptor {
            name: "exact_edge_grid".to_owned(),
            target: TouchGridTarget::Body(7),
            n_az: 5,
            n_el: 3,
            fov_az_rad: PI,
            fov_el_rad: PI,
            gamma: 1.0_f64,
            channels: 1,
            deposition: TouchGridDeposition::NearestBin,
            wrench_frame: TouchGridWrenchFrame::ContactFrame,
        })
        .unwrap();
        let edge_contacts = [
            TouchGridContact {
                body1_id: 1,
                body2_id: 7,
                geom1_id: 1,
                geom2_id: 7,
                position_world: [-1.0_f64, 0.0_f64, 0.0_f64], // az = -pi/2, el = 0 -> ix = 0, iy = 1
                normal_world: [0.0_f64, 0.0_f64, 1.0_f64],
                tangent1_world: [1.0_f64, 0.0_f64, 0.0_f64],
                tangent2_world: [0.0_f64, 1.0_f64, 0.0_f64],
                wrench_contact: [3.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
            TouchGridContact {
                body1_id: 2,
                body2_id: 7,
                geom1_id: 2,
                geom2_id: 7,
                position_world: [1.0_f64, 0.0_f64, 0.0_f64], // az = +pi/2, el = 0 -> ix = 4, iy = 1
                normal_world: [0.0_f64, 0.0_f64, 1.0_f64],
                tangent1_world: [1.0_f64, 0.0_f64, 0.0_f64],
                tangent2_world: [0.0_f64, 1.0_f64, 0.0_f64],
                wrench_contact: [5.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
        ];
        let mut edge_out = vec![0.0_f64; exact_grid.output_len()];
        let r_edge = exact_grid
            .eval_into(&RigidPose::IDENTITY, &edge_contacts, &mut edge_out)
            .unwrap();
        assert_eq!(r_edge.deposited_contact_count, 2);
        assert_eq!(r_edge.out_of_fov_count, 0);
        assert_eq!(edge_out[5], 3.0_f64);
        assert_eq!(edge_out[9], 5.0_f64);
    }

    // -----------------------------------------------------------------------
    // G0: Safe skip on HeightField and MeshWithoutSdf (plus self & dedup)
    // -----------------------------------------------------------------------

    #[test]
    fn g0_tactile_safe_skip_heightfield_and_mesh_without_sdf() {
        let desc = TactileTaxelDescriptor::flat_grid_patch(
            "palm_pad", 10, 1, 8, 8, 0.05_f64, 0.05_f64, 0.0_f64, true,
        )
        .unwrap();
        let sensor = TactileTaxelSensor::new(desc).unwrap();
        let mut scratch = TactileScratch::with_capacity(8);
        let mut out = vec![123.0_f64; sensor.output_len()];

        let hf = TactileTargetGeom {
            geom_id: 20,
            body_id: 2,
            pose: RigidPose::IDENTITY,
            twist: RigidTwist::ZERO,
            shape: TactileTargetShape::HeightField,
        };
        let raw_mesh = TactileTargetGeom {
            geom_id: 21,
            body_id: 3,
            pose: RigidPose::IDENTITY,
            twist: RigidTwist::ZERO,
            shape: TactileTargetShape::MeshWithoutSdf,
        };
        let r_only_unsupported = with_cx(301, |cx, _| {
            sensor
                .eval_into(
                    &RigidPose::IDENTITY,
                    &RigidTwist::ZERO,
                    &[hf, raw_mesh],
                    TactileEvalConfig::default(),
                    &mut scratch,
                    cx,
                    &mut out,
                )
                .expect("unsupported targets must be skipped, not fail")
        });
        assert!(r_only_unsupported.has_skipped_unsupported());
        assert_eq!(r_only_unsupported.skipped_unsupported_count, 2);
        assert_eq!(r_only_unsupported.skipped_heightfield_count, 1);
        assert_eq!(r_only_unsupported.skipped_mesh_without_sdf_count, 1);
        assert_eq!(r_only_unsupported.evaluated_target_count, 0);
        assert_eq!(r_only_unsupported.active_taxel_count, 0);
        assert!(out.iter().all(|&v| v.to_bits() == 0.0_f64.to_bits()));

        // Mixed list with self geom, unsupported shapes, valid sphere, and duplicate sphere.
        let self_geom = TactileTargetGeom {
            geom_id: 10,
            body_id: 1,
            pose: RigidPose::IDENTITY,
            twist: RigidTwist::ZERO,
            shape: TactileTargetShape::Sphere { radius: 1.0_f64 },
        };
        let valid_sphere = TactileTargetGeom {
            geom_id: 22,
            body_id: 4,
            pose: RigidPose::from_translation([0.0_f64, 0.0_f64, 0.04_f64]),
            twist: RigidTwist::pure_linear([0.2_f64, 0.0_f64, 0.0_f64]),
            shape: TactileTargetShape::Sphere { radius: 0.06_f64 },
        };
        let r_mixed = with_cx(302, |cx, _| {
            sensor
                .eval_into(
                    &RigidPose::IDENTITY,
                    &RigidTwist::ZERO,
                    &[self_geom, hf, valid_sphere, raw_mesh, valid_sphere],
                    TactileEvalConfig::default(),
                    &mut scratch,
                    cx,
                    &mut out,
                )
                .expect("mixed eval succeeds")
        });
        assert_eq!(r_mixed.skipped_self_count, 1);
        assert_eq!(r_mixed.skipped_duplicate_count, 1);
        assert_eq!(r_mixed.skipped_unsupported_count, 2);
        assert_eq!(r_mixed.evaluated_target_count, 1);
        assert!(r_mixed.active_taxel_count > 0);
        assert!(r_mixed.max_depth > 0.015_f64 && r_mixed.max_depth <= 0.02_f64 + 1e-14_f64);
    }

    // -----------------------------------------------------------------------
    // G5: 2,048-taxel parallel bit-identity across 1, 2, 4, 8 threads + cancel
    // -----------------------------------------------------------------------

    #[test]
    fn g5_tactile_2048_taxels_bit_identical_across_1_2_4_8_threads_and_cancel() {
        let nx = 64usize;
        let ny = 32usize;
        assert_eq!(nx * ny, 2_048);
        assert!(nx * ny >= TACTILE_PARALLEL_THRESHOLD);

        let desc = TactileTaxelDescriptor::flat_grid_patch(
            "dense_palm_2048",
            1,
            1,
            nx,
            ny,
            0.12_f64,
            0.06_f64,
            0.0_f64,
            true,
        )
        .unwrap();
        let sensor = TactileTaxelSensor::new(desc).unwrap();
        let sensor_pose = RigidPose {
            position: [0.1_f64, -0.2_f64, 0.3_f64],
            rotation: rot_z(FRAC_PI_4),
        };
        let sensor_twist = RigidTwist {
            origin: sensor_pose.position,
            linear: [0.05_f64, -0.02_f64, 0.01_f64],
            angular: [0.1_f64, -0.3_f64, 0.7_f64],
        };
        let targets = [
            TactileTargetGeom {
                geom_id: 11,
                body_id: 2,
                pose: RigidPose::from_translation([0.08_f64, -0.21_f64, 0.36_f64]),
                twist: RigidTwist {
                    origin: [0.08_f64, -0.21_f64, 0.36_f64],
                    linear: [-0.4_f64, 0.3_f64, 0.0_f64],
                    angular: [1.2_f64, 0.5_f64, -0.8_f64],
                },
                shape: TactileTargetShape::Sphere { radius: 0.09_f64 },
            },
            TactileTargetGeom {
                geom_id: 12,
                body_id: 3,
                pose: RigidPose {
                    position: [0.14_f64, -0.17_f64, 0.33_f64],
                    rotation: rot_x(0.25_f64),
                },
                twist: RigidTwist::pure_linear([0.15_f64, -0.25_f64, 0.0_f64]),
                shape: TactileTargetShape::Ellipsoid {
                    radii: [0.07_f64, 0.045_f64, 0.055_f64],
                },
            },
            TactileTargetGeom {
                geom_id: 13,
                body_id: 4,
                pose: RigidPose::from_translation([0.04_f64, -0.24_f64, 0.32_f64]),
                twist: RigidTwist::pure_linear([0.0_f64, 0.2_f64, -0.1_f64]),
                shape: TactileTargetShape::Box {
                    half_extents: [0.035_f64, 0.025_f64, 0.03_f64],
                },
            },
        ];

        let mut scratch = TactileScratch::with_capacity(8);
        let mut baseline: Option<Vec<f64>> = None;
        let mut baseline_active = 0usize;
        let mut baseline_max_bits = 0u64;

        for &threads in &[1usize, 2, 4, 8] {
            assert!(threads <= MAX_TACTILE_THREADS);
            let mut out = vec![0.0_f64; sensor.output_len()];
            let receipt = with_cx(500 + threads as u64, |cx, _| {
                sensor
                    .eval_into(
                        &sensor_pose,
                        &sensor_twist,
                        &targets,
                        TactileEvalConfig::with_threads(threads),
                        &mut scratch,
                        cx,
                        &mut out,
                    )
                    .expect("parallel eval succeeds")
            });
            assert_eq!(receipt.threads_used, threads);
            assert!(receipt.active_taxel_count > 100);
            if let Some(ref want) = baseline {
                assert_eq!(receipt.active_taxel_count, baseline_active);
                assert_eq!(receipt.max_depth.to_bits(), baseline_max_bits);
                assert_eq!(out.len(), want.len());
                for (i, (g, w)) in out.iter().zip(want.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "bit mismatch at index {i} for threads={threads}"
                    );
                }
            } else {
                baseline_active = receipt.active_taxel_count;
                baseline_max_bits = receipt.max_depth.to_bits();
                baseline = Some(out);
            }
        }

        // Pre-requested cancellation stops cleanly across both sequential and parallel modes.
        for &threads in &[1usize, 4] {
            let mut out = vec![0.0_f64; sensor.output_len()];
            let res = with_cx(600 + threads as u64, |cx, gate| {
                gate.request();
                sensor.eval_into(
                    &sensor_pose,
                    &sensor_twist,
                    &targets,
                    TactileEvalConfig::with_threads(threads),
                    &mut scratch,
                    cx,
                    &mut out,
                )
            });
            assert_eq!(res, Err(TactileError::Cancelled));
        }
    }

    // -----------------------------------------------------------------------
    // G0: Zero warm heap allocations, SI dimensions, and typed refusals
    // -----------------------------------------------------------------------

    #[test]
    fn g0_zero_warm_allocations_si_dims_and_typed_refusals() {
        let t_desc = TactileTaxelDescriptor::flat_grid_patch(
            "no_alloc_pad",
            1,
            1,
            16,
            16,
            0.05_f64,
            0.05_f64,
            0.0_f64,
            true,
        )
        .unwrap();
        assert_eq!(
            t_desc.channel_dims(),
            &[DIMS_LENGTH, DIMS_VELOCITY, DIMS_VELOCITY]
        );
        let t_probes = t_desc.channel_probe_descriptors("link_tip", 0, 0);
        assert_eq!(t_probes.len(), 3);
        assert_eq!(t_probes[0].dims, DIMS_LENGTH.0);
        assert_eq!(t_probes[1].dims, DIMS_VELOCITY.0);
        assert_eq!(t_probes[2].dims, DIMS_VELOCITY.0);

        let tactile = TactileTaxelSensor::new(t_desc).unwrap();
        let target = TactileTargetGeom {
            geom_id: 2,
            body_id: 2,
            pose: RigidPose::from_translation([0.0_f64, 0.0_f64, 0.04_f64]),
            twist: RigidTwist::pure_linear([0.1_f64, -0.2_f64, 0.0_f64]),
            shape: TactileTargetShape::Sphere { radius: 0.06_f64 },
        };
        let mut scratch = TactileScratch::with_capacity(8);
        let mut t_out = vec![0.0_f64; tactile.output_len()];

        // Warm up, then count heap allocations across 10 sequential calls.
        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();
        let key = StreamKey {
            seed: 701,
            kernel_id: 37,
            tile: 0,
            iteration: 0,
        };
        pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            tactile
                .eval_into(
                    &RigidPose::IDENTITY,
                    &RigidTwist::ZERO,
                    &[target],
                    TactileEvalConfig::default(),
                    &mut scratch,
                    &cx,
                    &mut t_out,
                )
                .unwrap();
            start_counting();
            for _ in 0..10 {
                let _ = tactile
                    .eval_into(
                        &RigidPose::IDENTITY,
                        &RigidTwist::ZERO,
                        &[target],
                        TactileEvalConfig::default(),
                        &mut scratch,
                        &cx,
                        &mut t_out,
                    )
                    .unwrap();
            }
            let allocs = stop_counting();
            assert_eq!(
                allocs, 0,
                "warm TactileTaxelSensor::eval_into allocated {allocs} times"
            );
        });

        // Zero allocations for TouchGridSensor (NearestBin and Bilinear).
        let g_desc = TouchGridDescriptor {
            name: "no_alloc_grid".to_owned(),
            target: TouchGridTarget::Body(1),
            n_az: 8,
            n_el: 8,
            fov_az_rad: PI,
            fov_el_rad: FRAC_PI_2,
            gamma: 1.75_f64,
            channels: 6,
            deposition: TouchGridDeposition::Bilinear,
            wrench_frame: TouchGridWrenchFrame::SiteFrame,
        };
        assert_eq!(
            g_desc.channel_dims(),
            &[
                DIMS_FORCE,
                DIMS_FORCE,
                DIMS_FORCE,
                DIMS_TORQUE,
                DIMS_TORQUE,
                DIMS_TORQUE,
            ]
        );
        let g_probes = g_desc.channel_probe_descriptors("link_tip", 3, 768);
        assert_eq!(g_probes.len(), 6);
        assert_eq!(g_probes[0].dims, DIMS_FORCE.0);
        assert_eq!(g_probes[3].dims, DIMS_TORQUE.0);
        assert_eq!(g_probes[0].shape, vec![8, 8]);

        let grid = TouchGridSensor::new(g_desc).unwrap();
        let contact = TouchGridContact {
            body1_id: 2,
            body2_id: 1,
            geom1_id: 20,
            geom2_id: 10,
            position_world: [0.01_f64, -0.005_f64, -0.05_f64],
            normal_world: [0.0_f64, 0.0_f64, 1.0_f64],
            tangent1_world: [1.0_f64, 0.0_f64, 0.0_f64],
            tangent2_world: [0.0_f64, 1.0_f64, 0.0_f64],
            wrench_contact: [5.0_f64, 0.5_f64, -0.25_f64, 0.02_f64, 0.01_f64, -0.01_f64],
        };
        let mut g_out = vec![0.0_f64; grid.output_len()];
        grid.eval_into(&RigidPose::IDENTITY, &[contact], &mut g_out)
            .unwrap();
        start_counting();
        for _ in 0..20 {
            let _ = grid
                .eval_into(&RigidPose::IDENTITY, &[contact], &mut g_out)
                .unwrap();
        }
        let g_allocs = stop_counting();
        assert_eq!(
            g_allocs, 0,
            "TouchGridSensor::eval_into allocated {g_allocs} times"
        );

        // Typed refusals.
        assert_eq!(
            TactileTaxelDescriptor::flat_grid_patch("  ", 1, 1, 2, 2, 0.1, 0.1, 0.0, false),
            Err(TactileError::EmptyName)
        );
        assert!(matches!(
            TactileTaxelDescriptor::flat_grid_patch("ok", 1, 1, 0, 2, 0.1, 0.1, 0.0, false),
            Err(TactileError::InvalidParameter { .. })
        ));
        let bad_basis = TactileTaxelDescriptor {
            name: "bad_basis".to_owned(),
            sensor_geom_id: 1,
            sensor_body_id: 1,
            taxel_positions: vec![[0.0_f64; 3]],
            taxel_normals: vec![[0.0_f64, 0.0_f64, 1.0_f64]],
            tangent_bases: Some(vec![(
                [1.0_f64, 0.0_f64, 0.0_f64],
                [1.0_f64, 0.0_f64, 0.0_f64], // parallel -> non-orthogonal!
            )]),
            slip_reduction: SlipReduction::SignedDeepest,
        };
        assert!(matches!(
            TactileTaxelSensor::new(bad_basis),
            Err(TactileError::NotOrthonormal { .. })
        ));

        // Reflection matrix (det = -1) rejected.
        let reflection = RigidPose {
            position: [0.0_f64; 3],
            rotation: [
                [-1.0_f64, 0.0_f64, 0.0_f64],
                [0.0_f64, 1.0_f64, 0.0_f64],
                [0.0_f64, 0.0_f64, 1.0_f64],
            ],
        };
        assert!(matches!(
            reflection.validate("reflection"),
            Err(TactileError::NotOrthonormal { .. })
        ));

        // Invalid TouchGrid descriptor parameters.
        let mk_grid = |channels, gamma, fov_az, fov_el| TouchGridDescriptor {
            name: "g".to_owned(),
            target: TouchGridTarget::Body(1),
            n_az: 4,
            n_el: 4,
            fov_az_rad: fov_az,
            fov_el_rad: fov_el,
            gamma,
            channels,
            deposition: TouchGridDeposition::NearestBin,
            wrench_frame: TouchGridWrenchFrame::SiteFrame,
        };
        assert!(matches!(
            TouchGridSensor::new(mk_grid(0, 1.0, PI, FRAC_PI_2)),
            Err(TactileError::InvalidParameter { .. })
        ));
        assert!(matches!(
            TouchGridSensor::new(mk_grid(7, 1.0, PI, FRAC_PI_2)),
            Err(TactileError::InvalidParameter { .. })
        ));
        assert!(matches!(
            TouchGridSensor::new(mk_grid(3, 0.0, PI, FRAC_PI_2)),
            Err(TactileError::InvalidParameter { .. })
        ));
        assert!(matches!(
            TouchGridSensor::new(mk_grid(3, 1.0, TAU + 0.1, FRAC_PI_2)),
            Err(TactileError::InvalidParameter { .. })
        ));
        assert!(matches!(
            TouchGridSensor::new(mk_grid(3, 1.0, PI, PI + 0.1)),
            Err(TactileError::InvalidParameter { .. })
        ));
        assert!(matches!(
            grid.eval_into(&RigidPose::IDENTITY, &[], &mut [0.0_f64; 4]),
            Err(TactileError::OutputTooSmall { .. })
        ));

        // Atomic refusal on non-finite contact wrench leaves output slice unmodified.
        let mut bad_c = contact;
        bad_c.wrench_contact[0] = f64::NAN;
        let sentinel = -77.5_f64;
        g_out.fill(sentinel);
        assert!(matches!(
            grid.eval_into(&RigidPose::IDENTITY, &[bad_c], &mut g_out),
            Err(TactileError::NonFinite { .. })
        ));
        assert!(g_out.iter().all(|&v| v.to_bits() == sentinel.to_bits()));
    }

    #[cfg(feature = "robotics-world")]
    #[test]
    fn tactile_taxels_evaluate_parametric_sdf_bowl_torus_and_gear_with_slip() {
        use fs_query::sdf::ParametricSdf;

        // 1. Hollow Bowl: taxel inside the spherical wall registers exact penetration depth;
        //    taxel inside the open cavity registers zero depth!
        let bowl = ParametricSdf::Bowl {
            radius_m: 0.10,
            rim_height_m: 0.0,
            wall_half_thickness_m: 0.01,
        };
        let torus = ParametricSdf::Torus {
            major_radius_m: 0.06,
            minor_radius_m: 0.015,
        };
        let gear = ParametricSdf::InvoluteGear {
            teeth: 12,
            pitch_diameter_m: 0.06,
            thickness_m: 0.02,
            pressure_angle_rad: 20.0_f64.to_radians(),
            bore_diameter_m: 0.016,
            phase_angle_rad: 0.0,
            tip_fillet_m: 0.0,
        };

        let sensor = TactileTaxelSensor::new(TactileTaxelDescriptor {
            name: "parametric_finger".to_owned(),
            sensor_geom_id: 999,
            sensor_body_id: 99,
            taxel_positions: vec![
                [0.0, 0.0, -0.10], // embedded at exact centerline of bowl bottom wall (depth = 0.01 m)
                [0.0, 0.0, -0.05], // free inside hollow bowl cavity (depth = 0)
                [0.06, 0.0, 0.0],  // inside torus centerline at (0.06, 0, 0) (depth = 0.015 m)
                [0.02, 0.0, 0.0],  // solid hub of involute gear (bore_r 0.008 < r=0.02 < root ~0.0237)
            ],
            taxel_normals: vec![[0.0, 0.0, 1.0]; 4],
            tangent_bases: Some(vec![
                ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
                4
            ]),
            slip_reduction: SlipReduction::SignedDeepest,
        })
        .expect("valid tactile sensor");

        let targets = [
            TactileTargetGeom {
                geom_id: 1,
                body_id: 1,
                pose: RigidPose::IDENTITY,
                twist: RigidTwist {
                    origin: [0.0, 0.0, 0.0],
                    linear: [0.25, -0.10, 0.0],
                    angular: [0.0, 0.0, 0.0],
                },
                shape: TactileTargetShape::ParametricSdf(bowl),
            },
            TactileTargetGeom {
                geom_id: 2,
                body_id: 2,
                pose: RigidPose::IDENTITY,
                twist: RigidTwist {
                    origin: [0.0, 0.0, 0.0],
                    linear: [0.0, 0.40, 0.0],
                    angular: [0.0, 0.0, 0.0],
                },
                shape: TactileTargetShape::ParametricSdf(torus),
            },
            TactileTargetGeom {
                geom_id: 3,
                body_id: 3,
                pose: RigidPose::IDENTITY,
                twist: RigidTwist::ZERO,
                shape: TactileTargetShape::ParametricSdf(gear),
            },
        ];

        let mut scratch = TactileScratch::with_capacity(targets.len());
        let mut out = vec![0.0_f64; sensor.output_len()];
        let receipt = with_cx(42, |cx, _| {
            sensor
                .eval_into(
                    &RigidPose::IDENTITY,
                    &RigidTwist::ZERO,
                    &targets,
                    TactileEvalConfig::default(),
                    &mut scratch,
                    cx,
                    &mut out,
                )
                .expect("eval parametric SDF targets")
        });

        assert_eq!(receipt.evaluated_target_count, 3);
        assert_eq!(receipt.skipped_unsupported_count, 0);
        assert_eq!(receipt.active_taxel_count, 3);

        let depth = &out[0..4];
        let slip_u = &out[4..8];
        let slip_v = &out[8..12];

        // Bowl bottom wall centerline: exact penetration = wall_half_thickness_m = 0.01 m.
        assert!(
            (depth[0] - 0.01).abs() < 1.0e-12,
            "bowl wall depth expected 0.01, got {}",
            depth[0]
        );
        // SignedDeepest slip = v_target - v_sensor = (0.25, -0.10, 0) - (0,0,0).
        assert!((slip_u[0] - 0.25).abs() < 1.0e-12);
        assert!((slip_v[0] + 0.10).abs() < 1.0e-12);

        // Hollow bowl interior cavity: zero contact!
        assert_eq!(depth[1], 0.0);
        assert_eq!(slip_u[1], 0.0);
        assert_eq!(slip_v[1], 0.0);

        // Torus centerline: exact penetration = minor_radius_m = 0.015 m.
        assert!(
            (depth[2] - 0.015).abs() < 1.0e-12,
            "torus depth expected 0.015, got {}",
            depth[2]
        );
        assert!((slip_v[2] - 0.40).abs() < 1.0e-12);

        // Involute gear hub: strictly positive penetration depth.
        assert!(depth[3] > 0.002, "gear hub must penetrate, got {}", depth[3]);

        // Fail-closed validation on invalid ParametricSdf parameters.
        let bad_target = TactileTargetGeom {
            geom_id: 9,
            body_id: 9,
            pose: RigidPose::IDENTITY,
            twist: RigidTwist::ZERO,
            shape: TactileTargetShape::ParametricSdf(ParametricSdf::Torus {
                major_radius_m: -0.1,
                minor_radius_m: 0.01,
            }),
        };
        with_cx(43, |cx, _| {
            assert!(matches!(
                sensor.eval_into(
                    &RigidPose::IDENTITY,
                    &RigidTwist::ZERO,
                    &[bad_target],
                    TactileEvalConfig::default(),
                    &mut scratch,
                    cx,
                    &mut out,
                ),
                Err(TactileError::InvalidParameter { .. })
            ));
        });
    }
}
