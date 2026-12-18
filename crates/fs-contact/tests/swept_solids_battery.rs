//! Gauntlet G0–G5 verification battery for `frankensim-physika-uplift-root-0vyf4.12`:
//! continuous-time swept moving-solid BVH, adaptive <=15° SLERP chords,
//! sphere-spin elision, 90° moving-wall + static-floor corner sliding,
//! analytic exponential Stokes drag across 15 decades of `dt / tau`,
//! ULP-safe surface separation at 1e8–1e9 m, Euler unwrapping, mass-conserving
//! quartic density splatting, cancellation, budgets, and bitwise thread parity.

use core::f64::consts::PI;

use fs_contact::swept_solids::{
    ASLEEP_TICK, QuarticDensityGrid3, RigidPose3, SweptBodyInput, SweptGeom, SweptSolidError,
    SweptSolidScene, SweptTransportConfig, SweptTriMesh, TracerOutcome, TracerParticle,
    UniformVelocityField, compact_active_tracers, integrate_stokes_drag_exact, quat_from_euler_xyz,
    separated, subdivide_rotation_chords, unwrap_euler_xyz,
};
use fs_evidence::Color;
use fs_exec::{CancelGate, Cx};

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            fs_exec::StreamKey {
                seed: 0x0F12_5EED,
                kernel_id: 412,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// G0 + G1: ULP separation strictly advances outward up to `|p| = 1e9 m`;
/// analytic Stokes drag matches exact ODE to `< 1e-13` across 15 decades
/// (`dt / tau in [1e-9, 1e6]`); `unwrap_euler_xyz` reconstructs quaternions to
/// `< 1e-12` while choosing minimal continuous jump across gimbal transitions.
#[test]
fn g0_g1_ulp_separation_stokes_drag_15_decades_and_euler_unwrap() {
    // 1. ULP-safe separation even at world coordinates 1e8 m and 1e9 m.
    for &scale in &[0.0_f64, 1.0, 1.0e4, 1.0e8, 1.0e9] {
        let p = [scale, -0.5 * scale, 0.25 * scale];
        for n in [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.577_350_269_189_625_8; 3]] {
            let out = separated(p, n, 1.0e-12);
            let progress = dot3(sub3(out, p), n);
            assert!(
                progress > 0.0,
                "ULP separation failed at scale={scale:e}, n={n:?}: progress={progress:e}"
            );
        }
    }

    // 2. Analytic exponential Stokes drag across 15 decades of dt / tau.
    let p0 = [1.0, -2.0, 0.5];
    let v0 = [12.0, -4.0, 3.0];
    let u_fluid = [-2.0, 5.0, 1.0];
    let g_eff = [0.0, -9.81, 0.0];
    let tau = 0.01_f64;

    for exp_i in -9..=6_i32 {
        let ratio = fs_math::det::pow(10.0, f64::from(exp_i));
        let dt = tau * ratio;
        let (pn, vn) =
            integrate_stokes_drag_exact(p0, v0, u_fluid, g_eff, tau, dt).expect("stokes drag");
        let v_target = [
            u_fluid[0] + tau * g_eff[0],
            u_fluid[1] + tau * g_eff[1],
            u_fluid[2] + tau * g_eff[2],
        ];
        // Analytic ODE check: v(t) = v_target + (v0 - v_target) * exp(-dt/tau).
        let decay = if ratio > 700.0 {
            0.0
        } else {
            fs_math::det::exp(-ratio)
        };
        let one_minus = if ratio < 1.0e-4 {
            -fs_math::det::expm1(-ratio)
        } else {
            1.0 - decay
        };
        for a in 0..3 {
            let v_exact = v_target[a] + (v0[a] - v_target[a]) * decay;
            let p_exact = p0[a] + v_target[a] * dt + (v0[a] - v_target[a]) * tau * one_minus;
            let v_err = (vn[a] - v_exact).abs() / (1.0 + v_exact.abs());
            let p_err = (pn[a] - p_exact).abs() / (1.0 + p_exact.abs());
            assert!(
                v_err < 1.0e-13,
                "Stokes velocity error {v_err:e} at dt/tau={ratio:e}"
            );
            assert!(
                p_err < 1.0e-13,
                "Stokes position error {p_err:e} at dt/tau={ratio:e}"
            );
            // Monotonicity / boundedness: vn lies strictly between v0 and v_target.
            let lo = v0[a].min(v_target[a]) - 1.0e-12;
            let hi = v0[a].max(v_target[a]) + 1.0e-12;
            assert!(vn[a] >= lo && vn[a] <= hi);
        }
    }

    // 3. Continuous XYZ Euler unwrapping across 3 full spins & pitch crossing pi/2.
    let mut prev = [0.0_f64; 3];
    for step in 0..120 {
        let t = step as f64 / 120.0;
        let q = quat_from_euler_xyz([3.0 * PI * t, 0.45 * PI * fs_math::det::sin(2.0 * PI * t), -2.5 * PI * t]);
        let unwrapped = unwrap_euler_xyz(q, prev).expect("unwrap");
        let q_rec = quat_from_euler_xyz(unwrapped);
        let q_dot = (q[0] * q_rec[0] + q[1] * q_rec[1] + q[2] * q_rec[2] + q[3] * q_rec[3]).abs();
        assert!(
            (1.0 - q_dot).abs() < 1.0e-12,
            "Euler reconstruction mismatch at step {step}: 1 - |q·q_rec| = {:e}",
            1.0 - q_dot
        );
        if step > 0 {
            let jump = fs_math::det::sqrt(
                (unwrapped[0] - prev[0]) * (unwrapped[0] - prev[0])
                    + (unwrapped[1] - prev[1]) * (unwrapped[1] - prev[1])
                    + (unwrapped[2] - prev[2]) * (unwrapped[2] - prev[2]),
            );
            assert!(jump < 0.35, "unwrapped Euler jumped discontinuously by {jump}");
        }
        prev = unwrapped;
    }
}

/// G1: 360°/frame spinning blade hits tracers on the swept arc with ZERO
/// tunneling misses via adaptive <=15° SLERP chord subdivision; stationary
/// sphere spinning at 1000 rad/s produces ZERO false curved-chord hits via
/// sphere-spin elision.
#[test]
fn g1_spinning_blade_360deg_zero_tunneling_and_sphere_spin_elision() {
    let gate = CancelGate::new_clock_free();

    // 1. Blade rotating a FULL 360° (via 4 x 90° knots) in one substep.
    //    Endpoint poses at t=0 and t=1 are IDENTICAL (along +X), so an endpoint-only
    //    check misses 100% of tracers sitting on the +Y, -X, -Y swept quadrants!
    let blade_knots = vec![
        RigidPose3::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0).unwrap(),
        RigidPose3::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5 * PI).unwrap(),
        RigidPose3::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], PI).unwrap(),
        RigidPose3::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.5 * PI).unwrap(),
        RigidPose3::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0 * PI).unwrap(),
    ];
    let sub = subdivide_rotation_chords(&blade_knots, false, [0.0; 3]).unwrap();
    // Each 90° interval subdivides to >= 6 chords (<= 15° each) => >= 24 total chords!
    assert!(
        sub.chord_count >= 24,
        "expected >= 24 chords for 360° sweep, got {}",
        sub.chord_count
    );
    assert!(sub.arc_sag > 0.0);

    // Thin blade mesh extending from x = 0.05..1.05 along local +X.
    let blade_mesh = SweptTriMesh::box_mesh([0.5, 0.03, 0.06]).unwrap();
    // Shift vertices by +0.55 in X so the blade sweeps an annulus r in [0.05, 1.05].
    let blade_verts = vec![
        [0.05, -0.03, -0.06],
        [1.05, -0.03, -0.06],
        [1.05, 0.03, -0.06],
        [0.05, 0.03, -0.06],
        [0.05, -0.03, 0.06],
        [1.05, -0.03, 0.06],
        [1.05, 0.03, 0.06],
        [0.05, 0.03, 0.06],
    ];
    let blade_tris = vec![
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [3, 7, 6], [3, 6, 2],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ];
    let _ = blade_mesh;
    let arm_mesh = SweptTriMesh::new(blade_verts, blade_tris).unwrap();

    let scene_blade = SweptSolidScene::build(
        &[SweptBodyInput {
            id: 1,
            geom: SweptGeom::TriMesh(arm_mesh),
            knots: blade_knots,
            is_static: false,
            birth_substep: 0,
            retire_substep: u64::MAX,
            restitution: 0.4,
            friction: 0.1,
        }],
        16,
    )
    .expect("blade scene");

    // Place 12 stationary tracers around the full swept circle at radius 0.6 m
    // (skipping 0° so they aren't initially embedded at t=0).
    let mut tracers: Vec<TracerParticle> = (1..12)
        .map(|k| {
            let ang = 2.0 * PI * (k as f64) / 12.0;
            let (s, c) = fs_math::det::sin_cos(ang);
            TracerParticle {
                id: k as u64,
                position: [0.6 * c, 0.6 * s, 0.0],
                velocity: [0.0; 3],
                mass: 1.0e-3,
                stokes_tau: 100.0,
                last_tick: 0,
            }
        })
        .collect();

    let cfg = SweptTransportConfig {
        dt: 1.0 / 60.0,
        substep: 0,
        gravity_eff: [0.0; 3],
        skin: 1.0e-5,
        max_tracers: 1024,
        chunk_size: 16,
        num_threads: 1,
    };
    let zero_field = UniformVelocityField { velocity: [0.0; 3] };

    with_cx(&gate, |cx| {
        let rep = scene_blade
            .advance_tracers(&mut tracers, &zero_field, &cfg, cx)
            .expect("blade sweep");
        assert!(matches!(rep.authority, Color::Estimated { .. }));
        for (i, &outcome) in rep.outcomes.iter().enumerate() {
            assert!(
                matches!(outcome, TracerOutcome::Collided { contacts } if contacts >= 1),
                "tracer {i} tunneled through 360°/frame spinning blade: outcome={outcome:?}"
            );
        }
    });

    // 2. Sphere-spin elision: stationary sphere of radius 1.0 m spinning at
    //    1000 rad/s (16.67 rad over dt = 1/60 s!) MUST NOT produce false hits
    //    on a tracer flying straight past 1e-4 m outside its surface!
    let spin_knots = vec![
        RigidPose3::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0).unwrap(),
        RigidPose3::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.8).unwrap(),
        RigidPose3::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 5.6).unwrap(),
        RigidPose3::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 8.4).unwrap(),
    ];
    let sphere_sub = subdivide_rotation_chords(&spin_knots, true, [0.0; 3]).unwrap();
    assert!(sphere_sub.sphere_spin_elided);
    assert_eq!(sphere_sub.arc_sag, 0.0);

    let scene_sphere = SweptSolidScene::build(
        &[SweptBodyInput {
            id: 2,
            geom: SweptGeom::Sphere {
                center: [0.0; 3],
                radius: 1.0,
            },
            knots: spin_knots,
            is_static: false,
            birth_substep: 0,
            retire_substep: u64::MAX,
            restitution: 0.5,
            friction: 0.0,
        }],
        16,
    )
    .expect("sphere scene");

    let mut pass_by = vec![TracerParticle {
        id: 99,
        position: [-1.5, 1.0001, 0.0],
        velocity: [180.0, 0.0, 0.0], // travels x = -1.5 -> +1.5 in 1/60 s, 1e-4 m outside sphere
        mass: 1.0e-3,
        stokes_tau: 1.0e6,
        last_tick: 0,
    }];
    with_cx(&gate, |cx| {
        let rep = scene_sphere
            .advance_tracers(&mut pass_by, &zero_field, &cfg, cx)
            .expect("sphere elision sweep");
        assert_eq!(
            rep.outcomes[0],
            TracerOutcome::Free,
            "spinning sphere produced false curved-chord hit!"
        );
        assert!((pass_by[0].position[1] - 1.0001).abs() < 1.0e-9);
    });
}

/// G1 + G2: 90° moving-wall + static-floor corner resolves cleanly in <= 4
/// departures without tunneling behind the static floor; mid-frame shard
/// birth/retirement switches seamlessly from parent solid to child shard.
#[test]
fn g1_g2_moving_wall_static_floor_corner_and_shard_birth_retire() {
    let gate = CancelGate::new_clock_free();
    let zero_field = UniformVelocityField { velocity: [0.0; 3] };

    // 1. 90° corner: static floor occupying y in [-1, 0], moving piston wall
    //    sweeping leftward from x = 0.2 -> 0.02 pushing a tracer sitting near
    //    the floor (x = 0.1, y = 0.01) downward-and-left into the corner!
    let floor = SweptBodyInput {
        id: 10,
        geom: SweptGeom::OrientedBox {
            half_extents: [2.0, 0.5, 2.0],
        },
        knots: vec![RigidPose3::translation([0.0, -0.5, 0.0])],
        is_static: true,
        birth_substep: 0,
        retire_substep: u64::MAX,
        restitution: 0.0,
        friction: 0.1,
    };
    let moving_wall = SweptBodyInput {
        id: 20,
        geom: SweptGeom::OrientedBox {
            half_extents: [0.05, 1.0, 2.0],
        },
        knots: vec![
            RigidPose3::translation([0.25, 1.0, 0.0]),
            RigidPose3::translation([0.07, 1.0, 0.0]),
        ],
        is_static: false,
        birth_substep: 0,
        retire_substep: u64::MAX,
        restitution: 0.0,
        friction: 0.1,
    };
    let scene_corner = SweptSolidScene::build(&[floor, moving_wall], 16).expect("corner scene");
    let mut corner_tracer = vec![TracerParticle {
        id: 1,
        position: [0.12, 0.015, 0.0],
        velocity: [0.0, -4.0, 0.0],
        mass: 1.0e-3,
        stokes_tau: 10.0,
        last_tick: 0,
    }];
    let cfg = SweptTransportConfig {
        dt: 1.0 / 60.0,
        substep: 0,
        gravity_eff: [0.0, -9.81, 0.0],
        skin: 1.0e-5,
        max_tracers: 64,
        chunk_size: 16,
        num_threads: 1,
    };
    with_cx(&gate, |cx| {
        let rep = scene_corner
            .advance_tracers(&mut corner_tracer, &zero_field, &cfg, cx)
            .expect("corner sweep");
        assert!(
            matches!(rep.outcomes[0], TracerOutcome::Collided { contacts } if contacts >= 1 && contacts <= 4),
            "corner outcome unexpected: {:?}",
            rep.outcomes[0]
        );
        // Must NOT tunnel below static floor y = 0!
        assert!(
            corner_tracer[0].position[1] >= 0.0,
            "tracer tunneled below static floor: y = {}",
            corner_tracer[0].position[1]
        );
        // Must NOT stay embedded inside moving wall (`x <= 0.02`)!
        assert!(
            corner_tracer[0].position[0] <= 0.02 + 1.0e-4,
            "moving wall failed to push tracer out of swept path: x = {}",
            corner_tracer[0].position[0]
        );
    });

    // 2. Parent-to-child shard birth/retirement windowing (`substep 0` sees
    //    parent block blocking x=0; `substep 1` sees parent retired and child
    //    shard shifted to x=5 so the ray flies cleanly through x=0!).
    let parent = SweptBodyInput {
        id: 100,
        geom: SweptGeom::OrientedBox {
            half_extents: [0.1, 1.0, 1.0],
        },
        knots: vec![RigidPose3::translation([0.0, 0.0, 0.0])],
        is_static: true,
        birth_substep: 0,
        retire_substep: 1,
        restitution: 0.5,
        friction: 0.0,
    };
    let child_shard = SweptBodyInput {
        id: 101,
        geom: SweptGeom::OrientedBox {
            half_extents: [0.1, 1.0, 1.0],
        },
        knots: vec![RigidPose3::translation([5.0, 0.0, 0.0])],
        is_static: true,
        birth_substep: 1,
        retire_substep: u64::MAX,
        restitution: 0.5,
        friction: 0.0,
    };
    let scene_life = SweptSolidScene::build(&[parent, child_shard], 16).expect("life scene");

    with_cx(&gate, |cx| {
        let mut t0 = vec![TracerParticle {
            id: 7,
            position: [-0.5, 0.0, 0.0],
            velocity: [60.0, 0.0, 0.0],
            mass: 1.0,
            stokes_tau: 1.0e6,
            last_tick: 0,
        }];
        let mut t1 = t0.clone();

        let rep0 = scene_life
            .advance_tracers(&mut t0, &zero_field, &cfg, cx)
            .expect("substep 0");
        assert!(matches!(rep0.outcomes[0], TracerOutcome::Collided { .. }));

        let cfg1 = SweptTransportConfig { substep: 1, ..cfg };
        let rep1 = scene_life
            .advance_tracers(&mut t1, &zero_field, &cfg1, cx)
            .expect("substep 1");
        assert_eq!(rep1.outcomes[0], TracerOutcome::Free);
        assert!(t1[0].position[0] > 0.4);
    });
}

/// G2 + G3 + G4 + G5: 10,000 tracers deflected by a spinning paddle inside a
/// thin-walled duct + mass-conserving quartic density splat; `+1e7 m`
/// translation invariance; cancellation & budget refusals; zero-alloc asleep
/// compaction; bitwise equality across 1 vs 4 threads (`SerialRunner` vs `TilePool`).
#[test]
fn g2_g3_g4_g5_10k_tracers_splat_translation_invariance_cancellation_and_determinism() {
    let gate = CancelGate::new_clock_free();

    let paddle_knots = vec![
        RigidPose3::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0).unwrap(),
        RigidPose3::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.4 * PI).unwrap(),
    ];
    let duct_wall = SweptBodyInput {
        id: 1,
        geom: SweptGeom::OrientedBox {
            half_extents: [2.0, 0.02, 1.0],
        },
        knots: vec![RigidPose3::translation([0.0, 1.2, 0.0])],
        is_static: true,
        birth_substep: 0,
        retire_substep: u64::MAX,
        restitution: 0.3,
        friction: 0.1,
    };
    let paddle = SweptBodyInput {
        id: 2,
        geom: SweptGeom::OrientedBox {
            half_extents: [0.6, 0.04, 0.4],
        },
        knots: paddle_knots,
        is_static: false,
        birth_substep: 0,
        retire_substep: u64::MAX,
        restitution: 0.5,
        friction: 0.05,
    };
    let scene = SweptSolidScene::build(&[duct_wall.clone(), paddle.clone()], 16).expect("duct+paddle");

    let n_tracers = 10_000usize;
    let base_tracers: Vec<TracerParticle> = (0..n_tracers)
        .map(|i| {
            let ix = (i % 100) as f64 / 99.0;
            let iy = (i / 100) as f64 / 99.0;
            TracerParticle {
                id: i as u64,
                position: [-0.8 + 1.6 * ix, -0.5 + 1.5 * iy, 0.0],
                velocity: [2.5, 1.5, 0.0],
                mass: 1.0e-4,
                stokes_tau: 0.05,
                last_tick: if i % 500 == 499 { ASLEEP_TICK } else { 0 },
            }
        })
        .collect();

    let cfg = SweptTransportConfig {
        dt: 1.0 / 60.0,
        substep: 0,
        gravity_eff: [0.0, -9.81, 0.0],
        skin: 1.0e-5,
        max_tracers: 20_000,
        chunk_size: 256,
        num_threads: 1,
    };
    let cfg4 = SweptTransportConfig {
        num_threads: 4,
        ..cfg
    };
    let field = UniformVelocityField {
        velocity: [3.0, 0.2, 0.0],
    };

    // G2 + G5: 10,000 tracers bit-identical across 1 vs 4 threads,
    // plus exact mass-conserving quartic density splat!
    let mut t_serial = base_tracers.clone();
    let mut t_pool4 = base_tracers.clone();
    with_cx(&gate, |cx| {
        let rep_s = scene
            .advance_tracers(&mut t_serial, &field, &cfg, cx)
            .expect("serial 10k");
        let rep_p = scene
            .advance_tracers(&mut t_pool4, &field, &cfg4, cx)
            .expect("pool4 10k");
        assert!(rep_s.total_contacts > 100, "expected paddle+duct deflections, got {}", rep_s.total_contacts);
        assert_eq!(rep_s.state_digest, rep_p.state_digest);
        assert_eq!(t_serial, t_pool4);

        let mut splat_s = QuarticDensityGrid3::new(0.1, 200_000).unwrap();
        let mut splat_p = QuarticDensityGrid3::new(0.1, 200_000).unwrap();
        let expected_mass = splat_s.splat_tracers(&t_serial, cx).expect("splat serial");
        let _ = splat_p.splat_tracers(&t_pool4, cx).expect("splat pool4");
        assert_eq!(splat_s.digest(), splat_p.digest());
        let rel_mass_err = (splat_s.total_mass() - expected_mass).abs() / expected_mass;
        assert!(
            rel_mass_err < 1.0e-12,
            "quartic splat must conserve mass to <1e-12, got {rel_mass_err:e}"
        );
    });

    // Zero-alloc asleep compaction removes exact count of ASLEEP_TICK tracers.
    let mut compact_vec = t_serial.clone();
    let removed = compact_active_tracers(&mut compact_vec);
    assert_eq!(removed, n_tracers / 500);
    assert_eq!(compact_vec.len(), n_tracers - removed);

    // G3: Large translation invariance (+1e7 m shift leaves collision counts and
    // relative velocities invariant).
    let shift = [1.0e7, -2.0e7, 0.5e7];
    let mut shifted_wall = duct_wall;
    for k in &mut shifted_wall.knots {
        k.position[0] += shift[0];
        k.position[1] += shift[1];
        k.position[2] += shift[2];
    }
    let mut shifted_paddle = paddle;
    for k in &mut shifted_paddle.knots {
        k.position[0] += shift[0];
        k.position[1] += shift[1];
        k.position[2] += shift[2];
    }
    let scene_shifted = SweptSolidScene::build(&[shifted_wall, shifted_paddle], 16).unwrap();
    let mut t_orig: Vec<TracerParticle> = base_tracers[..64].to_vec();
    let mut t_shift: Vec<TracerParticle> = t_orig
        .iter()
        .map(|t| TracerParticle {
            position: [
                t.position[0] + shift[0],
                t.position[1] + shift[1],
                t.position[2] + shift[2],
            ],
            ..*t
        })
        .collect();
    with_cx(&gate, |cx| {
        let r0 = scene
            .advance_tracers(&mut t_orig, &field, &cfg, cx)
            .unwrap();
        let r1 = scene_shifted
            .advance_tracers(&mut t_shift, &field, &cfg, cx)
            .unwrap();
        assert_eq!(r0.total_contacts, r1.total_contacts);
        for (a, b) in t_orig.iter().zip(t_shift.iter()) {
            let dv = fs_math::det::sqrt(
                (a.velocity[0] - b.velocity[0]) * (a.velocity[0] - b.velocity[0])
                    + (a.velocity[1] - b.velocity[1]) * (a.velocity[1] - b.velocity[1])
                    + (a.velocity[2] - b.velocity[2]) * (a.velocity[2] - b.velocity[2]),
            );
            assert!(dv < 1.0e-5, "velocity drift under +1e7 m translation: {dv:e}");
        }
    });

    // G4: Pre-cancelled Cx and over-budget tracer/body counts refuse cleanly.
    let cancelled_gate = CancelGate::new_clock_free();
    cancelled_gate.request();
    let mut t_cancel = base_tracers[..16].to_vec();
    let before_cancel = t_cancel.clone();
    with_cx(&cancelled_gate, |cx| {
        assert_eq!(
            scene.advance_tracers(&mut t_cancel, &field, &cfg, cx),
            Err(SweptSolidError::Cancelled)
        );
    });
    assert_eq!(t_cancel, before_cancel);

    let tight_cfg = SweptTransportConfig {
        max_tracers: 8,
        ..cfg
    };
    with_cx(&gate, |cx| {
        assert!(matches!(
            scene.advance_tracers(&mut t_cancel, &field, &tight_cfg, cx),
            Err(SweptSolidError::BudgetExceeded {
                resource: "tracers",
                ..
            })
        ));
    });
}
