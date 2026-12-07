//! Gauntlet G0/G1/G3 integration tests for contact tangential/spin surface
//! velocities (`surfacevel[3]` and 6D per-geom `(linear_local, angular_local)`)
//! across `fs-contact::frictional_multicontact::surfacevel` and
//! `fs-contact::sustained::solve`.

use fs_contact::frictional_multicontact::surfacevel::{
    FrictionalSurfaceContact, GeomSurfaceVelocity, relative_contact_surface_velocity,
    solve_surface_frictional_contact_islands, solve_surface_frictional_contacts,
    solve_surface_frictional_contacts_in_workspace,
};
use fs_contact::frictional_multicontact::{
    FrictionalContact, FrictionalContactConfig, FrictionalContactDeterminacy,
    FrictionalContactError, FrictionalContactWorkspace, IslandInertia, NormalVelocityLaw,
    solve_frictional_contacts,
};
use fs_contact::sustained::solve::{
    SolveControls, SolveError, SustainedSolveWorkspace, linearize_surface, solve, solve_surface,
    solve_surface_in_workspace, surface_step_energy,
};
use fs_contact::sustained::{ContactLawError, ContactPoint, NaturalMapScales};

const G: f64 = 9.80665;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn tight_config() -> FrictionalContactConfig {
    let mut cfg = FrictionalContactConfig::default();
    cfg.velocity_tolerance = 1e-13;
    cfg.impulse_tolerance = 1e-13;
    cfg.complementarity_tolerance = 1e-13;
    cfg.energy_tolerance = 1e-13;
    cfg.newton.absolute_tolerance = 1e-14;
    cfg.newton.relative_tolerance = 0.0;
    cfg
}

fn single_body_delassus(mass: f64) -> [f64; 9] {
    let inv_m = 1.0 / mass;
    [inv_m, 0.0, 0.0, 0.0, inv_m, 0.0, 0.0, 0.0, inv_m]
}

fn cuboid_four_corner_delassus(mass: f64, inertia: [f64; 3], corners: [[f64; 3]; 4]) -> Vec<f64> {
    // Frame per contact: [n = +z, t1 = +x, t2 = +y].
    let axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let inv_m = 1.0 / mass;
    let inv_i = [1.0 / inertia[0], 1.0 / inertia[1], 1.0 / inertia[2]];
    let cross = |r: [f64; 3], a: [f64; 3]| -> [f64; 3] {
        [
            r[1] * a[2] - r[2] * a[1],
            r[2] * a[0] - r[0] * a[2],
            r[0] * a[1] - r[1] * a[0],
        ]
    };
    let d = 12;
    let mut w = vec![0.0; d * d];
    for ci in 0..4 {
        for ai in 0..3 {
            let ri = cross(corners[ci], axes[ai]);
            for cj in 0..4 {
                for aj in 0..3 {
                    let rj = cross(corners[cj], axes[aj]);
                    let lin = inv_m
                        * (axes[ai][0] * axes[aj][0]
                            + axes[ai][1] * axes[aj][1]
                            + axes[ai][2] * axes[aj][2]);
                    let ang = inv_i[0] * ri[0] * rj[0]
                        + inv_i[1] * ri[1] * rj[1]
                        + inv_i[2] * ri[2] * rj[2];
                    w[(3 * ci + ai) * d + (3 * cj + aj)] = lin + ang;
                }
            }
        }
    }
    w
}

#[test]
fn default_zero_surface_velocity_is_bit_identical() {
    let base = vec![
        FrictionalContact {
            id: 1,
            gap: 0.0,
            activation_tolerance: 1e-8,
            relative_velocity: [-2.0, 0.7, -0.3],
            friction_coefficient: 0.35,
            normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
        },
        FrictionalContact {
            id: 2,
            gap: 0.0,
            activation_tolerance: 1e-8,
            relative_velocity: [-1.2, -0.4, 0.9],
            friction_coefficient: 0.25,
            normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.1 },
        },
    ];
    let mut w = vec![0.0; 36];
    for i in 0..6 {
        w[i * 6 + i] = 1.0 + 0.1 * i as f64;
    }
    w[0 * 6 + 3] = 0.15;
    w[3 * 6 + 0] = 0.15;
    w[1 * 6 + 4] = 0.08;
    w[4 * 6 + 1] = 0.08;

    let cfg = FrictionalContactConfig::default();
    let wrapped: Vec<FrictionalSurfaceContact> = base.iter().copied().map(Into::into).collect();
    let r_base = solve_frictional_contacts(&base, &w, cfg, || false).unwrap();
    let r_surf = solve_surface_frictional_contacts(&wrapped, &w, cfg, || false).unwrap();

    assert_eq!(r_base.impulses.len(), r_surf.impulses.len());
    for i in 0..2 {
        for a in 0..3 {
            assert_eq!(
                r_base.impulses[i][a].to_bits(),
                r_surf.impulses[i][a].to_bits()
            );
            assert_eq!(
                r_base.relative_velocities_after[i][a].to_bits(),
                r_surf.relative_velocities_after[i][a].to_bits()
            );
        }
    }
    assert_eq!(
        r_base.relative_work.to_bits(),
        r_surf.relative_work.to_bits()
    );
    assert_eq!(
        r_base.dissipated_energy.to_bits(),
        r_surf.dissipated_energy.to_bits()
    );
    assert_eq!(r_surf.surface_drive_work_j, 0.0);
    assert_eq!(
        r_surf.body_relative_work_j.to_bits(),
        r_surf.relative_work.to_bits()
    );
    assert_close(
        r_surf.surface_energy_receipt().energy_residual_j,
        0.0,
        1e-14,
        "zero surfacevel receipt",
    );

    // Nonzero omega_spin with zero translational components keeps 3-row Coulomb
    // solution identical while validating omega_spin finite.
    let spin_only: Vec<FrictionalSurfaceContact> = base
        .iter()
        .copied()
        .map(|c| FrictionalSurfaceContact::with_surface_velocity(c, [0.0, 0.0, 4.25]))
        .collect();
    let r_spin = solve_surface_frictional_contacts(&spin_only, &w, cfg, || false).unwrap();
    assert_eq!(r_base.impulses, r_spin.impulses);
    assert_eq!(r_spin.surface_drive_work_j, 0.0);

    // Sustained zero surface velocity matches solve() bit-for-bit.
    let mu = [0.4];
    let scales = [NaturalMapScales {
        normal_n_per_m: 100.0,
        tangent_n_per_m: 100.0,
    }];
    let init = [[10.0, 0.0, 0.0]];
    let controls = SolveControls::default();
    let mut resp_a = |f: &[[f64; 3]], _: &mut dyn FnMut() -> bool| -> Result<Vec<[f64; 3]>, ()> {
        Ok(vec![[
            0.01 * (f[0][0] - 9.8),
            0.02 + 0.01 * f[0][1],
            0.01 * f[0][2],
        ]])
    };
    let mut resp_b = |f: &[[f64; 3]], _: &mut dyn FnMut() -> bool| -> Result<Vec<[f64; 3]>, ()> {
        Ok(vec![[
            0.01 * (f[0][0] - 9.8),
            0.02 + 0.01 * f[0][1],
            0.01 * f[0][2],
        ]])
    };
    let s_base = solve(&mu, &scales, &init, controls, &mut resp_a, &mut || false).unwrap();
    let s_surf = solve_surface(
        &mu,
        &scales,
        &[[0.0; 3]],
        0.01,
        &init,
        controls,
        &mut resp_b,
        &mut || false,
    )
    .unwrap();
    for a in 0..3 {
        assert_eq!(
            s_base.forces_n[0][a].to_bits(),
            s_surf.forces_n[0][a].to_bits()
        );
        assert_eq!(
            s_base.paths_m[0][a].to_bits(),
            s_surf.paths_m[0][a].to_bits()
        );
    }
    assert_eq!(s_surf.surface_drive_work_j, 0.0);
}

#[test]
fn geom_surface_velocity_6d_roller_turntable_and_tread() {
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let frame = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

    // Powered cylindrical roller centered at [0, 0, -0.25], rotated +90 deg
    // around z so local +x maps to world +y, spinning at omega = 6 rad/s.
    let rot_z_90 = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let roller = GeomSurfaceVelocity::angular([6.0, 0.0, 0.0]);
    let sv_roller = relative_contact_surface_velocity(
        roller,
        [0.0, 0.0, -0.25],
        rot_z_90,
        GeomSurfaceVelocity::ZERO,
        [0.0, 0.0, 0.5],
        identity,
        [0.0, 0.0, 0.0],
        frame,
    )
    .unwrap();
    // omega_w = [0, 6, 0], arm = [0, 0, 0.25] => va = [+1.5, 0, 0], vb - va = [-1.5, 0, 0].
    assert_close(sv_roller[0], -1.5, 1e-15, "roller v_t1");
    assert_close(sv_roller[1], 0.0, 1e-15, "roller v_t2");
    assert_close(sv_roller[2], 0.0, 1e-15, "roller omega_spin");

    // Spinning turntable (geom_a) at origin, omega_a = [0, 0, 2], contact at [0.3, 0.4, 0].
    // Top geom_b has local linear [0.2, 0, 0] and spin [0, 0, 0.5].
    let turntable = GeomSurfaceVelocity::angular([0.0, 0.0, 2.0]);
    let top = GeomSurfaceVelocity {
        linear_local: [0.2, 0.0, 0.0],
        angular_local: [0.0, 0.0, 0.5],
    };
    let sv_table = relative_contact_surface_velocity(
        turntable,
        [0.0, 0.0, 0.0],
        identity,
        top,
        [0.3, 0.4, 0.2],
        identity,
        [0.3, 0.4, 0.0],
        frame,
    )
    .unwrap();
    // va = [0,0,2] x [0.3,0.4,0] = [-0.8, 0.6, 0]; vb - va = [1.0, -0.6, 0]; wb - wa = [0, 0, -1.5].
    assert_close(sv_table[0], 1.0, 1e-15, "turntable v_t1");
    assert_close(sv_table[1], -0.6, 1e-15, "turntable v_t2");
    assert_close(sv_table[2], -1.5, 1e-15, "turntable omega_spin");

    // Tracked tread on 20-deg ramp: geom_b rotated by -alpha around y so local +x is uphill.
    let alpha = 20.0_f64.to_radians();
    let (s, c) = alpha.sin_cos();
    let rot_ramp = [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]];
    let ramp_frame = [[-s, 0.0, c], [c, 0.0, s], [0.0, 1.0, 0.0]];
    let tread = GeomSurfaceVelocity::linear([-1.2, 0.0, 0.0]);
    let sv_tread = relative_contact_surface_velocity(
        GeomSurfaceVelocity::ZERO,
        [0.0; 3],
        identity,
        tread,
        [0.0; 3],
        rot_ramp,
        [0.0; 3],
        ramp_frame,
    )
    .unwrap();
    assert_close(sv_tread[0], -1.2, 1e-15, "tread v_t1");
    assert_close(sv_tread[1], 0.0, 1e-15, "tread v_t2");
    assert_close(sv_tread[2], 0.0, 1e-15, "tread omega_spin");
}

#[test]
fn conveyor_single_impulse_and_multistep_exact_energy_closure() {
    let m = 2.5;
    let mu = 0.4;
    let v_belt = 1.5;
    let w = single_body_delassus(m);
    let cfg = tight_config();

    // Single inelastic impulse strong enough to capture immediately (mu * p_n = 10 > m * v_belt = 3.75).
    let single = [FrictionalSurfaceContact::with_surface_velocity(
        FrictionalContact {
            id: 1,
            gap: 0.0,
            activation_tolerance: 1e-9,
            relative_velocity: [-10.0, 0.0, 0.0],
            friction_coefficient: mu,
            normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
        },
        [-v_belt, 0.0, 0.0],
    )];
    let res = solve_surface_frictional_contacts(&single, &w, cfg, || false).unwrap();
    assert_close(res.impulses[0][0], 25.0, 1e-12, "single p_n");
    assert_close(res.impulses[0][1], m * v_belt, 1e-12, "single p_t1");
    assert_close(
        res.relative_velocities_after[0][0],
        0.0,
        1e-12,
        "single v_n",
    );
    assert_close(
        res.relative_velocities_after[0][1],
        v_belt,
        1e-12,
        "single true body v_t1",
    );
    assert_close(
        res.surface_drive_work_j,
        m * v_belt * v_belt,
        1e-12,
        "single source_j == m v^2",
    );
    assert_close(
        -res.tangential_slip_work_j,
        0.5 * m * v_belt * v_belt,
        1e-12,
        "single tangential diss == 0.5 m v^2",
    );
    assert_close(
        -res.normal_relative_work_j,
        0.5 * m * 100.0,
        1e-12,
        "single normal diss",
    );
    assert_close(
        res.surface_energy_receipt().energy_residual_j,
        0.0,
        1e-12,
        "single energy residual",
    );

    // Multi-step capture: test both exact-divisor dt and non-commensurate dt.
    let t_stick = v_belt / (mu * G);
    let mut ws = FrictionalContactWorkspace::default();
    for (label, dt, steps) in [
        ("exact_divisor", t_stick / 50.0, 80usize),
        ("non_commensurate", 0.005, 110usize),
    ] {
        let mut v_box = 0.0_f64;
        let mut total_source = 0.0_f64;
        let mut total_tan_diss = 0.0_f64;
        for step in 1..=steps {
            let c = [FrictionalSurfaceContact::with_surface_velocity(
                FrictionalContact {
                    id: 1,
                    gap: 0.0,
                    activation_tolerance: 1e-9,
                    relative_velocity: [-G * dt, v_box, 0.0],
                    friction_coefficient: mu,
                    normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
                },
                [-v_belt, 0.0, 0.0],
            )];
            let r = solve_surface_frictional_contacts_in_workspace(&c, &w, cfg, &mut ws, || false)
                .unwrap();
            let receipt = r.surface_energy_receipt();
            assert_close(receipt.energy_residual_j, 0.0, 1e-12, label);
            let t = step as f64 * dt;
            let expected_v = (mu * G * t).min(v_belt);
            v_box = r.relative_velocities_after[0][1];
            assert_close(v_box, expected_v, 1e-12, label);
            total_source += r.surface_drive_work_j;
            total_tan_diss += (-r.tangential_slip_work_j).max(0.0);
        }
        let ke = 0.5 * m * v_box * v_box;
        assert_close(v_box, v_belt, 1e-12, label);
        assert_close(total_source, m * v_belt * v_belt, 1e-12, label);
        assert_close(ke, 0.5 * m * v_belt * v_belt, 1e-12, label);
        assert_close(total_tan_diss, 0.5 * m * v_belt * v_belt, 1e-12, label);
        assert_close(total_source - ke - total_tan_diss, 0.0, 1e-12, label);
    }
}

#[test]
fn psd_four_corner_uniform_belt_admitted_and_incompatible_belts_refused() {
    let corners = [
        [0.5, 0.5, -0.25],
        [0.5, -0.5, -0.25],
        [-0.5, 0.5, -0.25],
        [-0.5, -0.5, -0.25],
    ];
    let m = 2.0;
    let w = cuboid_four_corner_delassus(m, [0.5, 0.5, 0.8], corners);
    let mu = 0.4;
    let v_belt = 2.0;
    let cfg = tight_config();

    // Uniform conveyor belt: free_slip lies in range(W), coherent sliding on all 4 corners.
    let uniform: Vec<FrictionalSurfaceContact> = (0..4)
        .map(|i| {
            FrictionalSurfaceContact::with_surface_velocity(
                FrictionalContact {
                    id: i as u64 + 1,
                    gap: 0.0,
                    activation_tolerance: 1e-9,
                    relative_velocity: [-1.0, 0.0, 0.0],
                    friction_coefficient: mu,
                    normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
                },
                [-v_belt, 0.0, 0.0],
            )
        })
        .collect();
    let res = solve_surface_frictional_contacts(&uniform, &w, cfg, || false).unwrap();
    assert!(matches!(
        res.determinacy,
        FrictionalContactDeterminacy::UniqueVelocity(_)
    ));
    // Total p_n = m * 1 = 2.0, total p_t1 = mu * 2.0 = 0.8 => uniform v_x = 0.4 m/s.
    for i in 0..4 {
        assert_close(res.relative_velocities_after[i][0], 0.0, 1e-11, "4c v_n");
        assert_close(res.relative_velocities_after[i][1], 0.4, 1e-11, "4c v_x");
        assert_close(res.relative_velocities_after[i][2], 0.0, 1e-11, "4c v_y");
    }
    assert_close(res.surface_drive_work_j, 0.8 * v_belt, 1e-12, "4c source_j");
    assert_close(
        res.surface_energy_receipt().energy_residual_j,
        0.0,
        1e-12,
        "4c energy residual",
    );

    // Pure sticking on a uniform belt with ULP-level translational + yaw noise
    // (regression for 4-corner cuboid step 41 after capture): `range_representative`
    // strips opposing nullspace shear and zero-shear sticking certifies `UniqueVelocity`.
    let omega_z = -2.6e-16;
    let sticking: Vec<FrictionalSurfaceContact> = corners
        .iter()
        .enumerate()
        .map(|(i, r)| {
            FrictionalSurfaceContact::with_surface_velocity(
                FrictionalContact {
                    id: i as u64 + 1,
                    gap: 0.0,
                    activation_tolerance: 1e-9,
                    relative_velocity: [-0.09375, 1.5 + 1.0e-15 - omega_z * r[1], omega_z * r[0]],
                    friction_coefficient: mu,
                    normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
                },
                [-1.5, 0.0, 0.0],
            )
        })
        .collect();
    let stick_res = solve_surface_frictional_contacts(&sticking, &w, cfg, || false).unwrap();
    assert!(matches!(
        stick_res.determinacy,
        FrictionalContactDeterminacy::UniqueVelocity(_)
    ));
    for i in 0..4 {
        assert_close(
            stick_res.relative_velocities_after[i][0],
            0.0,
            1e-12,
            "4c stick v_n",
        );
        assert_close(
            stick_res.relative_velocities_after[i][1],
            1.5,
            1e-12,
            "4c stick v_x",
        );
        assert_close(
            stick_res.relative_velocities_after[i][2],
            0.0,
            1e-12,
            "4c stick v_y",
        );
        assert!(
            stick_res.impulses[i][1].hypot(stick_res.impulses[i][2]) <= 1e-13,
            "4c stick shear should be stripped of nullspace self-stress: {:?}",
            stick_res.impulses[i]
        );
    }
    assert_close(
        stick_res.surface_energy_receipt().energy_residual_j,
        0.0,
        1e-12,
        "4c stick energy residual",
    );

    // Incompatible dual belts (same sliding sign so traction direction is coherent,
    // but front belt speed != back belt speed -> work depends on normal-load gauge!).
    let dual: Vec<FrictionalSurfaceContact> = (0..4)
        .map(|i| {
            let belt = if i < 2 { 2.5 } else { 1.0 };
            FrictionalSurfaceContact::with_surface_velocity(
                FrictionalContact {
                    id: i as u64 + 1,
                    gap: 0.0,
                    activation_tolerance: 1e-9,
                    relative_velocity: [-1.0, 0.0, 0.0],
                    friction_coefficient: mu,
                    normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
                },
                [-belt, 0.0, 0.0],
            )
        })
        .collect();
    let err = solve_surface_frictional_contacts(&dual, &w, cfg, || false).unwrap_err();
    assert!(
        matches!(err, FrictionalContactError::UnresolvedWork { .. }),
        "expected UnresolvedWork for incompatible dual belts, got {err:?}"
    );
}

#[test]
fn islands_mixed_surface_velocities_aggregate_exactly() {
    let mut w = vec![0.0; 36];
    for i in 0..3 {
        w[i * 6 + i] = 0.5; // island 0: m = 2.0 kg
        w[(3 + i) * 6 + (3 + i)] = 1.0; // island 1: m = 1.0 kg
    }
    let contacts = [
        FrictionalSurfaceContact::with_surface_velocity(
            FrictionalContact {
                id: 10,
                gap: 0.0,
                activation_tolerance: 1e-9,
                relative_velocity: [-5.0, 0.0, 0.0],
                friction_coefficient: 0.5,
                normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
            },
            [-1.5, 0.0, 0.0],
        ),
        FrictionalSurfaceContact::new(FrictionalContact {
            id: 20,
            gap: 0.0,
            activation_tolerance: 1e-9,
            relative_velocity: [-4.0, 1.0, 0.0],
            friction_coefficient: 0.5,
            normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
        }),
    ];
    let mut ws = FrictionalContactWorkspace::default();
    let out = solve_surface_frictional_contact_islands(
        &contacts,
        &w,
        tight_config(),
        IslandInertia::FromMobility,
        &mut ws,
        || false,
    )
    .unwrap();
    assert_eq!(out.islands.len(), 2);
    // Island 0: m=2, p_n=10, mu*p_n=5 >= 2*1.5=3 => sticks at v_x=1.5, source=4.5 J.
    assert_close(out.surface_drive_work_j, 4.5, 1e-12, "islands source_j");
    assert_close(out.islands[0].result.surface_drive_work_j, 4.5, 1e-12, "i0");
    assert_close(out.islands[1].result.surface_drive_work_j, 0.0, 1e-15, "i1");
    assert_close(
        out.surface_energy_receipt().energy_residual_j,
        0.0,
        1e-12,
        "islands receipt residual",
    );
}

#[test]
fn sustained_conveyor_capture_and_energy_closure() {
    let m = 2.5;
    let mu = 0.4;
    let v_belt = 1.5;
    let t_stick = v_belt / (mu * G);
    let h = t_stick / 50.0;
    let scales = [NaturalMapScales {
        normal_n_per_m: m / (0.5 * h * h),
        tangent_n_per_m: m / (0.5 * h * h),
    }];
    let mut controls = SolveControls::default();
    controls.force_residual_tolerance_n = 1e-11;
    controls.difference_step_n = 1e-5;
    controls.newton.absolute_tolerance = 1e-12;
    controls.newton.relative_tolerance = 0.0;

    let mut ws = SustainedSolveWorkspace::default();
    let mut v_box = 0.0_f64;
    let mut total_source = 0.0_f64;
    let mut total_stored = 0.0_f64;
    let mut total_diss = 0.0_f64;
    let mut guess = [[m * G, mu * m * G, 0.0]];

    for step in 1..=80 {
        let v0 = v_box;
        let mut resp = |f: &[[f64; 3]], _: &mut dyn FnMut() -> bool| -> Result<Vec<[f64; 3]>, ()> {
            let gap = 0.5 * (f[0][0] / m - G) * h * h;
            let sx = v0 * h + 0.5 * (f[0][1] / m) * h * h;
            let sy = 0.5 * (f[0][2] / m) * h * h;
            Ok(vec![[gap, sx, sy]])
        };
        let report = solve_surface_in_workspace(
            &[mu],
            &scales,
            &[[-v_belt, 0.0, 0.0]],
            h,
            &guess,
            controls,
            &mut ws,
            &mut resp,
            &mut || false,
        )
        .unwrap();
        let receipt =
            surface_step_energy(&report.forces_n, &report.paths_m, &[[-v_belt, 0.0, 0.0]], h)
                .unwrap();
        assert_close(
            receipt.source_j,
            report.surface_drive_work_j,
            1e-14,
            "sustained source matches report",
        );
        assert_close(receipt.energy_residual_j, 0.0, 1e-12, "sustained residual");
        v_box = v0 + (report.forces_n[0][1] / m) * h;
        let expected_v = (mu * G * (step as f64 * h)).min(v_belt);
        assert_close(v_box, expected_v, 1e-10, "sustained velocity");
        total_source += receipt.source_j;
        total_stored += receipt.stored_j;
        total_diss += receipt.dissipated_j;
        guess = [report.forces_n[0]];
    }
    assert_close(v_box, v_belt, 1e-11, "sustained stuck velocity");
    assert_close(total_source, m * v_belt * v_belt, 1e-10, "sustained source");
    assert_close(
        total_stored,
        0.5 * m * v_belt * v_belt,
        1e-10,
        "sustained stored == 0.5 m v^2",
    );
    assert_close(
        total_diss,
        0.5 * m * v_belt * v_belt,
        1e-10,
        "sustained diss == 0.5 m v^2",
    );
    assert_close(
        total_source - total_stored - total_diss,
        0.0,
        1e-12,
        "sustained total closure",
    );
}

#[test]
fn galilean_invariance_contact_space() {
    let m = 1.75;
    let w = single_body_delassus(m);
    let cfg = tight_config();
    let vx = 1.3;
    let vy = -0.8;

    let on_belt = [FrictionalSurfaceContact::with_surface_velocity(
        FrictionalContact {
            id: 1,
            gap: 0.0,
            activation_tolerance: 1e-9,
            relative_velocity: [-2.4, 0.0, 0.0],
            friction_coefficient: 0.35,
            normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
        },
        [-vx, -vy, 0.0],
    )];
    let on_floor = [FrictionalContact {
        id: 1,
        gap: 0.0,
        activation_tolerance: 1e-9,
        relative_velocity: [-2.4, -vx, -vy],
        friction_coefficient: 0.35,
        normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
    }];
    let rb = solve_surface_frictional_contacts(&on_belt, &w, cfg, || false).unwrap();
    let rf = solve_frictional_contacts(&on_floor, &w, cfg, || false).unwrap();

    for a in 0..3 {
        assert_close(rb.impulses[0][a], rf.impulses[0][a], 1e-13, "impulse");
    }
    assert_close(
        rb.relative_velocities_after[0][0],
        rf.relative_velocities_after[0][0],
        1e-13,
        "v_n",
    );
    assert_close(
        rb.relative_velocities_after[0][1],
        rf.relative_velocities_after[0][1] + vx,
        1e-13,
        "v_t1 shifted",
    );
    assert_close(
        rb.relative_velocities_after[0][2],
        rf.relative_velocities_after[0][2] + vy,
        1e-13,
        "v_t2 shifted",
    );
    assert_close(
        rb.dissipated_energy,
        rf.dissipated_energy,
        1e-13,
        "dissipation frame invariant",
    );
    assert_close(
        rb.relative_work,
        rf.relative_work,
        1e-13,
        "slip work frame invariant",
    );
}

#[test]
fn rejects_non_finite_surface_velocities_and_invalid_duration() {
    let w = single_body_delassus(1.0);
    let cfg = FrictionalContactConfig::default();
    let base = FrictionalContact {
        id: 1,
        gap: 0.0,
        activation_tolerance: 1e-8,
        relative_velocity: [-1.0, 0.0, 0.0],
        friction_coefficient: 0.4,
        normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
    };
    let scales = NaturalMapScales {
        normal_n_per_m: 10.0,
        tangent_n_per_m: 10.0,
    };
    let pt = ContactPoint {
        force_n: [1.0, 0.0, 0.0],
        gap_m: 0.0,
        slip_increment_m: [0.0, 0.0],
        friction_coefficient: 0.4,
    };
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut ws = FrictionalContactWorkspace::default();

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for slot in 0..3 {
            let mut sv = [0.0; 3];
            sv[slot] = bad;
            let c = [FrictionalSurfaceContact::with_surface_velocity(base, sv)];
            assert!(matches!(
                solve_surface_frictional_contacts(&c, &w, cfg, || false),
                Err(FrictionalContactError::Invalid(_))
            ));
            assert!(matches!(
                solve_surface_frictional_contact_islands(
                    &c,
                    &w,
                    cfg,
                    IslandInertia::Unscaled,
                    &mut ws,
                    || false
                ),
                Err(FrictionalContactError::Invalid(_))
            ));
            assert!(matches!(
                linearize_surface(pt, sv, 0.01, scales),
                Err(ContactLawError::Invalid(_))
            ));
            let mut resp =
                |_: &[[f64; 3]], _: &mut dyn FnMut() -> bool| -> Result<Vec<[f64; 3]>, ()> {
                    panic!("response must not run for invalid surface velocity");
                };
            assert!(matches!(
                solve_surface(
                    &[0.4],
                    &[scales],
                    &[sv],
                    0.01,
                    &[[1.0, 0.0, 0.0]],
                    SolveControls::default(),
                    &mut resp,
                    &mut || false
                ),
                Err(SolveError::Invalid(_))
            ));
            assert!(matches!(
                surface_step_energy(&[[1.0, 0.0, 0.0]], &[[0.0; 3]], &[sv], 0.01),
                Err(ContactLawError::Invalid(_))
            ));
            let mut lin = [0.0; 3];
            lin[slot] = bad;
            assert!(
                GeomSurfaceVelocity::linear(lin)
                    .world_velocity_at([0.0; 3], identity, [0.0; 3])
                    .is_none()
            );
            assert!(matches!(
                relative_contact_surface_velocity(
                    GeomSurfaceVelocity::angular(lin),
                    [0.0; 3],
                    identity,
                    GeomSurfaceVelocity::ZERO,
                    [0.0; 3],
                    identity,
                    [0.0; 3],
                    identity
                ),
                Err(FrictionalContactError::Invalid(_))
            ));
        }
    }

    for bad_dt in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            linearize_surface(pt, [0.0; 3], bad_dt, scales),
            Err(ContactLawError::Invalid(_))
        ));
        assert!(matches!(
            surface_step_energy(&[[1.0, 0.0, 0.0]], &[[0.0; 3]], &[[0.0; 3]], bad_dt),
            Err(ContactLawError::Invalid(_))
        ));
        let mut resp = |_: &[[f64; 3]], _: &mut dyn FnMut() -> bool| -> Result<Vec<[f64; 3]>, ()> {
            panic!("response must not run for invalid duration_s");
        };
        assert!(matches!(
            solve_surface(
                &[0.4],
                &[scales],
                &[[0.0; 3]],
                bad_dt,
                &[[1.0, 0.0, 0.0]],
                SolveControls::default(),
                &mut resp,
                &mut || false
            ),
            Err(SolveError::Invalid(_))
        ));
    }
}
