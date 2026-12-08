use super::*;
use fs_bem::helmholtz::aperture::Aperture;
use fs_feec::acoustics::helmholtz::heterogeneous::time::exact::ExactTimeLimits;

#[test]
fn independent_opening_meshes_close_signed_causal_force_and_work() {
    const SIDE: f64 = 0.03;
    let gas = gas();
    let gate = CancelGate::new_clock_free();
    let (mesh, points) = kuhn_cube(1);
    let points: Vec<_> = points.iter().map(|p| p.map(|x| SIDE * x)).collect();
    let fe = HelmholtzFe::new(&mesh, &points, 2, medium(gas)).unwrap();
    let (exterior_mesh, exterior_points) = kuhn_cube(2);
    let exterior_points: Vec<_> = exterior_points
        .iter()
        .map(|p| p.map(|x| SIDE * x))
        .collect();
    let exterior_fe = HelmholtzFe::new(&exterior_mesh, &exterior_points, 1, medium(gas)).unwrap();
    let surface = boundary_surface(&exterior_fe);
    let signed = |p: [f64; 3]| 2.0 * p[1] / SIDE - 1.0;
    let mode_at = |x| BoundaryMode {
        traces: fe
            .boundary_faces()
            .into_iter()
            .filter(|f| f.iter().all(|&v| points[v as usize][0] == x))
            .map(|f| (f, f.map(|v| signed(points[v as usize]))))
            .collect(),
    };
    let modes = [mode_at(SIDE), mode_at(0.0)];
    let triangles = surface.triangles().unwrap();
    let panels: Vec<_> = triangles
        .iter()
        .enumerate()
        .filter_map(|(i, triangle)| triangle.iter().all(|p| p[0] == 0.0).then_some(i))
        .collect();
    assert_eq!(modes[1].traces.len(), 2);
    assert_eq!(panels.len(), 8);
    let chart = ApertureChart {
        reference_point: [0.0, SIDE / 2.0, SIDE / 2.0],
        outward: [-1.0, 0.0, 0.0],
        exterior_panels: &panels,
    };
    let mut opts = options();
    opts.angular_step_rad_s = 125.0;
    opts.relative_tolerance = 1e-3;
    let fit_limits = load_limits(&opts);
    let dt = core::f64::consts::TAU / fit_limits.band_rad_s[1];
    let build = |chart| {
        BoundCausalRadiation::new_projected(
            &fe,
            &modes,
            &[1],
            &surface,
            &gas,
            4,
            spatial(),
            OpeningProjection {
                charts: &[chart],
                maximum_surface_gap_m: 0.0,
                maximum_triangle_pairs: 45,
            },
            &route(),
            opts.clone(),
            dt,
            fit_limits,
            &gate,
        )
    };
    assert!(matches!(
        build(ApertureChart {
            exterior_panels: &panels[..7],
            ..chart
        }),
        Err(CausalRadiationError::Geometry(RadiationError::Invalid(
            "aperture chart fails to cover an original interior face"
        )))
    ));
    let owner = build(chart).unwrap();
    assert_eq!(owner.exterior_ports(), &[1]);
    assert_eq!(owner.field().ndof(), fe.ndof());
    assert_eq!(owner.fit_rungs().len(), 3);
    assert!(owner.source().volume_gains[0].abs() < 1e-18);
    assert_eq!(owner.source().rows.len(), opts.samples);
    assert_eq!(owner.validation_source().rows.len(), opts.samples - 1);

    // The exact area mean of an affine function is its value at the centroid.
    // Construct the BEM shape directly on the refined mesh.
    let reference_shape = triangles
        .iter()
        .enumerate()
        .map(|(i, triangle)| {
            if panels.contains(&i) {
                triangle.map(signed).iter().sum::<f64>() / 3.0
            } else {
                0.0
            }
        })
        .collect();
    let row = &owner.source().rows[63];
    let reference = aperture_impedance(
        &surface,
        &[Aperture {
            shape: reference_shape,
            reference_point: chart.reference_point,
            normal: chart.outward,
        }],
        &[row.omega],
        Medium::from(&gas),
        &route(),
        &gate,
    )
    .unwrap();
    let matrix_error = relative_gap(&row.impedance, &reference.rows[0].impedance).unwrap();
    assert!(matrix_error < 1e-11);

    let feed_load = fe.boundary_linear_load(&modes[0].traces).unwrap();
    let opening_load = fe.boundary_linear_load(&modes[1].traces).unwrap();
    let limits = CausalTimeLimits {
        interior: ExactTimeLimits::default(),
        maximum_exterior_ports: 1,
        interface_relative_tolerance: 1e-8,
    };
    let prepare = || owner.prepare(&[], &[], &[], limits, &gate).unwrap();
    let mut time = prepare();
    let mut replay = prepare();
    assert_eq!(time.driven_ports(), &[0]);
    let mut maximum_work_defect = 0.0_f64;
    let mut maximum_interface_residual = 0.0_f64;
    let mut maximum_exterior_velocity = 0.0_f64;
    for (index, input) in [0.002, -0.001, 0.0, 0.0].into_iter().enumerate() {
        let before = time.state().pressure_potential_pa_s().to_vec();
        let mut polls = 0;
        let expected = replay
            .step(&[input], &[], &mut || {
                polls += 1;
                false
            })
            .unwrap();
        if index == 1 {
            // Cancel at the acceptance checkpoint after both pressure solves.
            let CausalExteriorLoad::Rational(load) = time.exterior() else {
                panic!("expected the original rational exterior load");
            };
            let pole_states = load.pole_states().to_vec();
            let mut calls = 0;
            assert!(polls > 1);
            assert!(matches!(
                time.step(&[input], &[], &mut || {
                    calls += 1;
                    calls == polls
                }),
                Err(CausalTimeError::Cancelled)
            ));
            assert_eq!(time.accepted_steps(), 1);
            assert_eq!(time.state().pressure_potential_pa_s(), before);
            let CausalExteriorLoad::Rational(load) = time.exterior() else {
                panic!("cancellation replaced the exterior load");
            };
            assert_eq!(load.pole_states(), pole_states);
        }
        let step = time.step(&[input], &[], &mut || false).unwrap();
        assert_eq!(step.exterior_mean_force_n, expected.exterior_mean_force_n);
        assert_eq!(time.state().pressure_pa(), replay.state().pressure_pa());
        let integrated_force = |load: &[f64]| {
            load.iter()
                .zip(&before)
                .zip(time.state().pressure_potential_pa_s())
                .map(|((&weight, &start), &end)| weight * (end - start))
                .sum::<f64>()
        };
        let opening_force = integrated_force(&opening_load);
        let outward = step.outward_velocity_m_s[0];
        let scale = step
            .work
            .source_work_j
            .abs()
            .max(step.work.delta_fluid_energy_j.abs())
            .max(step.work.exterior_exchange_work_j.abs())
            .max(1e-24);
        let force_scale = (opening_force / dt)
            .abs()
            .max(step.exterior_mean_force_n[0].abs())
            .max(1e-24);
        assert!((opening_force / dt - step.exterior_mean_force_n[0]).abs() < 2e-8 * force_scale);
        for residual in [
            outward * opening_force - step.work.exterior_exchange_work_j,
            input * integrated_force(&feed_load) - step.work.boundary_drive_work_j,
            step.work.balance_residual_j(),
        ] {
            maximum_work_defect = maximum_work_defect.max(residual.abs() / scale);
        }
        maximum_interface_residual =
            maximum_interface_residual.max(step.interface_relative_residual);
        maximum_exterior_velocity = maximum_exterior_velocity.max(outward.abs());
    }
    assert_eq!(time.accepted_steps(), 4);
    assert!(maximum_exterior_velocity > 1e-12);
    assert!(maximum_work_defect < 3e-8);
    assert!(maximum_interface_residual <= limits.interface_relative_tolerance);
    let fit_error = owner.fit_rungs()[2].validation_max_relative_error;
    println!(
        "projected causal aperture matrix_error={matrix_error:.3e} fit_error={fit_error:.3e} work_defect={maximum_work_defect:.3e} interface_residual={maximum_interface_residual:.3e} peak_velocity_m_s={maximum_exterior_velocity:.3e}"
    );
}
