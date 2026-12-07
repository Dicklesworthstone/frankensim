use super::*;
use fs_bem::helmholtz::aperture::multipole::{
    COMPACT_ERROR_LIMIT, Calibration, MomentDegree, PreparedApertureMultipoles,
};
use std::sync::Arc;

#[test]
fn qualified_compact_signed_load_closes_full_sparse_pressure() {
    let gas = gas();
    let (mesh, points) = kuhn_cube(1);
    let points: Vec<_> = points
        .iter()
        .map(|p| [p[0] * LENGTH, p[1] * WIDTH, p[2] * WIDTH])
        .collect();
    let fe = HelmholtzFe::new(&mesh, &points, 2, medium(&gas)).unwrap();
    let ports = [
        signed(&fe, &patch(&fe, 0, 0.0)),
        signed(&fe, &patch(&fe, 0, LENGTH)),
    ];
    let exterior = surface(&fe);
    let gate = CancelGate::new_clock_free();
    let model = SparseRadiatingInterior::new(
        &fe,
        &ports,
        &[1],
        &exterior,
        &gas,
        None,
        budget(),
        sparse_limits(),
        &gate,
    )
    .unwrap();
    let ApertureRoute::Galerkin { budget: galerkin } = route() else {
        unreachable!("compact test needs native Galerkin evidence");
    };
    let hz = 60.0;
    let omegas = [5.0, 10.0, hz].map(|frequency| core::f64::consts::TAU * frequency);
    let ambient = Medium::from(&gas);
    let witness = aperture_impedance(
        &exterior,
        model.apertures(),
        &omegas,
        ambient,
        &route(),
        &gate,
    )
    .unwrap();
    let compact = PreparedApertureMultipoles::prepare(
        &exterior,
        model.apertures(),
        ambient,
        &witness,
        Calibration {
            anchor_rows: [0, 1],
            angular_refinement: galerkin.angular_refinement,
            maximum_quadrature_pairs: 91,
        },
        &gate,
    )
    .unwrap()
    .qualify(
        &witness,
        &[2],
        MomentDegree::Octupole,
        COMPACT_ERROR_LIMIT,
        &gate,
    )
    .unwrap();

    let retained = model
        .prepare_exterior_with_multipoles(hz, &compact, galerkin, &gate)
        .unwrap();
    assert_eq!(retained.source().rows[0].route, "compact-L3");
    assert_eq!(
        retained.source().rows[0].omega.to_bits(),
        omegas[2].to_bits()
    );
    assert!(retained.source().volume_gains[0].abs() < 1e-12 * WIDTH * WIDTH);
    let references = [gas.density * gas.sound_speed / (WIDTH * WIDTH); 2];
    let coupled = model
        .prepare_with_exterior(&retained, &references, &gate)
        .unwrap();
    assert!(core::ptr::eq(coupled.source(), retained.source()));
    let original = model.prepare(hz, &references, &route(), &gate).unwrap();
    let accepted = coupled.reaction_impedance()[0];
    let expected = original.reaction_impedance()[0];
    assert!((accepted - expected).abs() < COMPACT_ERROR_LIMIT * expected.abs());
    let drive = [C64::new(1.0e-6, -0.4e-6)];
    let response = coupled.response(&drive, &gate).unwrap();
    let oracle = original.response(&drive, &gate).unwrap();
    assert_eq!(response.interior.amplitudes.len(), fe.ndof());
    assert_eq!(response.interior.inward_flow_m3_s.len(), 2);
    // Reactive work dominates these weakly radiating signed modes. Measure
    // absolute roundoff against apparent work for both lossless solves.
    for solved in [&response, &oracle] {
        let apparent_work = 0.5
            * solved
                .interior
                .pressure_pa
                .iter()
                .zip(&solved.interior.inward_flow_m3_s)
                .map(|(p, q)| p.abs() * q.abs())
                .sum::<f64>();
        assert!(solved.radiation_power_w > 0.0 && solved.source_power_w > 0.0);
        assert!(solved.power_balance_residual_w.abs() < 256.0 * f64::EPSILON * apparent_work);
    }
    for (&[ar, ai], &[br, bi]) in response
        .interior
        .amplitudes
        .iter()
        .zip(&oracle.interior.amplitudes)
    {
        let (actual, expected) = (C64::new(ar, ai), C64::new(br, bi));
        assert!((actual - expected).abs() < COMPACT_ERROR_LIMIT * expected.abs().max(1e-8));
    }

    let wall_faces = patch(&fe, 2, 0.0);
    let damped = SparseRadiatingInterior::new(
        &fe,
        &ports,
        &[1],
        &exterior,
        &gas,
        Some((
            &wall_faces,
            BoundaryLayerGeometry {
                minimum_curvature_radius_m: f64::INFINITY,
                minimum_half_gap_m: WIDTH / 2.0,
                maximum_layer_ratio: 0.05,
            },
        )),
        budget(),
        sparse_limits(),
        &gate,
    )
    .unwrap();
    let damped_coupled = damped
        .prepare_with_exterior(&retained, &references, &gate)
        .unwrap();
    assert!(core::ptr::eq(damped_coupled.source(), retained.source()));
    let damped_response = damped_coupled.response(&drive, &gate).unwrap();
    assert!(damped_response.boundary_layer_power.viscous_w > 0.0);
    assert!(damped_response.boundary_layer_power.thermal_w > 0.0);
    let damped_balance =
        damped_response.power_balance_residual_w.abs() / damped_response.source_power_w;
    assert!(damped_balance < 2e-8);
    println!(
        "signed-port radiation [W] compact={:.12e} Galerkin={:.12e} damped_power_residual={damped_balance:.12e}",
        response.radiation_power_w, oracle.radiation_power_w,
    );

    let off_grid = hz + 1.0;
    let fallback = model
        .prepare_exterior_with_multipoles(off_grid, &compact, galerkin, &gate)
        .unwrap();
    let direct = model.prepare_exterior(off_grid, &route(), &gate).unwrap();
    assert_eq!(fallback.source().rows[0].route, "galerkin");
    assert_eq!(fallback.source().declaration, direct.source().declaration);
    assert_eq!(
        fallback.source().rows[0].impedance,
        direct.source().rows[0].impedance
    );

    let witness = Arc::new(witness);
    let replay = model
        .bind_galerkin_exterior(
            &[5.0, hz],
            Arc::clone(&witness),
            galerkin.angular_refinement,
            &gate,
        )
        .unwrap();
    assert_eq!(replay.len(), 2);
    assert!(core::ptr::eq(replay[0].source(), witness.as_ref()));
    assert!(core::ptr::eq(replay[0].source_row(), &witness.rows[0]));
    assert!(core::ptr::eq(replay[1].source(), witness.as_ref()));
    assert!(core::ptr::eq(replay[1].source_row(), &witness.rows[2]));
    let cached = model
        .prepare_with_exterior(&replay[1], &references, &gate)
        .unwrap()
        .response(&drive, &gate)
        .unwrap();
    assert_eq!(cached.interior.amplitudes, oracle.interior.amplitudes);
    assert_eq!(cached.interior.pressure_pa, oracle.interior.pressure_pa);
    assert_eq!(
        cached.radiation_power_w.to_bits(),
        oracle.radiation_power_w.to_bits()
    );
    assert_eq!(
        cached.power_balance_residual_w.to_bits(),
        oracle.power_balance_residual_w.to_bits()
    );

    let mut corrupt = (*witness).clone();
    corrupt.rows[2].impedance[0] = C64::new(-1.0, 0.0);
    for (frequencies, bank, refinement) in [
        (&[hz][..], Arc::new(corrupt), galerkin.angular_refinement),
        (
            &[hz][..],
            Arc::clone(&witness),
            galerkin.angular_refinement + 1,
        ),
        (
            &[off_grid][..],
            Arc::clone(&witness),
            galerkin.angular_refinement,
        ),
        (
            &[hz, hz][..],
            Arc::clone(&witness),
            galerkin.angular_refinement,
        ),
    ] {
        assert!(
            model
                .bind_galerkin_exterior(frequencies, bank, refinement, &gate)
                .is_err()
        );
    }
    gate.request();
    assert!(matches!(
        model.bind_galerkin_exterior(&[hz], witness, galerkin.angular_refinement, &gate),
        Err(RadiationError::Cancelled)
    ));
    assert!(matches!(
        model.prepare_exterior_with_multipoles(hz, &compact, galerkin, &gate),
        Err(RadiationError::Cancelled)
    ));
}
