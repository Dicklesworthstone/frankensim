use super::*;

/// Flip the outlet diagonal and retain the same closed, oriented exterior.
fn opposite_diagonal(fe: &HelmholtzFe<'_>) -> (SpherePanels, [usize; 2]) {
    let original = surface(fe);
    let mut triangles = original.triangles().unwrap().to_vec();
    let panels: [usize; 2] = triangles
        .iter()
        .enumerate()
        .filter(|(_, tri)| tri.iter().all(|p| p[0] >= LENGTH))
        .map(|(i, _)| i)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let corner = |y: f64, z: f64| {
        *fe.positions()
            .iter()
            .find(|p| p[0] >= LENGTH && p[1] == y && p[2] == z)
            .unwrap()
    };
    let [a, b, c, d] = [
        corner(0.0, 0.0),
        corner(WIDTH, 0.0),
        corner(WIDTH, WIDTH),
        corner(0.0, WIDTH),
    ];
    let first = [[a, b, c], [a, c, d]];
    let second = [[a, b, d], [b, c, d]];
    let has_first = first.iter().all(|tri| {
        panels
            .iter()
            .any(|&i| triangle_key(triangles[i]) == triangle_key(*tri))
    });
    let opposite = if has_first { second } else { first };
    for (i, triangle) in panels.into_iter().zip(opposite) {
        assert!(
            panels
                .iter()
                .all(|&j| triangle_key(triangles[j]) != triangle_key(triangle))
        );
        triangles[i] = triangle;
    }
    (SpherePanels::from_triangles(triangles).unwrap(), panels)
}

#[test]
fn projected_planar_openings_integrate_signed_affine_flux_across_crossing_edges() {
    let gas = gas();
    let (mesh, points) = kuhn_cube(1);
    let points: Vec<_> = points
        .iter()
        .map(|p| [p[0] * LENGTH, p[1] * WIDTH, p[2] * WIDTH])
        .collect();
    let fe = HelmholtzFe::new(&mesh, &points, 1, medium(&gas)).unwrap();
    let (target, panels) = opposite_diagonal(&fe);
    let right = patch(&fe, 0, LENGTH);
    let ports = [
        BoundaryMode::uniform(&patch(&fe, 0, 0.0)),
        BoundaryMode::uniform(&right),
        signed(&fe, &right),
    ];
    let gate = CancelGate::new_clock_free();
    let charts = [ApertureChart {
        reference_point: [LENGTH, WIDTH * 0.5, WIDTH * 0.5],
        outward: [1.0, 0.0, 0.0],
        exterior_panels: &panels,
    }; 2];
    let initial = OpeningProjection {
        charts: &charts,
        maximum_surface_gap_m: 0.0,
        maximum_triangle_pairs: 12,
    };
    let bind = |projection| {
        SparseRadiatingInterior::new_projected(
            &fe,
            &ports,
            &[1, 2],
            &target,
            &gas,
            None,
            budget(),
            sparse_limits(),
            projection,
            &gate,
        )
    };
    assert!(
        SparseRadiatingInterior::new(
            &fe,
            &ports,
            &[1, 2],
            &target,
            &gas,
            None,
            budget(),
            sparse_limits(),
            &gate,
        )
        .is_err()
    );
    let model = bind(initial).unwrap();
    for (i, triangle) in target.triangles().unwrap().iter().enumerate() {
        let on_port = if panels.contains(&i) { 1.0 } else { 0.0 };
        let actual = model.apertures()[1].shape[i];
        let mean = triangle
            .iter()
            .map(|p| (2.0 * p[1] / WIDTH - 1.0) / 3.0)
            .sum::<f64>();
        assert!((model.apertures()[0].shape[i] - on_port).abs() < 1e-14);
        assert!((actual - on_port * mean).abs() < 1e-14);
    }
    let signed_flow: f64 = panels
        .iter()
        .map(|&i| model.apertures()[1].shape[i] * target.areas()[i])
        .sum();
    assert!(signed_flow.abs() < 1e-15 * WIDTH * WIDTH);
    assert!(
        bind(OpeningProjection {
            maximum_triangle_pairs: 11,
            ..initial
        })
        .is_err()
    );
    let missing = [ApertureChart {
        exterior_panels: &panels[..1],
        ..charts[0]
    }; 2];
    assert!(
        bind(OpeningProjection {
            charts: &missing,
            ..initial
        })
        .is_err()
    );
    let duplicate_panels = [panels[0]; 2];
    let duplicate = [ApertureChart {
        exterior_panels: &duplicate_panels,
        ..charts[0]
    }; 2];
    assert!(
        bind(OpeningProjection {
            charts: &duplicate,
            ..initial
        })
        .is_err()
    );
    let reversed = [ApertureChart {
        outward: [-1.0, 0.0, 0.0],
        ..charts[0]
    }; 2];
    assert!(
        bind(OpeningProjection {
            charts: &reversed,
            ..initial
        })
        .is_err()
    );
    gate.request();
    assert!(matches!(bind(initial), Err(RadiationError::Cancelled)));
}

#[test]
fn projected_bent_opening_preserves_flux_and_closes_the_original_pressure_field() {
    let gas = gas();
    let (mesh, points) = kuhn_cube(1);
    let points: Vec<_> = points
        .iter()
        .map(|p| {
            [
                p[0] * (LENGTH + 0.004 * p[1] * p[2]),
                p[1] * WIDTH,
                p[2] * WIDTH,
            ]
        })
        .collect();
    let fe = HelmholtzFe::new(&mesh, &points, 2, medium(&gas)).unwrap();
    let left = patch(&fe, 0, 0.0);
    let right: Vec<_> = fe
        .boundary_faces()
        .into_iter()
        .filter(|face| {
            face.iter()
                .all(|&v| fe.positions()[v as usize][0] >= LENGTH)
        })
        .collect();
    let ports = [
        BoundaryMode::uniform(&left),
        BoundaryMode::uniform(&right),
        signed(&fe, &right),
    ];
    let (target, panels) = opposite_diagonal(&fe);
    let charts = [ApertureChart {
        reference_point: [LENGTH, WIDTH * 0.5, WIDTH * 0.5],
        outward: [1.0, 0.0, 0.0],
        exterior_panels: &panels,
    }; 2];
    let gate = CancelGate::new_clock_free();
    let bind = |maximum_surface_gap_m| {
        SparseRadiatingInterior::new_projected(
            &fe,
            &ports,
            &[1, 2],
            &target,
            &gas,
            None,
            budget(),
            sparse_limits(),
            OpeningProjection {
                charts: &charts,
                maximum_surface_gap_m,
                maximum_triangle_pairs: 12,
            },
            &gate,
        )
    };
    assert!(matches!(
        bind(0.0019),
        Err(RadiationError::Invalid(
            "aperture chart sheets exceed the declared surface separation"
        ))
    ));
    let model = bind(0.0021).unwrap();
    let area = model.interior().port_areas_m2()[1];
    for &panel in &panels {
        let integrated = target.areas()[panel] * model.apertures()[0].shape[panel];
        assert!((integrated - 0.5 * area).abs() < 1e-13 * area);
    }
    let signed_source: f64 = ports[2]
        .traces
        .iter()
        .map(|&(face, v)| fe.boundary_geometry(face).unwrap().2 * v.iter().sum::<f64>() / 3.0)
        .sum();
    let signed_target: f64 = panels
        .iter()
        .map(|&i| target.areas()[i] * model.apertures()[1].shape[i])
        .sum();
    assert!((signed_target - signed_source).abs() < 1e-13 * area);

    let r = gas.density * gas.sound_speed / area;
    let prepared = model.prepare(FREQUENCY, &[r; 3], &route(), &gate).unwrap();
    let response = prepared
        .response(&[C64::new(1e-6, -0.3e-6)], &gate)
        .unwrap();
    assert_eq!(response.interior.amplitudes.len(), fe.ndof());
    assert!(response.radiation_power_w > 0.0);
    assert!(response.port_relative_residual < 1e-10);
    assert!(response.power_balance_residual_w.abs() < 1e-8 * response.source_power_w);
    assert!(prepared.source().rows[0].reciprocity_defect < 1e-12);
    assert!(prepared.source().rows[0].passivity_margin >= -1e-12);
    // Independently contract the BEM matrix in panel-normal velocity
    // coordinates using all signed modal excitations and their FE areas.
    let velocity = response
        .outward_flow_m3_s
        .iter()
        .zip(&model.interior().port_areas_m2()[1..])
        .map(|(&q, &area)| q.scale(1.0 / area))
        .collect::<Vec<_>>();
    let impedance = &prepared.source().rows[0].impedance;
    let expected = velocity
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            velocity
                .iter()
                .enumerate()
                .map(|(j, &u)| (v.conj() * impedance[2 * i + j].conj() * u).re)
                .sum::<f64>()
        })
        .sum::<f64>()
        * 0.5;
    assert!((response.radiation_power_w - expected).abs() < 1e-12 * expected);
}
