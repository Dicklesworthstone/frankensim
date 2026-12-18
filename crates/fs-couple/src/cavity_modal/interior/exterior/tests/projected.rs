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

#[test]
fn projected_transverse_modes_drive_the_full_pressure_and_radiation_solve() {
    let gas = gas();
    let scaled = |points: &[[f64; 3]]| {
        points
            .iter()
            .map(|p| [p[0] * LENGTH, p[1] * WIDTH, p[2] * WIDTH])
            .collect::<Vec<_>>()
    };
    let (coarse, coarse_points) = kuhn_cube(1);
    let coarse_points = scaled(&coarse_points);
    let fe = HelmholtzFe::new(&coarse, &coarse_points, 2, medium(&gas)).unwrap();
    let (fine, fine_points) = kuhn_cube(2);
    let fine_points = scaled(&fine_points);
    let exterior_fe = HelmholtzFe::new(&fine, &fine_points, 1, medium(&gas)).unwrap();
    let exterior = surface(&exterior_fe);
    let panels: Vec<_> = exterior
        .triangles()
        .unwrap()
        .iter()
        .enumerate()
        .filter_map(|(i, tri)| tri.iter().all(|p| p[0] == LENGTH).then_some(i))
        .collect();
    assert_eq!(panels.len(), 8);
    let left = patch(&fe, 0, 0.0);
    let right = patch(&fe, 0, LENGTH);
    let feed = BoundaryMode {
        traces: left
            .iter()
            .map(|&face| {
                let values = face.map(|id| 0.35 + 1.3 * fe.positions()[id as usize][1] / WIDTH);
                (face, values)
            })
            .collect(),
    };
    let mut ports = [feed, BoundaryMode::uniform(&right)];
    let charts = [ApertureChart {
        reference_point: [LENGTH, WIDTH * 0.5, WIDTH * 0.5],
        outward: [1.0, 0.0, 0.0],
        exterior_panels: &panels,
    }];
    let gate = CancelGate::new_clock_free();
    let projection = OpeningProjection {
        charts: &charts,
        maximum_surface_gap_m: 0.0,
        maximum_triangle_pairs: 135,
    };
    let bind = |ports: &[BoundaryMode], projection| {
        SparseRadiatingInterior::new_projected_transverse(
            &fe,
            ports,
            &[1],
            &exterior,
            &gas,
            None,
            budget(),
            sparse_limits(),
            projection,
            &gate,
        )
    };
    let model = bind(&ports, projection).unwrap();
    assert_eq!(model.driven_modes(), &[0]);
    assert_eq!(model.radiating_modes(), &[1, 2, 3]);
    let area = model.interior().port_areas_m2()[1];
    let factor = 12.0_f64.sqrt() / WIDTH;
    for (panel, triangle) in exterior.triangles().unwrap().iter().enumerate() {
        let active = panels.contains(&panel);
        let mean = |axis| triangle.iter().map(|p| p[axis]).sum::<f64>() / 3.0;
        let [u, v] = if active {
            [
                factor * (WIDTH * 0.5 - mean(2)),
                factor * (mean(1) - WIDTH * 0.5),
            ]
        } else {
            [0.0; 2]
        };
        let constant = if active { 1.0 } else { 0.0 };
        for (aperture, expected) in model.apertures().iter().zip([constant, u, v]) {
            assert!((aperture.shape[panel] - expected).abs() < 1e-13);
        }
    }
    let r = gas.density * gas.sound_speed / area;
    let load = model.prepare_exterior(FREQUENCY, &route(), &gate).unwrap();
    assert_eq!(load.source().apertures, 3);
    for gain in &load.source().volume_gains[1..] {
        assert!(gain.abs() < 1e-13 * area);
    }
    let row = &load.source().rows[0];
    assert!(row.reciprocity_defect < 1e-12 && row.passivity_margin >= -1e-12);
    let solve = |refs: &[f64]| {
        model
            .prepare_retained_exterior(&load, refs, &gate)
            .unwrap()
            .response(&[C64::new(1e-6, -0.3e-6)], &gate)
            .unwrap()
    };
    let response = solve(&[r; 4]);
    let rescaled = solve(&[0.7 * r, 1.3 * r, 1.5 * r, 0.85 * r]);
    assert_eq!(response.interior.amplitudes.len(), fe.ndof());
    assert!(
        response.outward_flow_m3_s[1..]
            .iter()
            .any(|q| q.abs() > 1e-10)
    );
    for run in [&response, &rescaled] {
        assert!(run.port_relative_residual < 1e-10);
        assert!(run.radiation_power_w > 0.0);
        assert!(run.power_balance_residual_w.abs() < 1e-8 * run.source_power_w);
    }
    let amplitude_scale = response
        .interior
        .amplitudes
        .iter()
        .map(|&[re, im]| C64::new(re, im).abs())
        .fold(0.0, f64::max);
    for (a, b) in response
        .interior
        .amplitudes
        .iter()
        .zip(&rescaled.interior.amplitudes)
    {
        assert!(C64::new(a[0] - b[0], a[1] - b[1]).abs() < 1e-10 * amplitude_scale);
    }
    let velocity = response
        .outward_flow_m3_s
        .iter()
        .zip(&model.interior().port_areas_m2()[1..])
        .map(|(&q, &a)| q.scale(a.recip()))
        .collect::<Vec<_>>();
    let mut power = 0.0;
    for (i, &v) in velocity.iter().enumerate() {
        for (j, &u) in velocity.iter().enumerate() {
            power += (v.conj() * row.impedance[3 * i + j].conj() * u).re * 0.5;
        }
    }
    assert!((power - response.radiation_power_w).abs() < 1e-12 * power);

    assert!(matches!(
        bind(
            &ports,
            OpeningProjection {
                maximum_triangle_pairs: 134,
                ..projection
            }
        ),
        Err(RadiationError::Invalid(_))
    ));
    ports[1] = signed(&fe, &right);
    assert!(matches!(
        bind(&ports, projection),
        Err(RadiationError::Invalid(
            "transverse modes require a positive constant trace on each opening facet"
        ))
    ));
    gate.request();
    assert!(matches!(
        bind(&ports, projection),
        Err(RadiationError::Cancelled)
    ));
}
