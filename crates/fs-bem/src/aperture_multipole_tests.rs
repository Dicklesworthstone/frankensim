use super::*;
use fs_duct::network::CoupledTermination;

fn budget() -> Budget {
    Budget {
        maximum_unknowns: 128,
        maximum_cache_bytes: 16 << 20,
        maximum_work: 40_000_000,
        angular_refinement: 0,
    }
}

fn calibration() -> Calibration {
    Calibration {
        anchor_rows: [0, 1],
        angular_refinement: 0,
        maximum_quadrature_pairs: 91,
    }
}

fn two_port_fixture() -> (SpherePanels, Vec<Aperture>) {
    let surface = SpherePanels::icosphere(0.02, 0).unwrap();
    let apertures = [-1.0, 1.0]
        .map(|side| {
            let (index, &center) = surface
                .centroids()
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| (side * a[0]).total_cmp(&(side * b[0])))
                .unwrap();
            let mut shape = vec![0.0; surface.areas().len()];
            shape[index] = 1.0;
            Aperture {
                shape,
                reference_point: center,
                normal: surface.normals()[index],
            }
        })
        .to_vec();
    (surface, apertures)
}

fn reference(
    surface: &SpherePanels,
    apertures: &[Aperture],
    omegas: &[f64],
    medium: Medium,
    gate: &CancelGate,
) -> ApertureImpedance {
    aperture_impedance(
        surface,
        apertures,
        omegas,
        medium,
        &ApertureRoute::Galerkin { budget: budget() },
        gate,
    )
    .unwrap()
}

#[test]
fn signed_panel_moments_and_radial_derivatives_match_independent_integrals() {
    let gate = CancelGate::new_clock_free();
    let aperture = Aperture {
        shape: vec![-2.0],
        reference_point: [0.0; 3],
        normal: [0.0, 0.0, 1.0],
    };
    let triangles = [[[0.0; 3], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]]];
    let (port, samples) = sample_port(&aperture, &triangles, &[3.0], -6.0, &gate).unwrap();
    let u = [1.0, 0.0, 0.0];
    assert_eq!(port.moments.flow, -6.0);
    // Uniform x/2 on a triangle has density 2(1-x/2) in the scaled coordinate.
    for (observed, expected) in [
        (dot(port.moments.first, u), -4.0),
        (dot(u, port.moments.second_along(u)), -4.0),
        (port.moments.third_along(u), -4.8),
        (port.radius, 3.0),
    ] {
        assert!(
            (observed - expected).abs() < 1e-13,
            "{observed} vs {expected}"
        );
    }
    let radial = radial_moments(&samples, &samples, [0.0; 3], true, &gate).unwrap();
    let k = 0.017;
    let mut direct = 0.0;
    for a in &samples {
        for b in &samples {
            let distance = norm(sub(a.offset, b.offset));
            if distance > 0.0 {
                direct -=
                    a.weight * b.weight * 2.0 * det::sin(0.5 * k * distance).powi(2) / distance;
            }
        }
    }
    assert!((distributed_regular(radial, k) - direct).abs() < 1e-12);

    let t = 0.86;
    let (sin, cos) = det::sin_cos(t);
    let closed_form = [
        cos - 1.0,
        1.0 - cos - t * sin,
        2.0 * (cos - 1.0 + t * sin) - t * t * cos,
        6.0 * (1.0 - cos - t * sin) + 3.0 * t * t * cos + t * t * t * sin,
    ];
    for (observed, expected) in regular_derivatives(t).into_iter().zip(closed_form) {
        assert!((observed - expected).abs() < 2e-15);
    }
    // Angular Gram directions integrate the outgoing spherical average.
    let sinc = angular_rule()
        .iter()
        .map(|(direction, weight)| weight * det::cos(t * dot([0.6, 0.0, 0.8], *direction)))
        .sum::<f64>();
    assert!((sinc - sin / t).abs() < 2e-14);
}

#[test]
fn held_out_load_dispatches_exact_nodes_and_preserves_galerkin_fallback() {
    let gate = CancelGate::new_clock_free();
    let (surface, apertures) = two_port_fixture();
    let medium = Medium::air();
    let omegas = [5.0, 10.0, 35.0, 60.0].map(|hz| hz * TAU);
    let witness = reference(&surface, &apertures, &omegas, medium, &gate);
    let prepared = PreparedApertureMultipoles::prepare(
        &surface,
        &apertures,
        medium,
        &witness,
        calibration(),
        &gate,
    )
    .unwrap();
    assert_eq!(prepared.quadrature_pairs(), 91);
    let candidate = prepared
        .estimate(omegas[2], MomentDegree::Octupole, &gate)
        .unwrap();
    assert_eq!(candidate.reciprocity_defect, 0.0);
    assert!(candidate.passivity_margin >= POWER_FLOOR);
    let compact = prepared
        .qualify(
            &witness,
            &[2, 3],
            MomentDegree::Octupole,
            COMPACT_ERROR_LIMIT,
            &gate,
        )
        .unwrap();
    assert!(
        compact
            .samples()
            .iter()
            .all(|sample| sample.relative_error < COMPACT_ERROR_LIMIT)
    );
    let baked = compact
        .bake_or_galerkin(&surface, &apertures, &omegas[2..], medium, budget(), &gate)
        .unwrap();
    assert_eq!(baked.rows[0].route, "compact-L3");
    assert_eq!(baked.rows[0].impedance, candidate.impedance);
    assert_eq!(baked.volume_gains, witness.volume_gains);
    assert_ne!(baked.declaration, witness.declaration);
    CoupledTermination {
        omega: omegas[2],
        labels: vec!["left".into(), "right".into()],
        z: baked.acoustic(0).unwrap(),
        source_id: format!("exterior:{:016x}", baked.declaration),
    }
    .validate()
    .unwrap();

    // Include a point one ULP from the admitted first frequency. The original
    // Galerkin owner handles the complete request, including the qualified row.
    let between = [f64::from_bits(omegas[2].to_bits() + 1), omegas[3]];
    let fallback = compact
        .bake_or_galerkin(&surface, &apertures, &between, medium, budget(), &gate)
        .unwrap();
    let direct = reference(&surface, &apertures, &between, medium, &gate);
    assert_eq!(fallback.declaration, direct.declaration);
    for (actual, expected) in fallback.rows.iter().zip(direct.rows) {
        assert_eq!(actual.route, "galerkin");
        assert_eq!(actual.impedance, expected.impedance);
    }

    let mut swapped = apertures.clone();
    swapped.reverse();
    let fallback = compact
        .bake_or_galerkin(&surface, &swapped, &omegas[2..], medium, budget(), &gate)
        .unwrap();
    assert_eq!(fallback.rows[0].route, "galerkin");
    let direct = reference(&surface, &swapped, &omegas[2..], medium, &gate);
    assert_eq!(fallback.declaration, direct.declaration);
    assert_eq!(fallback.rows[0].impedance, direct.rows[0].impedance);
}

#[test]
fn preparation_and_qualification_reject_unbound_or_invalid_evidence() {
    let gate = CancelGate::new_clock_free();
    let (surface, apertures) = two_port_fixture();
    let medium = Medium::air();
    let omegas = [5.0, 10.0, 35.0].map(|hz| hz * TAU);
    let witness = reference(&surface, &apertures, &omegas, medium, &gate);
    let prepare = |reference: &ApertureImpedance| {
        PreparedApertureMultipoles::prepare(
            &surface,
            &apertures,
            medium,
            reference,
            calibration(),
            &gate,
        )
    };
    let mut edited = witness.clone();
    edited.rows[0].impedance[0].im = f64::NAN;
    assert!(prepare(&edited).is_err());
    let mut swapped = apertures.clone();
    swapped.reverse();
    assert!(
        PreparedApertureMultipoles::prepare(
            &surface,
            &swapped,
            medium,
            &witness,
            calibration(),
            &gate,
        )
        .is_err()
    );
    let wrong_medium = Medium {
        density: medium.density * 2.0,
        ..medium
    };
    assert!(
        PreparedApertureMultipoles::prepare(
            &surface,
            &apertures,
            wrong_medium,
            &witness,
            calibration(),
            &gate,
        )
        .is_err()
    );
    let wrong_geometry = SpherePanels::icosphere(0.021, 0).unwrap();
    assert!(
        PreparedApertureMultipoles::prepare(
            &wrong_geometry,
            &apertures,
            medium,
            &witness,
            calibration(),
            &gate,
        )
        .is_err()
    );
    for settings in [
        Calibration {
            maximum_quadrature_pairs: 90,
            ..calibration()
        },
        Calibration {
            anchor_rows: [1, 1],
            ..calibration()
        },
        Calibration {
            anchor_rows: [0, 5],
            ..calibration()
        },
        Calibration {
            angular_refinement: 1,
            ..calibration()
        },
    ] {
        assert!(
            PreparedApertureMultipoles::prepare(
                &surface, &apertures, medium, &witness, settings, &gate,
            )
            .is_err()
        );
    }
    edited = witness.clone();
    edited.rows[2].impedance[0].im *= 2.0;
    assert!(
        prepare(&witness)
            .unwrap()
            .qualify(
                &edited,
                &[2],
                MomentDegree::Octupole,
                COMPACT_ERROR_LIMIT,
                &gate,
            )
            .is_err()
    );
    assert!(
        prepare(&edited)
            .unwrap()
            .qualify(
                &edited,
                &[2],
                MomentDegree::Octupole,
                COMPACT_ERROR_LIMIT,
                &gate,
            )
            .is_err()
    );
    for rows in [&[0][..], &[2, 2], &[3]] {
        assert!(
            prepare(&witness)
                .unwrap()
                .qualify(
                    &witness,
                    rows,
                    MomentDegree::Octupole,
                    COMPACT_ERROR_LIMIT,
                    &gate,
                )
                .is_err()
        );
    }
    let prepared = prepare(&witness).unwrap();
    assert!(
        prepared
            .estimate(TAU * 50_000.0, MomentDegree::Octupole, &gate)
            .is_err()
    );
    gate.request();
    assert!(matches!(prepare(&witness), Err(HelmholtzError::Cancelled)));
    assert!(matches!(
        prepared.estimate(omegas[2], MomentDegree::Octupole, &gate),
        Err(HelmholtzError::Cancelled)
    ));
}

#[test]
fn zero_flow_signed_trace_retains_a_generalized_dipole_load() {
    let gate = CancelGate::new_clock_free();
    let (surface, ends) = two_port_fixture();
    let index = |port: &Aperture| port.shape.iter().position(|&weight| weight != 0.0).unwrap();
    let (a, b) = (index(&ends[0]), index(&ends[1]));
    let mut port = ends[0].clone();
    port.reference_point = [0.0; 3];
    port.shape[a] = surface.areas()[b];
    port.shape[b] = -surface.areas()[a];
    let ports = [port];
    let medium = Medium::air();
    let omegas = [5.0, 10.0, 35.0].map(|hz| hz * TAU);
    let witness = reference(&surface, &ports, &omegas, medium, &gate);
    assert_eq!(witness.volume_gains[0], 0.0);
    let prepared = PreparedApertureMultipoles::prepare(
        &surface,
        &ports,
        medium,
        &witness,
        calibration(),
        &gate,
    )
    .unwrap();
    let monopole = prepared
        .estimate(omegas[2], MomentDegree::Monopole, &gate)
        .unwrap();
    let dipole = prepared
        .estimate(omegas[2], MomentDegree::Dipole, &gate)
        .unwrap();
    assert_eq!(monopole.impedance[0].re, 0.0);
    assert!(dipole.impedance[0].re > 0.0);
    assert_eq!(monopole.impedance[0].im, dipole.impedance[0].im);
    let compact = prepared
        .qualify(
            &witness,
            &[2],
            MomentDegree::Dipole,
            COMPACT_ERROR_LIMIT,
            &gate,
        )
        .unwrap();
    let baked = compact
        .bake_or_galerkin(&surface, &ports, &omegas[2..], medium, budget(), &gate)
        .unwrap();
    assert_eq!(baked.rows[0].impedance, dipole.impedance);
    assert!(baked.acoustic(0).is_err());
}
