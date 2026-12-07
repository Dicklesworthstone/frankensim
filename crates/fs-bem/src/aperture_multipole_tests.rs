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
fn composed_galerkin_references_match_and_qualify_like_a_whole_band() {
    let gate = CancelGate::new_clock_free();
    let (surface, apertures) = two_port_fixture();
    let medium = Medium::air();
    let omegas = [5.0, 10.0, 35.0, 60.0].map(|hz| hz * TAU);
    let direct = reference(&surface, &apertures, &omegas, medium, &gate);
    let even = reference(&surface, &apertures, &[omegas[0], omegas[2]], medium, &gate);
    let odd = reference(&surface, &apertures, &[omegas[1], omegas[3]], medium, &gate);
    let references = [&odd, &even];
    let merged =
        combine_galerkin_references(&surface, &apertures, medium, 0, &references, &gate).unwrap();
    assert_eq!(merged.declaration, direct.declaration);
    assert_eq!(merged.apertures, direct.apertures);
    assert_eq!(merged.volume_gains, direct.volume_gains);
    assert_eq!(merged.rows.len(), direct.rows.len());
    for (actual, expected) in merged.rows.iter().zip(&direct.rows) {
        assert_eq!(actual.omega.to_bits(), expected.omega.to_bits());
        assert_eq!(actual.route, expected.route);
        assert_eq!(
            actual.reciprocity_defect.to_bits(),
            expected.reciprocity_defect.to_bits()
        );
        assert_eq!(
            actual.passivity_margin.to_bits(),
            expected.passivity_margin.to_bits()
        );
        for (a, b) in actual.impedance.iter().zip(&expected.impedance) {
            assert_eq!(
                (a.re.to_bits(), a.im.to_bits()),
                (b.re.to_bits(), b.im.to_bits())
            );
        }
    }
    let bake = |witness| {
        PreparedApertureMultipoles::prepare(
            &surface,
            &apertures,
            medium,
            witness,
            calibration(),
            &gate,
        )
        .unwrap()
        .qualify(
            witness,
            &[2, 3],
            MomentDegree::Octupole,
            COMPACT_ERROR_LIMIT,
            &gate,
        )
        .unwrap()
        .bake_or_galerkin(&surface, &apertures, &omegas[2..], medium, budget(), &gate)
        .unwrap()
    };
    let baked = bake(&merged);
    let baseline = bake(&direct);
    assert_eq!(baked.declaration, baseline.declaration);
    for (actual, expected) in baked.rows.iter().zip(&baseline.rows) {
        assert_eq!(actual.route, "compact-L3");
        assert_eq!(actual.impedance, expected.impedance);
    }

    let mut swapped = apertures.clone();
    swapped.reverse();
    let different_medium = Medium {
        density: medium.density * 1.01,
        ..medium
    };
    for (ports, gas, refinement, banks) in [
        (apertures.as_slice(), medium, 0, &[&even, &direct][..]),
        (apertures.as_slice(), medium, 0, &[][..]),
        (apertures.as_slice(), different_medium, 0, &references[..]),
        (apertures.as_slice(), medium, 1, &references[..]),
        (swapped.as_slice(), medium, 0, &references[..]),
    ] {
        assert!(
            combine_galerkin_references(&surface, ports, gas, refinement, banks, &gate).is_err()
        );
    }
    gate.request();
    assert!(matches!(
        combine_galerkin_references(&surface, &apertures, medium, 0, &references, &gate),
        Err(HelmholtzError::Cancelled)
    ));
}

#[test]
fn resistance_calibration_qualifies_the_block_and_preserves_reactance() {
    let gate = CancelGate::new_clock_free();
    let (surface, apertures) = two_port_fixture();
    let medium = Medium::air();
    let omegas = [5.0, 10.0, 35.0, 60.0].map(|hz| hz * TAU);
    let witness = reference(&surface, &apertures, &omegas, medium, &gate);
    let prepare = || {
        PreparedApertureMultipoles::prepare(
            &surface,
            &apertures,
            medium,
            &witness,
            calibration(),
            &gate,
        )
        .unwrap()
    };
    let degree = MomentDegree::Octupole;
    let comparison = ResistanceComparison {
        ports: &[0, 1],
        relative_tolerance: 0.05,
    };
    let original = prepare()
        .qualify(&witness, &[2], degree, COMPACT_ERROR_LIMIT, &gate)
        .unwrap();
    let calibrated = prepare()
        .qualify_with_resistance(
            &witness,
            &[2],
            degree,
            COMPACT_ERROR_LIMIT,
            comparison,
            &gate,
        )
        .unwrap();
    let (accepted, maximum_error) = calibrated.resistance_comparison().unwrap();
    assert_eq!(accepted.ports, comparison.ports);
    assert_eq!(accepted.relative_tolerance, comparison.relative_tolerance);
    assert!(maximum_error < comparison.relative_tolerance);
    assert!(original.resistance_comparison().is_none());

    let bake = |candidate: &QualifiedApertureMultipoles, omega| {
        candidate
            .bake_or_galerkin(&surface, &apertures, &[omega], medium, budget(), &gate)
            .unwrap()
    };
    let raw = bake(&original, omegas[2]);
    let corrected = bake(&calibrated, omegas[2]);
    assert_eq!(raw.rows[0].route, "compact-L3");
    assert_eq!(corrected.rows[0].route, "compact-resistance-calibrated");
    assert_ne!(raw.declaration, corrected.declaration);
    assert_eq!(raw.volume_gains, corrected.volume_gains);
    let row = &corrected.rows[0];
    assert!(row.reciprocity_defect == 0.0 && row.passivity_margin >= POWER_FLOOR);
    let anchor = prepare().estimate(omegas[1], degree, &gate).unwrap();
    let scale = |i: usize| {
        let index = i * 2 + i;
        det::sqrt(witness.rows[1].impedance[index].re) / det::sqrt(anchor.impedance[index].re)
    };
    for a in 0..2 {
        for b in 0..2 {
            let index = a * 2 + b;
            assert_eq!(
                row.impedance[index].im.to_bits(),
                raw.rows[0].impedance[index].im.to_bits()
            );
            let expected = raw.rows[0].impedance[index].re * scale(a) * scale(b);
            assert!((row.impedance[index].re / expected - 1.0).abs() < 1e-15);
        }
    }
    let fallback = bake(&calibrated, omegas[3]);
    assert_eq!(fallback.rows[0].route, "galerkin");
    assert_eq!(fallback.rows[0].impedance, witness.rows[3].impedance);

    let tight = ResistanceComparison {
        relative_tolerance: 1e-12,
        ..comparison
    };
    assert!(matches!(
        prepare().qualify_with_resistance(
            &witness,
            &[2],
            degree,
            COMPACT_ERROR_LIMIT,
            tight,
            &gate
        ),
        Err(HelmholtzError::BadParameter {
            what: "compact aperture sample exceeds the held-out resistance error gate",
        })
    ));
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

#[test]
fn same_chart_signed_modes_keep_distributed_cross_reactance() {
    let gate = CancelGate::new_clock_free();
    let (surface, ends) = two_port_fixture();
    let mean = &ends[0];
    let a = mean.shape.iter().position(|&weight| weight != 0.0).unwrap();
    let b = surface
        .centroids()
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != a)
        .min_by(|(_, x), (_, y)| {
            norm(sub(**x, mean.reference_point)).total_cmp(&norm(sub(**y, mean.reference_point)))
        })
        .unwrap()
        .0;
    let areas = surface.areas();
    let mut signed = mean.clone();
    signed.shape[a] = 4096.0 * areas[b];
    signed.shape[b] = -4096.0 * areas[a];
    let ports = [mean.clone(), signed];
    let medium = Medium::air();
    let omegas = [5.0, 10.0, 35.0, 45.0].map(|hz| hz * TAU);
    let witness = reference(&surface, &ports, &omegas, medium, &gate);
    assert_eq!(witness.volume_gains[1], 0.0);
    let settings = Calibration {
        maximum_quadrature_pairs: 210,
        ..calibration()
    };
    let prepared =
        PreparedApertureMultipoles::prepare(&surface, &ports, medium, &witness, settings, &gate)
            .unwrap();
    assert_eq!(prepared.quadrature_pairs(), 210);

    let triangles = surface.triangles().unwrap();
    let (_, constant) =
        sample_port(&ports[0], triangles, areas, witness.volume_gains[0], &gate).unwrap();
    let (_, signed) = sample_port(&ports[1], triangles, areas, 0.0, &gate).unwrap();
    let k = omegas[2] / medium.sound_speed;
    let mut direct = 0.0;
    for left in &signed {
        for right in &constant {
            let distance = norm(sub(left.offset, right.offset));
            if distance > 0.0 {
                direct -= left.weight * right.weight * 2.0 * det::sin(0.5 * k * distance).powi(2)
                    / distance;
            }
        }
    }
    let Reactive::Distributed(radial) = prepared.pairs[1].reactive else {
        panic!("same-chart cross term must use distributed quadrature");
    };
    assert!(direct.abs() > f64::EPSILON);
    assert!((distributed_regular(radial, k) / direct - 1.0).abs() < 1e-9);
    let compact = prepared
        .qualify(
            &witness,
            &[2],
            MomentDegree::Octupole,
            COMPACT_ERROR_LIMIT,
            &gate,
        )
        .unwrap();
    let ready = compact
        .bake_or_galerkin(&surface, &ports, &omegas[2..3], medium, budget(), &gate)
        .unwrap();
    let row = &ready.rows[0];
    assert_eq!(row.route, "compact-L3");
    assert_eq!(row.reciprocity_defect, 0.0);
    assert!(row.passivity_margin >= POWER_FLOOR);
    assert!(row.impedance[3].re > 0.0);
    assert_eq!(row.impedance[1], row.impedance[2]);
    let fallback = compact
        .bake_or_galerkin(&surface, &ports, &omegas[3..], medium, budget(), &gate)
        .unwrap();
    assert_eq!(fallback.rows[0].route, "galerkin");
    assert_eq!(fallback.rows[0].impedance, witness.rows[3].impedance);
}

#[test]
fn overlapping_distinct_aperture_charts_still_refuse() {
    let gate = CancelGate::new_clock_free();
    let (surface, apertures) = two_port_fixture();
    let given = &apertures[0];
    let mut shifted = given.clone();
    shifted.reference_point[0] += 1e-4;
    let mut opposed = given.clone();
    opposed.normal = given.normal.map(|coordinate| -coordinate);
    let medium = Medium::air();
    let omegas = [5.0, 10.0].map(|hz| hz * TAU);
    for other in [shifted, opposed] {
        let ports = [given.clone(), other];
        let witness = reference(&surface, &ports, &omegas, medium, &gate);
        assert!(matches!(
            PreparedApertureMultipoles::prepare(
                &surface,
                &ports,
                medium,
                &witness,
                calibration(),
                &gate,
            ),
            Err(HelmholtzError::BadParameter {
                what: "compact aperture support balls must be disjoint",
            })
        ));
    }
}
